"""Causal weekly evaluation of Fourier + Morlet volatility preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import volatility as _v
from .data import INTERVAL_MS
from .fourier_wavelet_features import (
    FOURIER_WAVELET_VOLATILITY_GROUPS,
    FourierWaveletFeatureStore,
    build_fourier_wavelet_feature_store,
    build_fourier_wavelet_volatility_dataset,
)
from .rolling_evaluation import (
    InsufficientRollingEvaluationData,
    build_rolling_cutoffs,
    required_rolling_rows,
)


EVALUATION_WEEKS = 90


@dataclass(frozen=True)
class FourierWaveletVolatilityResult:
    interval: str
    weeks: int
    horizon_steps: int
    required_rows: int
    cutoffs: pd.DataFrame
    detail: pd.DataFrame
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)
    block_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    paired_comparisons: pd.DataFrame = field(default_factory=pd.DataFrame)
    evidence: pd.DataFrame = field(default_factory=pd.DataFrame)


def _empty_walk_forward_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task": pd.Series(dtype="object"),
            "metric": pd.Series(dtype="object"),
            "folds_valid": pd.Series(dtype="int64"),
            "mean": pd.Series(dtype="float64"),
            "model": pd.Series(dtype="object"),
            "group": pd.Series(dtype="object"),
        }
    )


def _dataset_at_cutoff(
    frame: pd.DataFrame,
    interval: str,
    full: _v.VolatilityDataset,
    store: FourierWaveletFeatureStore,
    prefix_rows: int,
) -> _v.VolatilityDataset:
    horizon = full.horizon_steps
    window = full.window_size
    labelled_rows = prefix_rows - window - horizon + 1
    latest_index = prefix_rows - window
    if labelled_rows < 1 or latest_index < 0:
        raise ValueError("Il cutoff non contiene una storia supervisionata completa.")
    groups = store.groups()
    latest_feature_time = pd.to_datetime(frame["open_time"].iloc[prefix_rows - 1], utc=True)
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    return _v.VolatilityDataset(
        features={
            group: values.iloc[:labelled_rows].reset_index(drop=True)
            for group, values in groups.items()
        },
        target_volatility=full.target_volatility.iloc[:labelled_rows].reset_index(drop=True),
        target_log_volatility=full.target_log_volatility.iloc[:labelled_rows].reset_index(drop=True),
        feature_times=full.feature_times.iloc[:labelled_rows].reset_index(drop=True),
        target_end_times=full.target_end_times.iloc[:labelled_rows].reset_index(drop=True),
        latest_features={
            group: values.iloc[[latest_index]].reset_index(drop=True)
            for group, values in groups.items()
        },
        latest_feature_time=latest_feature_time,
        horizon_steps=horizon,
        window_size=window,
        decision_times=(
            full.decision_times.iloc[:labelled_rows].reset_index(drop=True)
            if full.decision_times is not None
            else None
        ),
        latest_decision_time=latest_feature_time + step,
    )


def _actual_volatility(frame: pd.DataFrame, cutoff) -> float:
    close = frame["close"].to_numpy(dtype=float)
    path = np.r_[
        close[int(cutoff.cutoff_position)],
        close[int(cutoff.hidden_start_position) : int(cutoff.hidden_end_position) + 1],
    ]
    return float(np.sqrt(np.sum(np.diff(np.log(path)) ** 2)))


def _common_row(cutoff, dataset: _v.VolatilityDataset, actual_volatility: float) -> dict:
    return {
        "week": int(cutoff.week),
        "block_id": int(cutoff.block_id),
        "feature_time": cutoff.cutoff_time,
        "decision_time": cutoff.hidden_start_time,
        "target_end_open_time": cutoff.hidden_end_time,
        "target_available_time": cutoff.future_end_exclusive,
        "history_rows": int(cutoff.prefix_rows),
        "supervised_rows": int(len(dataset.target_volatility)),
        "actual_volatility": float(actual_volatility),
    }


def _model_rows(
    cutoff,
    dataset: _v.VolatilityDataset,
    forecast: pd.DataFrame,
    actual_volatility: float,
) -> list[dict]:
    common = _common_row(cutoff, dataset, actual_volatility)
    rows: list[dict] = []
    for prediction in forecast.to_dict("records"):
        group = str(prediction["group"])
        threshold = float(prediction["threshold"])
        actual_class = int(actual_volatility > threshold)
        probability = float(prediction["probability"])
        class_valid = bool(
            prediction["classification_status"] == "ok"
            and np.isfinite(probability)
            and 0.0 <= probability <= 1.0
        )
        rows.append(
            {
                **common,
                "task": "classificazione",
                "group": group,
                "model": "logistic_regression",
                "method": f"{group}/logistic_regression",
                "threshold": threshold,
                "actual": actual_class,
                "prediction": probability if class_valid else np.nan,
                "loss": (probability - actual_class) ** 2 if class_valid else np.nan,
                "valid": class_valid,
                "status": prediction["classification_status"],
                "C": prediction["C"],
                "alpha": np.nan,
                "validation_score": prediction["validation_brier"],
                "training_rows": int(prediction["tuning_train_rows"]),
                "validation_rows": int(prediction["tuning_validation_rows"]),
                "validation_origins": int(prediction["validation_origins"]),
                "fit_rows": int(prediction["classification_fit_rows"]),
            }
        )
        predicted = float(prediction["predicted_volatility"])
        regression_valid = bool(
            prediction["regression_status"] == "ok" and np.isfinite(predicted)
        )
        rows.append(
            {
                **common,
                "task": "regressione",
                "group": group,
                "model": "ridge_regression",
                "method": f"{group}/ridge_regression",
                "threshold": threshold,
                "actual": float(actual_volatility),
                "prediction": predicted if regression_valid else np.nan,
                "loss": (predicted - actual_volatility) ** 2 if regression_valid else np.nan,
                "valid": regression_valid,
                "status": prediction["regression_status"],
                "C": np.nan,
                "alpha": prediction["alpha"],
                "validation_score": prediction["validation_rmse"],
                "training_rows": int(prediction["tuning_train_rows"]),
                "validation_rows": int(prediction["tuning_validation_rows"]),
                "validation_origins": int(prediction["validation_origins"]),
                "fit_rows": int(prediction["regression_fit_rows"]),
            }
        )
    return rows


def _baseline_rows(
    cutoff,
    dataset: _v.VolatilityDataset,
    threshold: float,
    actual_volatility: float,
) -> list[dict]:
    common = _common_row(cutoff, dataset, actual_volatility)
    target = dataset.target_volatility.to_numpy(dtype=float)
    labels = (target > threshold).astype(int)
    actual_class = int(actual_volatility > threshold)
    probability = float(np.mean(labels))
    mean_prediction = float(np.mean(target))
    persistence = float(target[-1])
    base = {
        "threshold": float(threshold),
        "C": np.nan,
        "alpha": np.nan,
        "validation_score": np.nan,
        "training_rows": int(len(target)),
        "validation_rows": 0,
        "validation_origins": 0,
        "fit_rows": int(len(target)),
        "valid": True,
        "status": "ok",
    }
    return [
        {
            **common,
            **base,
            "task": "classificazione",
            "group": "baseline_prevalenza",
            "model": "constant_probability",
            "method": "baseline_prevalenza/constant_probability",
            "actual": actual_class,
            "prediction": probability,
            "loss": (probability - actual_class) ** 2,
        },
        {
            **common,
            **base,
            "task": "regressione",
            "group": "baseline_media",
            "model": "historical_mean",
            "method": "baseline_media/historical_mean",
            "actual": actual_volatility,
            "prediction": mean_prediction,
            "loss": (mean_prediction - actual_volatility) ** 2,
        },
        {
            **common,
            **base,
            "task": "regressione",
            "group": "baseline_persistenza",
            "model": "last_observation",
            "method": "baseline_persistenza/last_observation",
            "actual": actual_volatility,
            "prediction": persistence,
            "loss": (persistence - actual_volatility) ** 2,
        },
    ]


def evaluate_fourier_wavelet_volatility(
    frame: pd.DataFrame,
    interval: str,
    *,
    weeks: int,
    min_supervised_rows: int = 512,
    feature_store: FourierWaveletFeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FourierWaveletVolatilityResult:
    """Freeze two volatility tasks on disjoint future seven-day blocks."""

    required = required_rolling_rows(
        interval,
        weeks=weeks,
        window_size=256,
        min_supervised_rows=min_supervised_rows,
    )
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    cutoffs = build_rolling_cutoffs(
        frame,
        interval,
        weeks=weeks,
        window_size=256,
        min_supervised_rows=min_supervised_rows,
    )
    store = feature_store or build_fourier_wavelet_feature_store(frame, interval)
    full = build_fourier_wavelet_volatility_dataset(
        frame, interval, feature_store=store
    )
    detail: list[dict] = []
    for cutoff in cutoffs.itertuples(index=False):
        dataset = _dataset_at_cutoff(
            frame, interval, full, store, int(cutoff.prefix_rows)
        )
        forecast = _v._current_forecast(
            dataset, interval, _empty_walk_forward_summary()
        )
        if tuple(forecast["group"]) != FOURIER_WAVELET_VOLATILITY_GROUPS:
            raise RuntimeError("Il forecast non contiene i quattro gruppi congelati.")
        actual_volatility = _actual_volatility(frame, cutoff)
        detail.extend(_model_rows(cutoff, dataset, forecast, actual_volatility))
        threshold = float(forecast["threshold"].iloc[0])
        detail.extend(
            _baseline_rows(cutoff, dataset, threshold, actual_volatility)
        )
        if progress_callback is not None:
            progress_callback(int(cutoff.week), int(weeks))
    detail_frame = pd.DataFrame(detail)
    if detail_frame.duplicated(["week", "task", "method"]).any():
        raise RuntimeError("La valutazione contiene righe settimana/task/metodo duplicate.")
    return FourierWaveletVolatilityResult(
        interval=interval,
        weeks=int(weeks),
        horizon_steps=_v.volatility_horizon_steps(interval),
        required_rows=required,
        cutoffs=cutoffs,
        detail=detail_frame,
    )


def run_fourier_wavelet_volatility_90_week_evaluation(
    frame: pd.DataFrame,
    *,
    feature_store: FourierWaveletFeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FourierWaveletVolatilityResult:
    """Run the frozen BTC-style daily 90-week preprocessing evaluation."""

    required = required_rolling_rows("1d", weeks=EVALUATION_WEEKS, window_size=256)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    times = pd.to_datetime(frame.get("open_time"), utc=True, errors="raise")
    if len(times) < 2 or (times.diff().iloc[1:] != pd.Timedelta(days=1)).any():
        raise ValueError("L'esperimento a 90 settimane richiede candele giornaliere 1d.")
    result = evaluate_fourier_wavelet_volatility(
        frame,
        "1d",
        weeks=EVALUATION_WEEKS,
        feature_store=feature_store,
        progress_callback=progress_callback,
    )
    from .fourier_wavelet_volatility_stats import (
        attach_fourier_wavelet_statistics,
    )

    return attach_fourier_wavelet_statistics(result)

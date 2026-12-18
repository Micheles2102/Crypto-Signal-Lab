"""Causal 90-week evaluation of decomposed seven-day signed returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import direction as _d
from . import volatility as _v
from .return_decomposition import (
    RETURN_METHODS,
    DecomposedReturnForecast,
    fit_decomposed_return_models,
)
from .return_decomposition_stats import (
    build_return_decomposition_blocks,
    build_return_decomposition_comparisons,
    build_return_decomposition_evidence,
    summarize_return_decomposition,
)
from .rolling_evaluation import (
    InsufficientRollingEvaluationData,
    WST_EXPERIMENT_GROUPS,
    _datasets_at_cutoff,
    build_rolling_cutoffs,
    required_rolling_rows,
)


@dataclass(frozen=True)
class ReturnDecompositionResult:
    interval: str
    weeks: int
    horizon_steps: int
    required_rows: int
    cutoffs: pd.DataFrame
    detail: pd.DataFrame
    summary: pd.DataFrame
    block_metrics: pd.DataFrame
    paired_comparisons: pd.DataFrame
    evidence: pd.DataFrame


def _fit_group_forecast(
    dataset: _d.DirectionDataset,
    group: str,
) -> DecomposedReturnForecast:
    """Fit the three components on the runner's existing causal split."""

    if group not in dataset.features or group not in dataset.latest_features:
        raise ValueError(f"Feature group missing from direction dataset: {group}.")
    split = _v._current_split(dataset, "1d")
    target = dataset.target_log_return.to_numpy(dtype=float)
    return fit_decomposed_return_models(
        dataset.features[group],
        target,
        split.train,
        split.validation_origins,
        np.arange(len(target), dtype=np.intp),
        dataset.latest_features[group],
    )


def _finite_scalar(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(values[0]) if len(values) == 1 and np.isfinite(values[0]) else np.nan


def _squared(value: float) -> float:
    if not np.isfinite(value):
        return np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.square(np.float64(value)))
    return result if np.isfinite(result) else np.nan


def _common_row(
    cutoff: pd.Series,
    *,
    group: str,
    method: str,
    actual_return: float,
    supervised_rows: int,
) -> dict[str, object]:
    return {
        "week": int(cutoff.week),
        "block_id": int(cutoff.block_id),
        "cutoff_time": cutoff.cutoff_time,
        "feature_open_time": cutoff.cutoff_time,
        "decision_time": cutoff.hidden_start_time,
        "future_start_time": cutoff.hidden_start_time,
        "future_end_time": cutoff.hidden_end_time,
        "future_end_exclusive": cutoff.future_end_exclusive,
        "history_rows": int(cutoff.prefix_rows),
        "supervised_rows": int(supervised_rows),
        "group": group,
        "method": method,
        "actual_return": float(actual_return),
        "actual_magnitude": float(abs(actual_return)),
        "actual_class": int(actual_return > 0.),
        "horizon_steps": int(cutoff.hidden_rows),
        "feature_version": "baseline" if group.startswith("baseline_") else "wst_experiment",
    }


def _scored_row(
    base: dict[str, object],
    *,
    probability: float,
    predicted_magnitude: float,
    predicted_return: float,
    classification_status: str,
    magnitude_status: str,
    direct_status: str,
    method_status: str,
    classification_applicable: bool,
    magnitude_applicable: bool,
    audit: dict[str, object],
) -> dict[str, object]:
    classification_valid = bool(
        classification_applicable
        and classification_status == "ok"
        and np.isfinite(probability)
        and 0. <= probability <= 1.
    )
    magnitude_valid = bool(
        magnitude_applicable
        and magnitude_status == "ok"
        and np.isfinite(predicted_magnitude)
        and predicted_magnitude >= 0.
    )
    return_valid = bool(method_status == "ok" and np.isfinite(predicted_return))
    actual_return = float(base["actual_return"])
    actual_magnitude = float(base["actual_magnitude"])
    actual_class = int(base["actual_class"])
    return_error = predicted_return - actual_return if return_valid else np.nan
    magnitude_error = (
        predicted_magnitude - actual_magnitude if magnitude_valid else np.nan
    )
    classification_loss = (
        (probability - actual_class) ** 2 if classification_valid else np.nan
    )
    row = {
        **base,
        "probability": probability,
        "predicted_class": bool(probability >= .5) if classification_valid else None,
        "predicted_magnitude": predicted_magnitude,
        "predicted_return": predicted_return,
        "classification_valid": classification_valid,
        "magnitude_valid": magnitude_valid,
        "return_valid": return_valid,
        "classification_status": classification_status,
        "magnitude_status": magnitude_status,
        "direct_status": direct_status,
        "method_status": method_status,
        "classification_loss": classification_loss,
        "magnitude_error": magnitude_error,
        "magnitude_squared_error": _squared(magnitude_error),
        "return_error": return_error,
        "absolute_error": abs(return_error) if return_valid else np.nan,
        "squared_error": _squared(return_error),
        "sign_correct": (
            bool(np.sign(predicted_return) == np.sign(actual_return))
            if return_valid else None
        ),
    }
    for key in (
        "C",
        "magnitude_alpha",
        "direct_alpha",
        "validation_brier",
        "validation_magnitude_rmse",
        "validation_direct_rmse",
        "magnitude_smearing_factor",
        "train_rows",
        "validation_origins",
        "classification_fit_rows",
        "magnitude_fit_rows",
        "direct_fit_rows",
    ):
        row[key] = audit.get(key, np.nan)
    return row


def _combined_status(forecast: DecomposedReturnForecast) -> str:
    if forecast.classification_status != "ok":
        return forecast.classification_status
    if forecast.magnitude_status != "ok":
        return forecast.magnitude_status
    return "ok"


def _feature_rows(
    cutoff: pd.Series,
    dataset: _d.DirectionDataset,
    group: str,
    forecast: DecomposedReturnForecast,
    actual_return: float,
) -> list[dict[str, object]]:
    probability = _finite_scalar(forecast.probability)
    magnitude = _finite_scalar(forecast.predicted_magnitude)
    predictions = {
        "ridge_direct": _finite_scalar(forecast.predicted_direct_return),
        "two_stage_soft": _finite_scalar(forecast.predicted_soft_return),
        "two_stage_hard": _finite_scalar(forecast.predicted_hard_return),
    }
    statuses = {
        "ridge_direct": forecast.direct_status,
        "two_stage_soft": _combined_status(forecast),
        "two_stage_hard": _combined_status(forecast),
    }
    rows = []
    for method in RETURN_METHODS:
        staged = method != "ridge_direct"
        base = _common_row(
            cutoff,
            group=group,
            method=method,
            actual_return=actual_return,
            supervised_rows=len(dataset.target_log_return),
        )
        rows.append(
            _scored_row(
                base,
                probability=probability,
                predicted_magnitude=magnitude,
                predicted_return=predictions[method],
                classification_status=forecast.classification_status,
                magnitude_status=forecast.magnitude_status,
                direct_status=forecast.direct_status,
                method_status=statuses[method],
                classification_applicable=staged,
                magnitude_applicable=staged,
                audit=forecast.audit,
            )
        )
    return rows


def _baseline_rows(
    cutoff: pd.Series,
    dataset: _d.DirectionDataset,
    actual_return: float,
) -> list[dict[str, object]]:
    target = dataset.target_log_return.to_numpy(dtype=float)
    predictions = (
        ("baseline_zero", "zero_return", 0.),
        ("baseline_media", "mean_return", float(np.mean(target))),
    )
    rows = []
    for group, method, prediction in predictions:
        base = _common_row(
            cutoff,
            group=group,
            method=method,
            actual_return=actual_return,
            supervised_rows=len(target),
        )
        rows.append(
            _scored_row(
                base,
                probability=np.nan,
                predicted_magnitude=np.nan,
                predicted_return=prediction,
                classification_status="not_applicable",
                magnitude_status="not_applicable",
                direct_status="not_applicable",
                method_status="ok",
                classification_applicable=False,
                magnitude_applicable=False,
                audit={},
            )
        )
    return rows


def run_return_decomposition_90_week_evaluation(
    frame: pd.DataFrame,
    *,
    feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ReturnDecompositionResult:
    """Evaluate three return estimators on the frozen daily 90-week cohort."""

    interval = "1d"
    weeks = 90
    window_size = 256
    if "open_time" in frame:
        times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
        if len(times) > 1 and (times.diff().iloc[1:] != pd.Timedelta(days=1)).any():
            raise ValueError(
                "L'esperimento sui rendimenti richiede dati giornalieri 1d regolari."
            )
    required = required_rolling_rows(interval, weeks, window_size)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    cutoffs = build_rolling_cutoffs(
        frame, interval, weeks=weeks, window_size=window_size
    )
    store = feature_store
    if store is None:
        store = _v.build_feature_store(
            frame, interval, window_size, include_wst=True
        )
    store = _v._resolve_feature_store(
        frame,
        interval,
        window_size,
        store,
        feature_version="wst_experiment",
    )
    groups = store.groups("wst_experiment")
    if tuple(groups) != WST_EXPERIMENT_GROUPS:
        raise ValueError("Il FeatureStore deve contenere i cinque gruppi WST congelati.")
    full_volatility = _v.build_volatility_dataset(
        frame,
        interval,
        window_size,
        feature_version="wst_experiment",
        feature_store=store,
    )
    direction_targets = _d.build_direction_targets(frame, interval, window_size)
    closes = frame["close"].to_numpy(dtype=float)
    detail: list[dict[str, object]] = []

    for cutoff in cutoffs.itertuples(index=False):
        cutoff_series = pd.Series(cutoff._asdict())
        _, dataset = _datasets_at_cutoff(
            frame,
            interval,
            full_volatility,
            direction_targets,
            int(cutoff.prefix_rows),
            feature_store=store,
            feature_version="wst_experiment",
        )
        actual_return = float(
            np.log(closes[int(cutoff.hidden_end_position)])
            - np.log(closes[int(cutoff.cutoff_position)])
        )
        for group in WST_EXPERIMENT_GROUPS:
            forecast = _fit_group_forecast(dataset, group)
            detail.extend(
                _feature_rows(
                    cutoff_series, dataset, group, forecast, actual_return
                )
            )
        detail.extend(_baseline_rows(cutoff_series, dataset, actual_return))
        if progress_callback is not None:
            progress_callback(int(cutoff.week), weeks)

    detail_frame = pd.DataFrame(detail)
    summary = summarize_return_decomposition(detail_frame, expected_weeks=weeks)
    blocks = build_return_decomposition_blocks(detail_frame, expected_weeks=weeks)
    comparisons = build_return_decomposition_comparisons(
        detail_frame, expected_weeks=weeks
    )
    evidence = build_return_decomposition_evidence(
        comparisons, blocks, expected_weeks=weeks
    )
    return ReturnDecompositionResult(
        interval=interval,
        weeks=weeks,
        horizon_steps=7,
        required_rows=required,
        cutoffs=cutoffs,
        detail=detail_frame,
        summary=summary,
        block_metrics=blocks,
        paired_comparisons=comparisons,
        evidence=evidence,
    )

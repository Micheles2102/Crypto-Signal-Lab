"""Valutazione pseudo-live su finestre settimanali non sovrapposte."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd

from . import direction as _d
from . import volatility as _v
from .data import INTERVAL_MS
from .evaluation_stats import (
    build_block_metrics,
    build_evidence,
    build_paired_comparisons,
    build_wst_evidence,
    build_wst_paired_comparisons,
)
from .volatility import volatility_horizon_steps


FEATURE_GROUPS = ("tradizionali", "trasformate", "combinate")
WST_EXPERIMENT_GROUPS = (
    "tradizionali",
    "trasformate",
    "combinate",
    "scattering",
    "scattering_fourier_haar",
)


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


class InsufficientRollingEvaluationData(ValueError):
    """La serie non contiene il prefisso minimo e tutte le settimane richieste."""

    def __init__(self, available: int, required: int) -> None:
        self.available = int(available)
        self.required = int(required)
        super().__init__(
            f"Disponibili {self.available} candele; ne servono almeno "
            f"{self.required} per la verifica rolling."
        )


@dataclass(frozen=True)
class RollingEvaluationResult:
    interval: str
    weeks: int
    horizon_steps: int
    required_rows: int
    cutoffs: pd.DataFrame
    detail: pd.DataFrame
    summary: pd.DataFrame
    block_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    paired_comparisons: pd.DataFrame = field(default_factory=pd.DataFrame)
    legacy_diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)
    evidence: pd.DataFrame = field(default_factory=pd.DataFrame)


def required_rolling_rows(
    interval: str,
    weeks: int = 30,
    window_size: int = 256,
    min_supervised_rows: int = 512,
) -> int:
    """Candele necessarie per il primo prefisso e tutti i target nascosti."""

    if isinstance(weeks, (bool, np.bool_)) or not isinstance(weeks, (int, np.integer)) or weeks < 1:
        raise ValueError("weeks deve essere un intero strettamente positivo.")
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size != 256
    ):
        raise ValueError("window_size deve essere esattamente 256 candele.")
    if (
        isinstance(min_supervised_rows, (bool, np.bool_))
        or not isinstance(min_supervised_rows, (int, np.integer))
        or min_supervised_rows < 1
    ):
        raise ValueError("min_supervised_rows deve essere un intero strettamente positivo.")
    horizon = volatility_horizon_steps(interval)
    effective_minimum = max(min_supervised_rows, 21 * horizon)
    return int(window_size + effective_minimum - 1 + (weeks + 1) * horizon)


def available_extended_weeks(
    frame: pd.DataFrame,
    interval: str,
    window_size: int = 256,
    min_supervised_rows: int = 512,
) -> tuple[int, str]:
    """Sceglie quattro o tre blocchi completi, altrimenti il controllo limitato."""

    for weeks in (120, 90, 30):
        required = required_rolling_rows(interval, weeks, window_size, min_supervised_rows)
        if len(frame) >= required:
            status = "evidenza_limitata_30_settimane" if weeks == 30 else "ok"
            return weeks, status
    raise InsufficientRollingEvaluationData(len(frame), required)


def build_rolling_cutoffs(
    frame: pd.DataFrame,
    interval: str,
    weeks: int = 30,
    window_size: int = 256,
    min_supervised_rows: int = 512,
) -> pd.DataFrame:
    """Descrive prefissi e target completi senza sovrapposizione."""

    required = required_rolling_rows(interval, weeks, window_size, min_supervised_rows)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    if "open_time" not in frame:
        raise ValueError("Colonna mancante: open_time.")
    times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    if times.isna().any() or times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("I timestamp devono essere validi e strettamente cronologici.")
    if len(times) > 1 and (times.diff().iloc[1:] != step).any():
        raise ValueError("Le candele devono essere regolari e senza gap.")

    horizon = volatility_horizon_steps(interval)
    first_start = len(frame) - weeks * horizon
    rows = []
    for index in range(weeks):
        hidden_start = first_start + index * horizon
        hidden_end = hidden_start + horizon - 1
        rows.append(
            {
                "week": index + 1,
                "block_id": index // 30 + 1,
                "prefix_rows": hidden_start,
                "cutoff_position": hidden_start - 1,
                "cutoff_time": times.iloc[hidden_start - 1],
                "hidden_start_position": hidden_start,
                "hidden_end_position": hidden_end,
                "hidden_start_time": times.iloc[hidden_start],
                "hidden_end_time": times.iloc[hidden_end],
                "future_end_exclusive": times.iloc[hidden_end] + step,
                "hidden_rows": horizon,
            }
        )
    return pd.DataFrame(rows)


def _stable_error_mean(errors: pd.Series, *, root_mean_square: bool) -> float:
    """Media/RCM scalata, senza overflow del quadrato o underflow prematuro."""

    values = np.abs(pd.to_numeric(errors, errors="coerce").to_numpy(dtype=float))
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    scale = float(values.max())
    if scale == 0:
        return 0.0
    normalized = values / scale
    aggregate = (
        np.sqrt(np.mean(normalized * normalized))
        if root_mean_square
        else np.mean(normalized)
    )
    return float(scale * aggregate)


def _summarize_detail(
    detail: pd.DataFrame,
    expected_weeks: int,
    *,
    feature_groups: tuple[str, ...] = FEATURE_GROUPS,
) -> pd.DataFrame:
    """Aggrega perdite primitive sul supporto comune dei gruppi dichiarati."""

    # Legacy weekly rows are diagnostic inputs, never primary ranking/support.
    detail = detail[~detail["group"].isin(("trasformate_legacy_256", "combinate_legacy_256"))]
    rows: list[dict] = []
    for domain in detail["domain"].drop_duplicates():
        domain_rows = detail[detail.domain == domain]
        for task, valid_column in (
            ("classificazione", "classification_valid"),
            ("regressione", "regression_valid"),
        ):
            if valid_column not in domain_rows:
                continue
            valid_sets = []
            for group in feature_groups:
                group_rows = domain_rows[domain_rows.group == group]
                valid_sets.append(set(group_rows.loc[group_rows[valid_column].fillna(False), "week"]))
            common = set.intersection(*valid_sets) if valid_sets else set()
            for group in domain_rows["group"].drop_duplicates():
                group_rows = domain_rows[domain_rows.group == group]
                valid_count = int(group_rows[valid_column].fillna(False).sum())
                # I tre gruppi di feature devono comparire anche con supporto
                # nullo; una baseline non pertinente all'altro task, invece,
                # non aggiunge informazione e rimane fuori dal riepilogo.
                if valid_count == 0 and group not in feature_groups:
                    continue
                common_rows = group_rows[
                    group_rows["week"].isin(common) & group_rows[valid_column].fillna(False)
                ]
                if task == "classificazione":
                    primary = float(common_rows["classification_loss"].mean()) if len(common_rows) else np.nan
                    row = {
                        "domain": domain,
                        "task": task,
                        "primary_metric": "brier",
                        "group": group,
                        "primary_value": primary,
                        "accuracy": float(common_rows["classification_correct"].mean()) if len(common_rows) else np.nan,
                        "mae": np.nan,
                        "sign_accuracy": np.nan,
                    }
                else:
                    primary = _stable_error_mean(
                        common_rows["regression_error"], root_mean_square=True
                    )
                    signs = common_rows["sign_correct"].dropna()
                    row = {
                        "domain": domain,
                        "task": task,
                        "primary_metric": "rmse",
                        "group": group,
                        "primary_value": primary,
                        "accuracy": np.nan,
                        "mae": _stable_error_mean(
                            common_rows["regression_error"], root_mean_square=False
                        ),
                        "sign_accuracy": float(signs.mean()) if len(signs) else np.nan,
                    }
                row.update(
                    {
                        "valid_weeks": valid_count,
                        "common_weeks": len(common),
                        "expected_weeks": expected_weeks,
                        "rank": np.nan,
                        "stato": (
                            "non_valutabile"
                            if valid_count == 0
                            else "ok"
                            if len(common) == expected_weeks and valid_count == expected_weeks
                            else "supporto_incompleto"
                        ),
                    }
                )
                rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    for (_, _), positions in summary.groupby(["domain", "task"], sort=False).groups.items():
        model_positions = [
            position for position in positions
            if summary.loc[position, "group"] in feature_groups
        ]
        if not model_positions:
            continue
        model_rows = summary.loc[model_positions]
        comparable = (
            (model_rows["common_weeks"] == expected_weeks).all()
            and np.isfinite(model_rows["primary_value"]).all()
            and set(model_rows["group"]) == set(feature_groups)
        )
        if comparable:
            stable_values = model_rows["primary_value"].round(15)
            summary.loc[model_positions, "rank"] = stable_values.rank(
                method="min", ascending=True
            ).to_numpy()
    return summary


def _datasets_at_cutoff(
    frame: pd.DataFrame,
    interval: str,
    full_volatility: _v.VolatilityDataset,
    direction_targets: _d.DirectionTargets,
    prefix_rows: int,
    *,
    feature_store: _v.FeatureStore | None = None,
    feature_version: _v.FeatureVersion = "multiscale",
) -> tuple[_v.VolatilityDataset, _d.DirectionDataset]:
    """Crea viste causali: soli target noti e feature dell'ultimo cutoff."""

    horizon = full_volatility.horizon_steps
    window = full_volatility.window_size
    labelled_rows = prefix_rows - window - horizon + 1
    latest_index = prefix_rows - window
    # The caller validates the shared store once, before traversing cutoffs.
    # Keep the dataset fallback for compatibility with existing internal users.
    groups = feature_store.groups(feature_version) if feature_store is not None else full_volatility.features
    history_features = {
        group: values.iloc[:labelled_rows].reset_index(drop=True)
        for group, values in groups.items()
    }
    latest_features = {
        group: values.iloc[[latest_index]].reset_index(drop=True)
        for group, values in groups.items()
    }
    feature_times = full_volatility.feature_times.iloc[:labelled_rows].reset_index(drop=True)
    target_end_times = full_volatility.target_end_times.iloc[:labelled_rows].reset_index(drop=True)
    feature_time = pd.to_datetime(frame["open_time"].iloc[prefix_rows - 1], utc=True)
    volatility = _v.VolatilityDataset(
        features=history_features,
        target_volatility=full_volatility.target_volatility.iloc[:labelled_rows].reset_index(drop=True),
        target_log_volatility=full_volatility.target_log_volatility.iloc[:labelled_rows].reset_index(drop=True),
        feature_times=feature_times,
        target_end_times=target_end_times,
        latest_features=latest_features,
        latest_feature_time=feature_time,
        horizon_steps=horizon,
        window_size=window,
        decision_times=(full_volatility.decision_times.iloc[:labelled_rows].reset_index(drop=True)
                        if full_volatility.decision_times is not None else None),
        latest_decision_time=feature_time + pd.Timedelta(milliseconds=INTERVAL_MS[interval]),
    )
    direction = _d.DirectionDataset(
        features=history_features,
        target_log_return=pd.Series(
            direction_targets.target_log_return[:labelled_rows], name="target_log_return"
        ),
        target_positive=pd.Series(
            direction_targets.target_positive[:labelled_rows], name="target_positive"
        ),
        feature_times=feature_times,
        target_end_times=target_end_times,
        latest_features=latest_features,
        latest_feature_time=feature_time,
        latest_close=float(frame["close"].iloc[prefix_rows - 1]),
        horizon_steps=horizon,
        window_size=window,
        decision_times=volatility.decision_times,
        latest_decision_time=volatility.latest_decision_time,
    )
    return volatility, direction


def _forecast_volatility(dataset: _v.VolatilityDataset, interval: str) -> pd.DataFrame:
    # Il confronto finale usa le 30 settimane stesse; qui serve soltanto
    # congelare C, soglia e forecast causali per tutti e tre i gruppi.
    return _v._current_forecast(dataset, interval, _empty_walk_forward_summary())


def _forecast_direction(dataset: _d.DirectionDataset, interval: str) -> pd.DataFrame:
    return _d._current_forecast(dataset, interval, _empty_walk_forward_summary())


def _base_detail(
    cutoff: pd.Series,
    domain: str,
    group: str,
    supervised_rows: int,
    actual_class: bool,
    actual_value: float,
) -> dict:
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
        "domain": domain,
        "group": group,
        "actual_class": bool(actual_class),
        "actual_value": float(actual_value),
        "feature_version": "baseline" if group.startswith("baseline_") else "multiscale",
    }


def _scored_row(
    base: dict,
    probability: float,
    predicted_value: float,
    classification_status: str,
    regression_status: str,
    *,
    threshold: float = np.nan,
    selected_classification: bool = False,
    selected_regression: bool = False,
) -> dict:
    if base["domain"] == "volatilita" and not np.isfinite(threshold):
        # Without a threshold neither the realized event nor its probability
        # is defined. Keep independent regression/direction scoring available.
        base = {**base, "actual_class": None}
        probability = np.nan
        classification_status = "not_evaluable_nonfinite_threshold"
    probability = float(probability) if pd.notna(probability) else np.nan
    predicted_value = float(predicted_value) if pd.notna(predicted_value) else np.nan
    class_valid = (
        classification_status == "ok"
        and np.isfinite(probability)
        and 0 <= probability <= 1
    )
    regression_valid = regression_status == "ok" and np.isfinite(predicted_value)
    predicted_class = bool(probability >= 0.5) if class_valid else None
    error = abs(predicted_value - base["actual_value"]) if regression_valid else np.nan
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        squared_error = float(np.square(np.float64(error))) if regression_valid else np.nan
    row = {
        **base,
        "probability": probability,
        "predicted_class": predicted_class,
        "classification_valid": bool(class_valid),
        "classification_loss": (
            float((probability - int(base["actual_class"])) ** 2) if class_valid else np.nan
        ),
        "classification_correct": (
            bool(predicted_class == base["actual_class"]) if class_valid else None
        ),
        "predicted_value": predicted_value,
        "regression_valid": bool(regression_valid),
        "regression_error": float(error) if regression_valid else np.nan,
        "regression_squared_error": squared_error,
        "sign_correct": (
            bool(np.sign(predicted_value) == np.sign(base["actual_value"]))
            if regression_valid and base["domain"] == "direzione"
            else None
        ),
        "threshold": float(threshold) if pd.notna(threshold) else np.nan,
        "selected_classification": bool(selected_classification),
        "selected_regression": bool(selected_regression),
        "classification_status": classification_status,
        "regression_status": regression_status,
        "predicted_percent_return": (
            float(100 * np.expm1(predicted_value))
            if regression_valid and base["domain"] == "direzione"
            else np.nan
        ),
        "actual_percent_return": (
            float(100 * np.expm1(base["actual_value"]))
            if base["domain"] == "direzione"
            else np.nan
        ),
    }
    # Preserve the existing wide weekly row: both tasks remain on one row,
    # with explicit per-task model IDs for consumers that need a long view.
    baseline = str(base.get("group", "")).startswith("baseline_")
    class_model = base.get("group") if baseline and base.get("group") == "baseline_prevalenza" else None
    reg_model = base.get("group") if baseline and base.get("group") != "baseline_prevalenza" else None
    if not baseline:
        class_model, reg_model = "logistic_regression", "ridge_regression"
    row.update({
        "classification_model": class_model,
        "regression_model": reg_model,
        "task": ";".join(name for name, model in (("classificazione", class_model), ("regressione", reg_model)) if model),
        "model": ";".join(model for model in (class_model, reg_model) if model),
    })
    return row


def _feature_rows(
    cutoff: pd.Series,
    volatility_dataset: _v.VolatilityDataset,
    direction_dataset: _d.DirectionDataset,
    volatility_forecast: pd.DataFrame,
    direction_forecast: pd.DataFrame,
    actual_volatility: float,
    actual_direction: float,
    *, feature_version: _v.FeatureVersion = "multiscale",
) -> list[dict]:
    rows = []
    supervised_rows = len(volatility_dataset.target_volatility)
    for forecast in volatility_forecast.to_dict("records"):
        threshold = float(forecast["threshold"])
        base = _base_detail(
            cutoff,
            "volatilita",
            forecast["group"],
            supervised_rows,
            actual_volatility > threshold,
            actual_volatility,
        )
        rows.append(
            _scored_row(
                base,
                forecast["probability"],
                forecast["predicted_volatility"],
                forecast["classification_status"],
                forecast["regression_status"],
                threshold=threshold,
                selected_classification=forecast["selected_classification"],
                selected_regression=forecast["selected_regression"],
            )
        )
    for forecast in direction_forecast.to_dict("records"):
        base = _base_detail(
            cutoff,
            "direzione",
            forecast["group"],
            supervised_rows,
            actual_direction > 0,
            actual_direction,
        )
        rows.append(
            _scored_row(
                base,
                forecast["probability"],
                forecast["predicted_log_return"],
                forecast["classification_status"],
                forecast["regression_status"],
                selected_classification=forecast["selected_classification"],
                selected_regression=forecast["selected_regression"],
            )
        )
    forecasts = volatility_forecast.to_dict("records") + direction_forecast.to_dict("records")
    for row, forecast in zip(rows, forecasts):
        row["feature_version"] = feature_version
        for column in ("C", "alpha", "smearing_factor", "validation_brier", "validation_rmse",
                       "target_transform", "tuning_train_rows", "tuning_validation_rows",
                       "validation_origins", "fit_rows"):
            row[column] = forecast.get(column, np.nan)
    return rows


def _baseline_rows(
    cutoff: pd.Series,
    volatility_dataset: _v.VolatilityDataset,
    direction_dataset: _d.DirectionDataset,
    actual_volatility: float,
    actual_direction: float,
    threshold: float,
) -> list[dict]:
    supervised_rows = len(volatility_dataset.target_volatility)
    vol_target = volatility_dataset.target_volatility.to_numpy(dtype=float)
    vol_labels = (vol_target > threshold).astype(int)
    direction_target = direction_dataset.target_log_return.to_numpy(dtype=float)
    direction_labels = direction_dataset.target_positive.to_numpy(dtype=int)
    vol_base = _base_detail(
        cutoff, "volatilita", "baseline_prevalenza", supervised_rows,
        actual_volatility > threshold, actual_volatility,
    )
    direction_base = _base_detail(
        cutoff, "direzione", "baseline_prevalenza", supervised_rows,
        actual_direction > 0, actual_direction,
    )
    rows = [
        _scored_row(vol_base, float(vol_labels.mean()), np.nan, "ok", "not_applicable", threshold=threshold),
        _scored_row(direction_base, float(direction_labels.mean()), np.nan, "ok", "not_applicable"),
    ]
    for group, predicted in (
        ("baseline_media", float(vol_target.mean())),
        (
            "baseline_persistenza",
            float(volatility_dataset.latest_features["tradizionali"]["past_volatility_7d"].iloc[0]),
        ),
    ):
        base = _base_detail(
            cutoff, "volatilita", group, supervised_rows,
            actual_volatility > threshold, actual_volatility,
        )
        rows.append(_scored_row(base, np.nan, predicted, "not_applicable", "ok", threshold=threshold))
    for group, predicted in (
        ("baseline_zero", 0.0),
        ("baseline_media", float(direction_target.mean())),
    ):
        base = _base_detail(
            cutoff, "direzione", group, supervised_rows,
            actual_direction > 0, actual_direction,
        )
        rows.append(_scored_row(base, np.nan, predicted, "not_applicable", "ok"))
    return rows


def run_rolling_evaluation(
    frame: pd.DataFrame,
    interval: str = "1d",
    weeks: int = 30,
    window_size: int = 256,
    min_supervised_rows: int = 512,
    *, feature_version: _v.FeatureVersion = "multiscale", feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> RollingEvaluationResult:
    """Congela e valuta entrambi i compiti su settimane future disgiunte."""

    required = required_rolling_rows(interval, weeks, window_size, min_supervised_rows)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    cutoffs = build_rolling_cutoffs(
        frame, interval, weeks, window_size, min_supervised_rows
    )
    store = _v._resolve_feature_store(
        frame,
        interval,
        window_size,
        feature_store,
        feature_version=feature_version,
    )
    full_volatility = _v.build_volatility_dataset(frame, interval, window_size,
                                                feature_version=feature_version, feature_store=store)
    direction_targets = _d.build_direction_targets(frame, interval, window_size)
    detail: list[dict] = []
    closes = frame["close"].to_numpy(dtype=float)
    for cutoff in cutoffs.itertuples(index=False):
        cutoff_series = pd.Series(cutoff._asdict())
        volatility_dataset, direction_dataset = _datasets_at_cutoff(
            frame, interval, full_volatility, direction_targets, int(cutoff.prefix_rows),
            feature_store=store, feature_version=feature_version,
        )
        volatility_forecast = _forecast_volatility(volatility_dataset, interval)
        direction_forecast = _forecast_direction(direction_dataset, interval)
        path = np.r_[
            closes[int(cutoff.cutoff_position)],
            closes[int(cutoff.hidden_start_position): int(cutoff.hidden_end_position) + 1],
        ]
        returns = np.diff(np.log(path))
        actual_volatility = float(np.sqrt(np.sum(returns**2)))
        actual_direction = float(np.log(path[-1]) - np.log(path[0]))
        detail.extend(
            _feature_rows(
                cutoff_series,
                volatility_dataset,
                direction_dataset,
                volatility_forecast,
                direction_forecast,
                actual_volatility,
                actual_direction,
                feature_version=feature_version,
            )
        )
        if feature_version == "multiscale":
            legacy_volatility, legacy_direction = _datasets_at_cutoff(
                frame, interval, full_volatility, direction_targets, int(cutoff.prefix_rows),
                feature_store=store, feature_version="legacy_256",
            )
            # No duplicate traditional fit; legacy uses separate dataset views
            # and the identical causal fitting protocol, targets and cutoffs.
            legacy_volatility, legacy_direction = (
                replace(dataset,
                        features={group: values for group, values in dataset.features.items() if group != "tradizionali"},
                        latest_features={group: values for group, values in dataset.latest_features.items() if group != "tradizionali"})
                for dataset in (legacy_volatility, legacy_direction)
            )
            legacy_rows = _feature_rows(
                cutoff_series, legacy_volatility, legacy_direction,
                _forecast_volatility(legacy_volatility, interval),
                _forecast_direction(legacy_direction, interval),
                actual_volatility, actual_direction, feature_version="legacy_256",
            )
            for row in legacy_rows:
                row["group"] += "_legacy_256"
            detail.extend(legacy_rows)
        threshold = float(volatility_forecast["threshold"].iloc[0])
        detail.extend(
            _baseline_rows(
                cutoff_series,
                volatility_dataset,
                direction_dataset,
                actual_volatility,
                actual_direction,
                threshold,
            )
        )
        if progress_callback is not None:
            progress_callback(int(cutoff.week), int(weeks))
    detail_frame = pd.DataFrame(detail)
    legacy_mask = detail_frame.group.str.endswith("_legacy_256")
    expected_blocks = (int(weeks) + 29) // 30
    if feature_version == "wst_experiment":
        block_metrics = build_block_metrics(
            detail_frame,
            expected_blocks,
            primary_groups=WST_EXPERIMENT_GROUPS,
        )
        paired_comparisons = build_wst_paired_comparisons(detail_frame, int(weeks))
        legacy_diagnostics = pd.DataFrame()
        evidence = build_wst_evidence(
            paired_comparisons, block_metrics, expected_blocks
        )
    else:
        block_metrics = build_block_metrics(detail_frame, expected_blocks)
        paired_comparisons = build_paired_comparisons(
            detail_frame[~legacy_mask], detail_frame[legacy_mask], int(weeks)
        )
        legacy_diagnostics = paired_comparisons[
            paired_comparisons.comparison.isin(
                ("vs_legacy", "trasformate_diagnostica")
            )
        ].reset_index(drop=True).copy()
        evidence = build_evidence(paired_comparisons, block_metrics, expected_blocks)
    summary_groups = (
        WST_EXPERIMENT_GROUPS if feature_version == "wst_experiment" else FEATURE_GROUPS
    )
    return RollingEvaluationResult(
        interval=interval,
        weeks=int(weeks),
        horizon_steps=volatility_horizon_steps(interval),
        required_rows=required,
        cutoffs=cutoffs,
        detail=detail_frame,
        summary=_summarize_detail(
            detail_frame,
            expected_weeks=int(weeks),
            feature_groups=summary_groups,
        ),
        block_metrics=block_metrics,
        paired_comparisons=paired_comparisons,
        legacy_diagnostics=legacy_diagnostics,
        evidence=evidence,
    )


def run_wst_rolling_evaluation(
    frame: pd.DataFrame,
    interval: str = "1d",
    *,
    feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> RollingEvaluationResult:
    """Esegue il confronto WST predefinito su esattamente 90 settimane."""

    if interval != "1d":
        raise ValueError("L'esperimento WST a 90 settimane richiede intervallo giornaliero 1d.")
    required = required_rolling_rows("1d", weeks=90, window_size=256)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    store = feature_store
    if store is None:
        store = _v.build_feature_store(frame, "1d", 256, include_wst=True)
    store.groups("wst_experiment")
    return run_rolling_evaluation(
        frame,
        "1d",
        weeks=90,
        window_size=256,
        feature_version="wst_experiment",
        feature_store=store,
        progress_callback=progress_callback,
    )


def run_extended_rolling_evaluation(
    frame: pd.DataFrame,
    interval: str = "1d",
    *,
    feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> RollingEvaluationResult:
    """Valuta 120/90 settimane, oppure le 30 disponibili come evidenza limitata.

    Il risultato conserva il numero di settimane scelto; il relativo stato di
    pianificazione è restituito da ``available_extended_weeks``. Le tabelle
    statistiche sono derivate dalle stesse perdite, senza ulteriori fit.
    """

    weeks, _ = available_extended_weeks(frame, interval)
    return run_rolling_evaluation(
        frame, interval, weeks=weeks, feature_store=feature_store,
        progress_callback=progress_callback,
    )

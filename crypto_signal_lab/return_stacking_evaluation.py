"""Nested causal 180/90-week evaluation of return prediction stacking."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable

import numpy as np
import pandas as pd

from . import direction as _d
from . import volatility as _v
from .return_stacking import STACK_BASE_GROUPS, fit_causal_prediction_stack
from .return_stacking_stats import (
    build_return_stacking_blocks,
    build_return_stacking_comparisons,
    build_return_stacking_evidence,
    summarize_return_stacking,
)
from .rolling_evaluation import (
    InsufficientRollingEvaluationData,
    WST_EXPERIMENT_GROUPS,
    _datasets_at_cutoff,
    _empty_walk_forward_summary,
    build_rolling_cutoffs,
    required_rolling_rows,
)


LEDGER_WEEKS = 180
EVALUATION_WEEKS = 90
WINDOW_SIZE = 256
STACK_REGRESSION_METHOD = "stack_ridge"
STACK_CLASSIFICATION_METHOD = "stack_logistic"
EQUAL_WEIGHT_METHOD = "equal_weight"
REGRESSION_REFERENCE_METHOD = "scattering_fourier_haar/ridge_direct"
CLASSIFICATION_REFERENCE_METHOD = "combinate/logistic_regression"
REGRESSION_METHODS = (
    STACK_REGRESSION_METHOD,
    EQUAL_WEIGHT_METHOD,
    *(f"{group}/ridge_direct" for group in STACK_BASE_GROUPS),
    REGRESSION_REFERENCE_METHOD,
    "baseline_zero/zero_return",
    "baseline_media/mean_return",
)
CLASSIFICATION_METHODS = (
    STACK_CLASSIFICATION_METHOD,
    EQUAL_WEIGHT_METHOD,
    *(f"{group}/logistic_regression" for group in STACK_BASE_GROUPS),
    CLASSIFICATION_REFERENCE_METHOD,
    "baseline_prevalenza/constant_probability",
)


@dataclass(frozen=True)
class ReturnStackingResult:
    interval: str
    weeks: int
    ledger_weeks: int
    horizon_steps: int
    required_rows: int
    cutoffs: pd.DataFrame
    base_ledger: pd.DataFrame
    detail: pd.DataFrame
    summary: pd.DataFrame
    block_metrics: pd.DataFrame
    paired_comparisons: pd.DataFrame
    evidence: pd.DataFrame


def _finite_scalar(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _validate_daily_frame(frame: pd.DataFrame) -> int:
    required = required_rolling_rows("1d", weeks=LEDGER_WEEKS, window_size=WINDOW_SIZE)
    if len(frame) < required:
        raise InsufficientRollingEvaluationData(len(frame), required)
    return required


def _forecast_row_map(forecast: pd.DataFrame) -> dict[str, pd.Series]:
    if not isinstance(forecast, pd.DataFrame) or "group" not in forecast:
        raise ValueError("Il forecast direzionale deve contenere la colonna group.")
    if forecast["group"].duplicated().any():
        raise ValueError("Il forecast direzionale contiene gruppi duplicati.")
    mapped = {str(row.group): row for _, row in forecast.iterrows()}
    if tuple(group for group in WST_EXPERIMENT_GROUPS if group in mapped) != WST_EXPERIMENT_GROUPS:
        missing = sorted(set(WST_EXPERIMENT_GROUPS).difference(mapped))
        raise ValueError(f"Forecast WST incompleto; gruppi mancanti: {missing}.")
    return mapped


def _ledger_row(
    cutoff: pd.Series,
    dataset: _d.DirectionDataset,
    forecast: pd.DataFrame,
    actual_return: float,
) -> dict[str, object]:
    mapped = _forecast_row_map(forecast)
    ledger_week = int(cutoff.week)
    target = dataset.target_log_return.to_numpy(dtype=float)
    labels = dataset.target_positive.to_numpy(dtype=float)
    row: dict[str, object] = {
        "ledger_week": ledger_week,
        "block_id": int(cutoff.block_id),
        "phase": "meta_history" if ledger_week <= 90 else "evaluation",
        "evaluation_week": ledger_week - 90 if ledger_week > 90 else np.nan,
        "cutoff_time": cutoff.cutoff_time,
        "decision_time": cutoff.hidden_start_time,
        "hidden_end_time": cutoff.hidden_end_time,
        "target_end_time": cutoff.future_end_exclusive,
        "future_end_exclusive": cutoff.future_end_exclusive,
        "prefix_rows": int(cutoff.prefix_rows),
        "supervised_rows": len(target),
        "actual_return": float(actual_return),
        "actual_class": int(actual_return > 0.0),
        "baseline_mean_return": float(np.mean(target)),
        "baseline_prevalence": float(np.mean(labels)),
    }
    audit_columns = (
        "C",
        "alpha",
        "validation_brier",
        "validation_rmse",
        "target_transform",
        "tuning_train_rows",
        "tuning_validation_rows",
        "validation_origins",
        "fit_rows",
    )
    for group in WST_EXPERIMENT_GROUPS:
        source = mapped[group]
        row.update(
            {
                f"probability_{group}": _finite_scalar(source.get("probability", np.nan)),
                f"predicted_return_{group}": _finite_scalar(source.get("predicted_log_return", np.nan)),
                f"classification_status_{group}": str(source.get("classification_status", "not_evaluable_missing_status")),
                f"regression_status_{group}": str(source.get("regression_status", "not_evaluable_missing_status")),
            }
        )
        for column in audit_columns:
            row[f"{column}_{group}"] = source.get(column, np.nan)
    return row


def build_causal_base_prediction_ledger(
    frame: pd.DataFrame,
    *,
    feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Build 180 weekly base forecasts, each fitted only on its causal prefix."""

    _validate_daily_frame(frame)
    cutoffs = build_rolling_cutoffs(
        frame, "1d", weeks=LEDGER_WEEKS, window_size=WINDOW_SIZE
    )
    store = feature_store
    if store is None:
        store = _v.build_feature_store(frame, "1d", WINDOW_SIZE, include_wst=True)
    store = _v._resolve_feature_store(
        frame,
        "1d",
        WINDOW_SIZE,
        store,
        feature_version="wst_experiment",
    )
    if tuple(store.groups("wst_experiment")) != WST_EXPERIMENT_GROUPS:
        raise ValueError("Il FeatureStore deve contenere i cinque gruppi WST congelati.")
    full_volatility = _v.build_volatility_dataset(
        frame,
        "1d",
        WINDOW_SIZE,
        feature_version="wst_experiment",
        feature_store=store,
    )
    direction_targets = _d.build_direction_targets(frame, "1d", WINDOW_SIZE)
    closes = frame["close"].to_numpy(dtype=float)
    rows = []
    empty_summary = _empty_walk_forward_summary()
    for cutoff in cutoffs.itertuples(index=False):
        cutoff_series = pd.Series(cutoff._asdict())
        _, dataset = _datasets_at_cutoff(
            frame,
            "1d",
            full_volatility,
            direction_targets,
            int(cutoff.prefix_rows),
            feature_store=store,
            feature_version="wst_experiment",
        )
        forecast = _d._current_forecast(dataset, "1d", empty_summary)
        actual_return = float(
            np.log(closes[int(cutoff.hidden_end_position)])
            - np.log(closes[int(cutoff.cutoff_position)])
        )
        rows.append(_ledger_row(cutoff_series, dataset, forecast, actual_return))
        if progress_callback is not None:
            progress_callback(int(cutoff.week), LEDGER_WEEKS)
    ledger = pd.DataFrame(rows)
    if len(ledger) != LEDGER_WEEKS or ledger["ledger_week"].duplicated().any():
        raise RuntimeError("Il ledger causale non contiene esattamente 180 settimane uniche.")
    return ledger


def _effective_status(status: object, value: float, *, probability: bool) -> str:
    status = str(status)
    if status != "ok":
        return status
    if not np.isfinite(value):
        return "not_evaluable_nonfinite_prediction"
    if probability and not 0.0 <= value <= 1.0:
        return "not_evaluable_probability_out_of_range"
    return "ok"


def _detail_row(
    source: pd.Series,
    *,
    task: str,
    method: str,
    value: float,
    status: str,
    audit: dict[str, object] | None = None,
) -> dict[str, object]:
    actual_return = float(source.actual_return)
    actual_class = int(source.actual_class)
    probability_task = task == "classificazione"
    status = _effective_status(status, value, probability=probability_task)
    valid = status == "ok"
    actual_value = float(actual_class if probability_task else actual_return)
    error = value - actual_value if valid else np.nan
    row = {
        "week": int(source.ledger_week) - 90,
        "ledger_week": int(source.ledger_week),
        "block_id": (int(source.ledger_week) - 91) // 30 + 1,
        "cutoff_time": source.cutoff_time,
        "decision_time": source.decision_time,
        "target_end_time": source.target_end_time,
        "task": task,
        "method": method,
        "actual_return": actual_return,
        "actual_class": actual_class,
        "actual_value": actual_value,
        "prediction": float(value) if np.isfinite(value) else np.nan,
        "predicted_return": float(value) if valid and not probability_task else np.nan,
        "probability": float(value) if valid and probability_task else np.nan,
        "valid": bool(valid),
        "status": status,
        "loss": float(error * error) if valid else np.nan,
        "absolute_error": float(abs(error)) if valid and not probability_task else np.nan,
        "squared_error": float(error * error) if valid and not probability_task else np.nan,
        "sign_correct": bool(np.sign(value) == np.sign(actual_return)) if valid and not probability_task else None,
        "classification_correct": bool((value >= 0.5) == bool(actual_class)) if valid and probability_task else None,
        "C": np.nan,
        "alpha": np.nan,
        "validation_brier": np.nan,
        "validation_rmse": np.nan,
        "intercept": np.nan,
        "coefficients_standardized": None,
        "meta_rows": np.nan,
        "meta_train_rows": np.nan,
        "meta_validation_rows": np.nan,
        "meta_refit_rows": np.nan,
    }
    if audit:
        row.update(audit)
    return row


def _mean_or_nan(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)) if len(values) and np.isfinite(values).all() else np.nan


def _stack_audit(forecast, task: str) -> dict[str, object]:
    classification = task == "classificazione"
    prefix = "classification" if classification else "regression"
    coefficients = forecast.audit[f"{prefix}_coefficients_standardized"]
    return {
        "C": forecast.audit["C"] if classification else np.nan,
        "alpha": forecast.audit["alpha"] if not classification else np.nan,
        "validation_brier": forecast.audit["validation_brier"] if classification else np.nan,
        "validation_rmse": forecast.audit["validation_rmse"] if not classification else np.nan,
        "intercept": forecast.audit[f"{prefix}_intercept"],
        "coefficients_standardized": json.dumps(list(coefficients)),
        "meta_rows": forecast.audit[f"{prefix}_meta_rows"],
        "meta_train_rows": forecast.audit[f"{prefix}_train_rows"],
        "meta_validation_rows": forecast.audit[f"{prefix}_validation_rows"],
        "meta_refit_rows": forecast.audit[f"{prefix}_refit_rows"],
    }


def _evaluate_base_prediction_ledger(ledger: pd.DataFrame) -> pd.DataFrame:
    """Evaluate weeks 91-180 without regenerating any base forecast."""

    if not isinstance(ledger, pd.DataFrame) or len(ledger) != LEDGER_WEEKS:
        raise ValueError("Il ledger deve contenere esattamente 180 settimane.")
    if list(ledger["ledger_week"]) != list(range(1, LEDGER_WEEKS + 1)):
        raise ValueError("Le settimane del ledger devono essere ordinate da 1 a 180.")
    rows: list[dict[str, object]] = []
    regression_columns = [f"predicted_return_{group}" for group in STACK_BASE_GROUPS]
    probability_columns = [f"probability_{group}" for group in STACK_BASE_GROUPS]
    for position in range(90, LEDGER_WEEKS):
        source = ledger.iloc[position]
        history = ledger.iloc[:position]
        if pd.to_datetime(history["target_end_time"], utc=True).max() > pd.to_datetime(source.decision_time, utc=True):
            raise ValueError("Il meta-modello riceverebbe un target non ancora osservabile.")
        current = ledger.iloc[[position]]
        stack = fit_causal_prediction_stack(history, current)

        regression_values = {
            STACK_REGRESSION_METHOD: float(stack.predicted_return[0]),
            EQUAL_WEIGHT_METHOD: _mean_or_nan(source[regression_columns]),
            **{f"{group}/ridge_direct": _finite_scalar(source[f"predicted_return_{group}"]) for group in STACK_BASE_GROUPS},
            REGRESSION_REFERENCE_METHOD: _finite_scalar(source["predicted_return_scattering_fourier_haar"]),
            "baseline_zero/zero_return": 0.0,
            "baseline_media/mean_return": _finite_scalar(source["baseline_mean_return"]),
        }
        regression_status = {
            STACK_REGRESSION_METHOD: stack.regression_status,
            EQUAL_WEIGHT_METHOD: "ok" if np.isfinite(regression_values[EQUAL_WEIGHT_METHOD]) else "not_evaluable_incomplete_experts",
            **{f"{group}/ridge_direct": source[f"regression_status_{group}"] for group in STACK_BASE_GROUPS},
            REGRESSION_REFERENCE_METHOD: source["regression_status_scattering_fourier_haar"],
            "baseline_zero/zero_return": "ok",
            "baseline_media/mean_return": "ok",
        }
        for method in REGRESSION_METHODS:
            rows.append(
                _detail_row(
                    source,
                    task="regressione",
                    method=method,
                    value=regression_values[method],
                    status=regression_status[method],
                    audit=_stack_audit(stack, "regressione") if method == STACK_REGRESSION_METHOD else None,
                )
            )

        classification_values = {
            STACK_CLASSIFICATION_METHOD: float(stack.probability[0]),
            EQUAL_WEIGHT_METHOD: _mean_or_nan(source[probability_columns]),
            **{f"{group}/logistic_regression": _finite_scalar(source[f"probability_{group}"]) for group in STACK_BASE_GROUPS},
            CLASSIFICATION_REFERENCE_METHOD: _finite_scalar(source["probability_combinate"]),
            "baseline_prevalenza/constant_probability": _finite_scalar(source["baseline_prevalence"]),
        }
        classification_status = {
            STACK_CLASSIFICATION_METHOD: stack.classification_status,
            EQUAL_WEIGHT_METHOD: "ok" if np.isfinite(classification_values[EQUAL_WEIGHT_METHOD]) else "not_evaluable_incomplete_experts",
            **{f"{group}/logistic_regression": source[f"classification_status_{group}"] for group in STACK_BASE_GROUPS},
            CLASSIFICATION_REFERENCE_METHOD: source["classification_status_combinate"],
            "baseline_prevalenza/constant_probability": "ok",
        }
        for method in CLASSIFICATION_METHODS:
            rows.append(
                _detail_row(
                    source,
                    task="classificazione",
                    method=method,
                    value=classification_values[method],
                    status=classification_status[method],
                    audit=_stack_audit(stack, "classificazione") if method == STACK_CLASSIFICATION_METHOD else None,
                )
            )
    detail = pd.DataFrame(rows)
    if detail.duplicated(["week", "task", "method"]).any():
        raise RuntimeError("La valutazione stacking contiene righe duplicate.")
    return detail


def run_return_stacking_90_week_evaluation(
    frame: pd.DataFrame,
    *,
    feature_store: _v.FeatureStore | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ReturnStackingResult:
    """Build the 180-week OOF ledger and evaluate stacking on its final 90 weeks."""

    required = _validate_daily_frame(frame)
    ledger = build_causal_base_prediction_ledger(
        frame,
        feature_store=feature_store,
        progress_callback=progress_callback,
    )
    detail = _evaluate_base_prediction_ledger(ledger)
    summary = summarize_return_stacking(detail, expected_weeks=EVALUATION_WEEKS)
    blocks = build_return_stacking_blocks(detail, expected_weeks=EVALUATION_WEEKS)
    comparisons = build_return_stacking_comparisons(detail, expected_weeks=EVALUATION_WEEKS)
    evidence = build_return_stacking_evidence(
        comparisons, blocks, expected_weeks=EVALUATION_WEEKS
    )
    cutoffs = ledger.iloc[-EVALUATION_WEEKS:][
        [
            "evaluation_week",
            "cutoff_time",
            "decision_time",
            "hidden_end_time",
            "target_end_time",
            "prefix_rows",
        ]
    ].rename(columns={"evaluation_week": "week"}).reset_index(drop=True)
    cutoffs["week"] = cutoffs["week"].astype(int)
    cutoffs.insert(1, "block_id", ((cutoffs["week"] - 1) // 30 + 1).astype(int))
    return ReturnStackingResult(
        interval="1d",
        weeks=EVALUATION_WEEKS,
        ledger_weeks=LEDGER_WEEKS,
        horizon_steps=7,
        required_rows=required,
        cutoffs=cutoffs,
        base_ledger=ledger,
        detail=detail,
        summary=summary,
        block_metrics=blocks,
        paired_comparisons=comparisons,
        evidence=evidence,
    )


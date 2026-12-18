"""Causal prediction-level stacking for seven-day signed returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import modeling as _m
from . import volatility as _v


STACK_BASE_GROUPS = ("tradizionali", "trasformate", "scattering")
REGRESSION_FEATURES = tuple(f"predicted_return_{group}" for group in STACK_BASE_GROUPS)
CLASSIFICATION_FEATURES = tuple(f"probability_{group}" for group in STACK_BASE_GROUPS)
LOGISTIC_C_GRID = _m.LOGISTIC_C_GRID
RIDGE_ALPHA_GRID = _m.RIDGE_ALPHA_GRID


@dataclass(frozen=True)
class StackingForecast:
    """Predictions and complete audit trail for the two independent stacks."""

    probability: np.ndarray
    predicted_return: np.ndarray
    classification_status: str
    regression_status: str
    audit: dict[str, object]


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validate_frames(history: pd.DataFrame, current: pd.DataFrame) -> None:
    if not isinstance(history, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise ValueError("history and current must be pandas DataFrames.")
    if current.empty:
        raise ValueError("current must contain at least one row.")
    history_required = {
        "actual_return",
        "actual_class",
        *REGRESSION_FEATURES,
        *CLASSIFICATION_FEATURES,
    }
    current_required = {*REGRESSION_FEATURES, *CLASSIFICATION_FEATURES}
    missing_history = sorted(history_required.difference(history.columns))
    missing_current = sorted(current_required.difference(current.columns))
    if missing_history or missing_current:
        raise ValueError(
            "Missing stacking columns: "
            f"history={missing_history}, current={missing_current}."
        )
    for frame in (history, current):
        probabilities = frame.loc[:, CLASSIFICATION_FEATURES].to_numpy(dtype=float)
        finite = np.isfinite(probabilities)
        if ((probabilities[finite] < 0.0) | (probabilities[finite] > 1.0)).any():
            raise ValueError("Base probabilities must lie in [0, 1].")
    labels = history["actual_class"].to_numpy(dtype=float)
    finite_labels = labels[np.isfinite(labels)]
    if not np.isin(finite_labels, [0.0, 1.0]).all():
        raise ValueError("actual_class must contain only binary values 0 and 1.")


def _complete_history(history: pd.DataFrame, features: tuple[str, ...], target: str):
    columns = (*features, target)
    numeric = history.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    complete = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    selected = numeric.loc[complete].reset_index(drop=True)
    return selected.loc[:, features], selected[target].to_numpy(dtype=float)


def _empty_task_audit(prefix: str, rows: int) -> dict[str, object]:
    return {
        f"{prefix}_meta_rows": rows,
        f"{prefix}_train_rows": 0,
        f"{prefix}_validation_rows": 0,
        f"{prefix}_refit_rows": 0,
    }


def _split(rows: int) -> tuple[np.ndarray, np.ndarray]:
    train_end = int(np.floor(0.70 * rows))
    return np.arange(train_end, dtype=int), np.arange(train_end, rows, dtype=int)


def _standardized_model_audit(pipeline) -> tuple[float, tuple[float, ...]]:
    estimator = pipeline.steps[-1][1]
    intercept = float(np.asarray(estimator.intercept_, dtype=float).reshape(-1)[0])
    coefficients = tuple(float(value) for value in np.asarray(estimator.coef_, dtype=float).reshape(-1))
    return intercept, coefficients


def _classification_stack(
    history: pd.DataFrame,
    current: pd.DataFrame,
    min_rows: int,
    candidates,
):
    features, labels = _complete_history(history, CLASSIFICATION_FEATURES, "actual_class")
    rows = len(features)
    audit = _empty_task_audit("classification", rows)
    audit.update(
        C=np.nan,
        validation_brier=np.nan,
        classification_intercept=np.nan,
        classification_coefficients_standardized=(np.nan,) * len(CLASSIFICATION_FEATURES),
    )
    probability = np.full(len(current), np.nan)
    if rows < min_rows:
        return probability, "not_evaluable_insufficient_meta_history", audit
    train, validation = _split(rows)
    audit.update(
        classification_train_rows=len(train),
        classification_validation_rows=len(validation),
    )
    selection = _v._numeric_selection(
        _m.select_logistic_c,
        features,
        labels,
        train,
        validation,
        candidates=candidates,
    )
    audit.update(C=selection.parameter, validation_brier=selection.validation_score)
    status = selection.status
    model = None
    if status == "ok":
        model, status = _v._numeric_fit(_m.fit_logistic, features, labels, selection.parameter)
        if status == "ok":
            audit["classification_refit_rows"] = rows
            probability, status = _v._numeric_prediction(
                model,
                current.loc[:, CLASSIFICATION_FEATURES],
                probability=True,
            )
    if model is not None:
        intercept, coefficients = _standardized_model_audit(model)
        audit.update(
            classification_intercept=intercept,
            classification_coefficients_standardized=coefficients,
        )
    else:
        audit.update(
            classification_intercept=np.nan,
            classification_coefficients_standardized=(np.nan,) * len(CLASSIFICATION_FEATURES),
        )
    return probability, status, audit


def _regression_stack(
    history: pd.DataFrame,
    current: pd.DataFrame,
    min_rows: int,
    candidates,
):
    features, target = _complete_history(history, REGRESSION_FEATURES, "actual_return")
    rows = len(features)
    audit = _empty_task_audit("regression", rows)
    audit.update(
        alpha=np.nan,
        validation_rmse=np.nan,
        regression_intercept=np.nan,
        regression_coefficients_standardized=(np.nan,) * len(REGRESSION_FEATURES),
    )
    predicted = np.full(len(current), np.nan)
    if rows < min_rows:
        return predicted, "not_evaluable_insufficient_meta_history", audit
    train, validation = _split(rows)
    audit.update(
        regression_train_rows=len(train),
        regression_validation_rows=len(validation),
    )
    selection = _v._numeric_selection(
        _m.select_ridge_alpha,
        features,
        target,
        train,
        validation,
        candidates=candidates,
        target_transform="identity",
    )
    audit.update(alpha=selection.parameter, validation_rmse=selection.validation_score)
    status = selection.status
    model = None
    if status == "ok":
        model, status = _v._numeric_fit(
            _m.fit_ridge,
            features,
            target,
            selection.parameter,
            "identity",
        )
        if status == "ok":
            audit["regression_refit_rows"] = rows
            future = current.loc[:, REGRESSION_FEATURES]
            _, status = _v._numeric_prediction(model.pipeline, future)
            if status == "ok":
                predicted, status = _m.predict_ridge(model, future)
    if model is not None:
        intercept, coefficients = _standardized_model_audit(model.pipeline)
        audit.update(
            regression_intercept=intercept,
            regression_coefficients_standardized=coefficients,
        )
    else:
        audit.update(
            regression_intercept=np.nan,
            regression_coefficients_standardized=(np.nan,) * len(REGRESSION_FEATURES),
        )
    return predicted, status, audit


def fit_causal_prediction_stack(
    history: pd.DataFrame,
    current: pd.DataFrame,
    *,
    min_rows: int = 60,
    alpha_grid=RIDGE_ALPHA_GRID,
    c_grid=LOGISTIC_C_GRID,
) -> StackingForecast:
    """Fit independent causal meta-models on past base-model predictions only."""

    min_rows = _positive_integer(min_rows, "min_rows")
    _validate_frames(history, current)
    probability, class_status, class_audit = _classification_stack(
        history, current, min_rows, c_grid
    )
    predicted, regression_status, regression_audit = _regression_stack(
        history, current, min_rows, alpha_grid
    )
    audit = {
        "base_groups": STACK_BASE_GROUPS,
        "classification_features": CLASSIFICATION_FEATURES,
        "regression_features": REGRESSION_FEATURES,
        **class_audit,
        **regression_audit,
    }
    return StackingForecast(
        probability=np.asarray(probability, dtype=float),
        predicted_return=np.asarray(predicted, dtype=float),
        classification_status=class_status,
        regression_status=regression_status,
        audit=audit,
    )


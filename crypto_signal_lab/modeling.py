"""Causal inner validation and regularized estimators, independent of domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import INTERVAL_MS


LOGISTIC_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
LOG_TARGET_EPSILON = 1e-12
TargetTransform = Literal["identity", "log_volatility", "log_magnitude"]


@dataclass(frozen=True)
class CausalValidationSplit:
    train: np.ndarray
    validation: np.ndarray
    validation_origins: np.ndarray
    audit: pd.DataFrame


@dataclass(frozen=True)
class ModelSelection:
    parameter: float
    validation_score: float
    status: str


@dataclass(frozen=True)
class RidgeFit:
    pipeline: Pipeline
    smearing_factor: float
    target_transform: TargetTransform


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def minimum_supervised_rows(interval: str, base: int = 512) -> int:
    """Sixteen training horizons, one purged horizon and four for validation."""
    base = _positive_integer(base, "base")
    if interval not in INTERVAL_MS:
        raise ValueError("Unsupported interval: use 1h, 4h or 1d.")
    return max(base, 21 * (7 * 86_400_000 // INTERVAL_MS[interval]))


def _indices(values, length: int | None = None) -> np.ndarray:
    indices = np.asarray(values)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("Indices must be a one-dimensional integer array.")
    if (indices < 0).any() or (np.diff(indices.astype(object)) <= 0).any():
        raise ValueError("Indices must be nonnegative, unique and increasing.")
    if length is not None and (indices >= length).any():
        raise ValueError("Index outside the supplied history.")
    return indices.astype(np.intp)


def select_validation_origins(validation: np.ndarray, horizon_steps: int) -> np.ndarray:
    """Select from the newest origin backwards, retaining exact H-row spacing."""
    h = _positive_integer(horizon_steps, "horizon_steps")
    indices = _indices(validation)
    if not len(indices) or (np.diff(indices) != 1).any():
        raise ValueError("Validation must be a nonempty contiguous tail.")
    return indices[::-h][::-1].copy()


def _timestamps(values, name: str) -> pd.Series:
    try:
        times = pd.Series(pd.to_datetime(values, utc=True, errors="raise")).reset_index(drop=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain UTC-compatible timestamps.") from error
    if times.isna().any() or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError(f"{name} must be valid, unique and monotonically increasing.")
    return times


def build_causal_validation_split(
    feature_times: pd.Series,
    target_end_times: pd.Series,
    horizon_steps: int,
) -> CausalValidationSplit:
    """Build an inner split from an already admissible supervised prefix.

    Target intervals are (feature_time, target_end_time]. A full H-row purge
    is mandatory, and timestamps independently verify its causal boundary.
    No target values or feature values are read or included in the audit.
    """
    h = _positive_integer(horizon_steps, "horizon_steps")
    times = _timestamps(feature_times, "feature_times")
    ends = _timestamps(target_end_times, "target_end_times")
    n = len(times)
    if len(ends) != n:
        raise ValueError("Feature and target timestamps must have equal lengths.")
    if (ends <= times).any():
        raise ValueError("Every target_end must follow its feature_time.")
    if n < max(512, 21 * h):
        raise ValueError(f"Insufficient supervised history: need {max(512, 21 * h)}, got {n}.")
    validation_rows = max(4 * h, (15 * n + 99) // 100)
    raw_train_rows = n - validation_rows
    if raw_train_rows < 17 * h:
        raise ValueError("Raw training history must retain at least 17 horizons.")
    train = np.arange(raw_train_rows - h)
    validation = np.arange(raw_train_rows, n)
    origins = select_validation_origins(validation, h)
    if len(train) < 16 * h or ends.iloc[train].max() >= times.iloc[validation[0]]:
        raise ValueError("The complete horizon purge does not establish a causal training boundary.")
    if (ends.iloc[origins[:-1]].to_numpy() > times.iloc[origins[1:]].to_numpy()).any():
        raise ValueError("Validation target intervals overlap at H-row spacing.")
    rows = []
    for partition, indices, raw_count in (
        ("train", train, raw_train_rows),
        ("validation", validation, validation_rows),
        ("validation_origins", origins, len(origins)),
    ):
        rows.append({
            "partition": partition, "raw_rows": raw_count, "kept_rows": len(indices),
            "purged_rows": raw_count - len(indices),
            "first_position": int(indices[0]), "last_position": int(indices[-1]),
            "feature_start_time": times.iloc[indices[0]],
            "feature_end_time": times.iloc[indices[-1]],
            "target_end_time": ends.iloc[indices].max(),
        })
    return CausalValidationSplit(train, validation, origins, pd.DataFrame(rows))


def _positive_parameter(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be finite and positive.")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def _features(features):
    try:
        values = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Features must be a finite numeric matrix.") from error
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("Features must be a nonempty finite numeric matrix.")
    return features if isinstance(features, pd.DataFrame) else values


def _target(target, length: int) -> np.ndarray:
    try:
        values = np.asarray(target, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Target must be a finite numeric vector.") from error
    if values.ndim != 1 or len(values) != length or not np.isfinite(values).all():
        raise ValueError("Target must be a finite vector aligned to features.")
    return values


def _transform(target_transform):
    if target_transform not in ("identity", "log_volatility", "log_magnitude"):
        raise ValueError(
            "target_transform must be identity, log_volatility or log_magnitude."
        )


def _uses_nonnegative_log(target_transform: TargetTransform) -> bool:
    return target_transform in ("log_volatility", "log_magnitude")


def fit_logistic(features, labels, c: float):
    c = _positive_parameter(c, "C")
    features = _features(features)
    labels = _target(labels, len(features))
    if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
        raise ValueError("Logistic training labels must contain both binary classes 0 and 1.")
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=c, penalty="l2", solver="lbfgs", max_iter=2000,
    )).fit(features, labels)


def fit_ridge(features, target, alpha: float, target_transform: TargetTransform) -> RidgeFit:
    alpha = _positive_parameter(alpha, "alpha")
    _transform(target_transform)
    features = _features(features)
    target = _target(target, len(features))
    if _uses_nonnegative_log(target_transform):
        if (target < 0).any():
            raise ValueError("Raw target must be nonnegative for a logarithmic transform.")
        target = np.log(target + LOG_TARGET_EPSILON)
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(features, target)
    factor = 1.
    if _uses_nonnegative_log(target_transform):
        with np.errstate(over="ignore", invalid="ignore"):
            factor = float(np.mean(np.exp(target - pipeline.predict(features))))
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Fit residuals produce a nonfinite Duan smearing factor.")
    return RidgeFit(pipeline, factor, target_transform)


def predict_ridge(model: RidgeFit, features: pd.DataFrame) -> tuple[np.ndarray, str]:
    _transform(model.target_transform)
    features = _features(features)
    with np.errstate(over="ignore", invalid="ignore"):
        predicted = model.pipeline.predict(features)
        if not np.isfinite(predicted).all():
            return np.full(len(features), np.nan), "not_evaluable_nonfinite_prediction"
        if _uses_nonnegative_log(model.target_transform):
            predicted = np.maximum(
                np.exp(predicted) * model.smearing_factor - LOG_TARGET_EPSILON,
                0.,
            )
    if not np.isfinite(predicted).all():
        return np.full(len(features), np.nan), "not_evaluable_nonfinite_prediction"
    return predicted, "ok"


def _selection_inputs(features, target, train, validation_origins, candidates):
    try:
        candidates = tuple(_positive_parameter(value, "candidate") for value in candidates)
    except TypeError as error:
        raise ValueError("Candidates must be an iterable of finite positive numbers.") from error
    if not candidates:
        raise ValueError("At least one candidate is required.")
    if np.ndim(features) != 2 or np.ndim(target) != 1 or len(features) != len(target):
        raise ValueError("Features and target must be aligned matrix/vector histories.")
    train = _indices(train, len(features))
    validation = _indices(validation_origins, len(features))
    if len(train) and len(validation) and train[-1] >= validation[0]:
        raise ValueError("Training indices must precede validation origins.")
    status = "ok"
    if not len(train):
        status = "not_evaluable_empty_train"
    elif not len(validation):
        status = "not_evaluable_empty_validation"
    return train, validation, candidates, status


def _slice(values, indices):
    return values.iloc[indices] if isinstance(values, (pd.DataFrame, pd.Series)) else np.asarray(values)[indices]


def _choose(scores: list[tuple[float, float]], prefer_larger: bool) -> ModelSelection:
    finite = [(score, parameter) for score, parameter in scores if np.isfinite(score)]
    if not finite:
        return ModelSelection(np.nan, np.nan, "not_evaluable_nonfinite_prediction")
    best = min(score for score, _ in finite)
    tied = [(parameter, score) for score, parameter in finite if np.isclose(score, best, rtol=1e-12, atol=1e-15)]
    parameter, score = (max if prefer_larger else min)(tied)
    return ModelSelection(parameter, score, "ok")


def select_logistic_c(
    features, labels, train: np.ndarray, validation_origins: np.ndarray,
    candidates=LOGISTIC_C_GRID,
) -> ModelSelection:
    train, validation, candidates, status = _selection_inputs(features, labels, train, validation_origins, candidates)
    if status != "ok":
        return ModelSelection(np.nan, np.nan, status)
    train_x = _features(_slice(features, train))
    validation_x = _features(_slice(features, validation))
    train_y = _target(_slice(labels, train), len(train))
    validation_y = _target(_slice(labels, validation), len(validation))
    if not np.isin(np.r_[train_y, validation_y], [0, 1]).all():
        raise ValueError("Logistic labels must be binary 0 and 1.")
    if len(np.unique(train_y)) < 2:
        return ModelSelection(np.nan, np.nan, "not_evaluable_single_class_train")
    scores = []
    for c in candidates:
        pipeline = fit_logistic(train_x, train_y, c)
        probabilities = pipeline.predict_proba(validation_x)[:, 1]
        scores.append((float(np.mean((probabilities - validation_y) ** 2)), c))
    return _choose(scores, prefer_larger=False)


def select_ridge_alpha(
    features, target, train: np.ndarray, validation_origins: np.ndarray, *,
    target_transform: TargetTransform,
    candidates=RIDGE_ALPHA_GRID,
) -> ModelSelection:
    _transform(target_transform)
    train, validation, candidates, status = _selection_inputs(features, target, train, validation_origins, candidates)
    if status != "ok":
        return ModelSelection(np.nan, np.nan, status)
    train_x = _features(_slice(features, train))
    validation_x = _features(_slice(features, validation))
    train_y = _target(_slice(target, train), len(train))
    validation_y = _target(_slice(target, validation), len(validation))
    if _uses_nonnegative_log(target_transform) and (np.r_[train_y, validation_y] < 0).any():
        raise ValueError("Raw target must be nonnegative for a logarithmic transform.")
    scores = []
    for alpha in candidates:
        model = fit_ridge(train_x, train_y, alpha, target_transform)
        predicted, prediction_status = predict_ridge(model, validation_x)
        score = np.nan
        if prediction_status == "ok":
            with np.errstate(over="ignore", invalid="ignore"):
                errors = predicted - validation_y
                scale = np.max(np.abs(errors))
                score = float(scale * np.sqrt(np.mean((errors / scale) ** 2))) if scale else 0.
        scores.append((score, alpha))
    return _choose(scores, prefer_larger=True)

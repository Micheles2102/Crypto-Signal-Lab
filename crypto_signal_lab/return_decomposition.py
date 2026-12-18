"""Causal models that separate seven-day return sign and magnitude."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import modeling as _m
from . import volatility as _v


RETURN_METHODS = ("ridge_direct", "two_stage_soft", "two_stage_hard")


@dataclass(frozen=True)
class DecomposedReturnForecast:
    probability: np.ndarray
    predicted_magnitude: np.ndarray
    predicted_soft_return: np.ndarray
    predicted_hard_return: np.ndarray
    predicted_direct_return: np.ndarray
    classification_status: str
    magnitude_status: str
    direct_status: str
    audit: dict[str, object]


def compose_signed_returns(
    probability,
    magnitude,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine sign probability and nonnegative magnitude without clipping."""

    probability = np.asarray(probability, dtype=float)
    magnitude = np.asarray(magnitude, dtype=float)
    if (
        probability.ndim != 1
        or magnitude.ndim != 1
        or not len(probability)
        or probability.shape != magnitude.shape
        or not np.isfinite(probability).all()
        or not np.isfinite(magnitude).all()
        or ((probability < 0.) | (probability > 1.)).any()
        or (magnitude < 0.).any()
    ):
        raise ValueError(
            "Probability and magnitude must be aligned finite one-dimensional "
            "arrays with probability in [0, 1] and nonnegative magnitude."
        )
    soft = (2. * probability - 1.) * magnitude
    hard = np.where(probability >= .5, magnitude, -magnitude)
    return soft, hard


def _fit_logistic(
    features: pd.DataFrame,
    labels: np.ndarray,
    train: np.ndarray,
    origins: np.ndarray,
    admitted: np.ndarray,
    future: pd.DataFrame,
    candidates,
):
    selection = _v._numeric_selection(
        _m.select_logistic_c,
        features,
        labels,
        train,
        origins,
        candidates=candidates,
    )
    probability = np.full(len(future), np.nan)
    model = None
    status = selection.status
    fit_rows = 0
    if status == "ok":
        model, status = _v._numeric_fit(
            _m.fit_logistic,
            features.iloc[admitted],
            labels[admitted],
            selection.parameter,
        )
        if status == "ok":
            fit_rows = len(admitted)
            probability, status = _v._numeric_prediction(model, future, probability=True)
    return probability, model, selection, status, fit_rows


def _fit_ridge(
    features: pd.DataFrame,
    target: np.ndarray,
    train: np.ndarray,
    origins: np.ndarray,
    admitted: np.ndarray,
    future: pd.DataFrame,
    candidates,
    target_transform: _m.TargetTransform,
):
    selection = _v._numeric_selection(
        _m.select_ridge_alpha,
        features,
        target,
        train,
        origins,
        candidates=candidates,
        target_transform=target_transform,
    )
    predicted = np.full(len(future), np.nan)
    model = None
    status = selection.status
    fit_rows = 0
    if status == "ok":
        model, status = _v._numeric_fit(
            _m.fit_ridge,
            features.iloc[admitted],
            target[admitted],
            selection.parameter,
            target_transform,
        )
        if status == "ok":
            fit_rows = len(admitted)
            _, status = _v._numeric_prediction(model.pipeline, future)
            if status == "ok":
                predicted, status = _m.predict_ridge(model, future)
    return predicted, model, selection, status, fit_rows


def fit_decomposed_return_models(
    features: pd.DataFrame,
    signed_target,
    train: np.ndarray,
    validation_origins: np.ndarray,
    admitted: np.ndarray,
    future: pd.DataFrame,
    c_grid=_m.LOGISTIC_C_GRID,
    alpha_grid=_m.RIDGE_ALPHA_GRID,
) -> DecomposedReturnForecast:
    """Fit sign, magnitude and direct models without reading future targets."""

    if not isinstance(features, pd.DataFrame) or not isinstance(future, pd.DataFrame):
        raise ValueError("features and future must be pandas DataFrames.")
    target = np.asarray(signed_target, dtype=float)
    if target.ndim != 1 or len(target) != len(features):
        raise ValueError("signed_target must be a vector aligned to features.")
    train = _m._indices(train, len(features))
    origins = _m._indices(validation_origins, len(features))
    admitted = _m._indices(admitted, len(features))
    if not set(train).issubset(admitted) or not set(origins).issubset(admitted):
        raise ValueError("admitted must contain training and validation origins.")
    labels = (target > 0.).astype(int)
    magnitude = np.abs(target)

    probability, _, c_selection, class_status, class_rows = _fit_logistic(
        features, labels, train, origins, admitted, future, c_grid
    )
    predicted_magnitude, magnitude_model, magnitude_selection, magnitude_status, magnitude_rows = _fit_ridge(
        features,
        magnitude,
        train,
        origins,
        admitted,
        future,
        alpha_grid,
        "log_magnitude",
    )
    predicted_direct, _, direct_selection, direct_status, direct_rows = _fit_ridge(
        features,
        target,
        train,
        origins,
        admitted,
        future,
        alpha_grid,
        "identity",
    )

    soft = np.full(len(future), np.nan)
    hard = np.full(len(future), np.nan)
    if class_status == "ok" and magnitude_status == "ok":
        soft, hard = compose_signed_returns(probability, predicted_magnitude)

    audit = {
        "C": c_selection.parameter,
        "magnitude_alpha": magnitude_selection.parameter,
        "direct_alpha": direct_selection.parameter,
        "validation_brier": c_selection.validation_score,
        "validation_magnitude_rmse": magnitude_selection.validation_score,
        "validation_direct_rmse": direct_selection.validation_score,
        "magnitude_smearing_factor": (
            magnitude_model.smearing_factor if magnitude_model is not None else np.nan
        ),
        "train_rows": len(train),
        "validation_origins": len(origins),
        "classification_fit_rows": class_rows,
        "magnitude_fit_rows": magnitude_rows,
        "direct_fit_rows": direct_rows,
    }
    return DecomposedReturnForecast(
        probability=np.asarray(probability, dtype=float),
        predicted_magnitude=np.asarray(predicted_magnitude, dtype=float),
        predicted_soft_return=np.asarray(soft, dtype=float),
        predicted_hard_return=np.asarray(hard, dtype=float),
        predicted_direct_return=np.asarray(predicted_direct, dtype=float),
        classification_status=class_status,
        magnitude_status=magnitude_status,
        direct_status=direct_status,
        audit=audit,
    )

"""Causal F1 optimization with transformed features and frozen block choices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .transform_increment import feature_matrix
from .transformer_features import SequenceDataset


TRANSFORM_GROUPS = ("fourier", "scattering", "combined")
CONTROL_GROUP = "traditional"
F1_GATE = 0.78
HORIZON_DAYS = 7
LOGISTIC_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
LOGISTIC_POSITIVE_WEIGHT_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
FEATURE_K_GRID = (8, 16, 24, 32, "all")
BOOSTING_STRUCTURES = (
    (0.03, 7, 250, 1.0),
    (0.08, 7, 100, 1.0),
    (0.03, 15, 250, 1.0),
    (0.08, 15, 100, 0.0),
)
BOOSTING_POSITIVE_WEIGHT_GRID = (1.0, 2.0, 4.0, 8.0)
BOOSTING_FEATURE_K_GRID = (32, "all")
RANDOM_STATE = 20261105


@dataclass(frozen=True)
class F1Metrics:
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    brier: float
    balanced_accuracy: float

    @property
    def passes_f1_gate(self) -> bool:
        return self.f1 > F1_GATE


@dataclass(frozen=True)
class ThresholdSelection:
    status: str
    threshold: Optional[float]
    metrics: Optional[F1Metrics]


@dataclass(frozen=True)
class CandidateSpec:
    model_type: str
    group: str
    c: Optional[float] = None
    positive_weight: float = 1.0
    feature_k: int | str = "all"
    boosting_structure: Optional[tuple[float, int, int, float]] = None


@dataclass
class CandidateEvaluation:
    status: str
    spec: CandidateSpec
    threshold_selection: Optional[ThresholdSelection]
    validation_probability: np.ndarray
    validation_actual: np.ndarray
    selected_indices: np.ndarray
    audit: dict


@dataclass(frozen=True)
class BlockSelection:
    block_id: int
    cutoff: pd.Timestamp
    spec: Optional[CandidateSpec]
    probability_threshold: Optional[float]
    validation_metrics: Optional[F1Metrics]
    candidate_records: tuple[dict, ...]


@dataclass
class TransformF1Result:
    predictions: pd.DataFrame
    inner_selection: pd.DataFrame
    feature_selection: pd.DataFrame


def _classification_arrays(actual, probability):
    actual = np.asarray(actual)
    probability = np.asarray(probability, dtype=float)
    if actual.ndim != 1 or probability.ndim != 1 or actual.shape != probability.shape or not len(actual):
        raise ValueError("Actual and probability must be non-empty aligned vectors")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and between zero and one")
    if not np.isin(actual, (0, 1)).all():
        raise ValueError("Actual labels must be binary")
    return actual.astype(int, copy=False), probability


def classification_metrics(actual: np.ndarray, probability: np.ndarray, threshold: float) -> F1Metrics:
    actual, probability = _classification_arrays(actual, probability)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between zero and one")
    predicted = (probability >= threshold).astype(int)
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return F1Metrics(
        tp=tp, fp=fp, tn=tn, fn=fn,
        precision=float(precision), recall=float(recall), f1=float(f1),
        brier=float(np.mean((probability - actual) ** 2)),
        balanced_accuracy=float((recall + specificity) / 2),
    )


def threshold_candidates(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, dtype=float)
    if probability.ndim != 1 or not len(probability) or not np.isfinite(probability).all():
        raise ValueError("Probability must be a non-empty finite vector")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probability must be between zero and one")
    grid = np.round(np.arange(0.10, 0.901, 0.05), 12)
    ordered = np.unique(probability)
    midpoints = (ordered[:-1] + ordered[1:]) / 2 if len(ordered) > 1 else np.empty(0)
    return np.unique(np.concatenate([grid, midpoints]))


def _threshold_rank(selection: ThresholdSelection):
    metrics = selection.metrics
    assert metrics is not None and selection.threshold is not None
    return (
        -metrics.f1,
        -min(metrics.precision, metrics.recall),
        metrics.brier,
        abs(selection.threshold - 0.5),
        selection.threshold,
    )


def choose_threshold(actual: np.ndarray, probability: np.ndarray) -> ThresholdSelection:
    actual, probability = _classification_arrays(actual, probability)
    if len(np.unique(actual)) < 2:
        return ThresholdSelection("single_class", None, None)
    candidates = [
        ThresholdSelection("ok", float(threshold), classification_metrics(actual, probability, threshold))
        for threshold in threshold_candidates(probability)
    ]
    return min(candidates, key=_threshold_rank)


def f1_temporal_partition(
    data: SequenceDataset,
    cutoff: pd.Timestamp,
    history_days: int = 1095,
    validation_days: int = 365,
) -> tuple[SequenceDataset, SequenceDataset, SequenceDataset]:
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("UTC-aware cutoff required")
    if str(cutoff.tz) != "UTC":
        cutoff = cutoff.tz_convert("UTC")
    if history_days <= validation_days + HORIZON_DAYS:
        raise ValueError("Insufficient partition horizon")
    if set(data.asset) != {"BTCUSDT"}:
        raise ValueError("BTC-only controlled experiment")
    start = cutoff - pd.Timedelta(days=history_days)
    validation_start = cutoff - pd.Timedelta(days=validation_days)
    mature = data.target_end <= cutoff
    recent = data.decision_time >= start
    train_mask = mature & recent & (data.target_end < validation_start)
    validation_mask = mature & recent & (data.decision_time >= validation_start)
    full_mask = mature & recent
    train = data.take(train_mask)
    validation = data.take(validation_mask)
    full = data.take(full_mask)
    if len(train) < 180 or len(validation) < 60:
        raise ValueError("Insufficient chronological history")
    if train.target_end.max() >= validation.decision_time.min():
        raise ValueError("Temporal purge failed")
    for part in (train, validation, full):
        if not np.isfinite(part.target_volatility).all():
            raise ValueError("Non-finite target")
    return train, validation, full


def _weekly_take(data: SequenceDataset) -> SequenceDataset:
    if not len(data):
        return data
    offsets = (data.decision_time - data.decision_time[0]).days
    return data.take(np.asarray(offsets % HORIZON_DAYS == 0))


def _prepare_candidate(train, validation, group, feature_k, positive_weight):
    x = feature_matrix(train, group)
    z_data = _weekly_take(validation)
    z = feature_matrix(z_data, group)
    available = x.shape[1]
    if feature_k != "all" and int(feature_k) > available:
        return None, None, None, z_data, {
            "available_features": available,
            "requested_features": feature_k,
        }
    volatility_threshold = float(np.median(train.target_volatility))
    y = (train.target_volatility > volatility_threshold).astype(int)
    actual = (z_data.target_volatility > volatility_threshold).astype(int)
    audit = {
        "available_features": available,
        "requested_features": feature_k,
        "volatility_class_threshold": volatility_threshold,
        "sample_weight_positive": float(positive_weight),
        "train_rows": len(train),
        "validation_rows": len(z_data),
        "train_max_label_time": train.target_end.max().isoformat(),
        "validation_start": z_data.decision_time.min().isoformat(),
        "validation_max_label_time": z_data.target_end.max().isoformat(),
    }
    if len(np.unique(y)) < 2 or len(np.unique(actual)) < 2:
        return "single_class", None, (y, actual), z_data, audit
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    validation_scaled = scaler.transform(z)
    selector = SelectKBest(f_classif, k=feature_k).fit(scaled, y)
    selected = selector.get_support(indices=True)
    return (selector.transform(scaled), selector.transform(validation_scaled), scaler,
            selector, selected), actual, y, z_data, audit


def fit_logistic_candidate(
    train: SequenceDataset,
    validation: SequenceDataset,
    group: str,
    c: float,
    positive_weight: float,
    feature_k: int | str,
) -> CandidateEvaluation:
    spec = CandidateSpec("logistic", group, float(c), float(positive_weight), feature_k)
    prepared, actual, _, _, audit = _prepare_candidate(
        train, validation, group, feature_k, positive_weight
    )
    if prepared is None:
        return CandidateEvaluation("oversized_k", spec, None, np.empty(0), np.empty(0, dtype=int),
                                   np.empty(0, dtype=int), audit)
    if prepared == "single_class":
        return CandidateEvaluation("single_class", spec, None, np.empty(0), np.empty(0, dtype=int),
                                   np.empty(0, dtype=int), audit)
    x, z, _, _, selected = prepared
    y = (train.target_volatility > audit["volatility_class_threshold"]).astype(int)
    weights = np.where(y == 1, positive_weight, 1.0)
    try:
        model = LogisticRegression(
            C=c, max_iter=2000, random_state=RANDOM_STATE, solver="liblinear"
        ).fit(x, y, sample_weight=weights)
        probability = model.predict_proba(z)[:, 1]
        selection = choose_threshold(actual, probability)
    except (ValueError, FloatingPointError) as exc:
        audit["error"] = type(exc).__name__
        return CandidateEvaluation("numeric_failure", spec, None, np.empty(0),
                                   np.asarray(actual), selected, audit)
    return CandidateEvaluation("ok", spec, selection, probability, np.asarray(actual),
                               selected, audit)


def fit_boosting_candidate(
    train: SequenceDataset,
    validation: SequenceDataset,
    group: str,
    structure: tuple[float, int, int, float],
    positive_weight: float,
    feature_k: int | str,
) -> CandidateEvaluation:
    spec = CandidateSpec(
        "boosting", group, None, float(positive_weight), feature_k, tuple(structure)
    )
    prepared, actual, _, _, audit = _prepare_candidate(
        train, validation, group, feature_k, positive_weight
    )
    if prepared is None:
        return CandidateEvaluation("oversized_k", spec, None, np.empty(0), np.empty(0, dtype=int),
                                   np.empty(0, dtype=int), audit)
    if prepared == "single_class":
        return CandidateEvaluation("single_class", spec, None, np.empty(0), np.empty(0, dtype=int),
                                   np.empty(0, dtype=int), audit)
    x, z, _, _, selected = prepared
    y = (train.target_volatility > audit["volatility_class_threshold"]).astype(int)
    weights = np.where(y == 1, positive_weight, 1.0)
    learning_rate, max_leaf_nodes, max_iter, l2 = structure
    try:
        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            max_iter=max_iter,
            l2_regularization=l2,
            random_state=RANDOM_STATE,
            early_stopping=False,
        ).fit(x, y, sample_weight=weights)
        probability = model.predict_proba(z)[:, 1]
        selection = choose_threshold(actual, probability)
    except (ValueError, FloatingPointError) as exc:
        audit["error"] = type(exc).__name__
        return CandidateEvaluation("numeric_failure", spec, None, np.empty(0),
                                   np.asarray(actual), selected, audit)
    return CandidateEvaluation("ok", spec, selection, probability, np.asarray(actual),
                               selected, audit)


def _candidate_rank(candidate: CandidateEvaluation):
    assert candidate.threshold_selection is not None
    metrics = candidate.threshold_selection.metrics
    assert metrics is not None
    spec = candidate.spec
    k_complexity = 10_000 if spec.feature_k == "all" else int(spec.feature_k)
    return (
        -metrics.f1,
        -min(metrics.precision, metrics.recall),
        metrics.brier,
        abs(candidate.threshold_selection.threshold - .5),
        candidate.threshold_selection.threshold,
        0 if spec.model_type == "logistic" else 1,
        k_complexity,
        spec.group,
    )


def _candidate_record(
    candidate: CandidateEvaluation,
    block_id: int,
    cutoff: pd.Timestamp,
    *,
    selected: bool,
) -> dict:
    selection = candidate.threshold_selection
    metrics = selection.metrics if selection is not None else None
    return {
        "block_id": block_id,
        "checkpoint_cutoff": pd.Timestamp(cutoff).isoformat(),
        "selected": bool(selected),
        "status": candidate.status,
        "model_type": candidate.spec.model_type,
        "group": candidate.spec.group,
        "c": candidate.spec.c,
        "positive_weight": candidate.spec.positive_weight,
        "feature_k": candidate.spec.feature_k,
        "boosting_structure": candidate.spec.boosting_structure,
        "probability_threshold": selection.threshold if selection else None,
        "precision": metrics.precision if metrics else None,
        "recall": metrics.recall if metrics else None,
        "f1": metrics.f1 if metrics else None,
        "brier": metrics.brier if metrics else None,
        **candidate.audit,
    }


def select_block_candidate(
    data: SequenceDataset, cutoff: pd.Timestamp, block_id: int
) -> BlockSelection:
    train, validation, _ = f1_temporal_partition(data, cutoff)
    evaluations = []
    for group in TRANSFORM_GROUPS:
        for c in LOGISTIC_C_GRID:
            for positive_weight in LOGISTIC_POSITIVE_WEIGHT_GRID:
                for feature_k in FEATURE_K_GRID:
                    evaluations.append(
                        fit_logistic_candidate(
                            train, validation, group, c, positive_weight, feature_k
                        )
                    )
    viable_logistic = [
        candidate for candidate in evaluations
        if candidate.status == "ok" and candidate.threshold_selection is not None
    ]
    if viable_logistic:
        best_logistic = min(viable_logistic, key=_candidate_rank)
    else:
        records = tuple(
            _candidate_record(candidate, block_id, cutoff, selected=False)
            for candidate in evaluations
        )
        return BlockSelection(block_id, pd.Timestamp(cutoff), None, None, None, records)
    if best_logistic.threshold_selection.metrics.f1 < F1_GATE:
        for group in TRANSFORM_GROUPS:
            for structure in BOOSTING_STRUCTURES:
                for positive_weight in BOOSTING_POSITIVE_WEIGHT_GRID:
                    for feature_k in BOOSTING_FEATURE_K_GRID:
                        evaluations.append(
                            fit_boosting_candidate(
                                train, validation, group, structure,
                                positive_weight, feature_k,
                            )
                        )
    viable = [
        candidate for candidate in evaluations
        if candidate.status == "ok" and candidate.threshold_selection is not None
    ]
    winner = min(viable, key=_candidate_rank)
    records = tuple(
        _candidate_record(candidate, block_id, cutoff, selected=candidate is winner)
        for candidate in evaluations
    )
    return BlockSelection(
        block_id=block_id,
        cutoff=pd.Timestamp(cutoff),
        spec=winner.spec,
        probability_threshold=winner.threshold_selection.threshold,
        validation_metrics=winner.threshold_selection.metrics,
        candidate_records=records,
    )


def build_180_week_calendar(data: SequenceDataset) -> pd.DataFrame:
    if set(data.asset) != {"BTCUSDT"}:
        raise ValueError("BTC-only controlled experiment")
    dates = pd.DatetimeIndex(data.decision_time).sort_values().unique()
    if len(dates) < 180:
        raise ValueError("Insufficient dates for 180 weeks")
    end = dates[-1]
    selected = pd.DatetimeIndex(
        [end - pd.Timedelta(days=HORIZON_DAYS * i) for i in range(179, -1, -1)]
    )
    if not selected.isin(dates).all() or not selected.to_series().diff().dropna().eq(
        pd.Timedelta(days=HORIZON_DAYS)
    ).all():
        raise ValueError("No complete consecutive weekly calendar")
    if selected[0] - dates[0] < pd.Timedelta(days=1095):
        raise ValueError("Insufficient pre-calendar history")
    return pd.DataFrame({
        "decision_time": selected,
        "block_id": np.repeat(np.arange(1, 7), 30),
        "week_in_block": np.tile(np.arange(1, 31), 6),
    })


def _refit_predict_origin(
    data: SequenceDataset, origin: pd.Timestamp, selection: BlockSelection
) -> dict:
    if selection.spec is None or selection.probability_threshold is None:
        raise ValueError("Block checkpoint is not evaluable")
    spec = selection.spec
    origin = pd.Timestamp(origin)
    history_mask = (
        (data.target_end <= origin)
        & (data.decision_time >= origin - pd.Timedelta(days=1095))
    )
    history = data.take(history_mask)
    test = data.take(data.decision_time == origin)
    if len(history) < 180 or len(test) != 1:
        raise ValueError("Missing causal history or test origin")
    volatility_threshold = float(np.median(history.target_volatility))
    y = (history.target_volatility > volatility_threshold).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("Single-class weekly refit")
    raw = feature_matrix(history, spec.group)
    test_raw = feature_matrix(test, spec.group)
    scaler = StandardScaler().fit(raw)
    x = scaler.transform(raw)
    z = scaler.transform(test_raw)
    if spec.feature_k != "all" and int(spec.feature_k) > x.shape[1]:
        raise ValueError("Frozen feature_k exceeds weekly columns")
    selector = SelectKBest(f_classif, k=spec.feature_k).fit(x, y)
    selected = selector.get_support(indices=True)
    x = selector.transform(x)
    z = selector.transform(z)
    weights = np.where(y == 1, spec.positive_weight, 1.0)
    if spec.model_type == "logistic":
        model = LogisticRegression(
            C=spec.c, max_iter=2000, random_state=RANDOM_STATE, solver="liblinear"
        ).fit(x, y, sample_weight=weights)
    elif spec.model_type == "boosting":
        learning_rate, leaves, iterations, l2 = spec.boosting_structure
        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate, max_leaf_nodes=leaves,
            max_iter=iterations, l2_regularization=l2,
            random_state=RANDOM_STATE, early_stopping=False,
        ).fit(x, y, sample_weight=weights)
    else:
        raise ValueError("Unknown frozen model type")
    probability = float(model.predict_proba(z)[0, 1])
    if not np.isfinite(probability):
        raise FloatingPointError("Non-finite weekly probability")
    actual_volatility = float(test.target_volatility[0])
    return {
        "actual_class": int(actual_volatility > volatility_threshold),
        "probability": probability,
        "predicted_class": int(probability >= selection.probability_threshold),
        "volatility_class_threshold": volatility_threshold,
        "actual_volatility": actual_volatility,
        "max_training_label_time": history.target_end.max(),
        "refit_rows": len(history),
        "selected_indices": selected,
    }


def run_transform_f1_walk_forward(
    data: SequenceDataset,
    calendar: pd.DataFrame,
    progress_callback=None,
) -> TransformF1Result:
    required = {"decision_time", "block_id", "week_in_block"}
    if set(calendar.columns) != required or len(calendar) != 180:
        raise ValueError("Calendar must contain exactly 180 registered origins")
    calendar = calendar.sort_values("decision_time").reset_index(drop=True)
    dates = pd.DatetimeIndex(calendar.decision_time)
    valid_blocks = (
        set(calendar.block_id) == set(range(1, 7))
        and calendar.groupby("block_id").size().eq(30).all()
        and all(
            np.array_equal(
                calendar.loc[calendar.block_id == block_id, "week_in_block"].to_numpy(),
                np.arange(1, 31),
            )
            for block_id in range(1, 7)
        )
    )
    if (
        not dates.is_unique
        or not dates.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all()
        or not valid_blocks
    ):
        raise ValueError("Calendar must be six consecutive 30-week blocks")
    predictions = []
    records = []
    features = []
    selections = {}
    for index, row in calendar.iterrows():
        block_id = int(row.block_id)
        origin = pd.Timestamp(row.decision_time)
        if block_id not in selections:
            selection = select_block_candidate(data, origin, block_id)
            if selection.spec is None:
                raise ValueError(f"Block {block_id} checkpoint is not evaluable")
            selections[block_id] = selection
            records.extend(selection.candidate_records)
        selection = selections[block_id]
        result = _refit_predict_origin(data, origin, selection)
        predictions.append({
            "decision_time": origin,
            "target_end": data.target_end[data.decision_time == origin][0],
            "block_id": block_id,
            "week_in_block": int(row.week_in_block),
            "model_type": selection.spec.model_type,
            "group": selection.spec.group,
            "selection_cutoff": selection.cutoff,
            "c": selection.spec.c,
            "boosting_structure": selection.spec.boosting_structure,
            "feature_k": selection.spec.feature_k,
            "positive_weight": selection.spec.positive_weight,
            "probability_threshold": selection.probability_threshold,
            **{key: value for key, value in result.items() if key != "selected_indices"},
        })
        for feature_index in result["selected_indices"]:
            features.append({
                "decision_time": origin,
                "block_id": block_id,
                "group": selection.spec.group,
                "feature_index": int(feature_index),
            })
        if progress_callback is not None:
            progress_callback(index + 1, len(calendar))
    frame = pd.DataFrame(predictions)
    if len(frame) != 180 or frame.max_training_label_time.gt(frame.decision_time).any():
        raise ValueError("Walk-forward causal audit failed")
    return TransformF1Result(
        predictions=frame,
        inner_selection=pd.DataFrame(records),
        feature_selection=pd.DataFrame(features),
    )


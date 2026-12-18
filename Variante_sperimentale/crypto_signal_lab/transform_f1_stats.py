"""Pure statistical summaries and preregistered gates for transform F1."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

BOOTSTRAP_SEED = 20261105
BOOTSTRAP_REPLICATIONS = 5000
BOOTSTRAP_BLOCK_WEEKS = 4


def _validated_arrays(frame: pd.DataFrame):
    required = {"actual_class", "predicted_class", "probability"}
    missing = required - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    actual = frame.actual_class.to_numpy()
    predicted = frame.predicted_class.to_numpy()
    probability = frame.probability.to_numpy(dtype=float)
    if (
        not np.isin(actual, (0, 1)).all()
        or not np.isin(predicted, (0, 1)).all()
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Invalid classification ledger")
    return actual.astype(int), predicted.astype(int), probability


def _roc_auc(actual: np.ndarray, probability: np.ndarray) -> float:
    positives = int(actual.sum())
    negatives = len(actual) - positives
    if not positives or not negatives:
        return np.nan
    order = np.argsort(probability, kind="mergesort")
    sorted_probability = probability[order]
    ranks = np.empty(len(actual), dtype=float)
    start = 0
    while start < len(actual):
        end = start + 1
        while (
            end < len(actual)
            and sorted_probability[end] == sorted_probability[start]
        ):
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    rank_sum = float(ranks[actual == 1].sum())
    return (
        rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def _metrics_arrays(
    actual: np.ndarray,
    predicted: np.ndarray,
    probability: np.ndarray,
) -> dict:
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = _roc_auc(actual, probability)
    return {
        "weeks": len(actual),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "actual_positives": int(actual.sum()),
        "predicted_positives": int(predicted.sum()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2),
        "brier": float(np.mean((probability - actual) ** 2)),
        "roc_auc": auc,
    }


def _metrics(frame: pd.DataFrame) -> dict:
    return _metrics_arrays(*_validated_arrays(frame))


def circular_four_week_indices(n_weeks: int, rng: np.random.Generator) -> np.ndarray:
    if not isinstance(n_weeks, (int, np.integer)) or n_weeks <= 0:
        raise ValueError("n_weeks must be positive")
    blocks = math.ceil(n_weeks / BOOTSTRAP_BLOCK_WEEKS)
    starts = rng.integers(0, n_weeks, size=blocks)
    indices = np.concatenate([
        (start + np.arange(BOOTSTRAP_BLOCK_WEEKS)) % n_weeks for start in starts
    ])
    return indices[:n_weeks].astype(int)


def summarize_transform_f1(
    predictions: pd.DataFrame,
    *,
    bootstrap_replications: int = BOOTSTRAP_REPLICATIONS,
) -> pd.DataFrame:
    if bootstrap_replications <= 0:
        raise ValueError("bootstrap_replications must be positive")
    metrics = _metrics(predictions)
    actual, predicted, probability = _validated_arrays(predictions)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicas = {"precision": [], "recall": [], "f1": [], "balanced_accuracy": [],
                "brier": [], "roc_auc": []}
    for _ in range(bootstrap_replications):
        index = circular_four_week_indices(len(predictions), rng)
        values = _metrics_arrays(
            actual[index], predicted[index], probability[index]
        )
        for name in replicas:
            replicas[name].append(values[name])
    for name, values in replicas.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        metrics[f"{name}_ci_low"] = (
            float(np.quantile(finite, .025)) if len(finite) else np.nan
        )
        metrics[f"{name}_ci_high"] = (
            float(np.quantile(finite, .975)) if len(finite) else np.nan
        )
    metrics.update({
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replications": int(bootstrap_replications),
        "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
    })
    return pd.DataFrame([metrics])


def build_transform_f1_blocks(predictions: pd.DataFrame) -> pd.DataFrame:
    if "block_id" not in predictions:
        raise ValueError("Missing block_id")
    groups = predictions.groupby("block_id", sort=True)
    if set(groups.groups) != set(range(1, 7)) or not groups.size().eq(30).all():
        raise ValueError("Expected six blocks of thirty weeks")
    rows = []
    for block_id, frame in groups:
        row = {"block_id": int(block_id), **_metrics(frame)}
        row["stability_evaluable"] = bool(
            row["actual_positives"] > 0 and row["actual_positives"] < row["weeks"]
        )
        row["stability_pass"] = bool(
            row["stability_evaluable"] and row["f1"] > .50
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _causal_cohort_ok(predictions: pd.DataFrame) -> bool:
    required = {
        "decision_time", "block_id", "actual_class", "predicted_class",
        "probability", "max_training_label_time",
    }
    if set(predictions.columns) < required or len(predictions) != 180:
        return False
    try:
        _validated_arrays(predictions)
        decision = pd.to_datetime(predictions.decision_time, utc=True)
        maximum = pd.to_datetime(predictions.max_training_label_time, utc=True)
    except (ValueError, TypeError):
        return False
    block_sizes = predictions.groupby("block_id").size()
    return bool(
        decision.is_unique
        and decision.sort_values().diff().dropna().eq(pd.Timedelta(days=7)).all()
        and set(block_sizes.index) == set(range(1, 7))
        and block_sizes.eq(30).all()
        and (maximum <= decision).all()
    )


def build_transform_f1_evidence(
    predictions: pd.DataFrame,
    *,
    summary: pd.DataFrame | None = None,
    blocks: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if summary is None:
        summary = summarize_transform_f1(predictions)
    if blocks is None:
        blocks = build_transform_f1_blocks(predictions)
    if len(summary) != 1:
        raise ValueError("Expected one pooled summary row")
    row = summary.iloc[0]
    stable = int(
        ((blocks.stability_evaluable.astype(bool)) & (blocks.f1 > .50)).sum()
    ) if len(blocks) == 6 else 0
    causal = _causal_cohort_ok(predictions)
    gates = [
        ("pooled_f1_gt_078", float(row.f1), ">", .78, float(row.f1) > .78),
        ("precision_gt_050", float(row.precision), ">", .50, float(row.precision) > .50),
        ("recall_gt_0214286", float(row.recall), ">", .214286,
         float(row.recall) > .214286),
        ("all_180_causal_origins", float(len(predictions)), "causal_equal", 180.,
         causal),
        ("four_of_six_stable_blocks", float(stable), ">=", 4., stable >= 4),
    ]
    return pd.DataFrame([
        {
            "gate": name,
            "value": value,
            "operator": operator,
            "threshold": threshold,
            "passed": bool(passed),
        }
        for name, value, operator, threshold, passed in gates
    ])


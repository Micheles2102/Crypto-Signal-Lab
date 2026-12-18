"""Pure paired statistics for the causal return-stacking experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .evaluation_stats import (
    BOOTSTRAP_BLOCK_WEEKS,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
    circular_block_bootstrap_indices,
)
_TASKS = ("regressione", "classificazione")
_PURE_GROUPS = ("tradizionali", "trasformate", "scattering")
STACK_REGRESSION_METHOD = "stack_ridge"
STACK_CLASSIFICATION_METHOD = "stack_logistic"
EQUAL_WEIGHT_METHOD = "equal_weight"
REGRESSION_REFERENCE_METHOD = "scattering_fourier_haar/ridge_direct"
CLASSIFICATION_REFERENCE_METHOD = "combinate/logistic_regression"
_REQUIRED_COLUMNS = {
    "week",
    "block_id",
    "task",
    "method",
    "actual_return",
    "actual_class",
    "actual_value",
    "prediction",
    "predicted_return",
    "probability",
    "valid",
    "status",
    "loss",
    "absolute_error",
    "squared_error",
    "sign_correct",
    "classification_correct",
}


def _expected_weeks(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("expected_weeks must be a positive multiple of 30.")
    value = int(value)
    if value < 30 or value % 30:
        raise ValueError("expected_weeks must be a positive multiple of 30.")
    return value


def _validate_detail(detail: pd.DataFrame, expected_weeks: int) -> pd.DataFrame:
    expected_weeks = _expected_weeks(expected_weeks)
    if not isinstance(detail, pd.DataFrame):
        raise ValueError("detail must be a pandas DataFrame.")
    missing = _REQUIRED_COLUMNS.difference(detail.columns)
    if missing:
        raise ValueError(f"Missing detail columns: {', '.join(sorted(missing))}.")
    frame = detail.copy(deep=True)
    if frame.empty or frame[["week", "task", "method"]].isna().any().any():
        raise ValueError("detail must contain identified weekly rows.")
    if frame.duplicated(["week", "task", "method"]).any():
        raise ValueError("detail contains duplicate week/task/method rows.")
    weeks = pd.to_numeric(frame["week"], errors="coerce").to_numpy(dtype=float)
    blocks = pd.to_numeric(frame["block_id"], errors="coerce").to_numpy(dtype=float)
    if not (
        np.isfinite(weeks).all()
        and (weeks == np.floor(weeks)).all()
        and (weeks >= 1).all()
        and (weeks <= expected_weeks).all()
        and np.array_equal(blocks, (weeks - 1) // 30 + 1)
    ):
        raise ValueError("week and block_id must identify planned 30-week blocks.")
    frame["week"] = weeks.astype(int)
    frame["block_id"] = blocks.astype(int)
    if not set(frame["task"]).issubset(_TASKS) or set(frame["task"]) != set(_TASKS):
        raise ValueError("task must contain regressione and classificazione only.")
    planned = set(range(1, expected_weeks + 1))
    for _, source in frame.groupby(["task", "method"], sort=False):
        if set(source["week"]) != planned or len(source) != expected_weeks:
            raise ValueError("Every task/method must declare every planned week.")
    for column in ("actual_return", "actual_class", "actual_value"):
        if not np.isfinite(pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must be finite for every row.")
    if not np.isin(frame["actual_class"].to_numpy(dtype=float), [0.0, 1.0]).all():
        raise ValueError("actual_class must be binary.")
    for week, source in frame.groupby("week", sort=False):
        if source["actual_return"].nunique(dropna=False) != 1 or source["actual_class"].nunique(dropna=False) != 1:
            raise ValueError(f"Targets are inconsistent across methods in week {week}.")
        for task, task_rows in source.groupby("task", sort=False):
            expected = task_rows["actual_return"].iloc[0] if task == "regressione" else task_rows["actual_class"].iloc[0]
            if not np.allclose(task_rows["actual_value"].to_numpy(dtype=float), float(expected), rtol=0, atol=0):
                raise ValueError(f"actual_value is inconsistent for {task} in week {week}.")
    if not frame["valid"].isin([True, False]).all():
        raise ValueError("valid must be boolean.")
    valid = frame["valid"].astype(bool)
    if not frame.loc[valid, "status"].eq("ok").all() or frame.loc[~valid, "status"].eq("ok").any():
        raise ValueError("valid and status disagree.")
    for task in _TASKS:
        mask = valid & frame["task"].eq(task)
        values = frame.loc[mask, ["prediction", "loss"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values[:, 1] < 0).any():
            raise ValueError("Valid predictions and losses must be finite and nonnegative.")
        if task == "regressione":
            predicted = frame.loc[mask, "predicted_return"].to_numpy(dtype=float)
            if not np.isfinite(predicted).all() or not np.allclose(
                predicted, frame.loc[mask, "prediction"].to_numpy(dtype=float), rtol=0, atol=0
            ):
                raise ValueError("Valid regression predictions are inconsistent.")
        else:
            probability = frame.loc[mask, "probability"].to_numpy(dtype=float)
            if (
                not np.isfinite(probability).all()
                or ((probability < 0.0) | (probability > 1.0)).any()
                or not np.allclose(
                    probability,
                    frame.loc[mask, "prediction"].to_numpy(dtype=float),
                    rtol=0,
                    atol=0,
                )
            ):
                raise ValueError("Valid classification probabilities are inconsistent.")
    return frame


def _stable_rmse(errors) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return float(scale * np.sqrt(np.mean((values / scale) ** 2))) if scale else 0.0


def _stable_mae(errors) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return float(scale * np.mean(np.abs(values) / scale)) if scale else 0.0


def _correlation(actual, predicted, method: str) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) < 2 or np.ptp(actual) == 0 or np.ptp(predicted) == 0:
        return np.nan
    return float(pd.Series(actual).corr(pd.Series(predicted), method=method))


def _classification_metrics(actual, probability) -> dict[str, float]:
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if not len(actual):
        return {key: np.nan for key in (
            "brier", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"
        )}
    predicted = (probability >= 0.5).astype(int)
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = (
        0.0
        if np.isfinite(precision) and np.isfinite(recall) and precision + recall == 0
        else 2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall)
        else np.nan
    )
    both_classes = len(np.unique(actual)) == 2
    balanced = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if both_classes else np.nan
    auc = float(roc_auc_score(actual, probability)) if both_classes else np.nan
    return {
        "brier": float(np.mean((probability - actual) ** 2)),
        "accuracy": float(np.mean(predicted == actual)),
        "balanced_accuracy": float(balanced),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
    }


def _metrics(source: pd.DataFrame) -> dict[str, object]:
    task = str(source["task"].iloc[0])
    valid = source["valid"].astype(bool).to_numpy()
    weeks = tuple(int(value) for value in source.loc[valid, "week"])
    common = {
        "valid_weeks": int(valid.sum()),
        "valid_week_ids": weeks,
        "rmse": np.nan,
        "mae": np.nan,
        "sign_accuracy": np.nan,
        "pearson": np.nan,
        "spearman": np.nan,
        "brier": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "roc_auc": np.nan,
    }
    if task == "regressione":
        actual = source.loc[valid, "actual_return"].to_numpy(dtype=float)
        predicted = source.loc[valid, "predicted_return"].to_numpy(dtype=float)
        errors = predicted - actual
        common.update(
            rmse=_stable_rmse(errors),
            mae=_stable_mae(errors),
            sign_accuracy=float(np.mean(np.sign(predicted) == np.sign(actual))) if len(actual) else np.nan,
            pearson=_correlation(actual, predicted, "pearson"),
            spearman=_correlation(actual, predicted, "spearman"),
        )
    else:
        actual = source.loc[valid, "actual_class"].to_numpy(dtype=int)
        probability = source.loc[valid, "probability"].to_numpy(dtype=float)
        common.update(_classification_metrics(actual, probability))
    return common


def summarize_return_stacking(detail: pd.DataFrame, expected_weeks: int = 90) -> pd.DataFrame:
    """Compute pooled metrics for every declared task/method."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    planned = set(range(1, expected_weeks + 1))
    rows = []
    for (task, method), source in frame.groupby(["task", "method"], sort=False):
        source = source.sort_values("week")
        metrics = _metrics(source)
        valid_ids = set(metrics.pop("valid_week_ids"))
        primary_metric = "rmse" if task == "regressione" else "brier"
        rows.append(
            {
                "task": task,
                "method": method,
                "primary_metric": primary_metric,
                "primary_value": metrics[primary_metric],
                **metrics,
                "expected_weeks": expected_weeks,
                "missing_weeks": tuple(sorted(planned - valid_ids)),
                "complete_support": valid_ids == planned,
                "status": "ok" if valid_ids == planned else "non_valutabile",
            }
        )
    return pd.DataFrame(rows)


def build_return_stacking_blocks(detail: pd.DataFrame, expected_weeks: int = 90) -> pd.DataFrame:
    """Compute exact consecutive 30-week diagnostics for every method."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    rows = []
    for (task, method), method_rows in frame.groupby(["task", "method"], sort=False):
        for block_id in range(1, expected_weeks // 30 + 1):
            planned = set(range((block_id - 1) * 30 + 1, block_id * 30 + 1))
            source = method_rows[method_rows["week"].isin(planned)].sort_values("week")
            metrics = _metrics(source)
            valid_ids = set(metrics.pop("valid_week_ids"))
            primary_metric = "rmse" if task == "regressione" else "brier"
            rows.append(
                {
                    "task": task,
                    "method": method,
                    "block_id": block_id,
                    "primary_metric": primary_metric,
                    "primary_value": metrics[primary_metric],
                    **metrics,
                    "expected_weeks": 30,
                    "missing_weeks": tuple(sorted(planned - valid_ids)),
                    "complete_support": valid_ids == planned,
                    "status": "ok" if valid_ids == planned else "non_valutabile",
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    keys = ["task", "method"]
    grouped = result.groupby(keys, sort=False)["primary_value"]
    result["block_primary_mean"] = grouped.transform("mean")
    result["block_primary_std"] = grouped.transform(
        lambda values: float(np.std(values.to_numpy(dtype=float), ddof=0))
    )
    result["block_count"] = grouped.transform("size").astype(int)
    result["complete_block_count"] = result.groupby(keys, sort=False)["complete_support"].transform("sum").astype(int)
    return result


def _method_series(frame: pd.DataFrame, task: str, method: str, expected_weeks: int) -> pd.DataFrame:
    source = frame[(frame["task"] == task) & (frame["method"] == method)].sort_values("week")
    result = pd.DataFrame(index=pd.RangeIndex(1, expected_weeks + 1))
    valid = source["valid"].astype(bool).to_numpy()
    if task == "regressione":
        metric_input = source["predicted_return"].to_numpy(dtype=float) - source["actual_return"].to_numpy(dtype=float)
        weekly_loss = np.square(metric_input)
    else:
        metric_input = np.square(source["probability"].to_numpy(dtype=float) - source["actual_class"].to_numpy(dtype=float))
        weekly_loss = metric_input.copy()
    metric_input[~valid] = np.nan
    weekly_loss[~valid] = np.nan
    indexed = source["week"].to_numpy(dtype=int)
    result.loc[indexed, "metric_input"] = metric_input
    result.loc[indexed, "weekly_loss"] = weekly_loss
    return result


def _primary_metric(values, task: str) -> float:
    values = np.asarray(values, dtype=float)
    return _stable_rmse(values) if task == "regressione" else float(np.mean(values)) if len(values) else np.nan


def _bootstrap_rmse(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values), axis=1)
    result = np.zeros(len(values), dtype=float)
    nonzero = scale > 0
    result[nonzero] = scale[nonzero] * np.sqrt(np.mean((values[nonzero] / scale[nonzero, None]) ** 2, axis=1))
    return result


def _paired_comparison(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    task: str,
    comparison: str,
    role: str,
    candidate_method: str,
    reference_method: str,
) -> dict[str, object]:
    candidate_valid = candidate["metric_input"].notna().to_numpy()
    reference_valid = reference["metric_input"].notna().to_numpy()
    common = candidate_valid & reference_valid
    weeks = candidate.index.to_numpy(dtype=int)
    candidate_input = candidate["metric_input"].to_numpy(dtype=float)[common]
    reference_input = reference["metric_input"].to_numpy(dtype=float)[common]
    candidate_metric = _primary_metric(candidate_input, task)
    reference_metric = _primary_metric(reference_input, task)
    evaluable = bool(
        len(candidate_input)
        and np.isfinite(candidate_metric)
        and np.isfinite(reference_metric)
        and reference_metric > 0.0
    )
    delta = candidate_metric - reference_metric if evaluable else np.nan
    relative = (reference_metric - candidate_metric) / reference_metric if evaluable else np.nan
    complete = bool(common.all())
    ci_lower = ci_upper = np.nan
    if complete and evaluable:
        indices = circular_block_bootstrap_indices(
            len(candidate_input), rng=np.random.default_rng(BOOTSTRAP_SEED)
        )
        if task == "regressione":
            replicas = _bootstrap_rmse(candidate_input[indices]) - _bootstrap_rmse(reference_input[indices])
        else:
            replicas = np.mean(candidate_input[indices] - reference_input[indices], axis=1)
        ci_lower, ci_upper = np.quantile(replicas, [0.025, 0.975])
    candidate_loss = candidate["weekly_loss"].to_numpy(dtype=float)
    reference_loss = reference["weekly_loss"].to_numpy(dtype=float)
    ties = common & np.isclose(candidate_loss, reference_loss, rtol=1e-12, atol=1e-15)
    wins = common & ~ties & (candidate_loss < reference_loss)
    losses = common & ~ties & (candidate_loss > reference_loss)
    outcomes = []
    for block_id in range(1, len(weeks) // 30 + 1):
        mask = common & (((weeks - 1) // 30 + 1) == block_id)
        if mask.sum() != 30:
            outcome = "incomplete"
        else:
            left = _primary_metric(candidate["metric_input"].to_numpy(dtype=float)[mask], task)
            right = _primary_metric(reference["metric_input"].to_numpy(dtype=float)[mask], task)
            outcome = "tie" if np.isclose(left, right, rtol=1e-12, atol=1e-15) else "win" if left < right else "loss"
        outcomes.append((block_id, outcome))
    metric_name = "rmse" if task == "regressione" else "brier"
    return {
        "task": task,
        "comparison": comparison,
        "role": role,
        "candidate": candidate_method,
        "reference": reference_method,
        "primary_metric": metric_name,
        "expected_weeks": len(weeks),
        "candidate_valid_weeks": int(candidate_valid.sum()),
        "reference_valid_weeks": int(reference_valid.sum()),
        "common_weeks": int(common.sum()),
        "common_week_ids": tuple(int(value) for value in weeks[common]),
        "missing_weeks": tuple(int(value) for value in weeks[~common]),
        "complete_support": complete,
        "candidate_metric": candidate_metric,
        "reference_metric": reference_metric,
        "delta": delta,
        "relative_improvement": relative,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "expected_blocks": len(outcomes),
        "block_outcomes": tuple(outcomes),
        "block_wins": sum(value == "win" for _, value in outcomes),
        "block_ties": sum(value == "tie" for _, value in outcomes),
        "block_losses": sum(value == "loss" for _, value in outcomes),
        "incomplete_blocks": sum(value == "incomplete" for _, value in outcomes),
        "weekly_wins": int(wins.sum()),
        "weekly_ties": int(ties.sum()),
        "weekly_losses": int(losses.sum()),
        "weekly_incomplete": int(len(weeks) - common.sum()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
        "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        "status": "ok" if complete and evaluable else "non_valutabile",
    }


def build_return_stacking_comparisons(detail: pd.DataFrame, expected_weeks: int = 90) -> pd.DataFrame:
    """Build only the comparisons frozen before viewing stacking results."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    specs = {
        "regressione": [
            ("stack_vs_reference", "primary", STACK_REGRESSION_METHOD, REGRESSION_REFERENCE_METHOD),
            ("stack_vs_baseline", "baseline_gate", STACK_REGRESSION_METHOD, "baseline_zero/zero_return"),
            ("equal_weight_vs_reference", "secondary", EQUAL_WEIGHT_METHOD, REGRESSION_REFERENCE_METHOD),
            *((f"{group}_vs_reference", "descriptive", f"{group}/ridge_direct", REGRESSION_REFERENCE_METHOD) for group in _PURE_GROUPS),
        ],
        "classificazione": [
            ("stack_vs_reference", "primary", STACK_CLASSIFICATION_METHOD, CLASSIFICATION_REFERENCE_METHOD),
            ("stack_vs_baseline", "baseline_gate", STACK_CLASSIFICATION_METHOD, "baseline_prevalenza/constant_probability"),
            ("equal_weight_vs_reference", "secondary", EQUAL_WEIGHT_METHOD, CLASSIFICATION_REFERENCE_METHOD),
            *((f"{group}_vs_reference", "descriptive", f"{group}/logistic_regression", CLASSIFICATION_REFERENCE_METHOD) for group in _PURE_GROUPS),
        ],
    }
    cache: dict[tuple[str, str], pd.DataFrame] = {}

    def series(task: str, method: str) -> pd.DataFrame:
        key = (task, method)
        if key not in cache:
            cache[key] = _method_series(frame, task, method, expected_weeks)
        return cache[key]

    rows = []
    for task in _TASKS:
        for comparison, role, candidate_method, reference_method in specs[task]:
            rows.append(
                _paired_comparison(
                    series(task, candidate_method),
                    series(task, reference_method),
                    task=task,
                    comparison=comparison,
                    role=role,
                    candidate_method=candidate_method,
                    reference_method=reference_method,
                )
            )
    return pd.DataFrame(rows)


def build_return_stacking_evidence(
    comparisons: pd.DataFrame,
    blocks: pd.DataFrame,
    expected_weeks: int = 90,
) -> pd.DataFrame:
    """Apply the seven frozen gates independently to regression/classification."""

    expected_weeks = _expected_weeks(expected_weeks)
    rows = []
    references = {
        "regressione": (STACK_REGRESSION_METHOD, REGRESSION_REFERENCE_METHOD, "baseline_zero/zero_return"),
        "classificazione": (STACK_CLASSIFICATION_METHOD, CLASSIFICATION_REFERENCE_METHOD, "baseline_prevalenza/constant_probability"),
    }
    for task in _TASKS:
        task_pairs = comparisons[comparisons["task"] == task]
        primary_rows = task_pairs[task_pairs["comparison"] == "stack_vs_reference"]
        baseline_rows = task_pairs[task_pairs["comparison"] == "stack_vs_baseline"]
        if len(primary_rows) != 1 or len(baseline_rows) != 1:
            raise ValueError(f"comparisons must contain one primary and baseline row for {task}.")
        primary = primary_rows.iloc[0]
        baseline = baseline_rows.iloc[0]
        candidate, reference, naive = references[task]
        selected_blocks = blocks[(blocks["task"] == task) & blocks["method"].isin({candidate, reference, naive})]
        expected_ids = set(range(1, expected_weeks // 30 + 1))
        complete_blocks = bool(
            len(selected_blocks) == 3 * len(expected_ids)
            and all(
                set(selected_blocks.loc[selected_blocks["method"] == method, "block_id"]) == expected_ids
                for method in (candidate, reference, naive)
            )
            and selected_blocks["complete_support"].astype(bool).all()
        )
        complete_support = bool(
            primary["complete_support"]
            and baseline["complete_support"]
            and primary["common_weeks"] == expected_weeks
            and baseline["common_weeks"] == expected_weeks
            and complete_blocks
        )
        metric_evaluable = bool(
            primary["status"] == "ok"
            and baseline["status"] == "ok"
            and np.isfinite(primary["relative_improvement"])
            and np.isfinite(primary["delta"])
            and np.isfinite(baseline["delta"])
        )
        relative = float(primary["relative_improvement"])
        relative_pass = bool(
            np.isfinite(relative)
            and (relative >= 0.02 or np.isclose(relative, 0.02, rtol=0, atol=8 * np.finfo(float).eps))
        )
        conditions = {
            "complete_support_pass": complete_support,
            "metric_evaluable_pass": metric_evaluable,
            "relative_improvement_pass": relative_pass,
            "ci_pass": bool(np.isfinite(primary["ci_upper"]) and primary["ci_upper"] < 0.0),
            "majority_pass": bool(primary["block_wins"] >= 2),
            "baseline_pass": bool(np.isfinite(baseline["delta"]) and baseline["delta"] < 0.0),
            "ninety_week_protocol_pass": bool(
                expected_weeks == 90 and primary["expected_blocks"] == 3 and baseline["expected_blocks"] == 3
            ),
        }
        robust = all(conditions.values())
        if not complete_support or not metric_evaluable or not conditions["ninety_week_protocol_pass"]:
            status = "non_valutabile"
        elif robust:
            status = "miglioramento_robusto"
        elif np.isfinite(primary["delta"]) and primary["delta"] < 0.0 and relative > 0.0:
            status = "miglioramento_descrittivo_non_robusto"
        else:
            status = "nessun_miglioramento"
        rows.append(
            {
                "task": task,
                "comparison": "stack_vs_reference",
                "candidate": candidate,
                "reference": reference,
                "baseline_reference": naive,
                "expected_weeks": expected_weeks,
                "relative_improvement": relative,
                "delta": primary["delta"],
                "ci_lower": primary["ci_lower"],
                "ci_upper": primary["ci_upper"],
                "block_wins": int(primary["block_wins"]),
                "weekly_wins": int(primary["weekly_wins"]),
                "weekly_losses": int(primary["weekly_losses"]),
                "baseline_delta": baseline["delta"],
                **conditions,
                "robust": robust,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


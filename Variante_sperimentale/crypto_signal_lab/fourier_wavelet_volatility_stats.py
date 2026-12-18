"""Pure statistics for the causal Fourier + Morlet volatility experiment.

This module never fits models or extracts features.  It consumes the frozen
weekly rows emitted by :mod:`fourier_wavelet_volatility_evaluation`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


BOOTSTRAP_SEED = 20261029
BOOTSTRAP_REPLICATIONS = 5000
BOOTSTRAP_BLOCK_WEEKS = 4

_TASKS = ("regressione", "classificazione")
_FULL_GROUP = "tradizionali_fourier_scattering"
_REQUIRED_DETAIL_COLUMNS = {
    "week",
    "block_id",
    "task",
    "group",
    "method",
    "actual",
    "prediction",
    "loss",
    "valid",
    "status",
}


def _positive_weeks(value: int, *, multiple_of_30: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError("expected_weeks deve essere un intero positivo.")
    value = int(value)
    if value < 1 or (multiple_of_30 and value % 30):
        raise ValueError(
            "expected_weeks deve essere positivo e multiplo di 30."
            if multiple_of_30
            else "expected_weeks deve essere un intero positivo."
        )
    return value


def _validate_detail(detail: pd.DataFrame, expected_weeks: int) -> pd.DataFrame:
    expected_weeks = _positive_weeks(expected_weeks)
    if not isinstance(detail, pd.DataFrame):
        raise ValueError("detail deve essere un DataFrame pandas.")
    missing = _REQUIRED_DETAIL_COLUMNS.difference(detail.columns)
    if missing:
        raise ValueError(
            "Colonne detail mancanti: " + ", ".join(sorted(missing)) + "."
        )
    frame = detail.copy(deep=True)
    if frame.empty or frame[["week", "task", "method"]].isna().any().any():
        raise ValueError("detail non può essere vuoto o privo di identificatori.")
    if frame.duplicated(["week", "task", "method"]).any():
        raise ValueError("detail contiene righe week/task/method duplicate.")

    numeric_weeks = pd.to_numeric(frame["week"], errors="coerce").to_numpy(
        dtype=float
    )
    numeric_blocks = pd.to_numeric(frame["block_id"], errors="coerce").to_numpy(
        dtype=float
    )
    if not (
        np.isfinite(numeric_weeks).all()
        and (numeric_weeks == np.floor(numeric_weeks)).all()
        and (numeric_weeks >= 1).all()
        and (numeric_weeks <= expected_weeks).all()
        and np.array_equal(
            numeric_blocks, (numeric_weeks.astype(int) - 1) // 30 + 1
        )
    ):
        raise ValueError("week e block_id non identificano i blocchi pianificati.")
    frame["week"] = numeric_weeks.astype(int)
    frame["block_id"] = numeric_blocks.astype(int)
    if set(frame["task"]) != set(_TASKS):
        raise ValueError("detail deve contenere regressione e classificazione.")

    planned = set(range(1, expected_weeks + 1))
    for (task, method), source in frame.groupby(["task", "method"], sort=False):
        if len(source) != expected_weeks or set(source["week"]) != planned:
            raise ValueError(
                f"{task}/{method} non dichiara tutte le settimane pianificate."
            )
        if source["group"].nunique(dropna=False) != 1:
            raise ValueError(f"{task}/{method} ha un gruppo incoerente.")

    if not frame["valid"].isin([True, False]).all():
        raise ValueError("valid deve essere booleano.")
    valid = frame["valid"].astype(bool)
    if not frame.loc[valid, "status"].eq("ok").all():
        raise ValueError("Le righe valide devono avere status='ok'.")
    if frame.loc[~valid, "status"].eq("ok").any():
        raise ValueError("Le righe non valide non possono avere status='ok'.")

    values = frame.loc[valid, ["actual", "prediction", "loss"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Le righe valide devono contenere valori finiti.")
    if (values["loss"] < 0).any():
        raise ValueError("Le loss valide non possono essere negative.")
    expected_loss = np.square(values["prediction"] - values["actual"])
    if not np.allclose(
        values["loss"], expected_loss, rtol=1e-10, atol=1e-15
    ):
        raise ValueError("La loss non coincide con l'errore quadratico dichiarato.")
    class_valid = valid & frame["task"].eq("classificazione")
    probabilities = frame.loc[class_valid, "prediction"].to_numpy(dtype=float)
    labels = frame.loc[class_valid, "actual"].to_numpy(dtype=float)
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Le probabilità devono appartenere a [0, 1].")
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("I target di classificazione devono essere binari.")

    for (week, task), source in frame.groupby(["week", "task"], sort=False):
        actual = pd.to_numeric(source["actual"], errors="coerce")
        finite = actual[np.isfinite(actual.to_numpy(dtype=float))]
        if finite.empty or not np.allclose(
            finite.to_numpy(dtype=float), float(finite.iloc[0]), rtol=0, atol=0
        ):
            raise ValueError(f"Target incoerente in {task}, settimana {week}.")
    return frame


def _stable_rmse(errors) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return (
        float(scale * np.sqrt(np.mean(np.square(values / scale))))
        if scale
        else 0.0
    )


def _stable_mae(errors) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return float(scale * np.mean(np.abs(values) / scale)) if scale else 0.0


def _correlation(actual, prediction, method: str) -> float:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if (
        len(actual) < 2
        or np.ptp(actual) == 0
        or np.ptp(prediction) == 0
    ):
        return np.nan
    return float(pd.Series(actual).corr(pd.Series(prediction), method=method))


def _regression_metrics(actual, prediction) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    errors = prediction - actual
    denominator = float(np.sum(np.square(actual - np.mean(actual)))) if len(actual) else 0.0
    r2 = 1.0 - float(np.sum(np.square(errors))) / denominator if denominator > 0 else np.nan
    return {
        "rmse": _stable_rmse(errors),
        "mae": _stable_mae(errors),
        "r2": float(r2),
        "pearson": _correlation(actual, prediction, "pearson"),
        "spearman": _correlation(actual, prediction, "spearman"),
        "brier": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "roc_auc": np.nan,
    }


def _classification_metrics(actual, probability) -> dict[str, float]:
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if not len(actual):
        return {
            "rmse": np.nan,
            "mae": np.nan,
            "r2": np.nan,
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
    predicted = (probability >= 0.5).astype(int)
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else np.nan
    both_classes = len(np.unique(actual)) == 2
    balanced = (
        0.5 * (tp / (tp + fn) + tn / (tn + fp))
        if both_classes
        else np.nan
    )
    auc_defined = (
        both_classes
        and len(probability) >= 2
        and np.ptp(probability) > 0
    )
    return {
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "pearson": np.nan,
        "spearman": np.nan,
        "brier": (
            float(np.mean(np.square(probability - actual)))
            if len(probability)
            else np.nan
        ),
        "accuracy": float(np.mean(predicted == actual)),
        "balanced_accuracy": float(balanced),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(actual, probability)) if auc_defined else np.nan,
    }


def build_fourier_wavelet_summary(
    detail: pd.DataFrame, expected_weeks: int
) -> pd.DataFrame:
    """Recompute pooled metrics and retain exact support diagnostics."""

    expected_weeks = _positive_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    planned = set(range(1, expected_weeks + 1))
    rows: list[dict[str, object]] = []
    for (task, method), source in frame.groupby(["task", "method"], sort=False):
        source = source.sort_values("week")
        valid = source["valid"].astype(bool).to_numpy()
        actual = source.loc[valid, "actual"].to_numpy(dtype=float)
        prediction = source.loc[valid, "prediction"].to_numpy(dtype=float)
        metrics = (
            _regression_metrics(actual, prediction)
            if task == "regressione"
            else _classification_metrics(actual, prediction)
        )
        valid_ids = set(source.loc[valid, "week"].to_numpy(dtype=int))
        undefined = (
            any(not np.isfinite(metrics[key]) for key in ("r2", "pearson", "spearman"))
            if task == "regressione"
            else not np.isfinite(metrics["roc_auc"])
        )
        primary = "rmse" if task == "regressione" else "brier"
        rows.append(
            {
                "task": task,
                "group": source["group"].iloc[0],
                "method": method,
                "primary_metric": primary,
                "primary_value": metrics[primary],
                **metrics,
                "expected_weeks": expected_weeks,
                "valid_weeks": int(valid.sum()),
                "valid_week_ids": tuple(sorted(valid_ids)),
                "missing_weeks": tuple(sorted(planned - valid_ids)),
                "complete_support": valid_ids == planned,
                "metric_status": (
                    "metriche_indefinite" if undefined else "ok"
                ),
                "status": "ok" if valid_ids == planned else "non_valutabile",
            }
        )
    return pd.DataFrame(rows)


def build_fourier_wavelet_calibration(
    detail: pd.DataFrame, bins: int = 10
) -> pd.DataFrame:
    """Return fixed-width probability calibration bins, including empty bins."""

    if isinstance(bins, (bool, np.bool_)) or not isinstance(
        bins, (int, np.integer)
    ) or int(bins) < 1:
        raise ValueError("bins deve essere un intero positivo.")
    bins = int(bins)
    if detail.empty:
        return pd.DataFrame()
    expected_weeks = int(pd.to_numeric(detail["week"], errors="raise").max())
    frame = _validate_detail(detail, expected_weeks)
    frame = frame[frame["task"].eq("classificazione")]
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, object]] = []
    for (method, group), source in frame.groupby(["method", "group"], sort=False):
        valid = source["valid"].astype(bool).to_numpy()
        probability = source.loc[valid, "prediction"].to_numpy(dtype=float)
        actual = source.loc[valid, "actual"].to_numpy(dtype=float)
        indices = np.clip(
            np.searchsorted(edges, probability, side="right") - 1, 0, bins - 1
        )
        for index in range(bins):
            selected = indices == index
            count = int(selected.sum())
            rows.append(
                {
                    "task": "classificazione",
                    "group": group,
                    "method": method,
                    "bin": index + 1,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": count,
                    "mean_probability": (
                        float(np.mean(probability[selected])) if count else np.nan
                    ),
                    "observed_frequency": (
                        float(np.mean(actual[selected])) if count else np.nan
                    ),
                    "status": "ok" if count else "vuoto",
                }
            )
    return pd.DataFrame(rows)


def _metrics_for_source(source: pd.DataFrame) -> dict[str, object]:
    source = source.sort_values("week")
    valid = source["valid"].astype(bool).to_numpy()
    actual = source.loc[valid, "actual"].to_numpy(dtype=float)
    prediction = source.loc[valid, "prediction"].to_numpy(dtype=float)
    metrics = (
        _regression_metrics(actual, prediction)
        if source["task"].iloc[0] == "regressione"
        else _classification_metrics(actual, prediction)
    )
    return {
        **metrics,
        "valid_weeks": int(valid.sum()),
        "valid_week_ids": tuple(
            int(value) for value in source.loc[valid, "week"]
        ),
    }


def build_fourier_wavelet_blocks(
    detail: pd.DataFrame, expected_weeks: int
) -> pd.DataFrame:
    """Recompute metrics in exact consecutive 30-week calendar blocks."""

    expected_weeks = _positive_weeks(expected_weeks, multiple_of_30=True)
    frame = _validate_detail(detail, expected_weeks)
    rows: list[dict[str, object]] = []
    for (task, method), method_rows in frame.groupby(
        ["task", "method"], sort=False
    ):
        for block_id in range(1, expected_weeks // 30 + 1):
            week_start = 30 * (block_id - 1) + 1
            week_end = week_start + 29
            planned = set(range(week_start, week_end + 1))
            source = method_rows[method_rows["week"].isin(planned)]
            metrics = _metrics_for_source(source)
            valid_ids = set(metrics.pop("valid_week_ids"))
            primary = "rmse" if task == "regressione" else "brier"
            rows.append(
                {
                    "task": task,
                    "group": source["group"].iloc[0],
                    "method": method,
                    "block_id": block_id,
                    "week_start": week_start,
                    "week_end": week_end,
                    "primary_metric": primary,
                    "primary_value": metrics[primary],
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
    result["complete_block_count"] = result.groupby(keys, sort=False)[
        "complete_support"
    ].transform("sum").astype(int)
    return result


def _circular_block_bootstrap_indices(
    n_weeks: int, *, rng: np.random.Generator
) -> np.ndarray:
    if n_weeks < 1:
        raise ValueError("n_weeks deve essere positivo.")
    block_count = (
        n_weeks + BOOTSTRAP_BLOCK_WEEKS - 1
    ) // BOOTSTRAP_BLOCK_WEEKS
    starts = rng.integers(
        0, n_weeks, size=(BOOTSTRAP_REPLICATIONS, block_count)
    )
    offsets = np.arange(BOOTSTRAP_BLOCK_WEEKS)
    indices = (starts[:, :, None] + offsets) % n_weeks
    return indices.reshape(BOOTSTRAP_REPLICATIONS, -1)[:, :n_weeks]


def _bootstrap_rmse(errors: np.ndarray) -> np.ndarray:
    values = np.asarray(errors, dtype=float)
    scale = np.max(np.abs(values), axis=1)
    result = np.zeros(len(values), dtype=float)
    nonzero = scale > 0
    result[nonzero] = scale[nonzero] * np.sqrt(
        np.mean(np.square(values[nonzero] / scale[nonzero, None]), axis=1)
    )
    return result


def _method_series(
    frame: pd.DataFrame, task: str, method: str, expected_weeks: int
) -> pd.DataFrame:
    source = frame[
        frame["task"].eq(task) & frame["method"].eq(method)
    ].sort_values("week")
    result = pd.DataFrame(index=pd.RangeIndex(1, expected_weeks + 1))
    if source.empty:
        result["metric_input"] = np.nan
        result["weekly_loss"] = np.nan
        return result
    valid = source["valid"].astype(bool).to_numpy()
    actual = source["actual"].to_numpy(dtype=float)
    prediction = source["prediction"].to_numpy(dtype=float)
    if task == "regressione":
        metric_input = prediction - actual
        weekly_loss = np.square(metric_input)
    else:
        metric_input = np.square(prediction - actual)
        weekly_loss = metric_input.copy()
    metric_input[~valid] = np.nan
    weekly_loss[~valid] = np.nan
    weeks = source["week"].to_numpy(dtype=int)
    result.loc[weeks, "metric_input"] = metric_input
    result.loc[weeks, "weekly_loss"] = weekly_loss
    return result


def _primary_metric(values, task: str) -> float:
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    return (
        _stable_rmse(values)
        if task == "regressione"
        else float(np.mean(values))
    )


def _paired_row(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    task: str,
    comparison: str,
    role: str,
    candidate_group: str,
    reference_group: str,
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
        and reference_metric > 0
    )
    delta = candidate_metric - reference_metric if evaluable else np.nan
    relative = (
        (reference_metric - candidate_metric) / reference_metric
        if evaluable
        else np.nan
    )
    complete = bool(common.all())
    ci_lower = ci_upper = np.nan
    if complete and evaluable:
        indices = _circular_block_bootstrap_indices(
            len(candidate_input), rng=np.random.default_rng(BOOTSTRAP_SEED)
        )
        if task == "regressione":
            replicas = _bootstrap_rmse(candidate_input[indices]) - _bootstrap_rmse(
                reference_input[indices]
            )
        else:
            replicas = np.mean(
                candidate_input[indices] - reference_input[indices], axis=1
            )
        ci_lower, ci_upper = np.quantile(replicas, [0.025, 0.975])

    candidate_loss = candidate["weekly_loss"].to_numpy(dtype=float)
    reference_loss = reference["weekly_loss"].to_numpy(dtype=float)
    ties = common & np.isclose(
        candidate_loss, reference_loss, rtol=1e-12, atol=1e-15
    )
    wins = common & ~ties & (candidate_loss < reference_loss)
    losses = common & ~ties & (candidate_loss > reference_loss)
    outcomes: list[tuple[int, str]] = []
    for block_id in range(1, len(weeks) // 30 + 1):
        mask = common & (((weeks - 1) // 30 + 1) == block_id)
        if int(mask.sum()) != 30:
            outcome = "incomplete"
        else:
            left = _primary_metric(
                candidate["metric_input"].to_numpy(dtype=float)[mask], task
            )
            right = _primary_metric(
                reference["metric_input"].to_numpy(dtype=float)[mask], task
            )
            outcome = (
                "tie"
                if np.isclose(left, right, rtol=1e-12, atol=1e-15)
                else "win"
                if left < right
                else "loss"
            )
        outcomes.append((block_id, outcome))
    return {
        "task": task,
        "comparison": comparison,
        "role": role,
        "candidate_group": candidate_group,
        "reference_group": reference_group,
        "candidate_method": candidate_method,
        "reference_method": reference_method,
        "primary_metric": "rmse" if task == "regressione" else "brier",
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
        "incomplete_blocks": sum(
            value == "incomplete" for _, value in outcomes
        ),
        "weekly_wins": int(wins.sum()),
        "weekly_ties": int(ties.sum()),
        "weekly_losses": int(losses.sum()),
        "weekly_incomplete": int(len(weeks) - common.sum()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
        "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        "status": "ok" if complete and evaluable else "non_valutabile",
    }


def build_fourier_wavelet_comparisons(
    detail: pd.DataFrame, expected_weeks: int
) -> pd.DataFrame:
    """Build the two primary gates and four frozen descriptive ablations."""

    expected_weeks = _positive_weeks(expected_weeks, multiple_of_30=True)
    frame = _validate_detail(detail, expected_weeks)

    def method(group: str, task: str) -> str:
        suffix = "ridge_regression" if task == "regressione" else "logistic_regression"
        return f"{group}/{suffix}"

    cache: dict[tuple[str, str], pd.DataFrame] = {}

    def series(task: str, method_name: str) -> pd.DataFrame:
        key = (task, method_name)
        if key not in cache:
            cache[key] = _method_series(
                frame, task, method_name, expected_weeks
            )
        return cache[key]

    secondary_specs = (
        (
            "fourier_incremental_vs_traditional",
            "tradizionali_fourier",
            "tradizionali",
        ),
        (
            "scattering_incremental_vs_traditional",
            "tradizionali_scattering",
            "tradizionali",
        ),
        ("full_vs_fourier", _FULL_GROUP, "tradizionali_fourier"),
        ("full_vs_scattering", _FULL_GROUP, "tradizionali_scattering"),
    )
    rows: list[dict[str, object]] = []
    for task in _TASKS:
        full_method = method(_FULL_GROUP, task)
        traditional_method = method("tradizionali", task)
        primary = _paired_row(
            series(task, full_method),
            series(task, traditional_method),
            task=task,
            comparison="full_vs_traditional",
            role="primary",
            candidate_group=_FULL_GROUP,
            reference_group="tradizionali",
            candidate_method=full_method,
            reference_method=traditional_method,
        )
        primary["baseline_candidates"] = tuple()
        primary["baseline_selection_common_weeks"] = np.nan
        rows.append(primary)

        for comparison, candidate_group, reference_group in secondary_specs:
            candidate_method = method(candidate_group, task)
            reference_method = method(reference_group, task)
            row = _paired_row(
                series(task, candidate_method),
                series(task, reference_method),
                task=task,
                comparison=comparison,
                role="secondary",
                candidate_group=candidate_group,
                reference_group=reference_group,
                candidate_method=candidate_method,
                reference_method=reference_method,
            )
            row["baseline_candidates"] = tuple()
            row["baseline_selection_common_weeks"] = np.nan
            rows.append(row)

        if task == "regressione":
            baseline_candidates = (
                "baseline_media/historical_mean",
                "baseline_persistenza/last_observation",
            )
            candidate_frames = [
                series(task, name) for name in baseline_candidates
            ]
            full_frame = series(task, full_method)
            selection_common = full_frame["metric_input"].notna().to_numpy()
            for candidate_frame in candidate_frames:
                selection_common &= candidate_frame["metric_input"].notna().to_numpy()
            values = [
                _primary_metric(
                    candidate_frame["metric_input"].to_numpy(dtype=float)[
                        selection_common
                    ],
                    task,
                )
                for candidate_frame in candidate_frames
            ]
            selected_index = min(
                range(len(values)),
                key=lambda index: (
                    values[index] if np.isfinite(values[index]) else np.inf,
                    index,
                ),
            )
            baseline_method = baseline_candidates[selected_index]
            baseline_group = baseline_method.split("/", 1)[0]
            baseline_common_weeks = int(selection_common.sum())
        else:
            baseline_candidates = ("baseline_prevalenza/constant_probability",)
            baseline_method = baseline_candidates[0]
            baseline_group = "baseline_prevalenza"
            baseline_common_weeks = int(
                (
                    series(task, full_method)["metric_input"].notna()
                    & series(task, baseline_method)["metric_input"].notna()
                ).sum()
            )
        baseline = _paired_row(
            series(task, full_method),
            series(task, baseline_method),
            task=task,
            comparison="full_vs_baseline",
            role="baseline_gate",
            candidate_group=_FULL_GROUP,
            reference_group=baseline_group,
            candidate_method=full_method,
            reference_method=baseline_method,
        )
        baseline["baseline_candidates"] = baseline_candidates
        baseline["baseline_selection_common_weeks"] = baseline_common_weeks
        rows.append(baseline)
    return pd.DataFrame(rows)


def build_fourier_wavelet_evidence(
    comparisons: pd.DataFrame, blocks: pd.DataFrame
) -> pd.DataFrame:
    """Apply every frozen robustness gate independently to both tasks."""

    comparison_columns = {
        "task",
        "comparison",
        "role",
        "candidate_method",
        "reference_method",
        "complete_support",
        "common_weeks",
        "relative_improvement",
        "delta",
        "ci_lower",
        "ci_upper",
        "block_wins",
        "expected_weeks",
        "expected_blocks",
        "status",
    }
    block_columns = {
        "task",
        "method",
        "block_id",
        "complete_support",
    }
    if not isinstance(comparisons, pd.DataFrame) or not isinstance(
        blocks, pd.DataFrame
    ):
        raise ValueError("comparisons e blocks devono essere DataFrame.")
    missing_comparison = comparison_columns.difference(comparisons.columns)
    missing_blocks = block_columns.difference(blocks.columns)
    if missing_comparison or missing_blocks:
        raise ValueError("Tabelle statistiche incomplete.")
    if comparisons.duplicated(["task", "comparison"]).any():
        raise ValueError("Confronti task/comparison duplicati.")
    if blocks.duplicated(["task", "method", "block_id"]).any():
        raise ValueError("Blocchi task/method/block_id duplicati.")

    rows: list[dict[str, object]] = []
    for task in _TASKS:
        task_pairs = comparisons[comparisons["task"].eq(task)]
        primary_rows = task_pairs[
            task_pairs["comparison"].eq("full_vs_traditional")
            & task_pairs["role"].eq("primary")
        ]
        baseline_rows = task_pairs[
            task_pairs["comparison"].eq("full_vs_baseline")
            & task_pairs["role"].eq("baseline_gate")
        ]
        if len(primary_rows) != 1 or len(baseline_rows) != 1:
            raise ValueError(
                f"Confronto primario o baseline mancante/duplicato per {task}."
            )
        primary = primary_rows.iloc[0]
        baseline = baseline_rows.iloc[0]
        needed_methods = {
            str(primary["candidate_method"]),
            str(primary["reference_method"]),
            str(baseline["reference_method"]),
        }
        selected_blocks = blocks[
            blocks["task"].eq(task) & blocks["method"].isin(needed_methods)
        ]
        expected_ids = {1, 2, 3}
        complete_blocks = bool(
            len(selected_blocks) == len(needed_methods) * len(expected_ids)
            and all(
                set(
                    selected_blocks.loc[
                        selected_blocks["method"].eq(method), "block_id"
                    ]
                )
                == expected_ids
                for method in needed_methods
            )
            and selected_blocks["complete_support"].astype(bool).all()
        )
        complete_support = bool(
            primary["complete_support"]
            and baseline["complete_support"]
            and int(primary["common_weeks"]) == 90
            and int(baseline["common_weeks"]) == 90
            and complete_blocks
        )
        metric_evaluable = bool(
            primary["status"] == "ok"
            and baseline["status"] == "ok"
            and np.isfinite(primary["delta"])
            and np.isfinite(primary["relative_improvement"])
            and np.isfinite(baseline["delta"])
        )
        relative = float(primary["relative_improvement"])
        relative_pass = bool(
            np.isfinite(relative)
            and (
                relative >= 0.02
                or np.isclose(
                    relative,
                    0.02,
                    rtol=0,
                    atol=8 * np.finfo(float).eps,
                )
            )
        )
        protocol_pass = bool(
            int(primary["expected_weeks"]) == 90
            and int(baseline["expected_weeks"]) == 90
            and int(primary["expected_blocks"]) == 3
            and int(baseline["expected_blocks"]) == 3
        )
        conditions = {
            "complete_support_pass": complete_support,
            "metric_evaluable_pass": metric_evaluable,
            "relative_improvement_pass": relative_pass,
            "ci_pass": bool(
                np.isfinite(primary["ci_upper"])
                and float(primary["ci_upper"]) < 0.0
            ),
            "majority_pass": bool(int(primary["block_wins"]) >= 2),
            "baseline_pass": bool(
                np.isfinite(baseline["delta"])
                and float(baseline["delta"]) < 0.0
            ),
            "ninety_week_protocol_pass": protocol_pass,
        }
        robust = all(conditions.values())
        rows.append(
            {
                "task": task,
                "comparison": "full_vs_traditional",
                "candidate_method": primary["candidate_method"],
                "reference_method": primary["reference_method"],
                "baseline_reference": baseline["reference_method"],
                "expected_weeks": 90,
                "relative_improvement": relative,
                "delta": primary["delta"],
                "ci_lower": primary["ci_lower"],
                "ci_upper": primary["ci_upper"],
                "block_wins": int(primary["block_wins"]),
                "baseline_delta": baseline["delta"],
                **conditions,
                "robust": robust,
                "status": (
                    "supporto_robusto" if robust else "nessun_miglioramento"
                ),
            }
        )
    return pd.DataFrame(rows)


def attach_fourier_wavelet_statistics(result):
    """Return a new result with all five derived statistical tables attached."""

    summary = build_fourier_wavelet_summary(result.detail, result.weeks)
    calibration = build_fourier_wavelet_calibration(result.detail)
    blocks = build_fourier_wavelet_blocks(result.detail, result.weeks)
    comparisons = build_fourier_wavelet_comparisons(result.detail, result.weeks)
    evidence = build_fourier_wavelet_evidence(comparisons, blocks)
    return replace(
        result,
        summary=summary,
        calibration=calibration,
        block_metrics=blocks,
        paired_comparisons=comparisons,
        evidence=evidence,
    )

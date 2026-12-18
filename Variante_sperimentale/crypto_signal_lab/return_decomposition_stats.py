"""Pure statistics for the signed-return decomposition experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation_stats import (
    BOOTSTRAP_BLOCK_WEEKS,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
    circular_block_bootstrap_indices,
)


_FEATURE_GROUPS = (
    "tradizionali",
    "trasformate",
    "combinate",
    "scattering",
    "scattering_fourier_haar",
)


_REQUIRED_COLUMNS = {
    "week",
    "block_id",
    "group",
    "method",
    "actual_return",
    "actual_magnitude",
    "actual_class",
    "probability",
    "predicted_magnitude",
    "predicted_return",
    "classification_valid",
    "magnitude_valid",
    "return_valid",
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
    if frame.empty or frame[["week", "group", "method"]].isna().any().any():
        raise ValueError("detail must contain identified weekly rows.")
    weeks = frame["week"].to_numpy()
    if (
        not np.issubdtype(weeks.dtype, np.integer)
        or (weeks < 1).any()
        or (weeks > expected_weeks).any()
    ):
        raise ValueError("week must contain integer IDs within the planned support.")
    if frame.duplicated(["week", "group", "method"]).any():
        raise ValueError("detail contains duplicate week/group/method rows.")
    expected_blocks = (frame["week"].to_numpy(dtype=int) - 1) // 30 + 1
    if not np.array_equal(frame["block_id"].to_numpy(dtype=int), expected_blocks):
        raise ValueError("block_id must match consecutive 30-week blocks.")
    return frame


def _stable_rmse(errors: np.ndarray) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return float(scale * np.sqrt(np.mean((values / scale) ** 2))) if scale else 0.


def _stable_mae(errors: np.ndarray) -> float:
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    scale = float(np.max(np.abs(values)))
    return float(scale * np.mean(np.abs(values) / scale)) if scale else 0.


def _correlation(actual: np.ndarray, predicted: np.ndarray, method: str) -> float:
    if len(actual) < 2 or np.ptp(actual) == 0 or np.ptp(predicted) == 0:
        return np.nan
    return float(pd.Series(actual).corr(pd.Series(predicted), method=method))


def _metrics(source: pd.DataFrame) -> dict[str, object]:
    return_mask = (
        source["return_valid"].astype(bool).to_numpy()
        & np.isfinite(source["actual_return"].to_numpy(dtype=float))
        & np.isfinite(source["predicted_return"].to_numpy(dtype=float))
    )
    classification_mask = (
        source["classification_valid"].astype(bool).to_numpy()
        & np.isfinite(source["probability"].to_numpy(dtype=float))
        & np.isfinite(source["actual_class"].to_numpy(dtype=float))
    )
    magnitude_mask = (
        source["magnitude_valid"].astype(bool).to_numpy()
        & np.isfinite(source["actual_magnitude"].to_numpy(dtype=float))
        & np.isfinite(source["predicted_magnitude"].to_numpy(dtype=float))
    )
    actual = source.loc[return_mask, "actual_return"].to_numpy(dtype=float)
    predicted = source.loc[return_mask, "predicted_return"].to_numpy(dtype=float)
    errors = predicted - actual
    actual_magnitude = source.loc[magnitude_mask, "actual_magnitude"].to_numpy(dtype=float)
    predicted_magnitude = source.loc[magnitude_mask, "predicted_magnitude"].to_numpy(dtype=float)
    magnitude_errors = predicted_magnitude - actual_magnitude
    probability = source.loc[classification_mask, "probability"].to_numpy(dtype=float)
    actual_class = source.loc[classification_mask, "actual_class"].to_numpy(dtype=float)
    return {
        "rmse": _stable_rmse(errors),
        "mae": _stable_mae(errors),
        "sign_accuracy": (
            float(np.mean(np.sign(predicted) == np.sign(actual))) if len(actual) else np.nan
        ),
        "brier": float(np.mean((probability - actual_class) ** 2)) if len(probability) else np.nan,
        "magnitude_rmse": _stable_rmse(magnitude_errors),
        "magnitude_mae": _stable_mae(magnitude_errors),
        "pearson": _correlation(actual, predicted, "pearson"),
        "spearman": _correlation(actual, predicted, "spearman"),
        "valid_weeks": int(return_mask.sum()),
        "classification_valid_weeks": int(classification_mask.sum()),
        "magnitude_valid_weeks": int(magnitude_mask.sum()),
        "valid_week_ids": tuple(int(value) for value in source.loc[return_mask, "week"]),
    }


def summarize_return_decomposition(
    detail: pd.DataFrame,
    expected_weeks: int = 90,
) -> pd.DataFrame:
    """Report pooled metrics without selecting a winning feature group."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    rows = []
    planned = set(range(1, expected_weeks + 1))
    for (group, method), source in frame.groupby(["group", "method"], sort=False):
        source = source.sort_values("week")
        metrics = _metrics(source)
        valid_ids = set(metrics.pop("valid_week_ids"))
        complete = valid_ids == planned
        rows.append({
            "group": group,
            "method": method,
            "primary_metric": "rmse",
            **metrics,
            "expected_weeks": expected_weeks,
            "missing_weeks": tuple(sorted(planned - valid_ids)),
            "complete_support": complete,
            "status": "ok" if complete else "non_valutabile",
        })
    return pd.DataFrame(rows)


def build_return_decomposition_blocks(
    detail: pd.DataFrame,
    expected_weeks: int = 90,
) -> pd.DataFrame:
    """Compute three 30-week blocks and their population variability."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    rows = []
    blocks = expected_weeks // 30
    for (group, method), group_rows in frame.groupby(["group", "method"], sort=False):
        for block_id in range(1, blocks + 1):
            start = 30 * (block_id - 1) + 1
            planned = set(range(start, start + 30))
            source = group_rows[group_rows["week"].isin(planned)].sort_values("week")
            metrics = _metrics(source)
            valid_ids = set(metrics.pop("valid_week_ids"))
            complete = valid_ids == planned
            rows.append({
                "block_id": block_id,
                "group": group,
                "method": method,
                "primary_metric": "rmse",
                **metrics,
                "expected_weeks": 30,
                "missing_weeks": tuple(sorted(planned - valid_ids)),
                "complete_support": complete,
                "status": "ok" if complete else "non_valutabile",
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    keys = ["group", "method"]
    grouped = result.groupby(keys, sort=False)["rmse"]
    result["block_primary_mean"] = grouped.transform("mean")
    result["block_primary_std"] = grouped.transform(
        lambda values: float(np.std(values.to_numpy(dtype=float), ddof=0))
    )
    result["block_count"] = grouped.transform("size").astype(int)
    result["complete_block_count"] = result.groupby(keys, sort=False)[
        "complete_support"
    ].transform("sum").astype(int)
    return result


def _losses(
    frame: pd.DataFrame,
    group: str,
    method: str,
    expected_weeks: int,
) -> pd.Series:
    source = frame[(frame["group"] == group) & (frame["method"] == method)].copy()
    source = source.sort_values("week")
    valid = (
        source["return_valid"].astype(bool).to_numpy()
        & np.isfinite(source["actual_return"].to_numpy(dtype=float))
        & np.isfinite(source["predicted_return"].to_numpy(dtype=float))
    )
    values = np.full(len(source), np.nan)
    values[valid] = np.abs(
        source.loc[valid, "predicted_return"].to_numpy(dtype=float)
        - source.loc[valid, "actual_return"].to_numpy(dtype=float)
    )
    return pd.Series(values, index=source["week"].to_numpy(dtype=int)).reindex(
        pd.RangeIndex(1, expected_weeks + 1)
    )


def _bootstrap_rmse(errors: np.ndarray) -> np.ndarray:
    values = np.asarray(errors, dtype=float)
    scale = np.max(np.abs(values), axis=1)
    result = np.zeros(len(values), dtype=float)
    nonzero = scale > 0
    result[nonzero] = scale[nonzero] * np.sqrt(
        np.mean((values[nonzero] / scale[nonzero, None]) ** 2, axis=1)
    )
    return result


def _paired_comparison(
    candidate_losses: pd.Series,
    reference_losses: pd.Series,
    *,
    comparison: str,
    role: str,
    candidate_group: str,
    candidate_method: str,
    reference_group: str,
    reference_method: str,
) -> dict[str, object]:
    candidate_valid = candidate_losses.notna().to_numpy()
    reference_valid = reference_losses.notna().to_numpy()
    common = candidate_valid & reference_valid
    weeks = candidate_losses.index.to_numpy(dtype=int)
    candidate = candidate_losses.to_numpy(dtype=float)[common]
    reference = reference_losses.to_numpy(dtype=float)[common]
    candidate_rmse = _stable_rmse(candidate)
    reference_rmse = _stable_rmse(reference)
    evaluable = bool(
        len(candidate)
        and np.isfinite(candidate_rmse)
        and np.isfinite(reference_rmse)
        and reference_rmse > 0
    )
    delta = candidate_rmse - reference_rmse if evaluable else np.nan
    relative = (
        (reference_rmse - candidate_rmse) / reference_rmse if evaluable else np.nan
    )
    ci_lower = ci_upper = np.nan
    if len(candidate):
        indices = circular_block_bootstrap_indices(
            len(candidate), rng=np.random.default_rng(BOOTSTRAP_SEED)
        )
        replicas = _bootstrap_rmse(candidate[indices]) - _bootstrap_rmse(reference[indices])
        ci_lower, ci_upper = np.quantile(replicas, [.025, .975])
    expected_weeks = len(weeks)
    expected_blocks = expected_weeks // 30
    outcomes = []
    for block_id in range(1, expected_blocks + 1):
        mask = common & (((weeks - 1) // 30 + 1) == block_id)
        if mask.sum() != 30:
            outcome = "incomplete"
        else:
            left = _stable_rmse(candidate_losses.to_numpy(dtype=float)[mask])
            right = _stable_rmse(reference_losses.to_numpy(dtype=float)[mask])
            outcome = (
                "tie"
                if np.isclose(left, right, rtol=1e-12, atol=1e-15)
                else "win" if left < right else "loss"
            )
        outcomes.append((block_id, outcome))
    candidate_array = candidate_losses.to_numpy(dtype=float)
    reference_array = reference_losses.to_numpy(dtype=float)
    ties = common & np.isclose(candidate_array, reference_array, rtol=1e-12, atol=1e-15)
    wins = common & ~ties & (candidate_array < reference_array)
    losses = common & ~ties & (candidate_array > reference_array)
    complete = bool(common.all())
    return {
        "comparison": comparison,
        "role": role,
        "candidate_group": candidate_group,
        "candidate_method": candidate_method,
        "reference_group": reference_group,
        "reference_method": reference_method,
        "primary_metric": "rmse",
        "expected_weeks": expected_weeks,
        "candidate_valid_weeks": int(candidate_valid.sum()),
        "reference_valid_weeks": int(reference_valid.sum()),
        "common_weeks": int(common.sum()),
        "common_week_ids": tuple(int(value) for value in weeks[common]),
        "missing_weeks": tuple(int(value) for value in weeks[~common]),
        "complete_support": complete,
        "candidate_rmse": candidate_rmse,
        "reference_rmse": reference_rmse,
        "delta": delta,
        "relative_improvement": relative,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "expected_blocks": expected_blocks,
        "block_outcomes": tuple(outcomes),
        "block_wins": sum(value == "win" for _, value in outcomes),
        "block_ties": sum(value == "tie" for _, value in outcomes),
        "block_losses": sum(value == "loss" for _, value in outcomes),
        "incomplete_blocks": sum(value == "incomplete" for _, value in outcomes),
        "weekly_wins": int(wins.sum()),
        "weekly_ties": int(ties.sum()),
        "weekly_losses": int(losses.sum()),
        "weekly_incomplete": int(expected_weeks - common.sum()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
        "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        "status": "ok" if complete and evaluable else "non_valutabile",
    }


def build_return_decomposition_comparisons(
    detail: pd.DataFrame,
    expected_weeks: int = 90,
) -> pd.DataFrame:
    """Build the frozen primary, baseline and descriptive comparisons."""

    expected_weeks = _expected_weeks(expected_weeks)
    frame = _validate_detail(detail, expected_weeks)
    cache: dict[tuple[str, str], pd.Series] = {}

    def series(group: str, method: str) -> pd.Series:
        key = (group, method)
        if key not in cache:
            cache[key] = _losses(frame, group, method, expected_weeks)
        return cache[key]

    specs = [
        (
            "primary_soft_vs_direct", "primary",
            "scattering_fourier_haar", "two_stage_soft",
            "scattering_fourier_haar", "ridge_direct",
        ),
        (
            "primary_soft_vs_zero", "baseline_gate",
            "scattering_fourier_haar", "two_stage_soft",
            "baseline_zero", "zero_return",
        ),
    ]
    specs.extend(
        (
            f"soft_vs_direct:{group}", "secondary", group, "two_stage_soft",
            group, "ridge_direct",
        )
        for group in _FEATURE_GROUPS if group != "scattering_fourier_haar"
    )
    specs.extend(
        (
            f"hard_vs_direct:{group}", "secondary", group, "two_stage_hard",
            group, "ridge_direct",
        )
        for group in _FEATURE_GROUPS
    )
    return pd.DataFrame([
        _paired_comparison(
            series(candidate_group, candidate_method),
            series(reference_group, reference_method),
            comparison=comparison,
            role=role,
            candidate_group=candidate_group,
            candidate_method=candidate_method,
            reference_group=reference_group,
            reference_method=reference_method,
        )
        for comparison, role, candidate_group, candidate_method, reference_group, reference_method in specs
    ])


def build_return_decomposition_evidence(
    comparisons: pd.DataFrame,
    blocks: pd.DataFrame,
    expected_weeks: int = 90,
) -> pd.DataFrame:
    """Apply the predeclared evidence gates to the single primary question."""

    expected_weeks = _expected_weeks(expected_weeks)
    primary_rows = comparisons[comparisons["comparison"] == "primary_soft_vs_direct"]
    baseline_rows = comparisons[comparisons["comparison"] == "primary_soft_vs_zero"]
    if len(primary_rows) != 1 or len(baseline_rows) != 1:
        raise ValueError("comparisons must contain one primary and one baseline gate row.")
    primary = primary_rows.iloc[0]
    baseline = baseline_rows.iloc[0]
    candidate_blocks = blocks[
        (blocks["group"] == "scattering_fourier_haar")
        & (blocks["method"] == "two_stage_soft")
    ]
    complete_support = bool(
        primary["complete_support"]
        and baseline["complete_support"]
        and primary["common_weeks"] == expected_weeks
        and baseline["common_weeks"] == expected_weeks
    )
    metric_evaluable = bool(primary["status"] == "ok" and baseline["status"] == "ok")
    relative = float(primary["relative_improvement"])
    relative_pass = bool(
        np.isfinite(relative)
        and (relative > .02 or np.isclose(relative, .02, rtol=1e-12, atol=1e-15))
    )
    ci_pass = bool(np.isfinite(primary["ci_upper"]) and primary["ci_upper"] < 0.)
    majority_pass = bool(primary["block_wins"] >= 2)
    baseline_pass = bool(np.isfinite(baseline["delta"]) and baseline["delta"] < 0.)
    protocol_pass = bool(
        expected_weeks == 90
        and primary["expected_blocks"] == 3
        and len(candidate_blocks) == 3
        and candidate_blocks["complete_support"].astype(bool).all()
    )
    robust = bool(
        complete_support
        and metric_evaluable
        and relative_pass
        and ci_pass
        and majority_pass
        and baseline_pass
        and protocol_pass
    )
    if not complete_support or not metric_evaluable or not protocol_pass:
        status = "non_valutabile"
    elif robust:
        status = "miglioramento_robusto"
    elif np.isfinite(relative) and relative > 0:
        status = "miglioramento_descrittivo_non_robusto"
    else:
        status = "nessun_miglioramento"
    return pd.DataFrame([{
        "comparison": primary["comparison"],
        "candidate_group": primary["candidate_group"],
        "candidate_method": primary["candidate_method"],
        "reference_group": primary["reference_group"],
        "reference_method": primary["reference_method"],
        "expected_weeks": expected_weeks,
        "relative_improvement": relative,
        "delta": primary["delta"],
        "ci_lower": primary["ci_lower"],
        "ci_upper": primary["ci_upper"],
        "block_wins": int(primary["block_wins"]),
        "weekly_wins": int(primary["weekly_wins"]),
        "weekly_losses": int(primary["weekly_losses"]),
        "baseline_delta": baseline["delta"],
        "complete_support_pass": complete_support,
        "metric_evaluable_pass": metric_evaluable,
        "relative_improvement_pass": relative_pass,
        "ci_pass": ci_pass,
        "majority_pass": majority_pass,
        "baseline_pass": baseline_pass,
        "ninety_week_protocol_pass": protocol_pass,
        "robust": robust,
        "status": status,
    }])

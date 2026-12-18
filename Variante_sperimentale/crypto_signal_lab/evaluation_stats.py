"""Paired, descriptive backtest statistics; no fitting or feature extraction.

Input is the existing wide weekly detail. Derived tables have one task per
row. Planned global weeks are 1..N; external blocks always contain 30 weeks.
Missing/invalid losses remain in support audits, never in a robust verdict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


BOOTSTRAP_SEED = 20261023
BOOTSTRAP_REPLICATIONS = 5000
BOOTSTRAP_BLOCK_WEEKS = 4
_DOMAINS = ("direzione", "volatilita")
_TASKS = ("classificazione", "regressione")
_PRIMARY_GROUPS = ("tradizionali", "trasformate", "combinate")
_WST_PRIMARY_GROUPS = (
    "tradizionali", "trasformate", "combinate",
    "scattering", "scattering_fourier_haar",
)
_LEGACY_GROUPS = ("combinate_legacy_256", "trasformate_legacy_256")
_WST_MODEL_COMPARISONS = (
    ("wst_vs_traditional", "scattering", "tradizionali"),
    (
        "wst_incremental_fourier_haar",
        "scattering_fourier_haar",
        "trasformate",
    ),
)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} deve essere un intero positivo.")
    return int(value)


def circular_block_bootstrap_indices(n_weeks: int, *, rng: np.random.Generator) -> np.ndarray:
    """Return 5,000 circular moving-block draws, truncated to n_weeks each."""

    n_weeks = _positive_integer(n_weeks, "n_weeks")
    n_blocks = (n_weeks + BOOTSTRAP_BLOCK_WEEKS - 1) // BOOTSTRAP_BLOCK_WEEKS
    starts = rng.integers(0, n_weeks, size=(BOOTSTRAP_REPLICATIONS, n_blocks))
    indices = (starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK_WEEKS)) % n_weeks
    return indices.reshape(BOOTSTRAP_REPLICATIONS, -1)[:, :n_weeks]


def _validate_detail(detail: pd.DataFrame) -> None:
    if detail.duplicated(["domain", "group", "week"]).any():
        raise ValueError("Settimane duplicate per dominio/gruppo.")
    weeks = pd.to_numeric(detail.week, errors="coerce").to_numpy(dtype=float)
    blocks = pd.to_numeric(detail.block_id, errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(weeks) & (weeks >= 1) & (weeks == np.floor(weeks))
            & (blocks == (weeks - 1) // 30 + 1)).all():
        raise ValueError("week e block_id devono identificare i blocchi pianificati di 30 settimane.")


def _baseline_groups(domain: str, task: str) -> tuple[str, ...]:
    if task == "classificazione":
        return ("baseline_prevalenza",)
    return ("baseline_media", "baseline_persistenza" if domain == "volatilita" else "baseline_zero")


def _losses(rows: pd.DataFrame, task: str) -> pd.Series:
    prefix = "classification" if task == "classificazione" else "regression"
    loss_column = "classification_loss" if task == "classificazione" else "regression_squared_error"
    losses = pd.to_numeric(rows[loss_column], errors="coerce").astype(float)
    valid = rows[f"{prefix}_valid"].fillna(False).astype(bool) & np.isfinite(losses) & (losses >= 0)
    return pd.Series(losses.where(valid).to_numpy(), index=rows.week, dtype=float)


def _metric(losses: np.ndarray, task: str, axis=None):
    # Scaling avoids overflow of the sum even when every individual loss is finite.
    losses = np.asarray(losses, dtype=float)
    if not losses.size:
        return np.nan
    scale = np.max(losses, axis=axis, keepdims=True)
    scaled = np.divide(losses, scale, out=np.zeros_like(losses), where=scale != 0)
    mean = np.mean(scaled, axis=axis)
    scale = np.squeeze(scale, axis=axis) if axis is not None else float(scale.reshape(-1)[0])
    return np.sqrt(scale) * np.sqrt(mean) if task == "regressione" else scale * mean


def _finite_mean(rows: pd.DataFrame, column: str) -> float:
    if column not in rows:
        return np.nan
    values = pd.to_numeric(rows[column], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def _finite_population_std(values: pd.Series) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    return float(np.std(array, ddof=0)) if len(array) else np.nan


def build_block_metrics(
    detail: pd.DataFrame,
    expected_blocks: int,
    *,
    primary_groups: tuple[str, ...] = _PRIMARY_GROUPS,
) -> pd.DataFrame:
    """Metrics on valid weekly losses, retaining every planned 30-week block."""

    expected_blocks = _positive_integer(expected_blocks, "expected_blocks")
    _validate_detail(detail)
    result = []
    for domain in _DOMAINS:
        domain_rows = detail[detail.domain == domain]
        for task in _TASKS:
            groups = sorted(set(primary_groups) | set(domain_rows.group))
            for group in groups:
                if group.startswith("baseline_") and group not in _baseline_groups(domain, task):
                    continue
                source = domain_rows[domain_rows.group == group].sort_values("week")
                losses = _losses(source, task)
                for block_id in range(1, expected_blocks + 1):
                    planned = pd.RangeIndex(30 * (block_id - 1) + 1, 30 * block_id + 1)
                    block = losses.reindex(planned)
                    valid = block.notna()
                    valid_rows = source[source.week.isin(block.index[valid])]
                    complete = bool(valid.all())
                    result.append({
                        "block_id": block_id, "domain": domain, "task": task, "group": group,
                        "primary_metric": "brier" if task == "classificazione" else "rmse",
                        "primary_value": float(_metric(block[valid].to_numpy(), task)),
                        "accuracy": _finite_mean(valid_rows, "classification_correct") if task == "classificazione" else np.nan,
                        "mae": _finite_mean(valid_rows, "regression_error") if task == "regressione" else np.nan,
                        "sign_accuracy": _finite_mean(valid_rows, "sign_correct") if task == "regressione" and domain == "direzione" else np.nan,
                        "valid_weeks": int(valid.sum()), "expected_weeks": 30,
                        "complete_support": complete,
                        "missing_weeks": tuple(int(week) for week in block.index[~valid]),
                        "status": "ok" if complete else "non_valutabile",
                    })
    frame = pd.DataFrame(result)
    if frame.empty:
        return frame
    keys = ["domain", "task", "group"]
    grouped = frame.groupby(keys, sort=False)["primary_value"]
    frame["block_primary_mean"] = grouped.transform("mean")
    frame["block_primary_std"] = grouped.transform(_finite_population_std)
    frame["block_count"] = grouped.transform("size").astype(int)
    frame["complete_block_count"] = frame.groupby(keys, sort=False)[
        "complete_support"
    ].transform("sum").astype(int)
    return frame


def _paired_row(domain: str, task: str, comparison: str, candidate: str, reference: str,
                candidate_losses: pd.Series, reference_losses: pd.Series,
                allowed: np.ndarray | None = None) -> dict:
    candidate_valid = candidate_losses.notna().to_numpy()
    reference_valid = reference_losses.notna().to_numpy()
    common = candidate_valid & reference_valid
    if allowed is not None:
        common &= allowed
    weeks = candidate_losses.index.to_numpy(dtype=int)
    expected_weeks = len(weeks)
    expected_blocks = (expected_weeks + 29) // 30
    candidate_values = candidate_losses.to_numpy()[common]
    reference_values = reference_losses.to_numpy()[common]
    candidate_metric = float(_metric(candidate_values, task))
    reference_metric = float(_metric(reference_values, task))
    delta = candidate_metric - reference_metric
    evaluable = bool(np.isfinite(candidate_metric) and np.isfinite(reference_metric) and reference_metric > 0)
    relative = (reference_metric - candidate_metric) / reference_metric if evaluable else np.nan
    ci_lower, ci_upper = np.nan, np.nan
    if common.any():
        indices = circular_block_bootstrap_indices(int(common.sum()), rng=np.random.default_rng(BOOTSTRAP_SEED))
        if task == "classificazione":
            replicas = np.mean((candidate_values - reference_values)[indices], axis=1)
        else:
            replicas = _metric(candidate_values[indices], task, axis=1) - _metric(reference_values[indices], task, axis=1)
        ci_lower, ci_upper = np.quantile(replicas, [.025, .975])
    outcomes = []
    for block_id in range(1, expected_blocks + 1):
        mask = common & ((weeks - 1) // 30 + 1 == block_id)
        if mask.sum() != 30:
            outcome = "incomplete"
        else:
            left = _metric(candidate_losses.to_numpy()[mask], task)
            right = _metric(reference_losses.to_numpy()[mask], task)
            outcome = "tie" if np.isclose(left, right, rtol=1e-12, atol=1e-15) else "win" if left < right else "loss"
        outcomes.append((block_id, outcome))
    candidate_array = candidate_losses.to_numpy(dtype=float)
    reference_array = reference_losses.to_numpy(dtype=float)
    weekly_tie_mask = common & np.isclose(
        candidate_array, reference_array, rtol=1e-12, atol=1e-15
    )
    weekly_win_mask = common & ~weekly_tie_mask & (candidate_array < reference_array)
    weekly_loss_mask = common & ~weekly_tie_mask & (candidate_array > reference_array)
    complete = bool(common.all())
    return {
        "domain": domain, "task": task, "comparison": comparison,
        "candidate": candidate, "reference": reference,
        "primary_metric": "brier" if task == "classificazione" else "rmse",
        "expected_weeks": expected_weeks, "candidate_valid_weeks": int(candidate_valid.sum()),
        "reference_valid_weeks": int(reference_valid.sum()), "common_weeks": int(common.sum()),
        "common_week_ids": tuple(int(week) for week in weeks[common]),
        "missing_weeks": tuple(int(week) for week in weeks[~common]),
        "candidate_missing_weeks": tuple(int(week) for week in weeks[~candidate_valid]),
        "reference_missing_weeks": tuple(int(week) for week in weeks[~reference_valid]),
        "complete_support": complete, "candidate_metric": candidate_metric,
        "reference_metric": reference_metric, "delta": delta, "relative_improvement": relative,
        "ci_lower": float(ci_lower), "ci_upper": float(ci_upper),
        "expected_blocks": expected_blocks, "block_outcomes": tuple(outcomes),
        "block_wins": sum(outcome == "win" for _, outcome in outcomes),
        "block_ties": sum(outcome == "tie" for _, outcome in outcomes),
        "block_losses": sum(outcome == "loss" for _, outcome in outcomes),
        "incomplete_blocks": sum(outcome == "incomplete" for _, outcome in outcomes),
        "weekly_wins": int(weekly_win_mask.sum()),
        "weekly_ties": int(weekly_tie_mask.sum()),
        "weekly_losses": int(weekly_loss_mask.sum()),
        "weekly_incomplete": int(expected_weeks - common.sum()),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
        "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        "status": "ok" if complete and evaluable else "non_valutabile",
    }


def build_paired_comparisons(primary_detail: pd.DataFrame, legacy_detail: pd.DataFrame,
                             expected_weeks: int) -> pd.DataFrame:
    """Four predeclared comparisons per task, on identical sorted paired weeks.

    The best baseline is selected on the intersection with *all* relevant
    baselines, never on an easier per-baseline subset or any legacy support.
    A gap still produces descriptive metrics/CI, but a non-evaluable status.
    """

    expected_weeks = _positive_integer(expected_weeks, "expected_weeks")
    # Diagnostic rows can never enter primary/baseline support selection.
    primary = primary_detail[~primary_detail.group.isin(_LEGACY_GROUPS)]
    if "feature_version" in primary:
        # Explicit legacy-mode runs retain unsuffixed group names for backward
        # compatibility. They are not multiscale candidates for this protocol.
        primary = primary[primary.group.eq("tradizionali")
                          | primary.group.str.startswith("baseline_")
                          | primary.feature_version.eq("multiscale")]
    legacy = legacy_detail[legacy_detail.group.isin(_LEGACY_GROUPS)]
    detail = pd.concat([primary, legacy], ignore_index=True)
    _validate_detail(detail)
    planned = pd.RangeIndex(1, expected_weeks + 1)
    result = []
    for domain in _DOMAINS:
        domain_rows = detail[detail.domain == domain]
        for task in _TASKS:
            baselines = _baseline_groups(domain, task)
            groups = (*_PRIMARY_GROUPS, *_LEGACY_GROUPS, *baselines)
            losses = {group: _losses(domain_rows[domain_rows.group == group], task).reindex(planned)
                      for group in groups}
            for family, candidate, reference in (
                ("incrementale", "combinate", "tradizionali"),
                ("vs_legacy", "combinate", "combinate_legacy_256"),
                ("trasformate_diagnostica", "trasformate", "trasformate_legacy_256"),
            ):
                result.append(_paired_row(domain, task, family, candidate, reference,
                                          losses[candidate], losses[reference]))
            common = np.logical_and.reduce([losses[group].notna().to_numpy() for group in ("combinate", *baselines)])
            # The declared order breaks exact selection ties reproducibly.
            values = {group: float(_metric(losses[group].to_numpy()[common], task)) for group in baselines}
            best = min(baselines, key=lambda group: values[group] if np.isfinite(values[group]) else np.inf)
            baseline = _paired_row(domain, task, "vs_baseline", "combinate", best,
                                   losses["combinate"], losses[best], allowed=common)
            baseline["baseline_candidates"] = baselines
            baseline["baseline_selection_common_weeks"] = int(common.sum())
            result.append(baseline)
    return pd.DataFrame(result)


def build_wst_paired_comparisons(
    detail: pd.DataFrame,
    expected_weeks: int,
) -> pd.DataFrame:
    """Confronti WST dichiarati a priori e relative baseline ingenue.

    Vengono prodotti soltanto due confronti fra modelli. Per ciascun candidato
    si aggiunge un confronto con la migliore baseline pertinente, scelta sul
    supporto comune al candidato e a tutte le baseline ammissibili.
    """

    expected_weeks = _positive_integer(expected_weeks, "expected_weeks")
    _validate_detail(detail)
    planned = pd.RangeIndex(1, expected_weeks + 1)
    result: list[dict] = []
    for domain in _DOMAINS:
        domain_rows = detail[detail.domain == domain]
        for task in _TASKS:
            baselines = _baseline_groups(domain, task)
            required_groups = {
                group
                for _, candidate, reference in _WST_MODEL_COMPARISONS
                for group in (candidate, reference)
            } | set(baselines)
            losses = {
                group: _losses(domain_rows[domain_rows.group == group], task).reindex(planned)
                for group in required_groups
            }
            for comparison, candidate, reference in _WST_MODEL_COMPARISONS:
                model_row = _paired_row(
                    domain,
                    task,
                    comparison,
                    candidate,
                    reference,
                    losses[candidate],
                    losses[reference],
                )
                model_row.update(
                    comparison_kind="model",
                    primary_comparison=comparison,
                )
                result.append(model_row)

                common = np.logical_and.reduce([
                    losses[group].notna().to_numpy()
                    for group in (candidate, *baselines)
                ])
                values = {
                    group: float(_metric(losses[group].to_numpy()[common], task))
                    for group in baselines
                }
                best = min(
                    baselines,
                    key=lambda group: (
                        values[group] if np.isfinite(values[group]) else np.inf,
                        baselines.index(group),
                    ),
                )
                baseline_row = _paired_row(
                    domain,
                    task,
                    f"{comparison}_vs_baseline",
                    candidate,
                    best,
                    losses[candidate],
                    losses[best],
                    allowed=common,
                )
                baseline_row.update(
                    comparison_kind="baseline",
                    primary_comparison=comparison,
                    baseline_candidates=baselines,
                    baseline_selection_common_weeks=int(common.sum()),
                )
                result.append(baseline_row)
    return pd.DataFrame(result)


def build_wst_evidence(
    paired_comparisons: pd.DataFrame,
    block_metrics: pd.DataFrame,
    expected_blocks: int,
) -> pd.DataFrame:
    """Applica le sette condizioni predefinite al protocollo WST da 90 settimane."""

    expected_blocks = _positive_integer(expected_blocks, "expected_blocks")
    rows: list[dict] = []
    for domain in _DOMAINS:
        for task in _TASKS:
            task_pairs = paired_comparisons[
                (paired_comparisons.domain == domain)
                & (paired_comparisons.task == task)
            ]
            task_blocks = block_metrics[
                (block_metrics.domain == domain) & (block_metrics.task == task)
            ]
            for comparison, candidate, reference in _WST_MODEL_COMPARISONS:
                primary_rows = task_pairs[task_pairs.comparison == comparison]
                baseline_id = f"{comparison}_vs_baseline"
                baseline_rows = task_pairs[task_pairs.comparison == baseline_id]
                if len(primary_rows) != 1 or len(baseline_rows) != 1:
                    raise ValueError(
                        f"Confronto WST mancante o duplicato: {domain}/{task}/{comparison}."
                    )
                primary = primary_rows.iloc[0]
                baseline = baseline_rows.iloc[0]
                needed = {candidate, reference, baseline.reference}
                selected_blocks = task_blocks[task_blocks.group.isin(needed)]
                expected_ids = set(range(1, expected_blocks + 1))
                complete_blocks = (
                    len(selected_blocks) == expected_blocks * len(needed)
                    and all(
                        set(selected_blocks.loc[
                            selected_blocks.group == group, "block_id"
                        ]) == expected_ids
                        for group in needed
                    )
                    and bool(selected_blocks.complete_support.all())
                )
                complete_support = bool(
                    primary.complete_support
                    and baseline.complete_support
                    and complete_blocks
                )
                metric_evaluable = bool(
                    np.isfinite(primary.relative_improvement)
                    and np.isfinite(primary.delta)
                    and np.isfinite(baseline.delta)
                )
                relative_pass = bool(
                    primary.relative_improvement >= .02
                    or np.isclose(
                        primary.relative_improvement,
                        .02,
                        rtol=0,
                        atol=8 * np.finfo(float).eps,
                    )
                )
                protocol_pass = bool(
                    expected_blocks == 3
                    and primary.expected_weeks == 90
                    and baseline.expected_weeks == 90
                )
                conditions = {
                    "complete_support_pass": complete_support,
                    "metric_evaluable_pass": metric_evaluable,
                    "relative_improvement_pass": relative_pass,
                    "ci_pass": bool(np.isfinite(primary.ci_upper) and primary.ci_upper < 0),
                    "majority_pass": bool(primary.block_wins > expected_blocks / 2),
                    "baseline_pass": bool(np.isfinite(baseline.delta) and baseline.delta < 0),
                    "ninety_week_protocol_pass": protocol_pass,
                }
                robust = all(conditions.values())
                if not complete_support or not metric_evaluable:
                    status = "non_valutabile"
                elif not protocol_pass:
                    status = "evidenza_limitata"
                elif robust:
                    status = "supporto_robusto"
                elif primary.delta < 0:
                    status = "miglioramento_descrittivo_non_robusto"
                else:
                    status = "nessun_miglioramento"
                rows.append({
                    "domain": domain,
                    "task": task,
                    "comparison": comparison,
                    "candidate": candidate,
                    "reference": reference,
                    "baseline_comparison": baseline_id,
                    "baseline_reference": baseline.reference,
                    "expected_blocks": expected_blocks,
                    "expected_weeks": int(primary.expected_weeks),
                    "relative_improvement": float(primary.relative_improvement),
                    "delta": float(primary.delta),
                    "ci_lower": float(primary.ci_lower),
                    "ci_upper": float(primary.ci_upper),
                    "block_wins": int(primary.block_wins),
                    "baseline_delta": float(baseline.delta),
                    "robust": robust,
                    "status": status,
                    **conditions,
                })
    return pd.DataFrame(rows)


def build_evidence(paired_comparisons: pd.DataFrame, block_metrics: pd.DataFrame,
                   expected_blocks: int) -> pd.DataFrame:
    """Independent task verdicts; all scientific gates are explicit booleans."""

    expected_blocks = _positive_integer(expected_blocks, "expected_blocks")
    result = []
    for domain in _DOMAINS:
        for task in _TASKS:
            pairs = paired_comparisons[(paired_comparisons.domain == domain) & (paired_comparisons.task == task)].set_index("comparison")
            blocks = block_metrics[(block_metrics.domain == domain) & (block_metrics.task == task)]
            baseline = pairs.loc["vs_baseline"]
            row = {"domain": domain, "task": task, "expected_blocks": expected_blocks,
                   "expected_weeks": expected_blocks * 30, "extended_protocol": expected_blocks >= 3,
                   "baseline_reference": baseline.reference}
            for verdict, family in (("valore_incrementale", "incrementale"),
                                    ("miglioramento_vs_legacy", "vs_legacy")):
                pair = pairs.loc[family]
                needed = {pair.candidate, pair.reference, baseline.reference}
                block_rows = blocks[blocks.group.isin(needed)]
                complete_blocks = (
                    len(block_rows) == expected_blocks * len(needed)
                    and all(set(block_rows.loc[block_rows.group == group, "block_id"]) == set(range(1, expected_blocks + 1)) for group in needed)
                    and bool(block_rows.complete_support.all())
                )
                complete = bool(pair.complete_support and baseline.complete_support and complete_blocks
                                and pair.expected_weeks == expected_blocks * 30
                                and baseline.expected_weeks == expected_blocks * 30)
                metric_evaluable = bool(np.isfinite(pair.relative_improvement) and np.isfinite(baseline.relative_improvement))
                conditions = {
                    "complete_support": complete,
                    "metric_evaluable": metric_evaluable,
                    # Subtracting two rounded metrics can put an exact 2%
                    # reduction a few machine epsilons below the boundary.
                    "relative_improvement_pass": bool(pair.relative_improvement >= .02 or np.isclose(
                        pair.relative_improvement, .02, rtol=0, atol=8 * np.finfo(float).eps)),
                    "ci_pass": bool(np.isfinite(pair.ci_upper) and pair.ci_upper < 0),
                    "majority_pass": bool(pair.block_wins > expected_blocks / 2),
                    "baseline_pass": bool(np.isfinite(baseline.delta) and baseline.delta < 0),
                    "extended_protocol_pass": row["extended_protocol"],
                }
                robust = all(conditions.values())
                if not complete or not metric_evaluable:
                    status = "non_valutabile"
                elif not row["extended_protocol"]:
                    status = "evidenza_limitata"
                elif robust:
                    status = "supporto_robusto"
                elif pair.delta < 0:
                    status = "miglioramento_descrittivo_non_robusto"
                else:
                    status = "nessun_miglioramento"
                row[verdict] = robust
                row[f"{verdict}_status"] = status
                row.update({f"{verdict}_{key}": value for key, value in conditions.items()})
            row["trasformate_migliorano_previsione"] = row["valore_incrementale"] and row["miglioramento_vs_legacy"]
            statuses = (row["valore_incrementale_status"], row["miglioramento_vs_legacy_status"])
            row["trasformate_migliorano_previsione_status"] = (
                "supporto_robusto" if row["trasformate_migliorano_previsione"] else
                "non_valutabile" if "non_valutabile" in statuses else
                "evidenza_limitata" if not row["extended_protocol"] else "supporto_robusto_non_confermato"
            )
            result.append(row)
    return pd.DataFrame(result)

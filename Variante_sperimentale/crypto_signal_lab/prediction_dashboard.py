"""View-model puro per il riepilogo delle previsioni sperimentali."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


GROUP_LABELS = {
    "tradizionali": "Caratteristiche tradizionali",
    "trasformate": "Fourier + Haar",
    "combinate": "Tradizionali + Fourier + Haar",
}


@dataclass(frozen=True)
class PredictionItem:
    key: str
    domain: str
    task: str
    label: str
    value: float | None
    unit: str
    group: str | None
    group_label: str
    model: str
    features: str
    primary_metric: str
    primary_score: float | None
    baseline_group: str | None
    baseline_score: float | None
    beats_baseline: bool | None
    status: str
    future_start_time: pd.Timestamp | None
    future_end_time: pd.Timestamp | None


@dataclass(frozen=True)
class PredictionDashboard:
    mode: Literal["automatico", "manuale"]
    requested_group: str | None
    items: tuple[PredictionItem, ...]

    def by_key(self) -> dict[str, PredictionItem]:
        return {item.key: item for item in self.items}


_TASKS = (
    ("volatility_classification", "volatilita", "classificazione", "Probabilità di alta volatilità", "probability", "probability", "brier", "logistic_regression"),
    ("volatility_regression", "volatilita", "regressione", "Volatilità prevista a 7 giorni", "predicted_volatility", "volatility", "rmse", "ridge_regression"),
    ("direction_classification", "direzione", "classificazione", "Probabilità di crescita", "probability", "probability", "brier", "logistic_regression"),
    ("direction_regression", "direzione", "regressione", "Variazione prevista a 7 giorni", "predicted_simple_return", "return", "rmse", "ridge_regression"),
)


def _finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _time(value) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value)


def _baseline(summary: pd.DataFrame, task: str, metric: str) -> tuple[str | None, float | None]:
    required = {"task", "metric", "group", "mean", "folds_valid"}
    if not required.issubset(summary.columns):
        return None, None
    rows = summary[
        summary["task"].eq(task)
        & summary["metric"].eq(metric)
        & summary["group"].astype(str).str.startswith("baseline_")
        & summary["folds_valid"].eq(3)
    ].copy()
    rows["mean"] = pd.to_numeric(rows["mean"], errors="coerce")
    rows = rows[np.isfinite(rows["mean"])]
    if rows.empty:
        return None, None
    row = rows.sort_values(["mean", "group"], kind="stable").iloc[0]
    return str(row["group"]), float(row["mean"])


def _candidate_score(
    summary: pd.DataFrame,
    task: str,
    metric: str,
    model: str,
    group: str,
) -> float | None:
    required = {"task", "metric", "model", "group", "mean", "folds_valid"}
    if not required.issubset(summary.columns):
        return None
    rows = summary[
        summary["task"].eq(task)
        & summary["metric"].eq(metric)
        & summary["model"].eq(model)
        & summary["group"].eq(group)
        & summary["folds_valid"].eq(3)
    ]
    if len(rows) != 1:
        return None
    return _finite_float(rows.iloc[0]["mean"])


def build_prediction_dashboard(
    volatility_current: pd.DataFrame,
    volatility_summary: pd.DataFrame,
    direction_current: pd.DataFrame,
    direction_summary: pd.DataFrame,
    requested_group: str | None = None,
) -> PredictionDashboard:
    """Costruisce le quattro stime senza eseguire nuovi fit."""
    if requested_group is not None and requested_group not in GROUP_LABELS:
        raise ValueError(f"Gruppo di previsione sconosciuto: {requested_group}")

    tables = {
        "volatilita": (volatility_current, volatility_summary),
        "direzione": (direction_current, direction_summary),
    }
    items: list[PredictionItem] = []
    for key, domain, task, label, value_column, unit, metric, model in _TASKS:
        current, summary = tables[domain]
        suffix = "classification" if task == "classificazione" else "regression"
        selected_column = f"selected_{suffix}"
        if requested_group is None:
            selected = (
                current[current[selected_column].eq(True)]
                if selected_column in current.columns
                else current.iloc[:0]
            )
        else:
            selected = (
                current[current["group"].eq(requested_group)]
                if "group" in current.columns
                else current.iloc[:0]
            )
        baseline_group, baseline_score = _baseline(summary, task, metric)
        if len(selected) != 1:
            missing_group = requested_group if requested_group is not None else None
            missing_label = GROUP_LABELS.get(missing_group, "Non valutabile")
            items.append(PredictionItem(
                key, domain, task, label, None, unit, missing_group, missing_label, model,
                missing_label, metric, None, baseline_group, baseline_score, None,
                "not_evaluable_selection", None, None,
            ))
            continue

        row = selected.iloc[0]
        group = str(row["group"])
        value = _finite_float(row.get(value_column))
        score = (
            _finite_float(row.get(f"selected_{suffix}_score"))
            if requested_group is None
            else _candidate_score(summary, task, metric, model, group)
        )
        task_status = row.get(f"{suffix}_status")
        comparison_status = (
            row.get(f"comparison_{suffix}_status")
            if requested_group is None
            else "ok" if score is not None and baseline_score is not None else "not_evaluable_walk_forward"
        )
        status = (
            "ok"
            if task_status == "ok" and comparison_status == "ok" and value is not None
            else str(comparison_status if comparison_status != "ok" else task_status or "not_evaluable")
        )
        if status != "ok":
            value = None
        beats = None if score is None or baseline_score is None else score < baseline_score
        features = GROUP_LABELS.get(group, "Non valutabile")
        items.append(PredictionItem(
            key, domain, task, label, value, unit, group, features, model, features,
            metric, score, baseline_group, baseline_score, beats, status,
            _time(row.get("future_start_time")), _time(row.get("future_end_time")),
        ))

    mode = "automatico" if requested_group is None else "manuale"
    return PredictionDashboard(mode, requested_group, tuple(items))


__all__ = [
    "GROUP_LABELS",
    "PredictionDashboard",
    "PredictionItem",
    "build_prediction_dashboard",
]

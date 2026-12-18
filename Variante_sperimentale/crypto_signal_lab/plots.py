"""Grafici Matplotlib prodotti dal notebook."""

from __future__ import annotations

from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .prediction_dashboard import PredictionDashboard
from .transforms import haar_approximation, haar_energy_by_level


COLORS = {"Fourier": "#2563eb", "Haar": "#ea580c", "reale": "#111827"}


def plot_prediction_dashboard(dashboard: PredictionDashboard) -> plt.Figure:
    """Probabilità ed endpoint a sette giorni, senza inventare una traiettoria."""
    items = dashboard.by_key()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    probability_panels = (
        (axes[0], items["volatility_classification"], "Volatilità a 7 giorni", "Alta", "Bassa", "#f59e0b"),
        (axes[1], items["direction_classification"], "Direzione a 7 giorni", "Crescita", "Decrescita", "#14b8a6"),
    )
    for axis, item, title, positive, negative, color in probability_panels:
        axis.set_title(title)
        axis.set_xlim(0, 1)
        axis.set_yticks([])
        if item.status == "ok" and item.value is not None and 0 <= item.value <= 1:
            probability = float(item.value)
            axis.barh([0], [probability], color=color, height=.42, label=positive)
            axis.barh([0], [1 - probability], left=[probability], color="#cbd5e1", height=.42, label=negative)
            axis.text(probability / 2, 0, f"{positive}\n{probability:.1%}", ha="center", va="center", fontsize=9)
            axis.text(probability + (1 - probability) / 2, 0, f"{negative}\n{1 - probability:.1%}", ha="center", va="center", fontsize=9)
        else:
            axis.text(.5, 0, "Non valutabile", ha="center", va="center")
        axis.grid(alpha=.18, axis="x")

    volatility = items["volatility_regression"]
    volatility_text = (
        f"Volatilità stimata: {volatility.value:.6g}"
        if volatility.status == "ok" and volatility.value is not None
        else "Volatilità numerica: non valutabile"
    )
    axes[0].set_xlabel(volatility_text)

    return_item = items["direction_regression"]
    axes[2].set_title("Rendimento previsto a 7 giorni")
    axes[2].set_yticks([])
    axes[2].axvline(0, color="#475569", linewidth=.9)
    if return_item.status == "ok" and return_item.value is not None:
        percent = 100 * float(return_item.value)
        limit = max(1.0, abs(percent) * 1.35)
        axes[2].set_xlim(-limit, limit)
        axes[2].barh([0], [percent], color="#22c55e" if percent >= 0 else "#ef4444", height=.42)
        axes[2].text(percent, 0, f" {percent:+.2f}% " if percent >= 0 else f" {percent:+.2f}% ",
                     ha="left" if percent >= 0 else "right", va="center", fontweight="bold")
    else:
        axes[2].set_xlim(-1, 1)
        axes[2].text(0, 0, "Non valutabile", ha="center", va="center")
    axes[2].set_xlabel("Variazione percentuale stimata; zero = nessuna variazione")
    axes[2].grid(alpha=.18, axis="x")
    return _finish(fig)


def _finish(fig: plt.Figure) -> plt.Figure:
    fig.tight_layout()
    return fig


def plot_overview(frame: pd.DataFrame) -> plt.Figure:
    """Prezzo, volume, log-prezzo e log-rendimento."""

    time = frame["open_time"]
    close = frame["close"].to_numpy(dtype=float)
    log_price = np.log(close)
    log_return = np.r_[np.nan, np.diff(log_price)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    axes[0, 0].plot(time, close, color="#111827", linewidth=1)
    axes[0, 0].set_title("Prezzo di chiusura reale")
    axes[0, 0].set_ylabel("Prezzo (quote asset)")
    axes[0, 1].plot(time, frame["volume"], color="#059669", linewidth=0.8)
    axes[0, 1].set_title("Volume (base asset)")
    axes[1, 0].plot(time, log_price, color="#7c3aed", linewidth=1)
    axes[1, 0].set_title("Log-prezzo")
    axes[1, 1].plot(time, log_return, color="#dc2626", linewidth=0.7)
    axes[1, 1].axhline(0, color="black", linewidth=0.5)
    axes[1, 1].set_title("Log-rendimento")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    return _finish(fig)


def plot_prepared_signal(times: Sequence[object], signal: Sequence[float]) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(14, 4))
    axis.plot(times, signal, color="#374151", linewidth=0.9)
    axis.axhline(0, color="black", linewidth=0.6)
    axis.set_title("Segnale analizzato: log-prezzo detrendizzato e standardizzato")
    axis.set_ylabel("Ampiezza standardizzata")
    axis.grid(alpha=0.2)
    return _finish(fig)


def plot_spectrum(spectrum: pd.DataFrame, peaks: pd.DataFrame) -> plt.Figure:
    valid = spectrum[
        np.isfinite(spectrum["periodo_giorni"])
        & (spectrum["periodo_giorni"] > 0)
        & (spectrum["cicli_nella_finestra"] >= 3)
    ]
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(valid["periodo_giorni"], valid["potenza"], color=COLORS["Fourier"], linewidth=0.9)
    if not peaks.empty:
        axis.scatter(peaks["periodo_giorni"], peaks["potenza"], color="#dc2626", zorder=3)
        for _, peak in peaks.head(3).iterrows():
            axis.annotate(
                f"{peak['periodo_giorni']:.1f} g",
                (peak["periodo_giorni"], peak["potenza"]),
                xytext=(5, 7),
                textcoords="offset points",
                fontsize=8,
                color="#991b1b",
            )
    axis.set_xscale("log")
    axis.set_xlabel("Periodo (giorni, scala logaritmica)")
    axis.set_ylabel("Potenza")
    axis.set_title("Spettro di Fourier: regione con almeno 3 cicli (finestra di Hann)")
    axis.grid(alpha=0.2, which="both")
    return _finish(fig)


def plot_peak_stability(stability: pd.DataFrame) -> plt.Figure:
    """Heatmap della varianza spiegata dai periodi candidati per finestra."""

    if stability.empty:
        fig, axis = plt.subplots(figsize=(9, 4))
        axis.text(
            0.5,
            0.5,
            "Stabilità non valutabile:\nnessun periodo completa almeno due cicli nelle sottofinestre.",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_axis_off()
        return _finish(fig)
    matrix = stability.pivot(
        index="periodo_giorni",
        columns="finestra",
        values="varianza_spiegata_percentuale",
    ).sort_index(ascending=False)
    fig, axis = plt.subplots(figsize=(9, max(4, 0.65 * len(matrix))))
    image = axis.imshow(matrix.to_numpy(), aspect="auto", cmap="Blues", vmin=0)
    axis.set_xticks(np.arange(len(matrix.columns)), matrix.columns)
    axis.set_yticks(
        np.arange(len(matrix.index)), [f"{period:.2f} g" for period in matrix.index]
    )
    axis.set_xlabel("Finestra temporale")
    axis.set_ylabel("Periodo candidato")
    axis.set_title("Stabilità descrittiva: varianza spiegata dalla singola armonica")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            if pd.notna(value):
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center")
    fig.colorbar(image, ax=axis, label="Varianza spiegata (%)")
    return _finish(fig)


def plot_harmonic_components(
    times: Sequence[object], components: dict[int, np.ndarray], periods_days: dict[int, float]
) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(14, 5))
    for index, component in components.items():
        axis.plot(times, component, linewidth=1, label=f"bin {index}: {periods_days[index]:.2f} giorni")
    axis.set_title("Contributi delle componenti Fourier dominanti")
    axis.set_ylabel("Ampiezza standardizzata")
    axis.grid(alpha=0.2)
    if components:
        axis.legend()
    return _finish(fig)


def plot_compression(table: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    budget_column = (
        "budget_effettivo_percentuale"
        if "budget_effettivo_percentuale" in table
        else "budget_percentuale"
    )
    for name, group in table.groupby("trasformata"):
        group = group.sort_values(budget_column)
        axes[0].plot(
            group[budget_column], group["nrmse"], marker="o", label=name, color=COLORS[name]
        )
        axes[1].plot(
            group[budget_column],
            group["energia_conservata_percentuale"],
            marker="o",
            label=name,
            color=COLORS[name],
        )
    axes[0].set_title("Errore di ricostruzione")
    axes[0].set_xlabel("Coefficienti effettivamente mantenuti (%)")
    axes[0].set_ylabel("NRMSE")
    axes[1].set_title("Energia conservata")
    axes[1].set_xlabel("Coefficienti effettivamente mantenuti (%)")
    axes[1].set_ylabel("Energia (%)")
    axes[1].set_ylim(0, 101)
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    return _finish(fig)


def plot_reconstructions(
    times: Sequence[object],
    original: Sequence[float],
    reconstructions: dict[tuple[str, float], np.ndarray],
    budget: float = 0.10,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, sharey=True)
    for axis, name in zip(axes, ["Fourier", "Haar"]):
        axis.plot(times, original, color="#9ca3af", linewidth=0.8, label="Originale")
        axis.plot(
            times,
            reconstructions[(name, budget)],
            color=COLORS[name],
            linewidth=1,
            label=f"{name}, budget {100 * budget:g}%",
        )
        axis.set_title(f"Ricostruzione {name}")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("Tempo")
    return _finish(fig)


def plot_haar_multiscale(
    times: Sequence[object], signal: Sequence[float], coefficients: Sequence[float]
) -> tuple[plt.Figure, plt.Figure]:
    """Approssimazioni fine, intermedia e dominante ed energia per scala."""

    max_level = int(np.log2(len(coefficients)))
    energy = haar_energy_by_level(coefficients)
    details = energy[energy["componente"] == "dettaglio"].sort_values("livello")
    dominant_level = int(
        details.loc[details["energia"].idxmax(), "livello"]
    )
    candidates = [1, max(2, max_level // 2), dominant_level]
    levels: list[int] = []
    for candidate in candidates:
        candidate = min(max(candidate, 1), max_level)
        if candidate not in levels:
            levels.append(candidate)
    fig_approx, axes = plt.subplots(len(levels) + 1, 1, figsize=(14, 2.4 * (len(levels) + 1)), sharex=True)
    axes[0].plot(times, signal, color="#6b7280", linewidth=0.8)
    axes[0].set_title("Segnale originale")
    for axis, level in zip(axes[1:], levels):
        axis.plot(times, haar_approximation(coefficients, level), color=COLORS["Haar"], linewidth=0.9)
        axis.set_title(f"Approssimazione Haar A{level} (scala {2**level} campioni)")
    for axis in axes:
        axis.grid(alpha=0.2)
    _finish(fig_approx)

    fig_energy, axis = plt.subplots(figsize=(10, 4.5))
    axis.bar(details["livello"].astype(str), details["energia_percentuale"], color=COLORS["Haar"])
    axis.set_xlabel("Livello Haar (1 = scala più fine)")
    axis.set_ylabel("Energia (%)")
    axis.set_title("Distribuzione dell'energia dei dettagli per scala")
    axis.grid(alpha=0.2, axis="y")
    _finish(fig_energy)
    return fig_approx, fig_energy


def plot_forecast(
    history: pd.DataFrame, result_predictions: pd.DataFrame, validation_end: int
) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(14, 6))
    context_start = max(0, validation_end - len(result_predictions))
    context = history.iloc[context_start:validation_end]
    axis.plot(context["open_time"], context["close"], color="#9ca3af", linewidth=1, label="Storia osservata")
    axis.plot(result_predictions["timestamp"], result_predictions["reale"], color="#111827", linewidth=1.4, label="Valori reali nel test")
    axis.plot(result_predictions["timestamp"], result_predictions["fourier"], color=COLORS["Fourier"], linewidth=1.1, label="Fourier armonico")
    axis.plot(result_predictions["timestamp"], result_predictions["persistenza"], color="#059669", linestyle="--", label="Persistenza")
    axis.plot(result_predictions["timestamp"], result_predictions["trend_log_lineare"], color="#7c3aed", linestyle=":", label="Trend log-lineare")
    axis.axvline(result_predictions["timestamp"].iloc[0], color="#dc2626", linestyle="--", label="Inizio test")
    axis.set_title("Backtest: il tratto a destra non è usato per costruire il modello")
    axis.set_ylabel("Prezzo (quote asset)")
    axis.grid(alpha=0.2)
    axis.legend(ncol=2)
    return _finish(fig)


def plot_walk_forward(
    fold_metrics: pd.DataFrame, aggregate_metrics: pd.DataFrame
) -> plt.Figure:
    """RMSE per fold e media con deviazione standard."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = {
        "Fourier armonico": "#2563eb",
        "Persistenza": "#059669",
        "Trend log-lineare": "#7c3aed",
    }
    for model, group in fold_metrics.groupby("modello", sort=False):
        group = group.sort_values("fold")
        axes[0].plot(
            group["fold"], group["rmse"], marker="o", label=model, color=palette[model]
        )
    axes[0].set_xticks(sorted(fold_metrics["fold"].unique()))
    axes[0].set_xlabel("Fold temporale")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("Prestazione nei tre periodi di test")
    axes[0].legend()

    aggregate = aggregate_metrics.sort_values("rmse_media")
    axes[1].bar(
        aggregate["modello"],
        aggregate["rmse_media"],
        yerr=aggregate["rmse_std"].fillna(0),
        color=[palette[name] for name in aggregate["modello"]],
        capsize=5,
    )
    axes[1].set_ylabel("RMSE medio ± deviazione standard")
    axes[1].set_title("Robustezza media walk-forward")
    axes[1].tick_params(axis="x", rotation=20)
    for axis in axes:
        axis.grid(alpha=0.2, axis="y")
    return _finish(fig)


_VOLATILITY_METRICS = (
    ("classificazione", "balanced_accuracy", "Accuratezza bilanciata", False),
    ("classificazione", "precision", "Precisione", False),
    ("classificazione", "recall", "Richiamo", False),
    ("classificazione", "f1", "F1", False),
    ("classificazione", "roc_auc", "ROC AUC", False),
    ("classificazione", "brier", "Brier", True),
    ("regressione", "mae", "MAE", True),
    ("regressione", "rmse", "RMSE", True),
    ("regressione", "r2", "R²", False),
)


def _volatility_identity(group: str, model: str) -> tuple[str, str]:
    groups = {
        "tradizionali": ("Tradizionali", "#7c3aed"),
        "trasformate": ("Trasformate (Fourier / Haar)", COLORS["Fourier"]),
        "combinate": ("Combinate", COLORS["Haar"]),
        "baseline_prevalenza": ("Baseline prevalenza", "#059669"),
        "baseline_media": ("Baseline media", "#059669"),
        "baseline_persistenza": ("Baseline persistenza", "#6b7280"),
        "baseline_zero": ("Baseline rendimento zero", "#6b7280"),
    }
    models = {
        "logistic_regression": "Regressione logistica",
        "ridge_regression": "Regressione Ridge",
        "constant_probability": "Probabilità costante",
        "mean_volatility": "Volatilità media",
        "persistence": "Persistenza",
        "zero_return": "Rendimento zero",
        "mean_return": "Rendimento medio",
    }
    label, color = groups.get(group, (group, "#374151"))
    return f"{label}\n{models.get(model, model)}", color


def _volatility_message(axis: plt.Axes, message: str) -> None:
    axis.text(.5, .5, message, ha="center", va="center", transform=axis.transAxes, fontsize=8)


def _volatility_metric_axes(walk_forward: bool = False) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    for axis, (task, _, label, lower) in zip(axes.flat, _VOLATILITY_METRICS):
        direction = "più basso è meglio" if lower else "più alto è meglio"
        summary = "walk-forward: media ± deviazione standard" if walk_forward else "test fuori campione"
        axis.set_title(f"{label} — {task}\n{summary} ({direction})", fontsize=10)
        axis.set_xlabel("Gruppo / modello")
        axis.set_ylabel(label)
        axis.grid(alpha=.2, axis="y")
    return fig, axes


def _volatility_metric_bars(axis: plt.Axes, table: pd.DataFrame, column: str, label: str,
                            deviation: bool = False) -> None:
    if table.empty:
        _volatility_message(axis, f"{label} non valutabile: nessun risultato disponibile.")
        return
    identities = [_volatility_identity(row.group, row.model) for row in table.itertuples()]
    positions = np.arange(len(table))
    values = table[column].to_numpy(dtype=float)
    valid = np.isfinite(values)
    axis.bar(positions[valid], values[valid], color=[identities[i][1] for i in positions[valid]])
    axis.set_xticks(positions, [item[0] for item in identities], rotation=25, ha="right", fontsize=8)
    for i in positions[~valid]:
        status = f" ({table.iloc[i]['stato']})" if "stato" in table else ""
        axis.text(i, .5, f"{label} non valutabile{status}", transform=axis.get_xaxis_transform(),
                  ha="center", va="center", rotation=90, fontsize=8)
    if deviation:
        std = table["std"].to_numpy(dtype=float)
        known_std = valid & np.isfinite(std) & (std >= 0)
        if known_std.any():
            axis.errorbar(positions[known_std], values[known_std], yerr=std[known_std],
                          fmt="none", ecolor=COLORS["reale"], capsize=5)
        for i in positions[valid & ~known_std]:
            axis.text(i, .5, "deviazione standard non valutabile", transform=axis.get_xaxis_transform(),
                      ha="center", va="center", rotation=90, fontsize=8)


def plot_volatility_metric_comparison(
    classification_metrics: pd.DataFrame, regression_metrics: pd.DataFrame,
) -> plt.Figure:
    """Metriche holdout separate; NaN non rappresentati come punteggi nulli."""
    fig, axes = _volatility_metric_axes()
    for axis, (task, metric, label, lower) in zip(axes.flat, _VOLATILITY_METRICS):
        table = classification_metrics if task == "classificazione" else regression_metrics
        _volatility_metric_bars(axis, table, metric, label)
        if lower:
            # Preserve the autoscaled maximum before fixing the nonnegative floor.
            axis.set_ylim(bottom=0)
    return _finish(fig)


def plot_volatility_predictions(predictions: pd.DataFrame) -> plt.Figure:
    """Serie allineate al tempo delle caratteristiche, solo regressioni valide."""
    fig, axis = plt.subplots(figsize=(14, 6))
    axis.set_title("Volatilità reale e prevista fuori campione")
    axis.set_xlabel("Tempo di osservazione delle caratteristiche")
    axis.set_ylabel("Volatilità a 7 giorni (log-rendimenti)")
    axis.grid(alpha=.2)
    valid = predictions
    if not predictions.empty:
        valid = predictions[
            predictions["model"].isin(("ridge_regression", "mean_volatility", "persistence"))
            & predictions["stato"].eq("ok") & predictions["feature_time"].notna()
            & np.isfinite(predictions["realized_volatility"])
            & np.isfinite(predictions["predicted_volatility"])
        ].sort_values("feature_time", kind="stable")
    if valid.empty:
        _volatility_message(axis, "Volatilità non valutabile: nessuna previsione di regressione valida.")
        return _finish(fig)
    actual = valid.drop_duplicates("feature_time")
    axis.plot(actual["feature_time"], actual["realized_volatility"], color=COLORS["reale"],
              linewidth=1.4, label="Volatilità reale")
    for (group, model), table in valid.groupby(["group", "model"], sort=False):
        label, color = _volatility_identity(group, model)
        axis.plot(table["feature_time"], table["predicted_volatility"], color=color,
                  linewidth=1., linestyle="--" if group.startswith("baseline_") else "-",
                  label=f"Volatilità prevista: {label.replace(chr(10), ' / ')}")
    axis.legend(ncol=2, fontsize=8)
    return _finish(fig)


def plot_probability_calibration(
    calibration: pd.DataFrame, event_label: str = "volatilità alta",
) -> plt.Figure:
    """Bin occupati e diagonale ideale; segnala fit assenti e test monoclasse."""
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.plot([0, 1], [0, 1], linestyle="--", color=COLORS["reale"], label="Calibrazione ideale")
    axis.set(xlim=(0, 1), ylim=(0, 1), title=f"Calibrazione della probabilità di {event_label}",
             xlabel=f"Probabilità media prevista di {event_label}",
             ylabel=f"Frequenza osservata di {event_label}")
    axis.grid(alpha=.2)
    messages = []
    if calibration.empty:
        messages.append("Calibrazione non valutabile: nessun risultato disponibile.")
    else:
        for (group, model), table in calibration.groupby(["group", "model"], sort=False):
            label, color = _volatility_identity(group, model)
            valid = table[(table["count"] > 0) & table["stato"].isin(("ok", "single_class_test"))
                          & np.isfinite(table["mean_probability"]) & np.isfinite(table["observed_frequency"])]
            valid = valid.sort_values("mean_probability", kind="stable")
            identity = label.replace("\n", " / ")
            statuses = ", ".join(table.loc[table["stato"] != "empty_bin", "stato"].unique())
            if valid.empty:
                messages.append(f"{identity}: calibrazione non valutabile ({statuses or 'nessun bin occupato'}).")
            else:
                axis.plot(valid["mean_probability"], valid["observed_frequency"], marker="o",
                          linewidth=1., label=identity, color=color)
                if valid["stato"].eq("single_class_test").any():
                    messages.append(f"{identity}: test con una sola classe (single_class_test).")
    if messages:
        axis.text(.02, .98, "\n".join(messages), va="top", transform=axis.transAxes, fontsize=8,
                  bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"}, wrap=True)
    axis.legend(loc="lower right", fontsize=8)
    return _finish(fig)


def plot_volatility_walk_forward(walk_forward_summary: pd.DataFrame) -> plt.Figure:
    """Media e deviazione campionaria delle metriche, senza imputare NaN."""
    fig, axes = _volatility_metric_axes(walk_forward=True)
    for axis, (task, metric, label, lower) in zip(axes.flat, _VOLATILITY_METRICS):
        table = walk_forward_summary
        if not table.empty:
            table = table[table["task"].eq(task) & table["metric"].eq(metric)]
        _volatility_metric_bars(axis, table, "mean", label, deviation=True)
        if lower:
            # Error bars must contribute to the autoscaled maximum as well.
            axis.set_ylim(bottom=0)
    return _finish(fig)


def plot_direction_predictions(predictions: pd.DataFrame) -> plt.Figure:
    """Log-rendimenti firmati allineati e ordinati, senza tagliare le perdite."""
    fig, axis = plt.subplots(figsize=(14, 6))
    axis.set(title="Log-rendimento reale e previsto fuori campione",
             xlabel="Tempo di osservazione delle caratteristiche (UTC)",
             ylabel="Log-rendimento a 7 giorni (firmato)")
    axis.axhline(0, color="#9ca3af", linewidth=.8, label="Rendimento zero")
    axis.grid(alpha=.2)
    valid = predictions
    if not predictions.empty:
        valid = predictions[
            predictions["model"].isin(("ridge_regression", "zero_return", "mean_return"))
            & predictions["feature_time"].notna()
            & np.isfinite(predictions["predicted_log_return"])
        ].sort_values("feature_time", kind="stable")
    if valid.empty:
        _volatility_message(axis, "Direzione non valutabile: nessuna previsione di regressione valida.")
    else:
        actual = valid[np.isfinite(valid["target_log_return"])].drop_duplicates("feature_time")
        axis.plot(actual["feature_time"], actual["target_log_return"], color=COLORS["reale"],
                  linewidth=1.4, label="Log-rendimento reale")
        for (group, model), table in valid.groupby(["group", "model"], sort=False):
            label, color = _volatility_identity(group, model)
            axis.plot(table["feature_time"], table["predicted_log_return"], color=color,
                      linestyle="--" if group.startswith("baseline_") else "-",
                      label=f"Log-rendimento previsto: {label.replace(chr(10), ' / ')}")
    axis.legend(ncol=2, fontsize=8)
    return _finish(fig)


def plot_direction_walk_forward(walk_forward_summary: pd.DataFrame) -> plt.Figure:
    """Brier e RMSE medi ± deviazione standard; missing non imputati a zero."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for axis, task, metric, label in zip(axes, ("classificazione", "regressione"),
                                       ("brier", "rmse"), ("Brier", "RMSE")):
        table = walk_forward_summary
        if not table.empty:
            table = table[table["task"].eq(task) & table["metric"].eq(metric)]
        _volatility_metric_bars(axis, table, "mean", label, deviation=True)
        axis.set(title=f"{label} walk-forward: media ± deviazione standard\n(più basso è meglio)",
                 xlabel="Gruppo / modello", ylabel=label)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.2, axis="y")
    return _finish(fig)


def plot_rolling_evaluation(summary: pd.DataFrame) -> plt.Figure:
    """Confronta i tre gruppi sul supporto comune delle settimane congelate.

    I valori mancanti o calcolati su un supporto incompleto sono annotati, non
    trasformati artificialmente in zeri. Le baseline restano nella tabella di
    riepilogo ma il grafico mette a confronto soltanto i tre gruppi di feature.
    """

    panels = (
        ("volatilita", "classificazione", "Brier", "Volatilità"),
        ("volatilita", "regressione", "RMSE", "Volatilità"),
        ("direzione", "classificazione", "Brier", "Direzione"),
        ("direzione", "regressione", "RMSE", "Direzione"),
    )
    labels = {
        "tradizionali": "Tradizionali",
        "trasformate": "Fourier / Haar",
        "combinate": "Combinate",
    }
    colors = {
        "tradizionali": "#7c3aed",
        "trasformate": COLORS["Fourier"],
        "combinate": COLORS["Haar"],
    }
    feature_groups = tuple(labels)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    global_expected_values = (
        pd.to_numeric(
            summary.get("expected_weeks", pd.Series(dtype=float)), errors="coerce"
        )
        .dropna()
        .astype(int)
    )
    global_expected = (
        int(global_expected_values.max()) if len(global_expected_values) else 0
    )

    for axis, (domain, task, metric, title) in zip(axes.flat, panels):
        table = summary.copy(deep=True)
        if not table.empty:
            table = table[
                table["domain"].eq(domain)
                & table["task"].eq(task)
                & table["group"].isin(feature_groups)
            ].copy()
            table["group"] = pd.Categorical(
                table["group"], categories=feature_groups, ordered=True
            )
            table = table.sort_values("group", kind="stable")

        expected_values = (
            pd.to_numeric(table.get("expected_weeks", pd.Series(dtype=float)), errors="coerce")
            .dropna()
            .astype(int)
        )
        expected = (
            int(expected_values.max()) if len(expected_values) else global_expected
        )
        common_values = (
            pd.to_numeric(table.get("common_weeks", pd.Series(dtype=float)), errors="coerce")
            .dropna()
            .astype(int)
        )
        common = int(common_values.min()) if len(common_values) else 0
        positions = np.arange(len(feature_groups))
        by_group = {row.group: row for row in table.itertuples(index=False)}

        for position, group in zip(positions, feature_groups):
            row = by_group.get(group)
            value = float(getattr(row, "primary_value", np.nan)) if row is not None else np.nan
            valid_weeks = int(getattr(row, "valid_weeks", 0)) if row is not None else 0
            row_common = int(getattr(row, "common_weeks", 0)) if row is not None else 0
            row_expected = int(getattr(row, "expected_weeks", expected)) if row is not None else expected
            status = getattr(row, "stato", "non_disponibile") if row is not None else "non_disponibile"
            complete = (
                row is not None
                and np.isfinite(value)
                and status == "ok"
                and row_expected > 0
                and valid_weeks == row_expected
                and row_common == row_expected
            )
            if complete:
                axis.bar(position, value, color=colors[group], width=.7)
            else:
                axis.text(
                    position,
                    .5,
                    f"{labels[group]}: {valid_weeks}/{row_expected or expected}\nnon valutabile",
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=8,
                )

        axis.set_xticks(positions, [labels[group] for group in feature_groups], rotation=18, ha="right")
        axis.set_title(f"{title} — {metric} (più basso è meglio)")
        axis.set_ylabel(metric)
        axis.set_xlabel(f"Settimane comuni: {common}/{expected}" if expected else "Settimane comuni: n.d.")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.2, axis="y")

    return _finish(fig)

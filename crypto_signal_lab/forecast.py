"""Backtest cronologico di regressione armonica, senza previsioni future."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .analysis import dominant_fourier_frequencies


@dataclass(frozen=True)
class HarmonicModel:
    frequencies: np.ndarray
    coefficients: np.ndarray
    time_scale: float
    requested_harmonics: int

    def predict_log(self, time: Sequence[float]) -> np.ndarray:
        return _design_matrix(np.asarray(time, dtype=float), self.frequencies, self.time_scale) @ self.coefficients


@dataclass(frozen=True)
class ForecastResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    validation: pd.DataFrame
    selected_harmonics: int
    effective_harmonics: int
    selected_frequencies: np.ndarray
    train_end: int
    validation_end: int
    test_start_time: object

    @property
    def selected_periods_samples(self) -> np.ndarray:
        return np.divide(
            1.0,
            self.selected_frequencies,
            out=np.full_like(self.selected_frequencies, np.inf),
            where=self.selected_frequencies > 0,
        )


@dataclass(frozen=True)
class WalkForwardResult:
    """Risultati di tre fold temporali consecutivi con training crescente."""

    fold_metrics: pd.DataFrame
    aggregate_metrics: pd.DataFrame
    selections: pd.DataFrame
    predictions: pd.DataFrame
    folds: int
    test_size: int


def chronological_split(length: int) -> tuple[int, int]:
    """Restituisce fine training (70%) e fine validazione (85%)."""

    if length < 128:
        raise ValueError("Il backtest richiede almeno 128 osservazioni continue.")
    train_end = int(np.floor(0.70 * length))
    validation_end = train_end + int(np.floor(0.15 * length))
    if min(train_end, validation_end - train_end, length - validation_end) < 16:
        raise ValueError("Le tre partizioni temporali sono troppo piccole.")
    return train_end, validation_end


def _design_matrix(time: np.ndarray, frequencies: np.ndarray, scale: float) -> np.ndarray:
    columns = [np.ones(len(time)), time / scale]
    for frequency in frequencies:
        phase = 2 * np.pi * frequency * time
        columns.extend([np.sin(phase), np.cos(phase)])
    return np.column_stack(columns)


def _dominant_frequencies(log_prices: np.ndarray, count: int) -> np.ndarray:
    time = np.arange(len(log_prices), dtype=float)
    scale = max(float(len(log_prices) - 1), 1.0)
    trend_design = np.column_stack([np.ones(len(time)), time / scale])
    trend_coefficients = np.linalg.lstsq(trend_design, log_prices, rcond=None)[0]
    residual = log_prices - trend_design @ trend_coefficients
    return dominant_fourier_frequencies(residual, count=count, min_cycles=3.0)


def _readonly_copy(values: np.ndarray) -> np.ndarray:
    copied = np.asarray(values, dtype=float).copy()
    copied.setflags(write=False)
    return copied


def fit_harmonic_model(log_prices: Sequence[float], harmonic_count: int) -> HarmonicModel:
    values = np.asarray(log_prices, dtype=float)
    if values.ndim != 1 or len(values) < 16 or not np.isfinite(values).all():
        raise ValueError("Serie logaritmica non valida per la regressione armonica.")
    if harmonic_count < 0:
        raise ValueError("Il numero di armoniche non può essere negativo.")
    frequencies = _dominant_frequencies(values, int(harmonic_count))
    time = np.arange(len(values), dtype=float)
    scale = max(float(len(values) - 1), 1.0)
    design = _design_matrix(time, frequencies, scale)
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return HarmonicModel(
        frequencies=frequencies,
        coefficients=coefficients,
        time_scale=scale,
        requested_harmonics=int(harmonic_count),
    )


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("Valori reali e previsti devono avere la stessa forma 1D.")
    error = actual - predicted
    denominator = np.abs(actual) + np.abs(predicted)
    smape_terms = np.divide(
        2 * np.abs(error), denominator, out=np.zeros_like(error), where=denominator > 0
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "smape_percentuale": float(100 * np.mean(smape_terms)),
    }


def _prices_from_log(log_values: np.ndarray) -> np.ndarray:
    if not np.isfinite(log_values).all():
        raise ValueError("La previsione logaritmica contiene valori non finiti.")
    prices = np.exp(log_values)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("La regressione ha prodotto prezzi non validi.")
    return prices


def run_backtest(
    close: Sequence[float],
    times: Sequence[object],
    harmonic_grid: Sequence[int] = (0, 1, 2, 3, 5, 8, 13, 21),
) -> ForecastResult:
    """Seleziona K sulla validazione e valuta una sola volta sul test finale."""

    close = np.asarray(close, dtype=float)
    times = np.asarray(times)
    if close.ndim != 1 or len(close) != len(times):
        raise ValueError("Prezzi e timestamp devono avere la stessa lunghezza.")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Il backtest richiede prezzi positivi e finiti.")
    train_end, validation_end = chronological_split(len(close))
    log_close = np.log(close)
    validation_rows: list[dict[str, float | int]] = []

    for requested in harmonic_grid:
        model = fit_harmonic_model(log_close[:train_end], int(requested))
        time_validation = np.arange(train_end, validation_end, dtype=float)
        predicted = _prices_from_log(model.predict_log(time_validation))
        metrics = regression_metrics(close[train_end:validation_end], predicted)
        validation_rows.append(
            {
                "armoniche_richieste": int(requested),
                "armoniche_effettive": len(model.frequencies),
                **metrics,
            }
        )
    validation = pd.DataFrame(validation_rows).sort_values(
        ["rmse", "armoniche_richieste"], kind="stable"
    )
    selected = int(validation.iloc[0]["armoniche_richieste"])

    final_model = fit_harmonic_model(log_close[:validation_end], selected)
    test_time = np.arange(validation_end, len(close), dtype=float)
    fourier_prediction = _prices_from_log(final_model.predict_log(test_time))
    trend_model = fit_harmonic_model(log_close[:validation_end], 0)
    trend_prediction = _prices_from_log(trend_model.predict_log(test_time))
    persistence_prediction = np.full(len(test_time), close[validation_end - 1])
    actual = close[validation_end:]

    predictions = pd.DataFrame(
        {
            "timestamp": times[validation_end:],
            "reale": actual,
            "fourier": fourier_prediction,
            "persistenza": persistence_prediction,
            "trend_log_lineare": trend_prediction,
        }
    )
    metric_rows = []
    for name, predicted in [
        ("Fourier armonico", fourier_prediction),
        ("Persistenza", persistence_prediction),
        ("Trend log-lineare", trend_prediction),
    ]:
        metric_rows.append({"modello": name, **regression_metrics(actual, predicted)})
    metrics = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)
    return ForecastResult(
        predictions=predictions,
        metrics=metrics,
        validation=validation.reset_index(drop=True),
        selected_harmonics=selected,
        effective_harmonics=len(final_model.frequencies),
        selected_frequencies=_readonly_copy(final_model.frequencies),
        train_end=train_end,
        validation_end=validation_end,
        test_start_time=times[validation_end],
    )


def run_walk_forward(
    close: Sequence[float],
    times: Sequence[object],
    harmonic_grid: Sequence[int] = (0, 1, 2, 3, 5, 8, 13, 21),
    folds: int = 3,
    test_fraction: float = 0.10,
) -> WalkForwardResult:
    """Esegue fold non sovrapposti sull'ultimo 30% con storia crescente.

    Prima di ciascun test, la storia disponibile viene divisa secondo il
    rapporto 70:15 (14/17 training, 3/17 validazione). Dopo la scelta di K il
    modello viene rifatto su tutta la storia precedente al test.
    """

    close = np.asarray(close, dtype=float)
    times = np.asarray(times)
    if close.ndim != 1 or len(close) != len(times):
        raise ValueError("Prezzi e timestamp devono avere la stessa lunghezza 1D.")
    if len(close) < 256:
        raise ValueError("Il walk-forward richiede almeno 256 osservazioni continue.")
    if folds != 3:
        raise ValueError("Questa analisi usa esattamente tre fold.")
    if not 0 < test_fraction <= 0.20:
        raise ValueError("test_fraction deve appartenere a (0, 0.20].")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Il walk-forward richiede prezzi positivi e finiti.")

    test_size = max(16, int(np.floor(test_fraction * len(close))))
    first_test_start = len(close) - folds * test_size
    if first_test_start <= 0:
        raise ValueError("La serie è troppo corta per costruire i tre fold.")
    log_close = np.log(close)
    metric_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for fold_index in range(folds):
        fold_number = fold_index + 1
        test_start = first_test_start + fold_index * test_size
        test_end = test_start + test_size
        history_end = test_start
        train_end = int(np.floor((14 / 17) * history_end))
        validation_count = history_end - train_end
        if train_end < 64 or validation_count < 16:
            raise ValueError("Training o validazione insufficienti in un fold.")

        validation_candidates: list[dict[str, float | int]] = []
        validation_time = np.arange(train_end, history_end, dtype=float)
        for requested in harmonic_grid:
            candidate = fit_harmonic_model(log_close[:train_end], int(requested))
            predicted_validation = _prices_from_log(
                candidate.predict_log(validation_time)
            )
            metrics = regression_metrics(
                close[train_end:history_end], predicted_validation
            )
            validation_candidates.append(
                {
                    "armoniche_richieste": int(requested),
                    "armoniche_effettive": len(candidate.frequencies),
                    **metrics,
                }
            )
        validation_table = pd.DataFrame(validation_candidates).sort_values(
            ["rmse", "armoniche_richieste"], kind="stable"
        )
        selected = int(validation_table.iloc[0]["armoniche_richieste"])

        final_model = fit_harmonic_model(log_close[:history_end], selected)
        trend_model = fit_harmonic_model(log_close[:history_end], 0)
        test_time = np.arange(test_start, test_end, dtype=float)
        fourier_prediction = _prices_from_log(final_model.predict_log(test_time))
        trend_prediction = _prices_from_log(trend_model.predict_log(test_time))
        persistence_prediction = np.full(test_size, close[history_end - 1])
        actual = close[test_start:test_end]

        predictions = pd.DataFrame(
            {
                "fold": fold_number,
                "timestamp": times[test_start:test_end],
                "reale": actual,
                "fourier": fourier_prediction,
                "persistenza": persistence_prediction,
                "trend_log_lineare": trend_prediction,
            }
        )
        prediction_frames.append(predictions)
        for model_name, predicted in [
            ("Fourier armonico", fourier_prediction),
            ("Persistenza", persistence_prediction),
            ("Trend log-lineare", trend_prediction),
        ]:
            metric_rows.append(
                {
                    "fold": fold_number,
                    "modello": model_name,
                    "inizio_test": times[test_start],
                    "fine_test": times[test_end - 1],
                    **regression_metrics(actual, predicted),
                }
            )
        selection_rows.append(
            {
                "fold": fold_number,
                "inizio_training": times[0],
                "fine_training": times[train_end - 1],
                "inizio_validazione": times[train_end],
                "fine_validazione": times[history_end - 1],
                "inizio_test": times[test_start],
                "fine_test": times[test_end - 1],
                "campioni_training": train_end,
                "campioni_validazione": validation_count,
                "campioni_test": test_size,
                "armoniche_selezionate": selected,
                "armoniche_effettive": len(final_model.frequencies),
                "frequenze_selezionate": tuple(
                    float(value) for value in final_model.frequencies
                ),
                "periodi_selezionati_campioni": tuple(
                    float(1 / value) for value in final_model.frequencies if value > 0
                ),
                "rmse_validazione": float(validation_table.iloc[0]["rmse"]),
            }
        )

    fold_metrics = pd.DataFrame(metric_rows)
    minimum_by_fold = fold_metrics.groupby("fold")["rmse"].transform("min")
    fold_metrics["migliore_o_pari"] = np.isclose(
        fold_metrics["rmse"], minimum_by_fold, rtol=1e-10, atol=1e-10
    )
    aggregate = (
        fold_metrics.groupby("modello", sort=False)
        .agg(
            mae_media=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_media=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            smape_media=("smape_percentuale", "mean"),
            smape_std=("smape_percentuale", "std"),
            fold_vinti_o_pareggiati=("migliore_o_pari", "sum"),
        )
        .reset_index()
        .sort_values("rmse_media")
        .reset_index(drop=True)
    )
    return WalkForwardResult(
        fold_metrics=fold_metrics,
        aggregate_metrics=aggregate,
        selections=pd.DataFrame(selection_rows),
        predictions=pd.concat(prediction_frames, ignore_index=True),
        folds=folds,
        test_size=test_size,
    )


def summarize_forecast(result: ForecastResult) -> str:
    """Formula una conclusione esclusivamente dalle metriche del test."""

    by_model = result.metrics.set_index("modello")
    fourier_rmse = float(by_model.loc["Fourier armonico", "rmse"])
    baseline = by_model.drop(index="Fourier armonico")["rmse"].sort_values()
    best_name = str(baseline.index[0])
    best_rmse = float(baseline.iloc[0])
    relation = "migliora" if fourier_rmse < best_rmse else "non migliora"
    difference = 100 * (fourier_rmse - best_rmse) / best_rmse if best_rmse else float("inf")
    return (
        f"La validazione ha scelto {result.selected_harmonics} armoniche "
        f"({result.effective_harmonics} effettivamente disponibili). Sul test storico, "
        f"il modello Fourier {relation} il migliore baseline ({best_name}): "
        f"RMSE Fourier={fourier_rmse:.6g}, RMSE baseline={best_rmse:.6g}, "
        f"differenza relativa={difference:+.2f}%. Nessun campione del test è stato usato "
        "per scegliere le armoniche."
    )


def summarize_walk_forward(result: WalkForwardResult) -> str:
    """Riassume stabilità delle selezioni e confronto medio con i baseline."""

    aggregate = result.aggregate_metrics.set_index("modello")
    fourier_rmse = float(aggregate.loc["Fourier armonico", "rmse_media"])
    baseline = aggregate.drop(index="Fourier armonico")["rmse_media"].sort_values()
    best_name = str(baseline.index[0])
    best_rmse = float(baseline.iloc[0])
    relation = "migliora" if fourier_rmse < best_rmse else "non migliora"
    difference = 100 * (fourier_rmse - best_rmse) / best_rmse if best_rmse else float("inf")
    selections = result.selections["armoniche_selezionate"].astype(int).tolist()
    return (
        f"Nei {result.folds} fold sono state selezionate {selections} armoniche. "
        f"In media Fourier {relation} il migliore baseline ({best_name}): "
        f"RMSE medio Fourier={fourier_rmse:.6g}, baseline={best_rmse:.6g}, "
        f"differenza relativa={difference:+.2f}%. Ogni fold usa soltanto dati "
        "precedenti al proprio intervallo di test."
    )

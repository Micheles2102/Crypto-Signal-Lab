"""Preparazione del segnale, spettro e interpretazioni calcolate."""

from __future__ import annotations

from dataclasses import dataclass
from math import log2
from typing import Sequence

import numpy as np
import pandas as pd

from .data import INTERVAL_MS, MarketDataError
from .transforms import dyadic_length, is_power_of_two


@dataclass(frozen=True)
class PreparedSignal:
    frame: pd.DataFrame
    log_price: np.ndarray
    linear_trend: np.ndarray
    detrended: np.ndarray
    standardized: np.ndarray
    trend_slope: float
    trend_intercept: float
    detrended_mean: float
    detrended_std: float


def prepare_transform_signal(frame: pd.DataFrame, min_points: int = 128) -> PreparedSignal:
    """Ritaglia l'ultimo blocco 2^n, poi detrendizza e standardizza il log-prezzo."""

    if len(frame) < min_points:
        raise MarketDataError(f"Servono almeno {min_points} campioni per l'analisi.")
    size = dyadic_length(len(frame))
    if size < min_points:
        raise MarketDataError("Il blocco diadico disponibile è troppo corto.")
    block = frame.iloc[-size:].copy().reset_index(drop=True)
    prices = block["close"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise MarketDataError("Il log-prezzo richiede prezzi positivi e finiti.")
    log_price = np.log(prices)
    time = np.arange(size, dtype=float)
    design = np.column_stack([np.ones(size), time])
    intercept, slope = np.linalg.lstsq(design, log_price, rcond=None)[0]
    trend = intercept + slope * time
    detrended = log_price - trend
    mean = float(np.mean(detrended))
    standard_deviation = float(np.std(detrended))
    if standard_deviation <= np.finfo(float).eps:
        raise MarketDataError("Il segnale detrendizzato ha varianza nulla.")
    standardized = (detrended - mean) / standard_deviation
    return PreparedSignal(
        frame=block,
        log_price=log_price,
        linear_trend=trend,
        detrended=detrended,
        standardized=standardized,
        trend_slope=float(slope),
        trend_intercept=float(intercept),
        detrended_mean=mean,
        detrended_std=standard_deviation,
    )


def sampling_summary(interval: str) -> dict[str, float | str]:
    """Parametri di campionamento, senza assumere ricostruibilità del mercato continuo."""

    if interval not in INTERVAL_MS:
        raise ValueError("Intervallo non supportato.")
    hours = INTERVAL_MS[interval] / 3_600_000
    return {
        "intervallo": interval,
        "passo_ore": hours,
        "frequenza_nyquist_cicli_ora": 1 / (2 * hours),
        "frequenza_nyquist_cicli_giorno": 24 / (2 * hours),
        "periodo_minimo_osservabile_ore": 2 * hours,
        "nota": (
            "Le candele sono campioni discreti aggregati: Nyquist descrive il limite "
            "del campionamento scelto, non garantisce che il prezzo continuo sia ricostruibile."
        ),
    }


def _windowed_fourier_arrays(
    signal: Sequence[float], min_cycles: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Restituisce frequenze, potenza Hann, cicli e maschera dei picchi ammessi."""

    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) < 8 or not np.isfinite(values).all():
        raise ValueError("Il segnale deve essere monodimensionale, finito e non banale.")
    if min_cycles <= 0:
        raise ValueError("Il numero minimo di cicli deve essere positivo.")
    coefficients = np.fft.rfft(values * np.hanning(len(values)), norm="ortho")
    frequencies = np.fft.rfftfreq(len(values), d=1.0)
    power = np.abs(coefficients) ** 2
    cycles = frequencies * len(values)
    eligible = (frequencies > 0) & (cycles >= min_cycles)
    local_peak = np.zeros(len(power), dtype=bool)
    if len(power) >= 3:
        local_peak[1:-1] = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
        local_peak[-1] = power[-1] > power[-2]
    selected = eligible & local_peak
    if not selected.any():
        selected = eligible
    return frequencies, power, cycles, selected


def dominant_fourier_frequencies(
    signal: Sequence[float], count: int, min_cycles: float = 3.0
) -> np.ndarray:
    """Frequenze dei picchi Hann più potenti ammessi dalla regola dei cicli."""

    if count < 0:
        raise ValueError("Il numero di frequenze non può essere negativo.")
    frequencies, power, _, selected = _windowed_fourier_arrays(signal, min_cycles)
    indices = np.flatnonzero(selected)
    ranked = indices[np.argsort(power[indices])[::-1]] if len(indices) else indices
    return frequencies[ranked[: int(count)]]


def fourier_spectrum(
    signal: Sequence[float], interval: str, min_cycles: int = 3, top_n: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spettro Hann e picchi con almeno ``min_cycles`` nella finestra.

    ``potenza_relativa_percentuale`` normalizza i bin dello spettro reale
    monolaterale affinché la loro somma sia 100. È una convenzione descrittiva
    del segnale finestrato, non l'energia delle componenti del segnale originale.
    """

    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) < 8:
        raise ValueError("Il segnale deve essere monodimensionale e non banale.")
    if interval not in INTERVAL_MS:
        raise ValueError("Intervallo non supportato.")
    frequencies, power, cycles, selected = _windowed_fourier_arrays(values, min_cycles)
    bins = np.arange(len(frequencies))
    period_samples = np.full_like(frequencies, np.inf, dtype=float)
    np.divide(1.0, frequencies, out=period_samples, where=frequencies > 0)
    hours_per_sample = INTERVAL_MS[interval] / 3_600_000
    spectrum = pd.DataFrame(
        {
            "bin": bins,
            "frequenza_cicli_per_campione": frequencies,
            "periodo_campioni": period_samples,
            "periodo_ore": period_samples * hours_per_sample,
            "periodo_giorni": period_samples * hours_per_sample / 24,
            "potenza": power,
            "potenza_relativa_percentuale": (
                100 * power / float(np.sum(power)) if np.sum(power) else 0.0
            ),
            "risoluzione_frequenza_cicli_per_campione": 1 / len(values),
            "cicli_nella_finestra": cycles,
        }
    )
    peaks = (
        spectrum.loc[selected]
        .sort_values("potenza", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return spectrum, peaks


def fourier_peak_stability(
    log_price: Sequence[float],
    times: Sequence[object],
    candidate_periods: Sequence[float],
    interval: str,
    min_cycles: float = 2.0,
) -> pd.DataFrame:
    """Misura la presenza di periodi già candidati in tre finestre sovrapposte.

    Ogni finestra copre metà del segnale e la sovrapposizione è del 50%. Il
    log-prezzo viene detrendizzato e standardizzato localmente; per ciascun
    periodo si stima una regressione seno-coseno. La varianza spiegata è un
    controllo descrittivo di stabilità, non un test di significatività.
    """

    values = np.asarray(log_price, dtype=float)
    times = np.asarray(times)
    if values.ndim != 1 or len(values) != len(times):
        raise ValueError("Log-prezzo e timestamp devono avere la stessa lunghezza 1D.")
    if len(values) < 256 or not is_power_of_two(len(values)):
        raise ValueError("La stabilità Fourier richiede almeno 256 campioni e N=2^n.")
    if not np.isfinite(values).all():
        raise ValueError("Il log-prezzo contiene valori non finiti.")
    if interval not in INTERVAL_MS:
        raise ValueError("Intervallo non supportato.")
    periods = np.asarray(candidate_periods, dtype=float)
    periods = periods[np.isfinite(periods) & (periods > 0)]
    periods = np.unique(periods)
    if not len(periods):
        raise ValueError("Fornire almeno un periodo candidato positivo.")

    window_size = len(values) // 2
    step = window_size // 2
    starts = (0, step, 2 * step)
    hours_per_sample = INTERVAL_MS[interval] / 3_600_000
    rows: list[dict[str, object]] = []

    for window_number, start in enumerate(starts, 1):
        stop = start + window_size
        local_log_price = values[start:stop]
        local_time = np.arange(window_size, dtype=float)
        trend_design = np.column_stack([np.ones(window_size), local_time])
        trend_coefficients = np.linalg.lstsq(
            trend_design, local_log_price, rcond=None
        )[0]
        detrended = local_log_price - trend_design @ trend_coefficients
        standard_deviation = float(np.std(detrended))
        if standard_deviation <= np.finfo(float).eps:
            raise ValueError("Una finestra ha varianza nulla dopo il detrending.")
        standardized = (detrended - np.mean(detrended)) / standard_deviation
        total_energy = float(np.sum(standardized**2))

        for period in periods:
            cycles = window_size / period
            if cycles < min_cycles:
                continue
            phase = 2 * np.pi * local_time / period
            harmonic_design = np.column_stack([np.sin(phase), np.cos(phase)])
            coefficients = np.linalg.lstsq(
                harmonic_design, standardized, rcond=None
            )[0]
            fitted = harmonic_design @ coefficients
            residual = standardized - fitted
            explained = 100 * max(
                0.0, 1.0 - float(np.sum(residual**2)) / total_energy
            )
            rows.append(
                {
                    "finestra": f"F{window_number}",
                    "inizio": times[start],
                    "fine": times[stop - 1],
                    "campioni": window_size,
                    "periodo_campioni": float(period),
                    "periodo_ore": float(period * hours_per_sample),
                    "periodo_giorni": float(period * hours_per_sample / 24),
                    "cicli_nella_finestra": float(cycles),
                    "ampiezza": float(np.hypot(coefficients[0], coefficients[1])),
                    "varianza_spiegata_percentuale": float(explained),
                }
            )

    columns = [
        "finestra",
        "inizio",
        "fine",
        "campioni",
        "periodo_campioni",
        "periodo_ore",
        "periodo_giorni",
        "cicli_nella_finestra",
        "ampiezza",
        "varianza_spiegata_percentuale",
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize_comparison(table: pd.DataFrame, reference_budget: float = 10.0) -> str:
    """Conclusione italiana derivata dalle metriche, mai fissata in anticipo."""

    needed = {"trasformata", "budget_percentuale", "nrmse"}
    if not needed.issubset(table.columns):
        raise ValueError("Tabella di confronto incompleta.")
    rows = table[np.isclose(table["budget_percentuale"], reference_budget)]
    if len(rows) != 2:
        raise ValueError("Budget di riferimento non disponibile per entrambe le trasformate.")
    winner = rows.sort_values("nrmse").iloc[0]
    loser = rows.sort_values("nrmse").iloc[1]
    non_lossless = table[table["budget_percentuale"] < 100]
    averages = non_lossless.groupby("trasformata")["nrmse"].mean().sort_values()
    return (
        f"Al budget del {reference_budget:g}% {winner['trasformata']} ricostruisce meglio "
        f"(NRMSE={winner['nrmse']:.4f} contro {loser['nrmse']:.4f}). "
        f"Sulla media dei budget compressi prevale {averages.index[0]} "
        f"(NRMSE medio={averages.iloc[0]:.4f}). Questo giudizio riguarda la ricostruzione: "
        "Fourier descrive strutture globali, mentre Haar localizza variazioni nel tempo."
    )

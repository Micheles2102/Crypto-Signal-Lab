"""Trasformate ortonormali e confronto a parità di coefficienti."""

from __future__ import annotations

from math import ceil, log2, sqrt
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def dyadic_length(length: int) -> int:
    """Massima potenza di due non superiore a ``length``."""

    if length < 1:
        raise ValueError("La lunghezza deve essere positiva.")
    return 1 << int(log2(length))


def haar_forward(signal: Sequence[float]) -> np.ndarray:
    """Trasformata di Haar ortonormale O(N), senza librerie wavelet."""

    result = np.asarray(signal, dtype=float).copy()
    if result.ndim != 1 or not is_power_of_two(len(result)):
        raise ValueError("Haar richiede un vettore monodimensionale lungo 2^n.")
    length = len(result)
    work = np.empty_like(result)
    root_two = sqrt(2.0)
    while length > 1:
        half = length // 2
        even = result[:length:2]
        odd = result[1:length:2]
        work[:half] = (even + odd) / root_two
        work[half:length] = (even - odd) / root_two
        result[:length] = work[:length]
        length = half
    return result


def haar_inverse(coefficients: Sequence[float]) -> np.ndarray:
    """Inversa esatta della convenzione usata da :func:`haar_forward`."""

    result = np.asarray(coefficients, dtype=float).copy()
    if result.ndim != 1 or not is_power_of_two(len(result)):
        raise ValueError("Haar inversa richiede un vettore lungo 2^n.")
    length = 1
    work = np.empty_like(result)
    root_two = sqrt(2.0)
    while length < len(result):
        approximation = result[:length].copy()
        detail = result[length : 2 * length].copy()
        work[: 2 * length : 2] = (approximation + detail) / root_two
        work[1 : 2 * length : 2] = (approximation - detail) / root_two
        result[: 2 * length] = work[: 2 * length]
        length *= 2
    return result


def haar_matrix(size: int) -> np.ndarray:
    """Costruisce H_N mostrando che ``haar_forward(x) == H_N @ x``."""

    if not is_power_of_two(size):
        raise ValueError("La matrice Haar esiste qui soltanto per N=2^n.")
    identity = np.eye(size)
    return np.column_stack([haar_forward(identity[:, column]) for column in range(size)])


def haar_level_slices(size: int) -> dict[int, slice]:
    """Slice dei dettagli: livello 1=fine, log2(N)=più grossolano."""

    if not is_power_of_two(size):
        raise ValueError("La lunghezza deve essere 2^n.")
    levels = int(log2(size))
    return {
        level: slice(size // (2**level), size // (2 ** (level - 1)))
        for level in range(1, levels + 1)
    }


def haar_approximation(coefficients: Sequence[float], level: int) -> np.ndarray:
    """Ricostruzione A_level ottenuta azzerando i dettagli fino a quel livello."""

    coefficients = np.asarray(coefficients, dtype=float)
    slices = haar_level_slices(len(coefficients))
    if level < 1 or level > len(slices):
        raise ValueError("Livello Haar fuori intervallo.")
    retained = coefficients.copy()
    for current_level in range(1, level + 1):
        retained[slices[current_level]] = 0.0
    return haar_inverse(retained)


def haar_energy_by_level(coefficients: Sequence[float]) -> pd.DataFrame:
    """Energia di approssimazione e dettagli, normalizzata sul totale."""

    coefficients = np.asarray(coefficients, dtype=float)
    total = float(np.sum(coefficients**2))
    rows = [
        {
            "componente": "approssimazione",
            "livello": int(log2(len(coefficients))),
            "scala_campioni": len(coefficients),
            "coefficienti": 1,
            "energia": float(coefficients[0] ** 2),
        }
    ]
    for level, section in haar_level_slices(len(coefficients)).items():
        values = coefficients[section]
        rows.append(
            {
                "componente": "dettaglio",
                "livello": level,
                "scala_campioni": 2**level,
                "coefficienti": len(values),
                "energia": float(np.sum(values**2)),
            }
        )
    table = pd.DataFrame(rows)
    table["energia_percentuale"] = 100 * table["energia"] / total if total else 0.0
    return table


def haar_detail_regions(
    coefficients: Sequence[float], times: Sequence[object], top_n: int = 10
) -> pd.DataFrame:
    """Associa i dettagli Haar più intensi ai loro intervalli temporali reali."""

    coefficients = np.asarray(coefficients, dtype=float)
    times = np.asarray(times)
    if len(times) != len(coefficients):
        raise ValueError("Timestamp e coefficienti devono avere la stessa lunghezza.")
    rows: list[dict[str, object]] = []
    for level, section in haar_level_slices(len(coefficients)).items():
        scale = 2**level
        for local_index, coefficient in enumerate(coefficients[section]):
            start = local_index * scale
            stop = min(start + scale, len(times))
            rows.append(
                {
                    "livello": level,
                    "scala_campioni": scale,
                    "inizio": times[start],
                    "fine": times[stop - 1],
                    "coefficiente": float(coefficient),
                    "ampiezza_assoluta": float(abs(coefficient)),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values("ampiezza_assoluta", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def _metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    error = original - reconstructed
    rmse = float(np.sqrt(np.mean(error**2)))
    standard_deviation = float(np.std(original))
    nrmse = rmse / standard_deviation if standard_deviation else float("nan")
    signal_energy = float(np.sum(original**2))
    error_energy = float(np.sum(error**2))
    if error_energy == 0:
        snr = float("inf")
    elif signal_energy == 0:
        snr = float("-inf")
    else:
        snr = 10 * np.log10(signal_energy / error_energy)
    return {"rmse": rmse, "nrmse": nrmse, "snr_db": float(snr)}


def _retain_haar(coefficients: np.ndarray, budget: float) -> tuple[np.ndarray, int]:
    count = len(coefficients) if budget >= 1 else max(1, ceil(budget * len(coefficients)))
    return _retain_haar_count(coefficients, count)


def _retain_haar_count(coefficients: np.ndarray, count: int) -> tuple[np.ndarray, int]:
    """Conserva esattamente ``count`` coefficienti Haar per modulo."""

    count = min(max(int(count), 1), len(coefficients))
    order = np.argsort(np.abs(coefficients))[::-1]
    retained = np.zeros_like(coefficients)
    retained[order[:count]] = coefficients[order[:count]]
    return retained, count


def _fourier_units(size: int) -> list[np.ndarray]:
    units = [np.array([0], dtype=int)]
    if size % 2 == 0:
        units.append(np.array([size // 2], dtype=int))
    units.extend(np.array([index, size - index], dtype=int) for index in range(1, (size + 1) // 2))
    return units


def _retain_fourier(coefficients: np.ndarray, budget: float) -> tuple[np.ndarray, int]:
    if budget >= 1:
        return coefficients.copy(), len(coefficients)
    target = max(1, ceil(budget * len(coefficients)))
    units = _fourier_units(len(coefficients))
    units.sort(key=lambda unit: float(np.sum(np.abs(coefficients[unit]) ** 2)), reverse=True)
    retained = np.zeros_like(coefficients)
    count = 0
    for unit in units:
        retained[unit] = coefficients[unit]
        count += len(unit)
        if count >= target:
            break
    return retained, count


def compare_transforms(
    signal: Sequence[float],
    budgets: Iterable[float] = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0),
) -> tuple[pd.DataFrame, dict[tuple[str, float], np.ndarray]]:
    """Confronta Haar e Fourier sullo stesso segnale e sugli stessi budget."""

    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not is_power_of_two(len(signal)):
        raise ValueError("Il confronto richiede un segnale 1D lungo 2^n.")
    haar_coefficients = haar_forward(signal)
    fourier_coefficients = np.fft.fft(signal, norm="ortho")
    total_energy = float(np.sum(signal**2))
    rows: list[dict[str, float | int | str]] = []
    reconstructions: dict[tuple[str, float], np.ndarray] = {}

    for budget in budgets:
        budget = float(budget)
        if not 0 < budget <= 1:
            raise ValueError("Ogni budget deve appartenere all'intervallo (0, 1].")
        retained_fourier, fourier_count = _retain_fourier(fourier_coefficients, budget)
        retained_haar, haar_count = _retain_haar_count(
            haar_coefficients, fourier_count
        )
        candidates = [
            ("Haar", retained_haar, haar_count, haar_inverse(retained_haar)),
            (
                "Fourier",
                retained_fourier,
                fourier_count,
                np.fft.ifft(retained_fourier, norm="ortho").real,
            ),
        ]
        for name, retained, count, reconstruction in candidates:
            metrics = _metrics(signal, reconstruction)
            retained_energy = float(np.sum(np.abs(retained) ** 2))
            rows.append(
                {
                    "trasformata": name,
                    "budget_percentuale": 100 * budget,
                    "coefficienti_mantenuti": count,
                    "coefficienti_totali": len(signal),
                    "budget_effettivo_percentuale": 100 * count / len(signal),
                    **metrics,
                    "energia_conservata_percentuale": (
                        100 * retained_energy / total_energy if total_energy else 0.0
                    ),
                }
            )
            reconstructions[(name, budget)] = reconstruction
    return pd.DataFrame(rows), reconstructions


def fourier_components(signal: Sequence[float], bins: Sequence[int]) -> dict[int, np.ndarray]:
    """Ricostruisce separatamente le componenti reali dei bin FFT richiesti."""

    signal = np.asarray(signal, dtype=float)
    coefficients = np.fft.rfft(signal, norm="ortho")
    components: dict[int, np.ndarray] = {}
    for raw_bin in bins:
        index = int(raw_bin)
        if index <= 0 or index >= len(coefficients):
            continue
        retained = np.zeros_like(coefficients)
        retained[index] = coefficients[index]
        components[index] = np.fft.irfft(retained, n=len(signal), norm="ortho")
    return components

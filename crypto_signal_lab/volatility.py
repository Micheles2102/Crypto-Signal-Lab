"""Feature causali tradizionali/Fourier/Haar e target di volatilità a sette giorni.

Il target è ``sqrt(sum(r**2))`` per i rendimenti logaritmici da t+1 a t+H,
senza annualizzazione, centratura o previsioni di prezzo/direzione.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from . import modeling as _m
from .data import INTERVAL_MS
from .scattering import extract_wst_feature_frame
from .transforms import haar_forward, haar_inverse, haar_level_slices


TRADITIONAL_FEATURE_NAMES = (
    "past_volatility_1d", "past_volatility_3d", "past_volatility_7d",
    "abs_log_return_1d", "abs_log_return_3d", "abs_log_return_7d",
    "mean_relative_range_1d", "mean_relative_range_3d", "mean_relative_range_7d",
    "log_volume_change_1d", "log_volume_change_7d", "volume_zscore_256",
    "return_mean_256", "return_std_256", "return_autocorr_lag1",
)

TRANSFORM_FEATURE_NAMES = (
    "residual_std", "fourier_dominant_bin_normalized", "fourier_dominant_period",
    "fourier_dominant_power", "fourier_power_bins_1_8", "fourier_power_bins_9_16",
    "fourier_power_bins_17_32", "fourier_power_bins_33_128",
    "fourier_centroid_normalized", "fourier_entropy_normalized",
    *(f"haar_detail_energy_level_{level}" for level in range(1, 9)),
    "haar_fine_to_coarse_ratio", "haar_max_abs_coefficient_normalized",
    "haar_nrmse_top_10_percent",
)


MULTISCALE_WINDOWS: tuple[int, ...] = (32, 64, 128, 256)
MULTISCALE_TRANSFORM_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"w{scale}_{name}"
    for scale in MULTISCALE_WINDOWS
    for name in (
        "residual_std", "fourier_dominant_frequency_nyquist", "fourier_dominant_power",
        "fourier_power_low", "fourier_power_mid", "fourier_power_high",
        "fourier_centroid", "fourier_entropy",
        "haar_energy_fine", "haar_energy_mid", "haar_energy_coarse",
        "haar_concentration_top10", "haar_max_abs_normalized",
        "haar_half_contrast", "haar_quarter_contrast",
    )
)


FeatureVersion = Literal["legacy_256", "multiscale", "wst_experiment"]


@dataclass(frozen=True)
class FeatureStore:
    """Feature causali per ogni origine, incluse quelle senza target futuro."""

    traditional: pd.DataFrame
    legacy_256: pd.DataFrame
    multiscale: pd.DataFrame
    combined_legacy_256: pd.DataFrame
    combined_multiscale: pd.DataFrame
    feature_open_times: pd.Series
    decision_times: pd.Series
    interval: str
    window_size: int
    frame_signature: str
    scattering: pd.DataFrame | None = None
    scattering_fourier_haar: pd.DataFrame | None = None

    def groups(self, version: FeatureVersion) -> dict[str, pd.DataFrame]:
        if version not in ("legacy_256", "multiscale", "wst_experiment"):
            raise ValueError(
                "feature_version deve essere legacy_256, multiscale oppure wst_experiment."
            )
        if version == "wst_experiment":
            if self.scattering is None or self.scattering_fourier_haar is None:
                raise ValueError(
                    "Il FeatureStore non contiene le feature WST/scattering richieste."
                )
            return {
                "tradizionali": self.traditional,
                "trasformate": self.multiscale,
                "combinate": self.combined_multiscale,
                "scattering": self.scattering,
                "scattering_fourier_haar": self.scattering_fourier_haar,
            }
        legacy = version == "legacy_256"
        return {
            "tradizionali": self.traditional,
            "trasformate": self.legacy_256 if legacy else self.multiscale,
            "combinate": self.combined_legacy_256 if legacy else self.combined_multiscale,
        }


@dataclass(frozen=True)
class PreparedTransformSuffix:
    """Residuo OLS standardizzato e deviazione standard del solo suffisso."""

    signal: np.ndarray
    residual_std: float


@dataclass(frozen=True)
class VolatilityDataset:
    """Tre gruppi con righe e target condivisi; ultima finestra senza target."""

    features: dict[str, pd.DataFrame]
    target_volatility: pd.Series
    target_log_volatility: pd.Series
    feature_times: pd.Series
    target_end_times: pd.Series
    latest_features: dict[str, pd.DataFrame]
    latest_feature_time: object
    horizon_steps: int
    window_size: int
    decision_times: pd.Series | None = None
    latest_decision_time: object = None


@dataclass(frozen=True)
class PurgedSplit:
    """Indici iloc conservati; nessuna riga purgata viene riassegnata."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    boundaries: pd.DataFrame


@dataclass(frozen=True)
class VolatilityHoldoutResult:
    threshold: float
    split: PurgedSplit
    selected_c: pd.DataFrame
    classification_metrics: pd.DataFrame
    regression_metrics: pd.DataFrame
    predictions: pd.DataFrame
    calibration: pd.DataFrame
    confusion_matrices: dict[str, np.ndarray]
    feature_importance: pd.DataFrame
    selected_alpha: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class VolatilityAnalysisResult:
    interval: str
    window_size: int
    horizon_steps: int
    supervised_rows: int
    holdout: VolatilityHoldoutResult
    walk_forward_metrics: pd.DataFrame
    walk_forward_summary: pd.DataFrame
    walk_forward_predictions: pd.DataFrame
    current_forecast: pd.DataFrame
    conclusion: str


@dataclass(frozen=True)
class VolatilityTargets:
    """Posizioni iloc inclusive; ogni finestra di feature termina al tempo t."""

    feature_end_positions: np.ndarray
    target_start_positions: np.ndarray
    target_end_positions: np.ndarray
    feature_times: np.ndarray
    target_end_times: np.ndarray
    realized_volatility: np.ndarray
    latest_window: pd.DataFrame
    horizon_steps: int
    window_size: int


class InsufficientVolatilityData(ValueError):
    """Dati insufficienti per almeno una finestra con target completo."""

    available: int
    required: int

    def __init__(self, available: int, required: int) -> None:
        self.available = available
        self.required = required
        super().__init__(
            f"Disponibili {available} campioni; ne servono almeno {required} "
            "per una finestra e sette giorni di volatilità realizzata."
        )


def volatility_horizon_steps(interval: str) -> int:
    """Numero di candele che copre esattamente sette giorni di calendario."""

    if interval not in INTERVAL_MS:
        raise ValueError("Intervallo non supportato: usare 1h, 4h oppure 1d.")
    return 7 * 86_400_000 // INTERVAL_MS[interval]


def build_volatility_targets(
    frame: pd.DataFrame, interval: str, window_size: int = 256
) -> VolatilityTargets:
    """Costruisce tutti e soli i target completi, senza ordinare o imputare dati.

    Per una feature alla posizione t la finestra è [t-W+1, t], mentre il
    target usa log(close[j]) - log(close[j-1]) per j in [t+1, t+H].
    ``latest_window`` è una copia delle ultime W righe, anche se il relativo
    target futuro non è ancora osservato. Tutte le posizioni sono relative
    all'ordine originale del frame, indipendentemente dalle etichette di indice.
    """

    horizon_steps = volatility_horizon_steps(interval)
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size < 1
    ):
        raise ValueError("window_size deve essere un intero strettamente positivo.")
    window_size = int(window_size)
    value_columns = ["open", "high", "low", "close", "volume"]
    missing = {"open_time", *value_columns}.difference(frame.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}.")
    values = frame[value_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV deve contenere solo valori finiti e strettamente positivi.")
    times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
    expected_step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    if times.isna().any() or (times.diff().iloc[1:] != expected_step).any():
        raise ValueError("I timestamp devono essere validi e regolari per l'intervallo scelto.")
    required = window_size + horizon_steps
    if len(frame) < required:
        raise InsufficientVolatilityData(available=len(frame), required=required)

    feature_end_positions = np.arange(window_size - 1, len(frame) - horizon_steps)
    target_start_positions = feature_end_positions + 1
    target_end_positions = feature_end_positions + horizon_steps
    # returns[i] è il rendimento della candela i+1, non della candela i.
    returns = np.diff(np.log(values[:, value_columns.index("close")]))
    future_returns = np.lib.stride_tricks.sliding_window_view(returns, horizon_steps)
    realized_volatility = np.sqrt(
        np.sum(np.square(future_returns[window_size - 1:]), axis=1)
    )
    time_values = times.to_numpy()
    return VolatilityTargets(
        feature_end_positions=feature_end_positions,
        target_start_positions=target_start_positions,
        target_end_positions=target_end_positions,
        feature_times=time_values[feature_end_positions],
        target_end_times=time_values[target_end_positions],
        realized_volatility=realized_volatility,
        latest_window=frame.iloc[-window_size:].copy(deep=True),
        horizon_steps=horizon_steps,
        window_size=window_size,
    )


def _validate_feature_window(window: pd.DataFrame) -> None:
    if len(window) != 256:
        raise ValueError("Le caratteristiche di volatilità richiedono esattamente 256 campioni.")
    columns = ("open", "high", "low", "close", "volume")
    missing = set(columns).difference(window.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}.")
    values = window[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV deve contenere solo valori finiti e strettamente positivi, volume incluso.")


def _require_finite_features(features: dict[str, float]) -> dict[str, float]:
    nonfinite = [name for name, value in features.items() if not np.isfinite(value)]
    if nonfinite:
        raise ValueError(
            f"Caratteristiche non finite ({', '.join(nonfinite)}): valori OHLCV troppo estremi."
        )
    return features


def extract_traditional_features(window: pd.DataFrame, interval: str) -> dict[str, float]:
    """Statistiche causali: 255 rendimenti interni alle 256 candele.

    La volatilità storica usa sqrt(sum(r²)), senza annualizzazione; std e
    z-score usano ddof=0. La correlazione indefinita vale esplicitamente zero.
    """

    steps_per_day = volatility_horizon_steps(interval) // 7
    _validate_feature_window(window)
    log_close = np.log(window["close"].to_numpy(dtype=float))
    returns = np.diff(log_close)
    close = window["close"].to_numpy(dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            relative_range = (
                window["high"].to_numpy(dtype=float) - window["low"].to_numpy(dtype=float)
            ) / close
    except FloatingPointError as error:
        raise ValueError("Range relativo non finito: valori OHLCV troppo estremi.") from error
    volume = window["volume"].to_numpy(dtype=float)
    log_volume = np.log(volume)
    features = {}
    for days in (1, 3, 7):
        count = days * steps_per_day
        features[f"past_volatility_{days}d"] = float(np.sqrt(np.sum(returns[-count:] ** 2)))
        features[f"abs_log_return_{days}d"] = float(abs(log_close[-1] - log_close[-count - 1]))
        # Divide before summing: the mean may be representable even when the sum is not.
        features[f"mean_relative_range_{days}d"] = float(np.sum(relative_range[-count:] / count))
    for days in (1, 7):
        count = days * steps_per_day
        features[f"log_volume_change_{days}d"] = float(log_volume[-1] - log_volume[-count - 1])
    # Z-score is scale invariant; bounded volumes avoid overflow in mean/variance.
    scaled_volume = volume / np.max(volume)
    volume_std = float(np.std(scaled_volume))
    features["volume_zscore_256"] = (
        float((scaled_volume[-1] - np.mean(scaled_volume)) / volume_std) if volume_std else 0.0
    )
    features["return_mean_256"] = float(np.mean(returns))
    features["return_std_256"] = float(np.std(returns))
    left, right = returns[:-1], returns[1:]
    correlation = (
        float(np.corrcoef(left, right)[0, 1]) if np.std(left) and np.std(right) else 0.0
    )
    features["return_autocorr_lag1"] = correlation if np.isfinite(correlation) else 0.0
    return _require_finite_features({name: features[name] for name in TRADITIONAL_FEATURE_NAMES})


def _extract_haar_features(signal: np.ndarray) -> dict[str, float]:
    """Shape Haar di un vettore già standardizzato di 256 campioni.

    Livello 1=fine, 8=grossolano. Le energie sono normalizzate sui soli
    dettagli; il budget di ricostruzione è 26 coefficienti (ceil(0.1*256)).
    """

    coefficients = haar_forward(signal)
    energies = np.array([
        np.sum(coefficients[section] ** 2)
        for section in haar_level_slices(256).values()
    ])
    detail_energy = float(np.sum(energies))
    normalized = energies / detail_energy if detail_energy else np.zeros(8)
    features = {
        f"haar_detail_energy_level_{level}": float(energy)
        for level, energy in enumerate(normalized, start=1)
    }
    features["haar_fine_to_coarse_ratio"] = (
        float(np.sum(normalized[:3]) / (np.sum(normalized[6:]) + 1e-12))
        if detail_energy else 0.0
    )
    coefficient_norm = float(np.linalg.norm(coefficients))
    features["haar_max_abs_coefficient_normalized"] = (
        float(np.max(np.abs(coefficients)) / coefficient_norm) if coefficient_norm else 0.0
    )
    retained = np.zeros_like(coefficients)
    indices = np.argsort(np.abs(coefficients))[-26:]
    retained[indices] = coefficients[indices]
    signal_std = float(np.std(signal))
    features["haar_nrmse_top_10_percent"] = (
        float(np.sqrt(np.mean((signal - haar_inverse(retained)) ** 2)) / signal_std)
        if signal_std else 0.0
    )
    return features


def extract_transform_features(window: pd.DataFrame) -> dict[str, float]:
    """OLS sul log-prezzo, poi FFT senza Hann e Haar sul residuo standardizzato.

    L'OLS è calcolata in coordinate centrate per evitare residui artificiali
    nelle finestre costanti. La FFT esclude DC e normalizza le potenze rFFT
    a somma uno, senza raddoppiare le frequenze interne.
    """

    _validate_feature_window(window)
    log_close = np.log(window["close"].to_numpy(dtype=float))
    centered = log_close - np.mean(log_close)
    x = np.arange(256, dtype=float) - 127.5
    residual = centered - x * (np.dot(x, centered) / np.dot(x, x))
    residual_std = float(np.std(residual))
    signal = residual / residual_std if residual_std else np.zeros(256)
    powers = np.abs(np.fft.rfft(signal, norm="ortho")[1:]) ** 2
    total_power = float(np.sum(powers))
    features = {name: 0.0 for name in TRANSFORM_FEATURE_NAMES}
    features["residual_std"] = residual_std
    if total_power:
        powers /= total_power
        bins = np.arange(1, 129)
        dominant = int(np.argmax(powers)) + 1
        features["fourier_dominant_bin_normalized"] = dominant / 128
        features["fourier_dominant_period"] = 256 / dominant
        features["fourier_dominant_power"] = float(powers[dominant - 1])
        for low, high in ((1, 8), (9, 16), (17, 32), (33, 128)):
            features[f"fourier_power_bins_{low}_{high}"] = float(np.sum(powers[low - 1:high]))
        features["fourier_centroid_normalized"] = float(np.dot(bins, powers) / 128)
        positive = powers[powers > 0]
        features["fourier_entropy_normalized"] = float(
            -np.sum(positive * np.log(positive)) / np.log(128)
        )
    features.update(_extract_haar_features(signal))
    return _require_finite_features(features)


def _prepare_transform_suffix(close: np.ndarray) -> PreparedTransformSuffix:
    """Log-prezzo e trend indipendenti per ciascuna lunghezza, senza padding."""

    log_close = np.log(close)
    # Subtract a local reference first so a constant log-price centers exactly,
    # even when summation would round its repeated nonzero value.
    centered = log_close - log_close[0]
    centered -= np.mean(centered)
    x = np.arange(len(close), dtype=float) - (len(close) - 1) / 2
    residual = centered - x * (np.dot(x, centered) / np.dot(x, x))
    residual_std = float(np.std(residual))
    signal = residual / residual_std if residual_std else np.zeros(len(close))
    return PreparedTransformSuffix(signal=signal, residual_std=residual_std)


def _extract_hann_fourier_features(signal: np.ndarray, scale: int) -> dict[str, float]:
    """Hann simmetrica, rFFT ortonormale e quote monolaterali senza DC.

    Frequenze e centroide sono relativi a Nyquist; l'entropia usa tutti
    gli N/2 bin non-DC nel denominatore, anche se alcuni hanno potenza zero.
    """

    prefix = f"w{scale}_fourier_"
    features = dict.fromkeys((prefix + name for name in (
        "dominant_frequency_nyquist", "dominant_power", "power_low",
        "power_mid", "power_high", "centroid", "entropy",
    )), 0.0)
    tapered = signal * np.hanning(scale)
    tapered -= np.mean(tapered)
    powers = np.abs(np.fft.rfft(tapered, norm="ortho")[1:]) ** 2
    powers[:-1] *= 2  # Nyquist has no distinct negative-frequency partner.
    total_power = float(np.sum(powers))
    if not total_power:
        return features
    powers /= total_power
    frequencies = np.arange(1, scale // 2 + 1) / (scale / 2)
    dominant = int(np.argmax(powers))
    features[prefix + "dominant_frequency_nyquist"] = float(frequencies[dominant])
    features[prefix + "dominant_power"] = float(powers[dominant])
    for band, lower, upper in (("low", 0, 1/8), ("mid", 1/8, 1/2), ("high", 1/2, 1)):
        features[prefix + "power_" + band] = float(np.sum(powers[(frequencies > lower) & (frequencies <= upper)]))
    features[prefix + "centroid"] = float(np.dot(frequencies, powers))
    positive = powers[powers > 0]
    features[prefix + "entropy"] = float(-np.sum(positive * np.log(positive)) / np.log(scale / 2))
    return features


def _nondecimated_haar_contrasts(signal: np.ndarray, scale: int) -> np.ndarray:
    """Tutti i dettagli Haar validi: (somma recente - precedente) / sqrt(s).

    Nessuna decimazione, estensione periodica o campione fuori dal suffisso.
    L'orientamento positivo indica una metà recente più alta.
    """

    cumulative = np.r_[0.0, np.cumsum(signal)]
    half = scale // 2
    previous = cumulative[half:len(signal) - half + 1] - cumulative[:len(signal) - scale + 1]
    recent = cumulative[scale:] - cumulative[half:len(signal) - half + 1]
    return (recent - previous) / np.sqrt(scale)


def _extract_nondecimated_haar_features(signal: np.ndarray, scale: int) -> dict[str, float]:
    """Energie medie per livello e statistiche del pool corretto per conteggio."""

    prefix = f"w{scale}_haar_"
    contrasts = [
        _nondecimated_haar_contrasts(signal, 2 ** level)
        for level in range(1, scale.bit_length())
    ]
    pooled = np.concatenate([values / np.sqrt(len(values)) for values in contrasts])
    energies = np.array([np.mean(values ** 2) for values in contrasts])
    total_energy = float(np.sum(energies))
    features = {
        prefix + "energy_" + name: float(np.sum(energies[section]) / total_energy) if total_energy else 0.0
        for name, section in (("fine", slice(0, 2)), ("mid", slice(2, 4)), ("coarse", slice(4, None)))
    }
    retained = int(np.ceil(.1 * len(pooled)))
    features[prefix + "concentration_top10"] = (
        float(np.sum(np.sort(pooled ** 2)[-retained:]) / total_energy) if total_energy else 0.0
    )
    features[prefix + "max_abs_normalized"] = (
        float(np.max(np.abs(pooled)) / np.sqrt(total_energy)) if total_energy else 0.0
    )
    half, quarter = scale // 2, scale // 4
    features[prefix + "half_contrast"] = float(np.mean(signal[half:]) - np.mean(signal[:half]))
    features[prefix + "quarter_contrast"] = float(np.mean(signal[-quarter:]) - np.mean(signal[-half:-quarter]))
    return features


def extract_multiscale_transform_features(window: pd.DataFrame) -> dict[str, float]:
    """60 descrittori causali dai suffissi 32/64/128/256; API legacy invariata."""

    _validate_feature_window(window)
    close = window["close"].to_numpy(dtype=float)
    features: dict[str, float] = {}
    for scale in MULTISCALE_WINDOWS:
        prepared = _prepare_transform_suffix(close[-scale:])
        features[f"w{scale}_residual_std"] = prepared.residual_std
        features.update(_extract_hann_fourier_features(prepared.signal, scale))
        features.update(_extract_nondecimated_haar_features(prepared.signal, scale))
    return _require_finite_features({name: features[name] for name in MULTISCALE_TRANSFORM_FEATURE_NAMES})


def _frame_signature(frame: pd.DataFrame) -> str:
    """SHA-256 canonico UTC/ns + OHLCV float64; ignora indice e metadati."""

    times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
    timestamps = np.asarray(times.array.as_unit("ns").asi8, dtype="<i8")
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype="<f8")
    digest = sha256(timestamps.tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _validate_store_window(window_size: int) -> None:
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size != 256
    ):
        raise ValueError("window_size deve essere l'intero 256 per queste caratteristiche.")


def build_feature_store(
    frame: pd.DataFrame,
    interval: str,
    window_size: int = 256,
    *,
    include_wst: bool = False,
) -> FeatureStore:
    """Estrae ogni versione una sola volta, dalle origini 255 fino all'ultima.

    Le feature includono la chiusura della candela: sono disponibili soltanto
    a ``open_time + durata_intervallo``, non all'apertura della stessa candela.
    """

    _validate_store_window(window_size)
    volatility_horizon_steps(interval)
    missing = {"open_time", "open", "high", "low", "close", "volume"}.difference(frame.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}.")
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV deve contenere solo valori finiti e strettamente positivi.")
    times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    if times.isna().any() or (times.diff().iloc[1:] != step).any():
        raise ValueError("I timestamp devono essere validi e regolari per l'intervallo scelto.")
    if len(frame) < window_size:
        raise InsufficientVolatilityData(len(frame), window_size)
    traditional_rows, legacy_rows, multiscale_rows = [], [], []
    for end in range(window_size - 1, len(frame)):
        window = frame.iloc[end - window_size + 1:end + 1]
        traditional_rows.append(extract_traditional_features(window, interval))
        legacy_rows.append(extract_transform_features(window))
        multiscale_rows.append(extract_multiscale_transform_features(window))
    traditional = pd.DataFrame(traditional_rows, columns=TRADITIONAL_FEATURE_NAMES)
    legacy = pd.DataFrame(legacy_rows, columns=TRANSFORM_FEATURE_NAMES)
    multiscale = pd.DataFrame(multiscale_rows, columns=MULTISCALE_TRANSFORM_FEATURE_NAMES)
    scattering = extract_wst_feature_frame(frame, window_size) if include_wst else None
    scattering_fourier_haar = (
        pd.concat([multiscale, scattering], axis=1) if scattering is not None else None
    )
    feature_times = times.iloc[window_size - 1:].reset_index(drop=True).rename("feature_time")
    return FeatureStore(
        traditional=traditional,
        legacy_256=legacy,
        multiscale=multiscale,
        combined_legacy_256=pd.concat([traditional, legacy], axis=1),
        combined_multiscale=pd.concat([traditional, multiscale], axis=1),
        feature_open_times=feature_times,
        decision_times=(feature_times + step).rename("decision_time"),
        interval=interval,
        window_size=int(window_size),
        frame_signature=_frame_signature(frame),
        scattering=scattering,
        scattering_fourier_haar=scattering_fourier_haar,
    )


def _resolve_feature_store(
    frame: pd.DataFrame,
    interval: str,
    window_size: int,
    feature_store: FeatureStore | None,
    *,
    feature_version: FeatureVersion,
) -> FeatureStore:
    if feature_store is None:
        store = build_feature_store(
            frame,
            interval,
            window_size,
            include_wst=feature_version == "wst_experiment",
        )
        # Convalida anche le versioni non riconosciute prima di restituire.
        store.groups(feature_version)
        return store
    if (feature_store.interval != interval or feature_store.window_size != window_size
            or feature_store.frame_signature != _frame_signature(frame)):
        raise ValueError("FeatureStore incompatibile con frame, intervallo o window_size.")
    feature_store.groups(feature_version)
    return feature_store


def build_volatility_dataset(
    frame: pd.DataFrame, interval: str, window_size: int = 256, *,
    feature_version: FeatureVersion = "multiscale",
    feature_store: FeatureStore | None = None,
) -> VolatilityDataset:
    """Usa le medesime finestre causali e i medesimi target per tutti i gruppi."""

    _validate_store_window(window_size)
    targets = build_volatility_targets(frame, interval, window_size=window_size)
    store = _resolve_feature_store(
        frame,
        interval,
        window_size,
        feature_store,
        feature_version=feature_version,
    )
    groups = store.groups(feature_version)
    labelled_rows = len(targets.realized_volatility)
    features = {group: values.iloc[:labelled_rows].reset_index(drop=True)
                for group, values in groups.items()}
    latest = {group: values.iloc[[-1]].reset_index(drop=True) for group, values in groups.items()}
    return VolatilityDataset(
        features=features,
        target_volatility=pd.Series(targets.realized_volatility, name="target_volatility"),
        target_log_volatility=pd.Series(
            np.log(targets.realized_volatility + 1e-12), name="target_log_volatility"
        ),
        feature_times=store.feature_open_times.iloc[:labelled_rows].reset_index(drop=True),
        target_end_times=pd.Series(targets.target_end_times, name="target_end_time"),
        latest_features=latest,
        latest_feature_time=pd.to_datetime(targets.latest_window["open_time"].iloc[-1], utc=True),
        horizon_steps=targets.horizon_steps,
        window_size=targets.window_size,
        decision_times=store.decision_times.iloc[:labelled_rows].reset_index(drop=True),
        latest_decision_time=store.decision_times.iloc[-1],
    )


def chronological_purged_split(dataset: VolatilityDataset) -> PurgedSplit:
    """Confini grezzi floor(70% N), floor(85% N), poi purge sull'intero target.

    Dal blocco precedente si elimina ogni target che termina *al o dopo* il
    primo feature_time del blocco grezzo successivo. Le finestre storiche delle
    feature possono sovrapporsi tra partizioni; nessun target ammesso attraversa
    il confine successivo. ``raw_stop`` è esclusivo. Righe e tempi effettivi
    sono riportati nell'audit.
    """

    length = len(dataset.target_volatility)
    return _purged_split(dataset, (0, int(np.floor(.70 * length)), int(np.floor(.85 * length)), length))


def _purged_split(dataset: VolatilityDataset, stops: tuple[int, int, int, int]) -> PurgedSplit:
    """Audit e purge timestamp condivisi da holdout, walk-forward e selezione C."""
    length = len(dataset.target_volatility)
    times = pd.to_datetime(dataset.feature_times, utc=True, errors="raise")
    ends = pd.to_datetime(dataset.target_end_times, utc=True, errors="raise")
    if len(times) != length or len(ends) != length:
        raise ValueError("I tempi e i target devono condividere le stesse righe.")
    if times.isna().any() or ends.isna().any() or not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("I feature_time devono essere validi e strettamente cronologici.")
    if (ends.to_numpy() < times.to_numpy()).any():
        raise ValueError("Un target non può terminare prima del feature_time.")
    partitions = {}
    audit = []
    for index, name in enumerate(("train", "validation", "test")):
        start, stop = stops[index:index + 2]
        candidates = np.arange(start, stop, dtype=int)
        next_time = times.iloc[stop] if index < 2 and stop < length else pd.NaT
        keep = (ends.iloc[candidates] < next_time).to_numpy() if pd.notna(next_time) else np.ones(len(candidates), dtype=bool)
        admitted, purged = candidates[keep], candidates[~keep]
        partitions[name] = admitted
        audit.append({
            "partition": name, "raw_start": start, "raw_stop": stop,
            "candidate_rows": len(candidates), "kept_rows": len(admitted),
            "purged_rows": len(purged), "candidate_indices": tuple(candidates),
            "kept_indices": tuple(admitted), "purged_indices": tuple(purged),
            "next_feature_time": next_time,
            "feature_start_time": times.iloc[admitted[0]] if len(admitted) else pd.NaT,
            "feature_end_time": times.iloc[admitted[-1]] if len(admitted) else pd.NaT,
            "target_end_time": ends.iloc[admitted].max() if len(admitted) else pd.NaT,
        })
    return PurgedSplit(**partitions, boundaries=pd.DataFrame(audit))


_CLASSIFICATION_METRICS = ("balanced_accuracy", "precision", "recall", "f1", "roc_auc", "brier")
_REGRESSION_METRICS = ("mae", "rmse", "r2")
_IMPORTANCE_COLUMNS = (
    "group", "model", "feature", "coefficient_standardized", "scaler_mean",
    "scaler_scale", "intercept", "fit_rows", "stato",
    "alpha", "validation_rmse", "target_transform", "smearing_factor",
)


def _classification_scores(actual: np.ndarray, probability: np.ndarray, status: str) -> dict:
    if status != "ok" or not len(actual):
        return {"stato": status if status != "ok" else "not_evaluable_empty_test",
                **dict.fromkeys(_CLASSIFICATION_METRICS, np.nan)}
    predicted = (probability >= 0.5).astype(int)
    two_classes = len(np.unique(actual)) == 2
    return {
        "stato": "ok" if two_classes else "single_class_test",
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)) if two_classes else np.nan,
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)) if two_classes else np.nan,
        "brier": float(brier_score_loss(actual, probability)),
    }


def _regression_scores(actual: np.ndarray, predicted: np.ndarray, status: str) -> dict:
    """Errori scalati e R² senza quadrati/somme fuori dal range float64.

    Solo le metriche realmente non rappresentabili diventano NaN; lo stato
    elenca le metriche indisponibili senza invalidare quelle calcolabili.
    """

    if status != "ok" or not len(actual):
        return {"stato": status if status != "ok" else "not_evaluable_empty_test",
                **dict.fromkeys(_REGRESSION_METRICS, np.nan)}
    constant_target = np.all(actual == actual[0])
    issues = ["single_row_test"] if len(actual) == 1 else (
        ["constant_test_target_r2_undefined"] if constant_target else []
    )
    with np.errstate(over="ignore"):
        error = actual - predicted
    if np.isfinite(error).all():
        error_scale = float(np.max(np.abs(error)))
        scaled_error = error / error_scale if error_scale else np.zeros_like(error)
    else:
        # Opposite-sign finite inputs can have a nonrepresentable difference.
        error_scale = float(max(np.max(np.abs(actual)), np.max(np.abs(predicted))))
        scaled_error = actual / error_scale - predicted / error_scale
    error_moment = float(np.mean(scaled_error ** 2))
    factors = {"mae": float(np.mean(np.abs(scaled_error))), "rmse": float(np.sqrt(error_moment))}
    with np.errstate(over="ignore", invalid="ignore"):
        values = {metric: float(error_scale * factor) for metric, factor in factors.items()}
    values["r2"] = np.nan
    for metric in ("mae", "rmse"):
        if not np.isfinite(values[metric]) or (values[metric] == 0 and error_scale > 0 and factors[metric] > 0):
            values[metric] = np.nan
            issues.append(f"nonrepresentable_{metric}")
    if len(actual) > 1 and not constant_target:
        if not error_scale:
            values["r2"] = 1.0
        else:
            # Preserve small differences before normalizing nearly constant targets.
            with np.errstate(over="ignore"):
                shifted_target = actual - actual[0]
            target_factor = 1.0
            if not np.isfinite(shifted_target).all():
                # Half-differences of finite float64 inputs cannot overflow.
                shifted_target = actual / 2 - actual[0] / 2
                target_factor = 2.0
            target_scale = float(np.max(np.abs(shifted_target)))
            scaled_target = shifted_target / target_scale
            target_moment = float(np.mean((scaled_target - np.mean(scaled_target)) ** 2))
            # RSS/TSS may be finite even when RSS, TSS or their scale ratio are not.
            log_ratio = 2 * (np.log(error_scale) - np.log(target_scale) - np.log(target_factor)) + np.log(error_moment) - np.log(target_moment)
            with np.errstate(over="ignore", invalid="ignore"):
                values["r2"] = float(-np.expm1(log_ratio))
            if not np.isfinite(values["r2"]):
                values["r2"] = np.nan
                issues.append("nonrepresentable_r2")
    return {"stato": ";".join(issues) if issues else "ok", **values}


def _calibration_rows(group: str, model: str, actual: np.ndarray, probability: np.ndarray, status: str) -> list[dict]:
    """Dieci bin uniformi [sinistra, destra), con 1.0 nell'ultimo bin."""

    if status != "ok" or not len(actual):
        return [{"group": group, "model": model, "bin": np.nan,
                 "bin_lower": np.nan, "bin_upper": np.nan, "count": 0,
                 "mean_probability": np.nan, "observed_frequency": np.nan,
                 "stato": status if status != "ok" else "not_evaluable_empty_test"}]
    bins = np.minimum((probability * 10).astype(int), 9)
    rows = []
    for index in range(10):
        mask = bins == index
        count = int(mask.sum())
        rows.append({
            "group": group, "model": model, "bin": index,
            "bin_lower": index / 10, "bin_upper": (index + 1) / 10,
            "count": count,
            "mean_probability": float(probability[mask].mean()) if count else np.nan,
            "observed_frequency": float(actual[mask].mean()) if count else np.nan,
            "stato": ("ok" if len(np.unique(actual)) == 2 else "single_class_test") if count else "empty_bin",
        })
    return rows


def _model_audit(group: str, model_name: str, features: pd.DataFrame, pipeline, fit_rows: int, **audit) -> list[dict]:
    """Coefficienti standardizzati: associazioni del modello, non causalità."""

    scaler, estimator = pipeline.steps[0][1], pipeline.steps[1][1]
    return [{
        "group": group, "model": model_name, "feature": feature,
        "coefficient_standardized": float(coefficient), "scaler_mean": float(mean),
        "scaler_scale": float(scale), "intercept": float(np.asarray(estimator.intercept_).ravel()[0]),
        "fit_rows": fit_rows, "stato": "ok", **audit,
    } for feature, coefficient, mean, scale in zip(
        features.columns, estimator.coef_.ravel(), scaler.mean_, scaler.scale_
    )]


def _numeric_fit(fitter, *args, **kwargs):
    """Isolate numeric failures, without swallowing schema/shape errors."""
    if not np.isfinite(np.asarray(args[0], dtype=float)).all():
        return None, "not_evaluable_nonfinite_fit"
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return fitter(*args, **kwargs), "ok"
    except (FloatingPointError, OverflowError):
        return None, "not_evaluable_nonfinite_fit"
    except ValueError as error:
        if str(error) == "Fit residuals produce a nonfinite Duan smearing factor.":
            return None, "not_evaluable_nonfinite_fit"
        raise


def _numeric_prediction(pipeline, features, *, probability=False):
    invalid = "not_evaluable_nonfinite_prediction"
    if not np.isfinite(np.asarray(features, dtype=float)).all():
        return np.full(len(features), np.nan), invalid
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            transformed = pipeline[:-1].transform(features)
            if not np.isfinite(transformed).all():
                return np.full(len(features), np.nan), invalid
            estimator = pipeline.steps[-1][1]
            predicted = (estimator.predict_proba(transformed)[:, 1] if probability
                         else estimator.predict(transformed))
    except (FloatingPointError, OverflowError):
        return np.full(len(features), np.nan), invalid
    if not np.isfinite(predicted).all():
        return np.full(len(features), np.nan), invalid
    return predicted, "ok"


def _numeric_selection(selector, features, target, train, origins, **kwargs):
    # The shared selector owns all parameter, index, class and target validation.
    # Numeric guards remain local to a domain group/task.
    for indices, failure in ((train, "fit"), (origins, "prediction")):
        if not np.isfinite(features.iloc[indices].to_numpy(dtype=float)).all():
            return _m.ModelSelection(np.nan, np.nan, f"not_evaluable_nonfinite_{failure}")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return selector(features, target, train, origins, **kwargs)
    except (FloatingPointError, OverflowError):
        return _m.ModelSelection(np.nan, np.nan, "not_evaluable_nonfinite_prediction")
    except ValueError as error:
        if str(error) == "Fit residuals produce a nonfinite Duan smearing factor.":
            return _m.ModelSelection(np.nan, np.nan, "not_evaluable_nonfinite_fit")
        if str(error).startswith("Input X contains infinity or a value too large"):
            return _m.ModelSelection(np.nan, np.nan, "not_evaluable_nonfinite_prediction")
        raise


def _validation_origins(validation, horizon):
    # Empty partitions must reach the shared selector's explicit empty status.
    return _m.select_validation_origins(validation, horizon) if len(validation) else validation.copy()


def _fit_selected_models(features, labels, target, train, origins, admitted, future,
                         c_grid, alpha_grid, target_transform):
    """Independent selection/refit; no future target enters either task."""
    c_selection = _numeric_selection(_m.select_logistic_c, features, labels, train, origins,
                                     candidates=c_grid)
    alpha_selection = _numeric_selection(_m.select_ridge_alpha, features, target, train, origins,
                                         candidates=alpha_grid, target_transform=target_transform)
    probability, predicted = np.full(len(future), np.nan), np.full(len(future), np.nan)
    logistic = ridge = None
    class_status, reg_status = c_selection.status, alpha_selection.status
    class_refit_rows = reg_refit_rows = 0
    if class_status == "ok":
        logistic, class_status = _numeric_fit(
            _m.fit_logistic, features.iloc[admitted], labels[admitted], c_selection.parameter)
        if class_status == "ok":
            class_refit_rows = len(admitted)
            if len(future):
                probability, class_status = _numeric_prediction(logistic, future, probability=True)
    if reg_status == "ok":
        ridge, reg_status = _numeric_fit(
            _m.fit_ridge, features.iloc[admitted], target[admitted], alpha_selection.parameter, target_transform)
        if reg_status == "ok":
            reg_refit_rows = len(admitted)
            if len(future):
                # Check scaled inference before sklearn can turn numeric overflow
                # into a structural ValueError, then use the shared inverse transform.
                _, reg_status = _numeric_prediction(ridge.pipeline, future)
                if reg_status == "ok":
                    predicted, reg_status = _m.predict_ridge(ridge, future)
    common = {"train_rows": len(train), "validation_origins": len(origins)}
    c_audit = {**common, "C": c_selection.parameter, "validation_brier": c_selection.validation_score,
               "refit_rows": class_refit_rows, "stato": class_status}
    ridge_audit = {"alpha": alpha_selection.parameter, "validation_rmse": alpha_selection.validation_score,
                   "target_transform": target_transform,
                   "smearing_factor": ridge.smearing_factor if ridge is not None else np.nan}
    alpha_audit = {**common, **ridge_audit, "refit_rows": reg_refit_rows, "stato": reg_status}
    return (probability, predicted, logistic, ridge, c_audit, alpha_audit, ridge_audit)


def _current_split(dataset, interval):
    if len(dataset.feature_times) < _m.minimum_supervised_rows(interval):
        empty = np.array([], dtype=int)
        return _m.CausalValidationSplit(empty, empty, empty, pd.DataFrame())
    return _m.build_causal_validation_split(dataset.feature_times, dataset.target_end_times, dataset.horizon_steps)


def run_volatility_holdout(
    dataset: VolatilityDataset,
    c_grid: tuple[float, ...] = _m.LOGISTIC_C_GRID,
    alpha_grid: tuple[float, ...] = _m.RIDGE_ALPHA_GRID,
) -> VolatilityHoldoutResult:
    """Selezione su validation, refit train+validation, metriche solo sul test.

    Classe alta significa V > mediana del solo training purged; la soglia resta
    fissa anche nel refit. Le metriche hanno una riga per gruppo/modello; le
    previsioni una riga per tempo/gruppo/modello, con NaN nei campi non pertinenti.
    Fit logistici non valutabili non vengono sostituiti con previsioni inventate.
    """

    return _evaluate_volatility_split(dataset, chronological_purged_split(dataset), c_grid, alpha_grid)


def _evaluate_volatility_split(
    dataset: VolatilityDataset,
    split: PurgedSplit,
    c_grid: tuple[float, ...] = _m.LOGISTIC_C_GRID,
    alpha_grid: tuple[float, ...] = _m.RIDGE_ALPHA_GRID,
) -> VolatilityHoldoutResult:
    """Nucleo riutilizzabile; il chiamante fornisce le sole righe già ammesse."""

    candidates = tuple(c_grid)
    alpha_candidates = tuple(alpha_grid)
    train, validation, test = split.train, split.validation, split.test
    origins = _validation_origins(validation, dataset.horizon_steps)
    admitted = np.concatenate([train, validation])
    target = dataset.target_volatility.to_numpy(dtype=float)
    threshold = float(np.median(target[train])) if len(train) else np.nan
    actual_class = (target > threshold).astype(int) if np.isfinite(threshold) else np.full(len(target), np.nan)
    classification, regression, selections, predictions, calibration, importance = [], [], [], [], [], []
    matrices, alpha_selections = {}, []

    def prediction_rows(group, model, status, probability=None, predicted=None):
        for position, row in enumerate(test):
            predictions.append({
                "feature_time": dataset.feature_times.iloc[row],
                "target_end_time": dataset.target_end_times.iloc[row],
                "realized_volatility": target[row], "actual_class": actual_class[row],
                "group": group, "model": model, "stato": status,
                "probability": probability[position] if probability is not None else np.nan,
                "predicted_class": int(probability[position] >= 0.5) if probability is not None else np.nan,
                "predicted_volatility": predicted[position] if predicted is not None else np.nan,
            })

    def add_classification(group, model, probability, status, include_matrix=False):
        classification.append({"group": group, "model": model,
                               **_classification_scores(actual_class[test], probability, status)})
        calibration.extend(_calibration_rows(group, model, actual_class[test], probability, status))
        prediction_rows(group, model, status, probability=probability if status == "ok" else None)
        if include_matrix:
            matrices[group] = (
                confusion_matrix(actual_class[test], (probability >= 0.5).astype(int), labels=[0, 1])
                if status == "ok" and len(test) else np.full((2, 2), np.nan)
            )

    def add_regression(group, model, predicted, status):
        regression.append({"group": group, "model": model,
                           **_regression_scores(target[test], predicted, status)})
        prediction_rows(group, model, status, predicted=predicted if status == "ok" else None)

    for group, features in dataset.features.items():
        probability, predicted, logistic, ridge, c_audit, alpha_audit, ridge_audit = _fit_selected_models(
            features, actual_class, target, train, origins, admitted, features.iloc[test],
            candidates, alpha_candidates, "log_volatility")
        c_audit.update(group=group, validation_rows=len(validation))
        alpha_audit.update(group=group, validation_rows=len(validation))
        selections.append(c_audit)
        alpha_selections.append(alpha_audit)
        if logistic is not None:
            importance.extend(_model_audit(group, "logistic_regression", features, logistic, len(admitted)))
        if ridge is not None:
            importance.extend(_model_audit(group, "ridge_regression", features, ridge.pipeline, len(admitted), **ridge_audit))
        add_classification(group, "logistic_regression", probability, c_audit["stato"], include_matrix=True)
        add_regression(group, "ridge_regression", predicted, alpha_audit["stato"])

    prevalence_status = "ok" if len(admitted) and np.isfinite(threshold) else "not_evaluable_empty_train"
    probability = np.full(len(test), np.mean(actual_class[admitted]) if prevalence_status == "ok" else np.nan)
    add_classification("baseline_prevalenza", "constant_probability", probability, prevalence_status)
    mean_status = "ok" if len(admitted) else "not_evaluable_empty_fit"
    predicted = np.full(len(test), np.mean(target[admitted]) if len(admitted) else np.nan)
    add_regression("baseline_media", "mean_volatility", predicted, mean_status)
    persistence = dataset.features["tradizionali"].iloc[test]["past_volatility_7d"].to_numpy(dtype=float)
    add_regression("baseline_persistenza", "persistence", persistence, "ok")
    return VolatilityHoldoutResult(
        threshold=threshold, split=split, selected_c=pd.DataFrame(selections),
        classification_metrics=pd.DataFrame(classification), regression_metrics=pd.DataFrame(regression),
        predictions=pd.DataFrame(predictions, columns=[
            "feature_time", "target_end_time", "realized_volatility", "actual_class", "group",
            "model", "stato", "probability", "predicted_class", "predicted_volatility",
        ]),
        calibration=pd.DataFrame(calibration), confusion_matrices=matrices,
        feature_importance=pd.DataFrame(importance, columns=_IMPORTANCE_COLUMNS),
        selected_alpha=pd.DataFrame(alpha_selections),
    )


def _walk_forward_splits(dataset: VolatilityDataset) -> list[PurgedSplit]:
    """Tre test finali consecutivi floor(10% N); validation ceil(15% storia)."""
    length = len(dataset.target_volatility)
    size = length // 10
    if not size:
        raise InsufficientVolatilityData(length, 10)
    return [
        _purged_split(dataset, (0, start - max(1, int(np.ceil(.15 * start))), start, start + size))
        for start in range(length - 3 * size, length, size)
    ]


def _summarize_walk_forward(metrics: pd.DataFrame) -> pd.DataFrame:
    """Deviazione campionaria (ddof=1); i pari merito contano ciascuno una vittoria."""
    def scaled_stat(series, statistic):
        valid = series.dropna().to_numpy(dtype=float)
        if not len(valid) or (statistic == "std" and len(valid) < 2):
            return np.nan
        multiplier = 1.0
        if statistic == "std":
            # Preserve ulp-sized differences before normalization, as in R².
            with np.errstate(over="ignore"):
                shifted = valid - valid[0]
            if not np.isfinite(shifted).all():
                shifted = valid / 2 - valid[0] / 2
                multiplier = 2.0
            valid = shifted
        scale = float(np.max(np.abs(valid)))
        if not scale:
            return 0.0
        normalized = valid / scale
        factor = np.mean(normalized) if statistic == "mean" else np.std(normalized, ddof=1)
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(scale * factor * multiplier)
        return value if np.isfinite(value) else np.nan

    values = metrics.copy()
    values.loc[~np.isfinite(values.value), "value"] = np.nan
    contest = values.groupby(["fold", "task", "metric"])["value"]
    lower = values.metric.isin(("brier", "mae", "rmse"))
    best = contest.transform("min").where(lower, contest.transform("max"))
    values["win"] = values.value.notna() & values.value.eq(best)
    return values.groupby(["task", "group", "model", "metric"], sort=False).agg(
        mean=("value", lambda series: scaled_stat(series, "mean")),
        std=("value", lambda series: scaled_stat(series, "std")),
        folds_valid=("value", "count"), wins=("win", "sum"),
    ).reset_index()


def _walk_forward_tables(dataset: VolatilityDataset) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics, predictions = [], []
    for fold, split in enumerate(_walk_forward_splits(dataset), 1):
        result = _evaluate_volatility_split(dataset, split)
        audit = {"fold": fold, "threshold": result.threshold}
        for row in split.boundaries.to_dict("records"):
            audit.update({f"{row['partition']}_{key}": value for key, value in row.items()
                          if key not in ("partition", "candidate_indices", "kept_indices", "purged_indices")})
        selections = result.selected_c.set_index("group")
        alphas = result.selected_alpha.set_index("group")
        for task, table, names in (
            ("classificazione", result.classification_metrics, _CLASSIFICATION_METRICS),
            ("regressione", result.regression_metrics, _REGRESSION_METRICS),
        ):
            for row in table.to_dict("records"):
                c = selections.loc[row["group"], "C"] if row["model"] == "logistic_regression" else np.nan
                ridge_audit = alphas.loc[row["group"], ["alpha", "validation_rmse", "target_transform", "smearing_factor"]].to_dict() if row["model"] == "ridge_regression" else {}
                for metric in names:
                    metrics.append({**audit, **ridge_audit, "task": task, "group": row["group"], "model": row["model"],
                                    "metric": metric, "value": row[metric], "stato": row["stato"], "C": c})
        predictions.append(result.predictions.assign(fold=fold))
    tidy = pd.DataFrame(metrics)
    return tidy, _summarize_walk_forward(tidy), pd.concat(predictions, ignore_index=True)


def _primary_selection(summary, task, metric, model, baseline_groups):
    # All primary means must cover the same three walk-forward test periods.
    scores = summary[(summary.task == task) & (summary.metric == metric) & (summary.folds_valid == 3)]
    eligible = scores[(scores.model == model) & np.isfinite(scores["mean"])]
    baselines = scores[scores.group.isin(baseline_groups) & np.isfinite(scores["mean"])]
    selected = eligible.sort_values(["mean", "group"], kind="stable").iloc[0] if len(eligible) else None
    baseline = float(baselines["mean"].min()) if len(baselines) else np.nan
    return selected, baseline


def _current_forecast(dataset: VolatilityDataset, interval: str, summary: pd.DataFrame) -> pd.DataFrame:
    """Tune on purged causal history; preserve its threshold through refit."""
    length = len(dataset.target_volatility)
    split = _current_split(dataset, interval)
    target = dataset.target_volatility.to_numpy(dtype=float)
    threshold = float(np.median(target[split.train])) if len(split.train) else np.nan
    labels = (target > threshold).astype(int)
    selected_class, baseline_brier = _primary_selection(
        summary, "classificazione", "brier", "logistic_regression", ["baseline_prevalenza"],
    )
    selected_reg, baseline_rmse = _primary_selection(
        summary, "regressione", "rmse", "ridge_regression", ["baseline_media", "baseline_persistenza"],
    )
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    rows = []
    decision_time = dataset.latest_decision_time
    if decision_time is None:
        decision_time = dataset.latest_feature_time + step
    for group, features in dataset.features.items():
        probability, predicted, _, _, c_audit, alpha_audit, ridge_audit = _fit_selected_models(
            features, labels, target, split.train, split.validation_origins, np.arange(length),
            dataset.latest_features[group], _m.LOGISTIC_C_GRID, _m.RIDGE_ALPHA_GRID, "log_volatility")
        classification_status, regression_status = c_audit["stato"], alpha_audit["stato"]
        if not len(split.train):
            classification_status = regression_status = "not_evaluable_insufficient_history"
        row = {
            "group": group, "probability": float(probability[0]), "threshold": threshold,
            "predicted_volatility": float(predicted[0]), "C": c_audit["C"],
            "validation_brier": c_audit["validation_brier"], **ridge_audit,
            "tuning_threshold": threshold, "tuning_train_rows": len(split.train),
            "tuning_validation_rows": len(split.validation),
            "validation_origins": len(split.validation_origins), "fit_rows": length,
            "classification_fit_rows": int(c_audit["refit_rows"]),
            "regression_fit_rows": int(alpha_audit["refit_rows"]),
            "baseline_probability": float(labels.mean()) if np.isfinite(threshold) else np.nan,
            "feature_time": dataset.latest_feature_time, "decision_time": decision_time,
            "future_start_time": decision_time,
            "future_end_time": decision_time + dataset.horizon_steps * step,
            "classification_status": classification_status, "regression_status": regression_status,
        }
        for suffix, italian, selected, baseline in (
            ("classification", "classificazione", selected_class, baseline_brier),
            ("regression", "regressione", selected_reg, baseline_rmse),
        ):
            chosen = selected is not None and group == selected["group"]
            score = float(selected["mean"]) if chosen else np.nan
            status = "ok" if selected is not None and np.isfinite(baseline) else "not_evaluable_walk_forward"
            row.update({f"selected_{suffix}": chosen, f"selected_{suffix}_score": score,
                        f"baseline_{suffix}_score": baseline, f"comparison_{suffix}_status": status,
                        f"supera_baseline_{italian}": bool(chosen and np.isfinite(baseline) and score < baseline)})
        # Se selezionata per entrambi i compiti deve superarli entrambi; una
        # responsabilità non assegnata non invalida il confronto dell'altra.
        row["supera_baseline"] = bool(
            (row["selected_classification"] or row["selected_regression"])
            and (not row["selected_classification"] or row["supera_baseline_classificazione"])
            and (not row["selected_regression"] or row["supera_baseline_regressione"])
        )
        row["stato"] = f"classificazione: {classification_status}; regressione: {regression_status}"
        rows.append(row)
    return pd.DataFrame(rows)


def run_volatility_analysis(
    frame: pd.DataFrame, interval: str, window_size: int = 256, min_supervised_rows: int = 512,
    *, feature_version: FeatureVersion = "multiscale", feature_store: FeatureStore | None = None,
) -> VolatilityAnalysisResult:
    """Analisi descrittiva fuori campione e stima della volatilità a sette giorni."""
    if isinstance(min_supervised_rows, (bool, np.bool_)) or not isinstance(min_supervised_rows, (int, np.integer)) or min_supervised_rows < 10:
        raise ValueError("min_supervised_rows deve essere un intero almeno pari a 10.")
    try:
        targets = build_volatility_targets(frame, interval, window_size)
    except InsufficientVolatilityData:
        raise InsufficientVolatilityData(0, min_supervised_rows) from None
    available = len(targets.realized_volatility)
    if available < min_supervised_rows:
        raise InsufficientVolatilityData(available, min_supervised_rows)
    dataset = build_volatility_dataset(frame, interval, window_size,
                                       feature_version=feature_version, feature_store=feature_store)
    holdout = run_volatility_holdout(dataset)
    metrics, summary, predictions = _walk_forward_tables(dataset)
    result = VolatilityAnalysisResult(
        interval, window_size, dataset.horizon_steps, available, holdout,
        metrics, summary, predictions, _current_forecast(dataset, interval, summary), "",
    )
    return replace(result, conclusion=summarize_volatility(result))


def summarize_volatility(result: VolatilityAnalysisResult) -> str:
    """Conclusione dinamica derivata esclusivamente dalle tabelle del risultato."""
    messages = []
    for task, suffix, metric in (("classificazione", "classification", "Brier"), ("regressione", "regression", "RMSE")):
        selected = result.current_forecast[result.current_forecast[f"selected_{suffix}"]]
        if selected.empty:
            messages.append(f"Per la {task} nessun gruppo è selezionabile: confronto walk-forward non valutabile; non supera la baseline.")
            continue
        row = selected.iloc[0]
        comparison = "supera" if row[f"supera_baseline_{task}"] else "non supera"
        if row[f"comparison_{suffix}_status"] != "ok":
            comparison += " (confronto non valutabile)"
        messages.append(
            f"Per la {task} è selezionato il gruppo {row['group']} "
            f"({metric} medio walk-forward {row[f'selected_{suffix}_score']:.4g}); "
            f"{comparison} la baseline (valore {row[f'baseline_{suffix}_score']:.4g})."
        )
        if row[f"{suffix}_status"] != "ok":
            messages.append(f"La stima corrente di {task} non è valutabile ({row[f'{suffix}_status']}).")
    messages.append("Volatilità alta non indica crescita o diminuzione del prezzo. Queste stime non garantiscono risultati futuri e non sono consigli finanziari.")
    return " ".join(messages)

"""Causal Fourier activity and Morlet scattering preprocessing for volatility."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import INTERVAL_MS
from .scattering import WST_FEATURE_NAMES, extract_wst_feature_frame, window_log_returns
from .volatility import (
    TRADITIONAL_FEATURE_NAMES,
    VolatilityDataset,
    _frame_signature,
    build_volatility_targets,
    extract_traditional_features,
)


FOURIER_ACTIVITY_SCALES: tuple[int, ...] = (32, 64, 128, 256)
_FOURIER_ACTIVITY_SUFFIXES: tuple[str, ...] = (
    "fourier_dominant_frequency_nyquist",
    "fourier_dominant_power",
    "fourier_power_low",
    "fourier_power_mid",
    "fourier_power_high",
    "fourier_centroid",
    "fourier_entropy",
)
FOURIER_ACTIVITY_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"w{scale}_{suffix}"
    for scale in FOURIER_ACTIVITY_SCALES
    for suffix in _FOURIER_ACTIVITY_SUFFIXES
)
FOURIER_WAVELET_VOLATILITY_GROUPS: tuple[str, ...] = (
    "tradizionali",
    "tradizionali_fourier",
    "tradizionali_scattering",
    "tradizionali_fourier_scattering",
)


@dataclass(frozen=True)
class FourierWaveletFeatureStore:
    """Aligned causal features for every 256-candle origin."""

    traditional: pd.DataFrame
    fourier: pd.DataFrame
    scattering: pd.DataFrame
    feature_open_times: pd.Series
    decision_times: pd.Series
    interval: str
    window_size: int
    frame_signature: str

    def groups(self) -> dict[str, pd.DataFrame]:
        groups = {
            "tradizionali": self.traditional,
            "tradizionali_fourier": pd.concat(
                [self.traditional, self.fourier], axis=1
            ),
            "tradizionali_scattering": pd.concat(
                [self.traditional, self.scattering], axis=1
            ),
            "tradizionali_fourier_scattering": pd.concat(
                [self.traditional, self.fourier, self.scattering], axis=1
            ),
        }
        for frame in groups.values():
            if not frame.columns.is_unique:
                raise ValueError("I gruppi Fourier/Wavelet contengono colonne duplicate.")
        return groups


def _fourier_activity_scale(activity: np.ndarray, scale: int) -> dict[str, float]:
    prefix = f"w{scale}_fourier_"
    names = {
        prefix + "dominant_frequency_nyquist": 0.0,
        prefix + "dominant_power": 0.0,
        prefix + "power_low": 0.0,
        prefix + "power_mid": 0.0,
        prefix + "power_high": 0.0,
        prefix + "centroid": 0.0,
        prefix + "entropy": 0.0,
    }
    signal = np.asarray(activity[-scale:], dtype=float)
    tapered = (signal - np.mean(signal)) * np.hanning(scale)
    powers = np.abs(np.fft.rfft(tapered, norm="ortho")[1:]) ** 2
    if len(powers) > 1:
        powers[:-1] *= 2.0
    total = float(np.sum(powers))
    if not np.isfinite(total) or total <= 0.0:
        return names
    powers /= total
    frequencies = np.arange(1, scale // 2 + 1, dtype=float) / (scale / 2)
    dominant = int(np.argmax(powers))
    names[prefix + "dominant_frequency_nyquist"] = float(frequencies[dominant])
    names[prefix + "dominant_power"] = float(powers[dominant])
    for label, lower, upper in (
        ("low", 0.0, 1 / 8),
        ("mid", 1 / 8, 1 / 2),
        ("high", 1 / 2, 1.0),
    ):
        mask = (frequencies > lower) & (frequencies <= upper)
        names[prefix + f"power_{label}"] = float(np.sum(powers[mask]))
    names[prefix + "centroid"] = float(np.dot(frequencies, powers))
    positive = powers[powers > 0]
    names[prefix + "entropy"] = float(
        -np.sum(positive * np.log(positive)) / np.log(scale / 2)
    )
    return names


def extract_fourier_activity_features(window: pd.DataFrame) -> dict[str, float]:
    """Summarize spectral shape of absolute returns over four trailing scales."""

    activity = np.abs(window_log_returns(window))
    features: dict[str, float] = {}
    for scale in FOURIER_ACTIVITY_SCALES:
        features.update(_fourier_activity_scale(activity, scale))
    values = np.asarray(list(features.values()), dtype=float)
    if tuple(features) != FOURIER_ACTIVITY_FEATURE_NAMES or not np.isfinite(values).all():
        raise ValueError("Le caratteristiche Fourier devono essere ordinate, finite e complete.")
    return features


def _validated_frame_times(
    frame: pd.DataFrame, interval: str, window_size: int
) -> pd.Series:
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or int(window_size) != 256
    ):
        raise ValueError("window_size deve essere l'intero 256.")
    if interval not in INTERVAL_MS:
        raise ValueError("Intervallo non supportato: usare 1h, 4h oppure 1d.")
    columns = ("open_time", "open", "high", "low", "close", "volume")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}.")
    if len(frame) < 256:
        raise ValueError("Servono almeno 256 candele per il preprocessing.")
    values = frame[list(columns[1:])].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV deve contenere valori finiti e strettamente positivi.")
    times = pd.Series(pd.to_datetime(frame["open_time"], utc=True, errors="raise"))
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    if (
        times.isna().any()
        or times.duplicated().any()
        or not times.is_monotonic_increasing
        or (times.diff().iloc[1:] != step).any()
    ):
        raise ValueError("I timestamp devono essere unici, crescenti, regolari e compatibili.")
    return times.reset_index(drop=True)


def _validate_feature_frame(
    frame: pd.DataFrame,
    *,
    expected_names: tuple[str, ...],
    expected_rows: int,
    label: str,
) -> pd.DataFrame:
    values = frame.reset_index(drop=True).copy(deep=True)
    if tuple(values.columns) != expected_names or len(values) != expected_rows:
        raise ValueError(f"Schema o numero di righe {label} incompatibile.")
    numeric = values.to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not values.columns.is_unique:
        raise ValueError(f"Le caratteristiche {label} devono essere finite e uniche.")
    return values


def build_fourier_wavelet_feature_store(
    frame: pd.DataFrame,
    interval: str,
    window_size: int = 256,
    *,
    batch_size: int = 128,
) -> FourierWaveletFeatureStore:
    """Extract traditional, Fourier and Morlet features once per causal origin."""

    times = _validated_frame_times(frame, interval, window_size)
    expected_rows = len(frame) - 255
    traditional_rows: list[dict[str, float]] = []
    fourier_rows: list[dict[str, float]] = []
    for end in range(255, len(frame)):
        window = frame.iloc[end - 255 : end + 1]
        traditional_rows.append(extract_traditional_features(window, interval))
        fourier_rows.append(extract_fourier_activity_features(window))
    traditional = _validate_feature_frame(
        pd.DataFrame(traditional_rows),
        expected_names=TRADITIONAL_FEATURE_NAMES,
        expected_rows=expected_rows,
        label="tradizionali",
    )
    fourier = _validate_feature_frame(
        pd.DataFrame(fourier_rows),
        expected_names=FOURIER_ACTIVITY_FEATURE_NAMES,
        expected_rows=expected_rows,
        label="Fourier",
    )
    scattering = _validate_feature_frame(
        extract_wst_feature_frame(frame, window_size=256, batch_size=batch_size),
        expected_names=WST_FEATURE_NAMES,
        expected_rows=expected_rows,
        label="Wavelet Scattering",
    )
    feature_times = times.iloc[255:].reset_index(drop=True).rename("feature_time")
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    return FourierWaveletFeatureStore(
        traditional=traditional,
        fourier=fourier,
        scattering=scattering,
        feature_open_times=feature_times,
        decision_times=(feature_times + step).rename("decision_time"),
        interval=interval,
        window_size=256,
        frame_signature=_frame_signature(frame),
    )


def build_fourier_wavelet_volatility_dataset(
    frame: pd.DataFrame,
    interval: str,
    window_size: int = 256,
    *,
    feature_store: FourierWaveletFeatureStore | None = None,
) -> VolatilityDataset:
    """Align all preprocessing groups with the existing seven-day RV target."""

    if feature_store is not None and (
        feature_store.interval != interval
        or feature_store.window_size != window_size
    ):
        raise ValueError(
            "FourierWaveletFeatureStore incompatibile con intervallo o window_size 256."
        )
    _validated_frame_times(frame, interval, window_size)
    if feature_store is None:
        store = build_fourier_wavelet_feature_store(frame, interval, window_size)
    else:
        store = feature_store
        if (
            store.interval != interval
            or store.window_size != 256
            or store.frame_signature != _frame_signature(frame)
        ):
            raise ValueError("FourierWaveletFeatureStore incompatibile con i dati richiesti.")
    groups = store.groups()
    expected_rows = len(frame) - 255
    if any(len(values) != expected_rows for values in groups.values()):
        raise ValueError("FourierWaveletFeatureStore incompatibile con il numero di origini.")
    targets = build_volatility_targets(frame, interval, window_size=256)
    labelled_rows = len(targets.realized_volatility)
    features = {
        name: values.iloc[:labelled_rows].reset_index(drop=True)
        for name, values in groups.items()
    }
    latest = {
        name: values.iloc[[-1]].reset_index(drop=True)
        for name, values in groups.items()
    }
    return VolatilityDataset(
        features=features,
        target_volatility=pd.Series(targets.realized_volatility, name="target_volatility"),
        target_log_volatility=pd.Series(
            np.log(targets.realized_volatility + 1e-12),
            name="target_log_volatility",
        ),
        feature_times=store.feature_open_times.iloc[:labelled_rows].reset_index(drop=True),
        target_end_times=pd.Series(targets.target_end_times, name="target_end_time"),
        latest_features=latest,
        latest_feature_time=pd.to_datetime(
            targets.latest_window["open_time"].iloc[-1], utc=True
        ),
        horizon_steps=targets.horizon_steps,
        window_size=256,
        decision_times=store.decision_times.iloc[:labelled_rows].reset_index(drop=True),
        latest_decision_time=store.decision_times.iloc[-1],
    )

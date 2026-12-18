"""Wavelet Scattering 1D causale per le feature predittive.

Questo modulo congela la configurazione Kymatio e costruisce la mappatura dei
cammini usando soltanto i metadati dei filtri, mai prezzi o target futuri.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import warnings

import kymatio
from kymatio.numpy import Scattering1D
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScatteringConfig:
    shape: int
    J: int
    Q: tuple[int, int]
    T: int
    max_order: int
    oversampling: int = 1


class ScatteringCompatibilityError(RuntimeError):
    """La versione Kymatio non soddisfa il contratto WST congelato."""


MAIN_WST_CONFIG = ScatteringConfig(256, 5, (2, 1), 32, 2, 1)
WST_EPSILON = 1e-12
_REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = (
    "open_time", "open", "high", "low", "close", "volume",
)
_WST_OUTPUT_LENGTH = 16

ENERGY_PERIOD_BANDS: tuple[tuple[float, float], ...] = (
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.0),
    (16.0, 32.0),
    (32.0, 64.0),
    (64.0, np.inf),
)
S2_CARRIER_BANDS: tuple[tuple[float, float], ...] = (
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.0),
)
S2_MODULATION_BANDS: tuple[tuple[float, float], ...] = (
    (16.0, 64.0),
    (64.0, np.inf),
)
FIRST_ORDER_TARGET_PERIODS: tuple[float, ...] = tuple(
    float(value) for value in 2 ** (1 + np.arange(10, dtype=float) / 2)
)

WST_FEATURE_NAMES: tuple[str, ...] = (
    "wst_energy_period_2_4",
    "wst_energy_period_4_8",
    "wst_energy_period_8_16",
    "wst_energy_period_16_32",
    "wst_energy_period_32_64",
    "wst_energy_period_64_plus",
    "wst_entropy_scale_full",
    "wst_entropy_scale_recent_quarter",
    "wst_entropy_time_quarters",
    "wst_entropy_s2_cells",
    "wst_concentration_hhi",
    "wst_concentration_max_scale_share",
    "wst_concentration_top2_scale_share",
    "wst_concentration_top10_path_share",
    "wst_recent_energy_log_ratio_total",
    "wst_recent_energy_log_ratio_fine",
    "wst_recent_energy_log_ratio_mid",
    "wst_recent_energy_log_ratio_coarse",
    *(f"wst_s1_target_{index:02d}" for index in range(10)),
    "wst_s2_carrier_2_4_mod_medium",
    "wst_s2_carrier_2_4_mod_long",
    "wst_s2_carrier_4_8_mod_medium",
    "wst_s2_carrier_4_8_mod_long",
    "wst_s2_carrier_8_16_mod_medium",
    "wst_s2_carrier_8_16_mod_long",
)


@dataclass(frozen=True)
class ScatteringLayout:
    first_order_indices: tuple[int, ...]
    first_order_periods: tuple[float, ...]
    first_order_targets: tuple[float, ...]
    energy_band_indices: tuple[tuple[int, ...], ...]
    second_order_cells: tuple[tuple[int, ...], ...]
    parent_first_order_by_second: tuple[int, ...]
    all_first_order_indices: tuple[int, ...]
    all_second_order_indices: tuple[int, ...]


def _config_payload(config: ScatteringConfig) -> dict[str, object]:
    payload = asdict(config)
    payload["Q"] = list(config.Q)
    payload["out_type"] = "list"
    return payload


@lru_cache(maxsize=None)
def _get_scattering(config: ScatteringConfig):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            transform = Scattering1D(
                J=config.J,
                shape=config.shape,
                Q=config.Q,
                T=config.T,
                max_order=config.max_order,
                oversampling=config.oversampling,
                out_type="list",
            )
        except Exception as exc:  # pragma: no cover - depends on Kymatio build
            raise ScatteringCompatibilityError(
                f"Kymatio non accetta la configurazione WST: {exc}"
            ) from exc
    support_warnings = [
        str(item.message) for item in captured
        if "support" in str(item.message).lower() or "border" in str(item.message).lower()
    ]
    if support_warnings:
        raise ScatteringCompatibilityError(
            "Supporto del segnale insufficiente per evitare effetti di bordo: "
            + "; ".join(support_warnings)
        )
    return transform


def _finite_period(xi: float, *, path: int, order: int) -> float:
    if not np.isfinite(xi) or xi <= 0:
        raise ScatteringCompatibilityError(
            f"Frequenza centrale non valida nel cammino {path} di ordine {order}."
        )
    return float(1.0 / xi)


@lru_cache(maxsize=None)
def get_scattering_layout(
    config: ScatteringConfig = MAIN_WST_CONFIG,
) -> ScatteringLayout:
    """Costruisce il layout fisso dei cammini dal solo filter bank Kymatio."""

    transform = _get_scattering(config)
    try:
        metadata = transform.meta()
        orders = np.asarray(metadata["order"], dtype=int)
        xis = np.asarray(metadata["xi"], dtype=float)
        keys = tuple(tuple(int(value) for value in key) for key in metadata["key"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ScatteringCompatibilityError(
            "Metadati Kymatio incompleti: servono order, xi e key."
        ) from exc
    if xis.ndim != 2 or len(orders) != len(xis) or len(keys) != len(orders):
        raise ScatteringCompatibilityError("Forma dei metadati Kymatio non compatibile.")

    first = tuple(int(index) for index in np.flatnonzero(orders == 1))
    second = tuple(int(index) for index in np.flatnonzero(orders == 2))
    if len(first) < len(FIRST_ORDER_TARGET_PERIODS):
        raise ScatteringCompatibilityError(
            "Cammini di primo ordine insufficienti: ne servono almeno dieci."
        )
    first_periods = np.array(
        [_finite_period(xis[index, 0], path=index, order=1) for index in first]
    )

    targets = np.asarray(FIRST_ORDER_TARGET_PERIODS)
    available = list(range(len(first)))
    selected_columns: list[int] = []
    for target in targets:
        column = min(
            available,
            key=lambda candidate: (
                abs(np.log(first_periods[candidate] / target)),
                first[candidate],
            ),
        )
        selected_columns.append(column)
        available.remove(column)
    selected_indices = tuple(first[column] for column in selected_columns)
    selected_periods = tuple(float(first_periods[column]) for column in selected_columns)
    if len(set(selected_indices)) != len(targets):
        raise ScatteringCompatibilityError("La selezione dei cammini S1 non e univoca.")

    energy_bands = tuple(
        tuple(index for index, period in zip(first, first_periods)
              if lower <= period < upper)
        for lower, upper in ENERGY_PERIOD_BANDS
    )
    if any(not indices for indices in energy_bands):
        raise ScatteringCompatibilityError(
            "Una o piu bande energetiche non contengono cammini di primo ordine."
        )

    first_by_key = {keys[index]: index for index in first}
    parents = [-1] * len(orders)
    cells: list[tuple[int, ...]] = []
    second_periods: dict[int, tuple[float, float]] = {}
    for index in second:
        if len(keys[index]) != 2:
            raise ScatteringCompatibilityError("Chiave di un cammino S2 non valida.")
        parent = first_by_key.get((keys[index][0],))
        if parent is None:
            raise ScatteringCompatibilityError("Cammino S2 privo del genitore S1.")
        parents[index] = parent
        second_periods[index] = (
            _finite_period(xis[index, 0], path=index, order=2),
            _finite_period(xis[index, 1], path=index, order=2),
        )
    for carrier_lower, carrier_upper in S2_CARRIER_BANDS:
        for modulation_lower, modulation_upper in S2_MODULATION_BANDS:
            cell = tuple(
                index for index in second
                if carrier_lower <= second_periods[index][0] < carrier_upper
                and modulation_lower <= second_periods[index][1] < modulation_upper
            )
            cells.append(cell)
    if len(cells) != 6 or any(not cell for cell in cells):
        raise ScatteringCompatibilityError(
            "Le sei celle di interazione S2 devono contenere cammini reali."
        )

    return ScatteringLayout(
        first_order_indices=selected_indices,
        first_order_periods=selected_periods,
        first_order_targets=tuple(float(value) for value in targets),
        energy_band_indices=energy_bands,
        second_order_cells=tuple(cells),
        parent_first_order_by_second=tuple(parents),
        all_first_order_indices=first,
        all_second_order_indices=second,
    )


def scattering_runtime_metadata() -> dict[str, object]:
    """Metadati JSON-serializzabili della trasformata effettivamente usata."""

    layout = get_scattering_layout()
    return {
        "kymatio_version": str(kymatio.__version__),
        "backend": "numpy",
        "dtype": "float64",
        "main_config": _config_payload(MAIN_WST_CONFIG),
        "feature_count": len(WST_FEATURE_NAMES),
        "feature_names": list(WST_FEATURE_NAMES),
        "first_order_targets": list(layout.first_order_targets),
        "first_order_selected_indices": list(layout.first_order_indices),
        "first_order_selected_periods": list(layout.first_order_periods),
        "energy_band_indices": [list(indices) for indices in layout.energy_band_indices],
        "second_order_cells": [list(indices) for indices in layout.second_order_cells],
    }


def _validate_ohlcv(frame: pd.DataFrame, *, exact_length: int | None = None) -> pd.Series:
    """Valida un frame senza riordinarlo, correggerlo o modificarlo."""

    if exact_length is not None and len(frame) != exact_length:
        raise ValueError(f"La finestra deve contenere esattamente {exact_length} righe.")
    missing = set(_REQUIRED_OHLCV_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Colonne OHLCV mancanti: {', '.join(sorted(missing))}.")
    values = frame[list(_REQUIRED_OHLCV_COLUMNS[1:])].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLCV deve contenere valori finiti e strettamente positivi.")
    times = pd.to_datetime(frame["open_time"], utc=True, errors="raise")
    differences = times.diff().iloc[1:]
    if (
        times.isna().any()
        or times.duplicated().any()
        or not times.is_monotonic_increasing
        or len(differences) == 0
        or differences.nunique(dropna=False) != 1
        or differences.iloc[0] <= pd.Timedelta(0)
    ):
        raise ValueError("I timestamp devono essere validi, crescenti, unici e regolari.")
    return times


def window_log_returns(window: pd.DataFrame) -> np.ndarray:
    """Costruisce i 256 rendimenti causali usati dalla WST.

    Il primo valore e il rendimento open-to-close della prima candela della
    finestra. I restanti 255 sono rendimenti close-to-close interni alla
    finestra. Non viene applicata una normalizzazione dipendente dalla finestra.
    """

    _validate_ohlcv(window, exact_length=MAIN_WST_CONFIG.shape)
    opens = window["open"].to_numpy(dtype=np.float64, copy=True)
    closes = window["close"].to_numpy(dtype=np.float64, copy=True)
    returns = np.empty(MAIN_WST_CONFIG.shape, dtype=np.float64)
    returns[0] = np.log(closes[0] / opens[0])
    returns[1:] = np.diff(np.log(closes))
    if not np.isfinite(returns).all():
        raise ValueError("I rendimenti logaritmici devono essere finiti.")
    return returns


def _transform_signals(signals: np.ndarray) -> tuple[np.ndarray, ...]:
    """Applica una sola volta la WST a un batch ``(batch, 256)``."""

    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != MAIN_WST_CONFIG.shape:
        raise ValueError("Il batch WST deve avere forma (batch, 256).")
    if not np.isfinite(values).all():
        raise ValueError("Il batch WST contiene rendimenti non finiti.")
    output = _get_scattering(MAIN_WST_CONFIG)(values)
    coefficients: list[np.ndarray] = []
    for path in output:
        if not isinstance(path, dict) or "coef" not in path:
            raise ScatteringCompatibilityError("Output Kymatio privo dei coefficienti attesi.")
        coefficient = np.asarray(path["coef"], dtype=np.float64)
        if coefficient.shape != (len(values), _WST_OUTPUT_LENGTH):
            raise ScatteringCompatibilityError(
                "Ogni cammino WST deve produrre 16 posizioni temporali per segnale."
            )
        if not np.isfinite(coefficient).all():
            raise ScatteringCompatibilityError("Kymatio ha prodotto coefficienti non finiti.")
        coefficients.append(coefficient)
    return tuple(coefficients)


def _stack_paths(
    coefficients: tuple[np.ndarray, ...] | list[np.ndarray],
    indices: tuple[int, ...],
) -> np.ndarray:
    if not indices:
        raise ScatteringCompatibilityError("Un aggregato WST non puo essere vuoto.")
    try:
        stacked = np.stack([np.asarray(coefficients[index], dtype=np.float64)
                            for index in indices], axis=1)
    except (IndexError, ValueError) as exc:
        raise ScatteringCompatibilityError("Coefficienti WST incompatibili con il layout.") from exc
    if stacked.ndim != 3 or stacked.shape[2] != _WST_OUTPUT_LENGTH:
        raise ScatteringCompatibilityError(
            "I coefficienti WST devono avere forma (batch, cammini, 16)."
        )
    return stacked


def _normalized_entropy(energies: np.ndarray) -> np.ndarray:
    """Entropia di Shannon in [0, 1], con convenzione zero per energia nulla."""

    values = np.asarray(energies, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Le energie per l'entropia devono essere bidimensionali.")
    count = values.shape[1]
    if count <= 1:
        return np.zeros(values.shape[0], dtype=np.float64)
    totals = values.sum(axis=1, keepdims=True)
    shares = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    terms = np.zeros_like(shares)
    positive = shares > 0
    terms[positive] = shares[positive] * np.log(shares[positive])
    return -terms.sum(axis=1) / np.log(float(count))


def _mean_square(
    coefficients: tuple[np.ndarray, ...] | list[np.ndarray],
    indices: tuple[int, ...],
    time_slice: slice = slice(None),
) -> np.ndarray:
    paths = _stack_paths(coefficients, indices)[:, :, time_slice]
    return np.mean(np.square(paths), axis=(1, 2))


def _features_from_coefficients(
    coefficients: tuple[np.ndarray, ...] | list[np.ndarray],
    layout: ScatteringLayout | None = None,
) -> np.ndarray:
    """Riduce i cammini Kymatio nelle 34 feature congelate."""

    layout = get_scattering_layout() if layout is None else layout
    if not coefficients:
        raise ScatteringCompatibilityError("Kymatio non ha prodotto cammini.")
    first = np.asarray(coefficients[0], dtype=np.float64)
    if first.ndim != 2 or first.shape[1] != _WST_OUTPUT_LENGTH:
        raise ScatteringCompatibilityError("Output WST con forma temporale inattesa.")
    batch = first.shape[0]
    for coefficient in coefficients:
        array = np.asarray(coefficient, dtype=np.float64)
        if array.shape != (batch, _WST_OUTPUT_LENGTH) or not np.isfinite(array).all():
            raise ScatteringCompatibilityError("Cammini WST con forma o valori incompatibili.")

    # 1) Sei energie per banda di periodo S1.
    scale_energy = np.column_stack([
        _mean_square(coefficients, indices) for indices in layout.energy_band_indices
    ])
    logged_scale_energy = np.log(WST_EPSILON + scale_energy)

    # 2) Quattro entropie normalizzate.
    recent_scale_energy = np.column_stack([
        _mean_square(coefficients, indices, slice(12, 16))
        for indices in layout.energy_band_indices
    ])
    quarter_energy = np.column_stack([
        _mean_square(coefficients, layout.all_first_order_indices, slice(start, start + 4))
        for start in (0, 4, 8, 12)
    ])
    s2_cell_energy = np.column_stack([
        _mean_square(coefficients, indices) for indices in layout.second_order_cells
    ])
    entropies = np.column_stack([
        _normalized_entropy(scale_energy),
        _normalized_entropy(recent_scale_energy),
        _normalized_entropy(quarter_energy),
        _normalized_entropy(s2_cell_energy),
    ])

    # 3) Quattro misure di concentrazione energetica.
    scale_totals = scale_energy.sum(axis=1, keepdims=True)
    scale_shares = np.divide(
        scale_energy, scale_totals, out=np.zeros_like(scale_energy), where=scale_totals > 0
    )
    sorted_scale_shares = np.sort(scale_shares, axis=1)
    all_paths = (*layout.all_first_order_indices, *layout.all_second_order_indices)
    path_values = _stack_paths(coefficients, all_paths)
    path_energy = np.mean(np.square(path_values), axis=2)
    path_totals = path_energy.sum(axis=1)
    retained = int(np.ceil(0.1 * len(all_paths)))
    top_path_energy = np.sort(path_energy, axis=1)[:, -retained:].sum(axis=1)
    top_path_share = np.divide(
        top_path_energy,
        path_totals,
        out=np.zeros(batch, dtype=np.float64),
        where=path_totals > 0,
    )
    concentrations = np.column_stack([
        np.square(scale_shares).sum(axis=1),
        sorted_scale_shares[:, -1],
        sorted_scale_shares[:, -2:].sum(axis=1),
        top_path_share,
    ])

    # 4) Log-rapporti di energia recente: totale, fine, media, grossolana.
    recent_groups = (
        layout.all_first_order_indices,
        tuple(index for band in layout.energy_band_indices[:2] for index in band),
        tuple(index for band in layout.energy_band_indices[2:4] for index in band),
        tuple(index for band in layout.energy_band_indices[4:] for index in band),
    )
    recent_ratios = np.column_stack([
        np.log(WST_EPSILON + _mean_square(coefficients, indices, slice(12, 16)))
        - np.log(WST_EPSILON + _mean_square(coefficients, indices, slice(8, 12)))
        for indices in recent_groups
    ])

    # 5) Dieci coefficienti S1 associati ai periodi-obiettivo congelati.
    selected_s1 = _stack_paths(coefficients, layout.first_order_indices)
    s1_features = np.log(WST_EPSILON + np.mean(np.abs(selected_s1), axis=2))

    # 6) Sei interazioni S2 normalizzate sul rispettivo genitore S1.
    s2_features: list[np.ndarray] = []
    for cell in layout.second_order_cells:
        per_path: list[np.ndarray] = []
        for index in cell:
            parent = layout.parent_first_order_by_second[index]
            if parent < 0:
                raise ScatteringCompatibilityError("Cammino S2 senza genitore S1 valido.")
            child_values = np.asarray(coefficients[index], dtype=np.float64)
            parent_values = np.asarray(coefficients[parent], dtype=np.float64)
            log_ratio = (
                np.log(WST_EPSILON + np.abs(child_values))
                - np.log(WST_EPSILON + np.abs(parent_values))
            )
            per_path.append(np.median(log_ratio, axis=1))
        s2_features.append(np.median(np.column_stack(per_path), axis=1))

    result = np.column_stack([
        logged_scale_energy,
        entropies,
        concentrations,
        recent_ratios,
        s1_features,
        np.column_stack(s2_features),
    ])
    if result.shape != (batch, len(WST_FEATURE_NAMES)):
        raise ScatteringCompatibilityError("Il riduttore WST non ha prodotto 34 feature.")
    if not np.isfinite(result).all():
        raise ScatteringCompatibilityError("Le feature WST devono essere tutte finite.")
    return result


def extract_wst_features(window: pd.DataFrame) -> dict[str, float]:
    """Estrae le 34 feature ordinate da una singola finestra causale."""

    returns = window_log_returns(window)
    row = _features_from_coefficients(_transform_signals(returns[None, :]))[0]
    return {name: float(value) for name, value in zip(WST_FEATURE_NAMES, row)}


def extract_wst_feature_frame(
    frame: pd.DataFrame,
    window_size: int = 256,
    *,
    batch_size: int = 128,
) -> pd.DataFrame:
    """Estrae in batch una riga WST per ogni origine dalla riga 255 in poi."""

    if isinstance(window_size, (bool, np.bool_)) or window_size != MAIN_WST_CONFIG.shape:
        raise ValueError("window_size deve essere l'intero 256.")
    if (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or batch_size < 1
    ):
        raise ValueError("batch_size deve essere un intero strettamente positivo.")
    if len(frame) < window_size:
        raise ValueError(f"Servono almeno {window_size} righe per estrarre le feature WST.")
    _validate_ohlcv(frame)

    opens = frame["open"].to_numpy(dtype=np.float64, copy=True)
    closes = frame["close"].to_numpy(dtype=np.float64, copy=True)
    log_close = np.log(closes)
    close_returns = np.diff(log_close)
    number_of_windows = len(frame) - window_size + 1
    signals = np.empty((number_of_windows, window_size), dtype=np.float64)
    signals[:, 0] = np.log(closes[:number_of_windows] / opens[:number_of_windows])
    signals[:, 1:] = np.lib.stride_tricks.sliding_window_view(
        close_returns, window_size - 1
    )
    if not np.isfinite(signals).all():
        raise ValueError("I rendimenti logaritmici devono essere finiti.")

    rows: list[np.ndarray] = []
    batch_size = int(batch_size)
    for start in range(0, number_of_windows, batch_size):
        coefficients = _transform_signals(signals[start:start + batch_size])
        rows.append(_features_from_coefficients(coefficients))
    values = np.vstack(rows)
    return pd.DataFrame(values, columns=WST_FEATURE_NAMES)


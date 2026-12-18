"""Validazione degli input e pipeline condivisa dall'app Streamlit."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis import (
    PreparedSignal,
    fourier_peak_stability,
    fourier_spectrum,
    prepare_transform_signal,
)
from .data import (
    INTERVAL_MS,
    BinanceClient,
    ContinuityResult,
    DataRequest,
    MarketDataError,
    fetch_market_data,
    most_recent_contiguous_segment,
    normalized_utc_range,
)
from .forecast import ForecastResult, WalkForwardResult, run_backtest, run_walk_forward
from .direction import (
    DirectionAnalysisResult,
    InsufficientDirectionData,
    run_direction_analysis,
)
from .transforms import (
    compare_transforms,
    haar_detail_regions,
    haar_energy_by_level,
    haar_forward,
)
from .volatility import (
    FeatureStore,
    _frame_signature,
    build_feature_store,
    InsufficientVolatilityData,
    VolatilityAnalysisResult,
    run_volatility_analysis,
)
from .rolling_evaluation import (
    InsufficientRollingEvaluationData,
    RollingEvaluationResult,
    run_rolling_evaluation,
)


CUSTOM_SYMBOL_OPTION = "Coppia personalizzata"


@dataclass(frozen=True)
class AnalysisBundle:
    request: DataRequest
    frame: pd.DataFrame
    metadata: dict[str, Any]
    continuity: ContinuityResult
    prepared: PreparedSignal
    spectrum: pd.DataFrame
    peaks: pd.DataFrame
    stability: pd.DataFrame
    haar_coefficients: np.ndarray
    haar_energy: pd.DataFrame
    haar_regions: pd.DataFrame
    comparison: pd.DataFrame
    reconstructions: dict[tuple[str, float], np.ndarray]
    backtest: ForecastResult
    walk_forward: WalkForwardResult | None
    volatility: VolatilityAnalysisResult | None = None
    volatility_message: str | None = None
    direction: DirectionAnalysisResult | None = None
    direction_message: str | None = None
    rolling_evaluation: RollingEvaluationResult | None = None
    rolling_evaluation_message: str | None = None
    feature_store: FeatureStore | None = None
    data_sha256: str | None = None


def resolve_symbol(preset: str, custom: str) -> str:
    """Restituisce la coppia scelta senza sostituzioni silenziose."""

    if preset == CUSTOM_SYMBOL_OPTION:
        symbol = custom.strip().upper()
        if not symbol:
            raise MarketDataError("Inserire una coppia personalizzata da validare su Binance.")
        return symbol
    return preset.strip().upper()


def estimate_observations(start_date: object, end_date: object, interval: str) -> int:
    """Stima il numero massimo di candele nell'intervallo inclusivo scelto."""

    if interval not in INTERVAL_MS:
        raise MarketDataError("Intervallo non supportato: usare 1h, 4h oppure 1d.")
    start, end_exclusive = normalized_utc_range(start_date, end_date)
    duration_ms = (end_exclusive - start).total_seconds() * 1000
    return int(ceil(duration_ms / INTERVAL_MS[interval]))


def build_request(
    preset: str,
    custom: str,
    interval: str,
    start_date: object,
    end_date: object,
    use_cache: bool,
    max_rows: int = 20_000,
) -> DataRequest:
    """Converte il form in una richiesta normalizzata e ne controlla la dimensione."""

    symbol = resolve_symbol(preset, custom)
    estimate = estimate_observations(start_date, end_date, interval)
    request = DataRequest(
        symbol=symbol,
        interval=interval,
        start_date=str(start_date),
        end_date=str(end_date),
        max_rows=max_rows,
        use_cache=use_cache,
    ).normalized()
    if estimate > request.max_rows:
        formatted_limit = f"{request.max_rows:,}".replace(",", ".")
        raise MarketDataError(
            f"La richiesta può contenere circa {estimate} osservazioni e supera il limite "
            f"di {formatted_limit}. Ridurre le date o scegliere una frequenza più ampia."
        )
    return request


def round_numeric_columns(frame: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """Arrotonda solo le colonne numeriche, lasciando intatti timestamp e testo."""

    rounded = frame.copy()
    numeric_columns = rounded.select_dtypes(include="number").columns
    rounded[numeric_columns] = rounded[numeric_columns].round(decimals)
    return rounded


def _empty_stability_table() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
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
    )


def run_analysis(
    request: DataRequest,
    cache_dir: str | Path = "data/cache",
    client: BinanceClient | None = None,
) -> AnalysisBundle:
    """Esegue una sola volta l'intera analisi sui dati reali ottenuti dalla richiesta."""

    normalized = request.normalized()
    frame, metadata = fetch_market_data(normalized, cache_dir=cache_dir, client=client)
    continuity = most_recent_contiguous_segment(frame, normalized.interval, min_points=128)
    segment = continuity.segment
    feature_store = build_feature_store(segment, normalized.interval) if len(segment) >= 256 else None
    data_sha256 = feature_store.frame_signature if feature_store is not None else _frame_signature(segment)
    prepared = prepare_transform_signal(segment, min_points=128)
    spectrum, peaks = fourier_spectrum(
        prepared.standardized, normalized.interval, min_cycles=3, top_n=10
    )
    stability = _empty_stability_table()
    if len(prepared.frame) >= 256 and not peaks.empty:
        stability = fourier_peak_stability(
            prepared.log_price,
            prepared.frame["open_time"].to_numpy(),
            peaks.head(5)["periodo_campioni"].to_numpy(),
            normalized.interval,
            min_cycles=2,
        )

    haar_coefficients = haar_forward(prepared.standardized)
    haar_energy = haar_energy_by_level(haar_coefficients)
    haar_regions = haar_detail_regions(
        haar_coefficients, prepared.frame["open_time"].to_numpy(), top_n=10
    )
    comparison, reconstructions = compare_transforms(prepared.standardized)
    backtest = run_backtest(
        segment["close"].to_numpy(dtype=float), segment["open_time"].to_numpy()
    )
    walk_forward = None
    if len(segment) >= 256:
        walk_forward = run_walk_forward(
            segment["close"].to_numpy(dtype=float), segment["open_time"].to_numpy()
        )

    volatility = None
    volatility_message = None
    try:
        volatility = run_volatility_analysis(segment, normalized.interval, feature_store=feature_store)
    except InsufficientVolatilityData as error:
        volatility_message = (
            f"Disponibili {error.available} righe supervisionate per la volatilità; "
            f"ne servono almeno {error.required}. L'analisi descrittiva resta disponibile."
        )

    direction = None
    direction_message = None
    try:
        direction = run_direction_analysis(segment, normalized.interval, feature_store=feature_store)
    except InsufficientDirectionData as error:
        direction_message = (
            f"Disponibili {error.available} righe supervisionate per la direzione; "
            f"ne servono almeno {error.required}. Le altre analisi restano disponibili."
        )

    rolling_evaluation = None
    rolling_evaluation_message = None
    try:
        rolling_evaluation = run_rolling_evaluation(segment, normalized.interval, weeks=30, feature_store=feature_store)
    except InsufficientRollingEvaluationData as error:
        rolling_evaluation_message = (
            f"Disponibili {error.available} candele per la verifica su 30 settimane; "
            f"ne servono almeno {error.required}. Le altre analisi restano disponibili."
        )

    return AnalysisBundle(
        request=normalized,
        frame=frame,
        metadata=metadata,
        continuity=continuity,
        prepared=prepared,
        spectrum=spectrum,
        peaks=peaks,
        stability=stability,
        haar_coefficients=haar_coefficients,
        haar_energy=haar_energy,
        haar_regions=haar_regions,
        comparison=comparison,
        reconstructions=reconstructions,
        backtest=backtest,
        walk_forward=walk_forward,
        volatility=volatility,
        volatility_message=volatility_message,
        direction=direction,
        direction_message=direction_message,
        rolling_evaluation=rolling_evaluation,
        rolling_evaluation_message=rolling_evaluation_message,
        feature_store=feature_store,
        data_sha256=data_sha256,
    )

"""Download, validazione e provenienza dei dati Binance Spot.

Il modulo non genera né interpola prezzi. Una cache può essere usata soltanto se
la richiesta (simbolo, intervallo e date) coincide esattamente e se l'hash del
CSV è ancora valido.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


BASE_URL = "https://data-api.binance.vision"
INTERVAL_MS = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]


class MarketDataError(RuntimeError):
    """Errore esplicito di acquisizione o validazione dei dati di mercato."""


@dataclass(frozen=True)
class DataRequest:
    """Parametri pubblici del download; ``end_date`` è inclusiva."""

    symbol: str = "BTCUSDT"
    interval: str = "1d"
    start_date: str = "2020-01-01"
    end_date: str = "2026-01-01"
    max_rows: int = 20_000
    use_cache: bool = True

    def normalized(self) -> "DataRequest":
        symbol = self.symbol.strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{5,24}", symbol):
            raise MarketDataError(
                "Il simbolo deve essere una coppia Binance valida, per esempio BTCUSDT."
            )
        if self.interval not in INTERVAL_MS:
            raise MarketDataError("Intervallo non supportato: usare 1h, 4h oppure 1d.")
        if not 128 <= int(self.max_rows) <= 100_000:
            raise MarketDataError("max_rows deve essere compreso tra 128 e 100000.")
        start, end_exclusive = normalized_utc_range(self.start_date, self.end_date)
        return DataRequest(
            symbol=symbol,
            interval=self.interval,
            start_date=start.date().isoformat(),
            end_date=(end_exclusive - pd.Timedelta(days=1)).date().isoformat(),
            max_rows=int(self.max_rows),
            use_cache=bool(self.use_cache),
        )


@dataclass(frozen=True)
class ContinuityResult:
    """Segmento continuo più recente e tabella degli eventuali gap precedenti."""

    segment: pd.DataFrame
    gaps: pd.DataFrame


JsonGetter = Callable[[str, dict[str, Any]], Any]


def normalized_utc_range(start_date: Any, end_date: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Converte due date in [inizio, fine esclusiva) a mezzanotte UTC."""

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = start.normalize()
    end_exclusive = end.normalize() + pd.Timedelta(days=1)
    if start >= end_exclusive:
        raise MarketDataError("La data iniziale deve precedere o coincidere con quella finale.")
    return start, end_exclusive


class BinanceClient:
    """Client minimale per i soli endpoint pubblici necessari al laboratorio."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: int = 20,
        get_json: JsonGetter | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)
        self._injected_get_json = get_json

    def _get_json(self, endpoint: str, params: dict[str, Any]) -> Any:
        if self._injected_get_json is not None:
            return self._injected_get_json(endpoint, params)
        url = f"{self.base_url}{endpoint}?{urlencode(params)}"
        request = Request(url, headers={"User-Agent": "crypto-signal-lab/1.0"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = response.read().decode("utf-8")
            return json.loads(payload)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MarketDataError(f"Binance HTTP {exc.code}: {detail[:300]}") from exc
        except (URLError, TimeoutError) as exc:
            raise MarketDataError(f"Binance non raggiungibile: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise MarketDataError("Binance ha restituito una risposta JSON non valida.") from exc

    def validate_symbol(self, symbol: str) -> dict[str, Any]:
        """Conferma che la coppia esista ed espone base e quote asset."""

        payload = self._get_json("/api/v3/exchangeInfo", {"symbol": symbol})
        symbols = payload.get("symbols", []) if isinstance(payload, dict) else []
        if len(symbols) != 1 or symbols[0].get("symbol") != symbol:
            raise MarketDataError(f"La coppia {symbol} non esiste su Binance Spot.")
        info = symbols[0]
        if info.get("status") != "TRADING":
            raise MarketDataError(
                f"La coppia {symbol} esiste ma non è attualmente in stato TRADING."
            )
        return info

    def fetch_ohlcv(self, request: DataRequest) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Scarica tutte le candele richieste con paginazione deterministica."""

        request = request.normalized()
        info = self.validate_symbol(request.symbol)
        start, end_exclusive = normalized_utc_range(request.start_date, request.end_date)
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end_exclusive.timestamp() * 1000)
        step_ms = INTERVAL_MS[request.interval]
        current = start_ms
        rows: list[list[Any]] = []

        while current < end_ms:
            remaining_with_sentinel = request.max_rows + 1 - len(rows)
            if remaining_with_sentinel <= 0:
                break
            limit = min(1000, remaining_with_sentinel)
            page = self._get_json(
                "/api/v3/klines",
                {
                    "symbol": request.symbol,
                    "interval": request.interval,
                    "startTime": current,
                    "endTime": end_ms - 1,
                    "limit": limit,
                },
            )
            if not isinstance(page, list):
                raise MarketDataError("Formato inatteso nella risposta /api/v3/klines.")
            if not page:
                break
            if any(not isinstance(row, list) or len(row) < 12 for row in page):
                raise MarketDataError("Una candela Binance non contiene i 12 campi previsti.")
            rows.extend(page)
            next_start = int(page[-1][0]) + step_ms
            if next_start <= current:
                raise MarketDataError("La paginazione Binance non sta avanzando.")
            current = next_start
            if len(page) < limit:
                break

        if len(rows) > request.max_rows:
            raise MarketDataError(
                f"La richiesta supera {request.max_rows} osservazioni: "
                "ridurre l'intervallo di date o usare una frequenza più ampia."
            )
        if not rows:
            raise MarketDataError("Nessuna candela disponibile per coppia e date richieste.")

        frame = klines_to_frame(rows)
        now_utc = pd.Timestamp.now(tz="UTC")
        frame = frame.loc[
            (frame["open_time"] >= start) & (frame["open_time"] < end_exclusive)
            & (frame["close_time"] <= now_utc)
        ].reset_index(drop=True)
        validate_market_frame(frame)
        provenance = {
            "base_asset": info.get("baseAsset"),
            "quote_asset": info.get("quoteAsset"),
            "status": info.get("status"),
        }
        return frame, provenance


def klines_to_frame(rows: list[list[Any]]) -> pd.DataFrame:
    """Converte la risposta grezza Binance in un DataFrame tipizzato."""

    if not rows:
        raise MarketDataError("Impossibile convertire una lista di candele vuota.")
    if any(len(row) < len(KLINE_COLUMNS) for row in rows):
        raise MarketDataError("Risposta kline incompleta.")
    frame = pd.DataFrame([row[:12] for row in rows], columns=KLINE_COLUMNS)
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["trades"] = frame["trades"].astype("int64")
    return frame.drop(columns=["ignore"]).sort_values("open_time").reset_index(drop=True)


def validate_market_frame(frame: pd.DataFrame) -> None:
    """Rifiuta dati vuoti, duplicati, non finiti o economicamente impossibili."""

    required = {"open_time", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise MarketDataError(f"Colonne mancanti: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise MarketDataError("Il dataset è vuoto.")
    if frame["open_time"].duplicated().any():
        raise MarketDataError("Sono presenti timestamp duplicati; nessuna riga è stata rimossa.")
    numeric = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise MarketDataError("Il dataset contiene valori non finiti.")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise MarketDataError("I prezzi devono essere strettamente positivi.")
    if (frame["volume"] < 0).any():
        raise MarketDataError("Il volume non può essere negativo.")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise MarketDataError("Almeno una candela ha un massimo incoerente.")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise MarketDataError("Almeno una candela ha un minimo incoerente.")


def most_recent_contiguous_segment(
    frame: pd.DataFrame, interval: str, min_points: int = 128
) -> ContinuityResult:
    """Seleziona il segmento successivo all'ultimo gap senza inventare campioni."""

    if interval not in INTERVAL_MS:
        raise MarketDataError("Intervallo non supportato per il controllo dei gap.")
    validate_market_frame(frame)
    ordered = frame.sort_values("open_time").reset_index(drop=True)
    expected = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    deltas = ordered["open_time"].diff()
    gap_positions = np.flatnonzero((deltas.iloc[1:] != expected).to_numpy()) + 1
    gap_rows: list[dict[str, Any]] = []
    for position in gap_positions:
        elapsed = ordered.loc[position, "open_time"] - ordered.loc[position - 1, "open_time"]
        gap_rows.append(
            {
                "dopo": ordered.loc[position - 1, "open_time"],
                "prima": ordered.loc[position, "open_time"],
                "durata": elapsed,
                "campioni_mancanti": max(int(elapsed / expected) - 1, 0),
            }
        )
    start_position = int(gap_positions[-1]) if len(gap_positions) else 0
    segment = ordered.iloc[start_position:].reset_index(drop=True)
    if len(segment) < min_points:
        raise MarketDataError(
            f"Il segmento continuo più recente contiene {len(segment)} campioni; "
            f"ne servono almeno {min_points}. Ampliare le date o usare un intervallo maggiore."
        )
    gaps = pd.DataFrame(
        gap_rows, columns=["dopo", "prima", "durata", "campioni_mancanti"]
    )
    return ContinuityResult(segment=segment, gaps=gaps)


def _request_payload(request: DataRequest) -> dict[str, Any]:
    normalized = request.normalized()
    payload = asdict(normalized)
    payload.pop("use_cache", None)
    return payload


def _cache_paths(cache_dir: Path, request: DataRequest) -> tuple[Path, Path]:
    payload = json.dumps(_request_payload(request), sort_keys=True, separators=(",", ":"))
    key = sha256(payload.encode("utf-8")).hexdigest()[:16]
    stem = f"{request.normalized().symbol}_{request.interval}_{key}"
    return cache_dir / f"{stem}.csv", cache_dir / f"{stem}.metadata.json"


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def save_cache(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    request: DataRequest,
    cache_dir: Path,
) -> tuple[Path, Path]:
    """Salva CSV reale e metadati verificabili."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path, metadata_path = _cache_paths(cache_dir, request)
    frame.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")
    serializable = dict(metadata)
    serializable["csv_sha256"] = _file_sha256(csv_path)
    metadata_path.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path, metadata_path


def load_cache(request: DataRequest, cache_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carica soltanto una cache esatta e con hash valido."""

    csv_path, metadata_path = _cache_paths(cache_dir, request)
    if not csv_path.exists() or not metadata_path.exists():
        raise MarketDataError("Nessuna cache esatta disponibile per questa richiesta.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("request") != _request_payload(request):
        raise MarketDataError("I metadati della cache non corrispondono alla richiesta.")
    if metadata.get("csv_sha256") != _file_sha256(csv_path):
        raise MarketDataError("L'hash della cache non è valido: file rifiutato.")
    frame = pd.read_csv(
        csv_path,
        parse_dates=["open_time", "close_time"],
        float_precision="round_trip",
    )
    for column in NUMERIC_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    validate_market_frame(frame)
    metadata["loaded_from_cache"] = True
    metadata["cache_csv"] = str(csv_path)
    return frame, metadata


def fetch_market_data(
    request: DataRequest,
    cache_dir: str | Path = "data/cache",
    client: BinanceClient | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scarica dati reali; in caso di rete assente tenta una cache esatta."""

    request = request.normalized()
    cache_dir = Path(cache_dir)
    client = client or BinanceClient()
    try:
        frame, symbol_info = client.fetch_ohlcv(request)
        metadata: dict[str, Any] = {
            "source": "Binance Spot Public Market Data",
            "base_url": client.base_url,
            "endpoints": ["/api/v3/exchangeInfo", "/api/v3/klines"],
            "request": _request_payload(request),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "effective_start_utc": frame["open_time"].iloc[0].isoformat(),
            "effective_end_utc": frame["open_time"].iloc[-1].isoformat(),
            "rows": int(len(frame)),
            "closed_candles_only": True,
            "loaded_from_cache": False,
            **symbol_info,
        }
        if request.use_cache:
            try:
                csv_path, _ = save_cache(frame, metadata, request, cache_dir)
                metadata["cache_csv"] = str(csv_path)
                metadata["csv_sha256"] = _file_sha256(csv_path)
            except OSError as exc:
                metadata["cache_warning"] = f"Cache non salvata: {exc}"
        return frame, metadata
    except MarketDataError as api_error:
        if not request.use_cache:
            raise
        try:
            frame, metadata = load_cache(request, cache_dir)
            metadata["api_warning"] = str(api_error)
            return frame, metadata
        except MarketDataError as cache_error:
            raise MarketDataError(
                f"Download fallito ({api_error}) e cache non utilizzabile ({cache_error})."
            ) from api_error

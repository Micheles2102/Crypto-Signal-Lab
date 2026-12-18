"""Download riproducibile del pannello esteso: piu' asset e candele orarie reali.

Usa soltanto il client Binance gia' presente in ``data.py`` (dati pubblici, nessuna
credenziale) e la sua cache con hash. Nessun dato viene interpolato o inventato.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from .data import DataRequest, MarketDataError, fetch_market_data

# Coppie USDT liquide con storia lunga su Binance Spot.
EXTENDED_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT", "XRPUSDT", "ADAUSDT",
    "TRXUSDT", "ETCUSDT", "XLMUSDT", "LINKUSDT", "DOGEUSDT", "SOLUSDT",
)
START_DATE = "2017-08-01"
END_DATE = "2026-10-26"  # stessa ultima candela della coorte congelata a 90 settimane
INTERVALS: tuple[str, ...] = ("1d", "1h")
CACHE_DIR = Path("data/cache/extended")


def request_for(symbol: str, interval: str, end_date: str = END_DATE) -> DataRequest:
    return DataRequest(symbol=symbol, interval=interval, start_date=START_DATE,
                       end_date=end_date, max_rows=100_000, use_cache=True)


def download_all(cache_dir: Path = CACHE_DIR, end_date: str = END_DATE) -> dict[str, dict[str, object]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict[str, object]] = {}
    for symbol in EXTENDED_SYMBOLS:
        for interval in INTERVALS:
            key = f"{symbol}_{interval}"
            try:
                frame, metadata = fetch_market_data(request_for(symbol, interval, end_date), cache_dir)
            except MarketDataError as error:
                report[key] = {"status": "error", "error": str(error)}
                print(f"{key}: ERRORE {error}", flush=True)
                continue
            report[key] = {
                "status": "ok", "rows": int(len(frame)),
                "first": str(frame.open_time.iloc[0]), "last": str(frame.open_time.iloc[-1]),
                "csv_sha256": metadata.get("csv_sha256"),
                "from_cache": bool(metadata.get("loaded_from_cache", False)),
            }
            print(f"{key}: {len(frame)} candele {frame.open_time.iloc[0]} -> {frame.open_time.iloc[-1]}",
                  flush=True)
            time.sleep(0.5)
    (cache_dir / "download-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_extended(symbol: str, interval: str, cache_dir: Path = CACHE_DIR, end_date: str = END_DATE):
    """Carica dalla sola cache esatta (nessuna rete)."""

    from .data import load_cache

    frame, metadata = load_cache(request_for(symbol, interval, end_date), cache_dir)
    return frame, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--end-date", default=END_DATE)
    args = parser.parse_args(argv)
    report = download_all(Path(args.cache_dir), args.end_date)
    failed = [key for key, item in report.items() if item["status"] != "ok"]
    print(f"completati {len(report) - len(failed)}/{len(report)}; falliti: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

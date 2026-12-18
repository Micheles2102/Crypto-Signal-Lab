"""Verified daily multi-asset panels; no interpolation or implicit substitutions."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BinanceClient, DataRequest, fetch_market_data

DAY = pd.Timedelta(days=1)
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT")


def utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def validate_daily_frame(frame: pd.DataFrame, *, as_of=None,symbol=None) -> None:
    if "symbol" in frame:
        labels=set(frame["symbol"].astype(str))
        if len(labels)!=1 or symbol is not None and labels!={symbol}:
            raise ValueError("Mixed or mismatched symbol labels")
    if len(frame) < 256:
        raise ValueError("Daily history too short: at least 256 closed candles required")
    columns = ["open", "high", "low", "close", "volume"]
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid OHLCV: finite positive values required")
    if ((frame.high < frame[["open", "close", "low"]].max(axis=1)) |
        (frame.low > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC candle")
    times = pd.to_datetime(frame.open_time, utc=True)
    if times.duplicated().any() or not times.is_monotonic_increasing or not (times.diff().iloc[1:] == DAY).all():
        raise ValueError("Daily timestamps must be regular: gaps/duplicates rejected")
    if not (times == times.dt.normalize()).all():
        raise ValueError("Daily timestamps must start at UTC midnight")
    if ((times + DAY) > utc(as_of if as_of is not None else pd.Timestamp.now(tz="UTC"))).any():
        raise ValueError("Only completely closed daily candles are allowed")


def first_available_date(symbol: str) -> str:
    client = BinanceClient()
    client.validate_symbol(symbol)
    rows = client._get_json("/api/v3/klines", {
        "symbol":symbol,"interval":"1d","startTime":0,"limit":1})
    if not isinstance(rows,list) or not rows:
        raise ValueError(f"No historical daily candles for {symbol}")
    return pd.Timestamp(rows[0][0],unit="ms",tz="UTC").date().isoformat()


def load_panel(symbols: tuple[str,...], end_date: str, cache_dir: Path) -> dict[str,pd.DataFrame]:
    if not symbols or len(set(symbols)) != len(symbols) or "BTCUSDT" not in symbols:
        raise ValueError("Unique symbols including BTCUSDT required")
    root=Path(cache_dir); root.mkdir(parents=True,exist_ok=True)
    identity={"symbols":list(symbols),"end_date":str(end_date),"interval":"1d"}
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    manifest_path=root/f"panel-{key}.json"
    panel={}
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["request"] != identity or set(manifest["assets"]) != set(symbols):
            raise ValueError("Panel manifest request mismatch")
        for symbol,item in manifest["assets"].items():
            path=root/item["file"]
            if path.parent.resolve()!=root.resolve() or sha256(path.read_bytes()).hexdigest()!=item["sha256"]:
                raise ValueError("Panel cache hash/path mismatch")
            frame=pd.read_csv(path,float_precision="round_trip")
            frame["open_time"]=pd.to_datetime(frame.open_time,utc=True)
            provenance=item.get("provenance",{})
            claimed=provenance.get("request",{}).get("symbol",provenance.get("symbol",symbol))
            if claimed!=symbol: raise ValueError("Panel symbol provenance mismatch")
            validate_daily_frame(frame,symbol=symbol)
            if len(frame)!=item["rows"]:
                raise ValueError("Panel row count mismatch")
            panel[symbol]=frame
        return panel
    manifest={"request":identity,"retrieved_at_utc":pd.Timestamp.now(tz="UTC").isoformat(),"assets":{}}
    for symbol in symbols:
        request=DataRequest(symbol,"1d",first_available_date(symbol),end_date,max_rows=20000,use_cache=True)
        frame,provenance=fetch_market_data(request,cache_dir=root/"source")
        claimed=provenance.get("request",{}).get("symbol",provenance.get("symbol",symbol))
        if claimed!=symbol: raise ValueError("Downloaded symbol provenance mismatch")
        validate_daily_frame(frame,symbol=symbol)
        frame=frame[["open_time","open","high","low","close","volume"]].copy().reset_index(drop=True)
        frame["open_time"]=pd.to_datetime(frame.open_time,utc=True)
        validate_daily_frame(frame)
        path=root/f"{key}-{symbol}.csv"
        frame.to_csv(path,index=False)
        manifest["assets"][symbol]={"file":path.name,"sha256":sha256(path.read_bytes()).hexdigest(),
            "rows":len(frame),"first":frame.open_time.iloc[0].isoformat(),
            "last":frame.open_time.iloc[-1].isoformat(),"provenance":provenance}
        panel[symbol]=frame
    temporary=manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    temporary.replace(manifest_path)
    return panel


def eligible_panel_at_cutoff(panel: dict[str,pd.DataFrame], cutoff: pd.Timestamp,
                             horizon_days: int=7) -> dict[str,pd.DataFrame]:
    if horizon_days!=7:
        raise ValueError("The experiment requires a seven-day horizon")
    result={}
    for symbol,frame in panel.items():
        past=frame.loc[pd.to_datetime(frame.open_time,utc=True)+DAY <= utc(cutoff)].copy().reset_index(drop=True)
        validate_daily_frame(past,as_of=cutoff,symbol=symbol)
        result[symbol]=past
    return result

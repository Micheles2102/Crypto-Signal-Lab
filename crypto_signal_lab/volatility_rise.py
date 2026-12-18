"""La volatilita' della prossima settimana supera quella dell'ultima? Le trasformate aiutano?

Protocollo preregistrato: docs/experiments/2026-12-06-volatility-rise-preregistration.md
(sezione 10 per l'ipotesi principale H_T sulle trasformate).

Target per asset e giorno ``d``: ``1`` se la somma dei 7 rendimenti close-close al quadrato
successivi supera quella dei 7 che terminano in ``d``. Le trasformate (Haar, Fourier, WST
normalizzata) sono calcolate sulle ultime 256 ore di rendimenti consecutivi fino alla
chiusura di ``d``. Ogni lunedi' di cutoff il modello e' riaddestrato sulle righe con target
gia' chiuso e prevede i sette giorni da ``cutoff`` a ``cutoff + 6``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from . import extended_volatility as ev
from .extended_data import CACHE_DIR, END_DATE, EXTENDED_SYMBOLS, load_extended
from .fourier_wavelet_features import FOURIER_ACTIVITY_SCALES, _fourier_activity_scale
from .scattering import WST_FEATURE_NAMES, _features_from_coefficients, _transform_signals
from .transform_fixes import normalize_window_signals

WINDOW_HOURS = 256
WEEKS_PER_BLOCK = 30
BOOTSTRAP_REPS = 5000
BOOTSTRAP_BLOCK = 4
BOOTSTRAP_SEED = 20261029
ANALYSES = {
    # Analisi A: i 90 lunedi' del replay del 29 ottobre (dati fino al 2026-10-26).
    "A": {"first_cutoff": "2025-02-03", "weeks": 90, "end_date": END_DATE},
    # Analisi B: 52 lunedi' prospettici; l'ultimo target si chiude il 2027-10-25.
    "B": {"first_cutoff": "2026-10-26", "weeks": 52, "end_date": "2027-10-25"},
}

HAR = tuple(ev.HAR_FEATURES)
HAAR = tuple(ev.HAAR_FEATURES)
FOURIER = tuple(
    f"intra_{name}" for scale in FOURIER_ACTIVITY_SCALES
    for name in _fourier_activity_scale(np.ones(scale), scale))
WST = tuple(f"intra_{name}_norm" for name in WST_FEATURE_NAMES)
TRANSFORMS = HAAR + FOURIER + WST
GROUPS: dict[str, tuple[str, ...]] = {
    "har": HAR,
    "har_trasformate": HAR + TRANSFORMS,
    "har_haar": HAR + HAAR,
    "har_fourier": HAR + FOURIER,
    "har_wst": HAR + WST,
}
MODEL_PLAN: tuple[tuple[str, str], ...] = tuple((g, "logistic") for g in GROUPS) + (
    ("har", "boosting"), ("har_trasformate", "boosting"))
BASELINE = "ritorno_alla_media"
# (candidato, riferimento, livello dell'IC, ruolo)
COMPARISONS: tuple[tuple[str, str, float, str], ...] = (
    ("har_trasformate/logistic", "har/logistic", 0.95, "principale H_T"),
    ("har_haar/logistic", "har/logistic", 1 - 0.05 / 3, "famiglia"),
    ("har_fourier/logistic", "har/logistic", 1 - 0.05 / 3, "famiglia"),
    ("har_wst/logistic", "har/logistic", 1 - 0.05 / 3, "famiglia"),
    ("har_trasformate/boosting", "har/boosting", 0.95, "boosting"),
    ("har_trasformate/logistic", BASELINE, 0.95, "H2"),
    ("har/logistic", BASELINE, 0.95, "H2"),
)


# --------------------------------------------------------------------------
# Target e baseline
# --------------------------------------------------------------------------

def rise_columns(close: pd.Series) -> pd.DataFrame:
    """Target "sale" e regola di ritorno alla media da chiusure giornaliere su calendario."""

    r2 = np.log(close).diff() ** 2
    past = r2.rolling(7, min_periods=7).sum()
    future = pd.concat([r2.shift(-k) for k in range(1, 8)], axis=1).sum(axis=1, min_count=7)
    mean28 = 7 * r2.rolling(28, min_periods=28).mean()
    y = (future > past).astype(float).where(future.notna() & past.notna())
    baseline = (past < mean28).astype(float).where(past.notna() & mean28.notna())
    return pd.DataFrame({"rv_past7": past, "rv_future7": future, "y": y,
                         "baseline": baseline}, index=close.index)


# --------------------------------------------------------------------------
# Trasformate intraday
# --------------------------------------------------------------------------

def intraday_windows(hourly: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """Ultimi 256 rendimenti orari consecutivi con apertura prima di ``giorno + 1``.

    Stessa definizione della finestra Haar di ``extended_volatility``. Righe NaN se la
    storia non basta.
    """

    h = hourly[["open_time", "close"]].copy()
    h["open_time"] = pd.to_datetime(h["open_time"], utc=True)
    h = h.sort_values("open_time").reset_index(drop=True)
    consecutive = h["open_time"].diff().eq(pd.Timedelta(hours=1)).to_numpy()
    returns = np.diff(np.log(h["close"].to_numpy(float)), prepend=np.nan)
    keep = consecutive & np.isfinite(returns)
    series, times = returns[keep], h["open_time"].to_numpy()[keep]
    ends = np.searchsorted(times, (days + pd.Timedelta(days=1)).to_numpy(), side="left")
    windows = np.full((len(days), WINDOW_HOURS), np.nan)
    for i, end in enumerate(ends):
        if end >= WINDOW_HOURS:
            windows[i] = series[end - WINDOW_HOURS:end]
    return windows


def transform_features(hourly: pd.DataFrame, days: pd.DatetimeIndex,
                       batch_size: int = 256) -> pd.DataFrame:
    """Fourier di |r| e WST normalizzata sulle finestre intraday (Haar e' gia' nel pannello)."""

    windows = intraday_windows(hourly, days)
    valid = np.isfinite(windows).all(axis=1)
    out = np.full((len(days), len(FOURIER) + len(WST)), np.nan)
    rows = np.flatnonzero(valid)
    for i in rows:
        activity = np.abs(windows[i])
        values: list[float] = []
        for scale in FOURIER_ACTIVITY_SCALES:
            values.extend(_fourier_activity_scale(activity, scale).values())
        out[i, :len(FOURIER)] = values
    signals = normalize_window_signals(windows[rows]) if len(rows) else np.empty((0, WINDOW_HOURS))
    for start in range(0, len(rows), batch_size):
        chunk = signals[start:start + batch_size]
        out[rows[start:start + batch_size], len(FOURIER):] = _features_from_coefficients(
            _transform_signals(chunk))
    return pd.DataFrame(out, index=days, columns=list(FOURIER + WST))


def asset_rise_frame(symbol: str, cache_dir: Path = CACHE_DIR, end_date: str = END_DATE) -> pd.DataFrame:
    base = ev.asset_frame(symbol, cache_dir, end_date=end_date).set_index("day")
    daily, _ = load_extended(symbol, "1d", cache_dir, end_date=end_date)
    hourly, _ = load_extended(symbol, "1h", cache_dir, end_date=end_date)
    close = daily.assign(open_time=pd.to_datetime(daily["open_time"], utc=True)).set_index(
        "open_time")["close"].sort_index().reindex(base.index)
    frame = base.join(rise_columns(close)).join(transform_features(hourly, base.index))
    frame.index.name = "day"
    return frame.reset_index()


def build_rise_panel(symbols=EXTENDED_SYMBOLS, cache_dir: Path = CACHE_DIR,
                     end_date: str = END_DATE) -> pd.DataFrame:
    panel = pd.concat([asset_rise_frame(s, cache_dir, end_date) for s in symbols], ignore_index=True)
    # Stesse righe per tutti i gruppi: tutte le caratteristiche presenti.
    complete = panel[list(HAR + TRANSFORMS)].notna().all(axis=1)
    return panel.assign(complete=complete & np.isfinite(panel[list(HAR + TRANSFORMS)]).all(axis=1))


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------

def cutoffs_for(analysis: str) -> list[pd.Timestamp]:
    spec = ANALYSES[analysis]
    first = pd.Timestamp(spec["first_cutoff"], tz="UTC")
    if first.dayofweek != 0:
        raise ValueError("I cutoff devono essere lunedi'.")
    return [first + pd.Timedelta(weeks=k) for k in range(spec["weeks"])]


def split_week(panel: pd.DataFrame, cutoff: pd.Timestamp):
    """Training (target chiuso entro il cutoff), validazione (ultimi 180 giorni), test (7 giorni)."""

    usable = panel[panel["complete"] & panel["y"].notna()]
    admitted = usable[usable["target_end"] <= cutoff]
    val_start = cutoff - pd.Timedelta(days=ev.VALIDATION_DAYS)
    train = admitted[admitted["target_end"] <= val_start]
    valid = admitted[admitted["day"] > val_start]
    test = usable[(usable["day"] >= cutoff) & (usable["day"] < cutoff + pd.Timedelta(days=7))
                  & usable["baseline"].notna()]
    return admitted, train, valid, test


def _run_week(panel: pd.DataFrame, week: int, cutoff: pd.Timestamp) -> list[dict]:
    admitted, train, valid, test = split_week(panel, cutoff)
    if test.empty:
        return []
    block = (week - 1) // WEEKS_PER_BLOCK + 1
    common = {"week": week, "block_id": block, "cutoff": cutoff,
              "train_rows": len(admitted), "assets_in_training": admitted["asset"].nunique()}
    rows = []
    for day, asset, y, b in zip(test["day"], test["asset"], test["y"], test["baseline"]):
        rows.append({**common, "day": day, "asset": asset, "method": BASELINE,
                     "probability": float(b), "actual": int(y)})
    for group, kind in MODEL_PLAN:
        cols = list(GROUPS[group])
        model, audit = ev.fit_select(kind, train[cols].to_numpy(), train["y"].to_numpy(int),
                                     valid[cols].to_numpy(), valid["y"].to_numpy(int),
                                     admitted[cols].to_numpy(), admitted["y"].to_numpy(int))
        probability = model.predict(test[cols].to_numpy())
        for day, asset, y, p in zip(test["day"], test["asset"], test["y"], probability):
            rows.append({**common, "day": day, "asset": asset, "method": f"{group}/{kind}",
                         "probability": float(p), "actual": int(y), **audit})
    return rows


def run_replay(panel: pd.DataFrame, cutoffs: list[pd.Timestamp], n_jobs: int = -1) -> pd.DataFrame:
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_week)(panel, week, cutoff) for week, cutoff in enumerate(cutoffs, start=1))
    return pd.DataFrame([row for week_rows in results for row in week_rows])


# --------------------------------------------------------------------------
# Metriche e confronti
# --------------------------------------------------------------------------

def _brier_ba(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    pred = p >= 0.5
    pos, neg = y == 1, y == 0
    ba = 0.5 * (np.mean(pred[pos]) + np.mean(~pred[neg])) if pos.any() and neg.any() else np.nan
    return float(np.mean((p - y) ** 2)), float(ba)


def _block_samples(weeks: np.ndarray, reps: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    unique = np.sort(np.unique(weeks))
    index = {w: np.flatnonzero(weeks == w) for w in unique}
    n = len(unique)
    samples = []
    for _ in range(reps):
        starts = rng.integers(0, n, size=(n + BOOTSTRAP_BLOCK - 1) // BOOTSTRAP_BLOCK)
        chosen = ((starts[:, None] + np.arange(BOOTSTRAP_BLOCK)) % n).ravel()[:n]
        samples.append(np.concatenate([index[unique[i]] for i in chosen]))
    return samples


def compare(detail: pd.DataFrame, scope_assets: list[str] | None = None,
            reps: int = BOOTSTRAP_REPS) -> pd.DataFrame:
    frame = detail if scope_assets is None else detail[detail["asset"].isin(scope_assets)]
    wide = frame.pivot_table(index=["week", "block_id", "day", "asset"], columns="method",
                             values="probability")
    actual = frame.drop_duplicates(["day", "asset"]).set_index(["day", "asset"])["actual"]
    y = actual.reindex(wide.index.droplevel(["week", "block_id"])).to_numpy(int)
    weeks = wide.index.get_level_values("week").to_numpy()
    blocks = wide.index.get_level_values("block_id").to_numpy()
    samples = _block_samples(weeks, reps, BOOTSTRAP_SEED)
    rows = []
    for candidate, reference, level, role in COMPARISONS:
        c, r = wide[candidate].to_numpy(), wide[reference].to_numpy()

        def delta(idx):
            bc, ac = _brier_ba(c[idx], y[idx])
            br, ar = _brier_ba(r[idx], y[idx])
            return bc - br, ac - ar

        point = delta(np.arange(len(y)))
        boot = np.array([delta(idx) for idx in samples])
        tail = (1 - level) / 2
        block_wins = sum(delta(np.flatnonzero(blocks == b))[0] < 0 for b in np.unique(blocks))
        rows.append({"candidate": candidate, "reference": reference, "role": role,
                     "ci_level": level, "n": len(y),
                     "delta_brier": point[0],
                     "brier_ci_low": np.quantile(boot[:, 0], tail),
                     "brier_ci_high": np.quantile(boot[:, 0], 1 - tail),
                     "brier_blocks_won": int(block_wins), "blocks": int(len(np.unique(blocks))),
                     "delta_balanced_accuracy": point[1],
                     "ba_ci_low": np.nanquantile(boot[:, 1], tail),
                     "ba_ci_high": np.nanquantile(boot[:, 1], 1 - tail)})
    return pd.DataFrame(rows)


def summarize(detail: pd.DataFrame, reps: int = BOOTSTRAP_REPS) -> pd.DataFrame:
    rows = []
    for scope, frame in (("12 asset", detail), ("BTC", detail[detail["asset"] == "BTCUSDT"])):
        for method, g in frame.groupby("method", sort=False):
            p, y = g["probability"].to_numpy(), g["actual"].to_numpy(int)
            samples = _block_samples(g["week"].to_numpy(), reps, BOOTSTRAP_SEED)
            ba = np.array([_brier_ba(p[i], y[i])[1] for i in samples])
            rows.append({"scope": scope, "method": method, **ev._metrics(p, y),
                         "ba_ci_low": np.nanquantile(ba, 0.025),
                         "ba_ci_high": np.nanquantile(ba, 0.975)})
    return pd.DataFrame(rows)


def verdict(comparisons: pd.DataFrame) -> str:
    row = comparisons[comparisons["role"] == "principale H_T"].iloc[0]
    if row["brier_ci_high"] < 0 and row["brier_blocks_won"] >= 2:
        return "trasformate_aggiungono_informazione"
    if row["brier_ci_low"] > 0:
        return "trasformate_peggiorano"
    return "contributo_non_dimostrato"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--analysis", choices=sorted(ANALYSES), required=True)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        print(f"{output} esiste gia': nessuna sovrascrittura.", file=sys.stderr)
        return 2
    spec = ANALYSES[args.analysis]
    panel = build_rise_panel(cache_dir=Path(args.cache_dir), end_date=spec["end_date"])
    detail = run_replay(panel, cutoffs_for(args.analysis), n_jobs=args.n_jobs)
    output.mkdir(parents=True)
    detail.to_csv(output / "detail.csv", index=False)
    summary = summarize(detail)
    summary.to_csv(output / "summary.csv", index=False)
    comparisons = pd.concat([compare(detail).assign(scope="12 asset"),
                             compare(detail, ["BTCUSDT"]).assign(scope="BTC")], ignore_index=True)
    comparisons.to_csv(output / "comparisons.csv", index=False)
    result = verdict(comparisons[comparisons["scope"] == "12 asset"])
    module = Path(__file__)
    (output / "manifest.json").write_text(json.dumps({
        "analysis": args.analysis, **spec, "symbols": list(EXTENDED_SYMBOLS),
        "groups": {k: len(v) for k, v in GROUPS.items()}, "model_plan": [list(m) for m in MODEL_PLAN],
        "verdict_H_T": result, "module_sha256": _sha256(module),
        "detail_sha256": _sha256(output / "detail.csv"),
        "rows_per_method": int(len(detail) // (len(MODEL_PLAN) + 1)),
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string(index=False))
    print(comparisons.round(5).to_string(index=False))
    print("verdetto H_T:", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

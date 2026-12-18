"""Volatilita' e direzione a sette giorni con piu' candele: 12 asset e dati orari reali.

Esperimento del 6 dicembre 2026 (protocollo in docs/experiments/2026-12-06-extended-data.md).

Piu' candele per il training in due modi:
1. training congiunto su 12 coppie USDT (righe di tutti gli asset con target gia' osservato);
2. candele orarie: volatilita' realizzata intraday (24 rendimenti al giorno) al posto
   della sola stima giornaliera close-close.

La trasformata multiscala viene applicata dove ha contenuto informativo: varianza wavelet
di Haar non decimata, per scala da 2 a 128 ore, sulle ultime 256 ore di rendimenti
(struttura di autocorrelazione intraday) e del loro valore assoluto (clustering della
volatilita' fra scale). Tutte le caratteristiche sono logaritmi o rapporti, quindi
confrontabili fra asset con prezzi diversi.

Valutazione: le stesse 90 settimane BTC del replay del 29 ottobre (stessa volatilita'
realizzata, stessa soglia di ogni settimana) piu' tutti gli asset negli stessi cutoff.
Ogni settimana il modello vede solo righe il cui target e' completamente osservato.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .extended_data import CACHE_DIR, EXTENDED_SYMBOLS, load_extended
from .volatility import _nondecimated_haar_contrasts

HORIZON_DAYS = 7
HAAR_WINDOW_HOURS = 256
HAAR_SCALES: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)
MIN_HOURS_PER_DAY = 20
LOGISTIC_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
VALIDATION_DAYS = 180
SEED = 20261206
EPS = 1e-12

HAR_FEATURES = (
    "log_rv_1d", "log_rv_5d", "log_rv_22d", "log_rv_ratio_1_22", "log_rv_ratio_5_22",
    "log_pk_1d", "log_pk_5d", "log_pk_22d", "neg_semivar_share_5d",
    "log_volume_ratio_5_22", "log_return_1d", "log_return_5d", "log_return_22d",
    "log_rv_daily_cc_7d",
)
HAAR_FEATURES = tuple(f"haar_ret_log_energy_{s}h" for s in HAAR_SCALES) + tuple(
    f"haar_abs_log_energy_{s}h" for s in HAAR_SCALES)
GROUPS = {"har_intraday": HAR_FEATURES, "har_intraday_haar": HAR_FEATURES + HAAR_FEATURES}
MODELS = ("logistic", "boosting")


# --------------------------------------------------------------------------
# Caratteristiche
# --------------------------------------------------------------------------

def daily_intraday_measures(hourly: pd.DataFrame) -> pd.DataFrame:
    """Varianza realizzata oraria e semivarianza negativa per giorno UTC."""

    h = hourly[["open_time", "close"]].copy()
    h["open_time"] = pd.to_datetime(h["open_time"], utc=True)
    h = h.sort_values("open_time").reset_index(drop=True)
    consecutive = h["open_time"].diff().eq(pd.Timedelta(hours=1))
    returns = np.log(h["close"]).diff().where(consecutive)
    h["r2"] = returns ** 2
    h["neg_r2"] = h["r2"].where(returns < 0, 0.0)
    h["valid"] = returns.notna()
    h["day"] = h["open_time"].dt.floor("D")
    grouped = h.groupby("day")
    out = pd.DataFrame({
        "rv_hourly": grouped["r2"].sum(min_count=1),
        "neg_rv_hourly": grouped["neg_r2"].sum(min_count=1),
        "hours": grouped["valid"].sum(),
    })
    out.loc[out["hours"] < MIN_HOURS_PER_DAY, ["rv_hourly", "neg_rv_hourly"]] = np.nan
    return out


def haar_intraday_features(hourly: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Varianza wavelet Haar per scala sulle ultime 256 ore fino alla chiusura del giorno."""

    h = hourly[["open_time", "close"]].copy()
    h["open_time"] = pd.to_datetime(h["open_time"], utc=True)
    h = h.sort_values("open_time").reset_index(drop=True)
    consecutive = h["open_time"].diff().eq(pd.Timedelta(hours=1)).to_numpy()
    returns = np.diff(np.log(h["close"].to_numpy(float)), prepend=np.nan)
    keep = consecutive & np.isfinite(returns)
    series = returns[keep]
    times = h["open_time"].to_numpy()[keep]
    # ultima ora inclusa per ciascun giorno: open_time < giorno + 1d
    ends = np.searchsorted(times, (days + pd.Timedelta(days=1)).to_numpy(), side="left")
    rows = np.full((len(days), len(HAAR_FEATURES)), np.nan)
    for i, end in enumerate(ends):
        if end < HAAR_WINDOW_HOURS:
            continue
        window = series[end - HAAR_WINDOW_HOURS:end]
        for block, signal in enumerate((window, np.abs(window) - np.mean(np.abs(window)))):
            variance = float(np.var(signal))
            if variance <= 0:
                continue
            for j, scale in enumerate(HAAR_SCALES):
                energy = float(np.mean(_nondecimated_haar_contrasts(signal, scale) ** 2))
                rows[i, block * len(HAAR_SCALES) + j] = np.log(EPS + energy / variance)
    return pd.DataFrame(rows, index=days, columns=list(HAAR_FEATURES))


def asset_frame(symbol: str, cache_dir: Path = CACHE_DIR, end_date: str | None = None) -> pd.DataFrame:
    """Una riga per giorno: caratteristiche causali, target futuri e tempi."""

    extra = {} if end_date is None else {"end_date": end_date}
    daily, _ = load_extended(symbol, "1d", cache_dir, **extra)
    hourly, _ = load_extended(symbol, "1h", cache_dir, **extra)
    d = daily.copy()
    d["open_time"] = pd.to_datetime(d["open_time"], utc=True)
    d = d.set_index("open_time").sort_index()
    calendar = pd.date_range(d.index[0], d.index[-1], freq="D", tz="UTC")
    d = d.reindex(calendar)  # i giorni mancanti restano NaN: nessuna interpolazione
    close = d["close"]
    r = np.log(close).diff()
    intraday = daily_intraday_measures(hourly).reindex(calendar)
    # Se mancano ore, la varianza del giorno usa il rendimento close-close (documentato).
    rv = intraday["rv_hourly"].fillna(r ** 2)
    neg = intraday["neg_rv_hourly"].fillna((r ** 2).where(r < 0, 0.0))
    pk = (np.log(d["high"] / d["low"]) ** 2) / (4 * np.log(2))
    f = pd.DataFrame(index=calendar)
    roll = lambda s, n: s.rolling(n, min_periods=n).mean()
    f["log_rv_1d"] = np.log(EPS + rv)
    f["log_rv_5d"] = np.log(EPS + roll(rv, 5))
    f["log_rv_22d"] = np.log(EPS + roll(rv, 22))
    f["log_rv_ratio_1_22"] = f["log_rv_1d"] - f["log_rv_22d"]
    f["log_rv_ratio_5_22"] = f["log_rv_5d"] - f["log_rv_22d"]
    f["log_pk_1d"] = np.log(EPS + pk)
    f["log_pk_5d"] = np.log(EPS + roll(pk, 5))
    f["log_pk_22d"] = np.log(EPS + roll(pk, 22))
    f["neg_semivar_share_5d"] = neg.rolling(5, min_periods=5).sum() / (EPS + rv.rolling(5, min_periods=5).sum())
    f["log_volume_ratio_5_22"] = np.log(roll(d["volume"], 5) / roll(d["volume"], 22))
    log_close = np.log(close)
    for n in (1, 5, 22):
        f[f"log_return_{n}d"] = log_close - log_close.shift(n)
    f["log_rv_daily_cc_7d"] = np.log(EPS + (r ** 2).rolling(7, min_periods=7).sum())
    f = f.join(haar_intraday_features(hourly, calendar))
    # Target: 7 rendimenti close-close successivi, tutti osservati.
    future_r2 = pd.concat([(r ** 2).shift(-k) for k in range(1, HORIZON_DAYS + 1)], axis=1)
    f["target_vol"] = np.sqrt(future_r2.sum(axis=1, min_count=HORIZON_DAYS))
    f["target_return"] = log_close.shift(-HORIZON_DAYS) - log_close
    f["target_end"] = calendar + pd.Timedelta(days=HORIZON_DAYS)
    f["asset"] = symbol
    f.index.name = "day"
    return f.reset_index()


def build_panel(symbols=EXTENDED_SYMBOLS, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    return pd.concat([asset_frame(s, cache_dir) for s in symbols], ignore_index=True)


# --------------------------------------------------------------------------
# Modelli
# --------------------------------------------------------------------------

def causal_threshold(target: np.ndarray) -> float:
    """Regola del replay originale: mediana del training interno (85%, purge di 7)."""

    n = len(target)
    validation = max(4 * HORIZON_DAYS, (15 * n + 99) // 100)
    return float(np.median(target[: n - validation - HORIZON_DAYS]))


@dataclass
class Fitted:
    scaler: StandardScaler | None
    model: object

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return self.model.predict_proba(x)[:, 1]


def _fit(kind: str, x: np.ndarray, y: np.ndarray, c: float | None = None, iters: int | None = None) -> Fitted:
    if kind == "logistic":
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x), y)
        return Fitted(scaler, model)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
        max_iter=iters or 300, early_stopping=False, random_state=SEED).fit(x, y)
    return Fitted(None, model)


def fit_select(kind: str, x_tr, y_tr, x_va, y_va, x_all, y_all) -> tuple[Fitted, dict]:
    """Iperparametri sulla validazione causale, poi refit su tutta la storia ammessa."""

    if kind == "logistic":
        scores = []
        for c in LOGISTIC_C_GRID:
            p = _fit(kind, x_tr, y_tr, c=c).predict(x_va)
            scores.append((float(np.mean((p - y_va) ** 2)), c))
        score, c = min(scores, key=lambda item: (item[0], item[1]))
        return _fit(kind, x_all, y_all, c=c), {"C": c, "validation_brier": score}
    # Un solo fit sul training interno; il numero di iterazioni e' scelto con il Brier
    # della validazione temporale a ogni stadio (nessun dato di validazione nel fit).
    probe = _fit(kind, x_tr, y_tr, iters=300).model
    losses = [float(np.mean((p[:, 1] - y_va) ** 2)) for p in probe.staged_predict_proba(x_va)]
    best = int(np.argmin(losses)) + 1
    return _fit(kind, x_all, y_all, iters=best), {"iterations": best, "validation_brier": losses[best - 1]}


def run_replay(panel: pd.DataFrame, reference_detail: pd.DataFrame, progress=None) -> pd.DataFrame:
    """Per ogni settimana della coorte: fit sulle righe con target osservato, previsione al cutoff."""

    ref = reference_detail[(reference_detail.task == "classificazione")
                           & (reference_detail.method == "tradizionali/uniforme")].copy()
    ref["feature_time"] = pd.to_datetime(ref["feature_time"], utc=True)
    ref = ref.sort_values("week")
    panel = panel.copy()
    rows = []
    for week in ref.itertuples(index=False):
        cutoff = week.feature_time
        admitted = panel[(panel["target_end"] <= cutoff) & panel["target_vol"].notna()]
        # Soglia per asset con la regola originale; per BTC la soglia esatta del replay.
        thresholds = {a: causal_threshold(g.sort_values("day")["target_vol"].to_numpy())
                      for a, g in admitted.groupby("asset")}
        thresholds["BTCUSDT"] = float(week.threshold)
        admitted = admitted.assign(
            y_vol=(admitted["target_vol"] > admitted["asset"].map(thresholds)).astype(int),
            y_dir=(admitted["target_return"] > 0).astype(int))
        val_start = cutoff - pd.Timedelta(days=VALIDATION_DAYS)
        train = admitted[admitted["target_end"] <= val_start]
        valid = admitted[admitted["day"] > val_start]
        today = panel[(panel["day"] == cutoff)]
        for group, columns in GROUPS.items():
            cols = list(columns)
            complete = lambda frame: frame[frame[cols].notna().all(axis=1)]
            tr, va, al, te = complete(train), complete(valid), complete(admitted), complete(today)
            for kind in MODELS:
                for task, ycol in (("volatilita", "y_vol"), ("direzione", "y_dir")):
                    model, audit = fit_select(kind, tr[cols].to_numpy(), tr[ycol].to_numpy(),
                                              va[cols].to_numpy(), va[ycol].to_numpy(),
                                              al[cols].to_numpy(), al[ycol].to_numpy())
                    probability = model.predict(te[cols].to_numpy())
                    for asset, p, tv, tr_ in zip(te["asset"], probability, te["target_vol"], te["target_return"]):
                        if not np.isfinite(tv if task == "volatilita" else tr_):
                            continue
                        actual = int(tv > thresholds.get(asset, np.nan)) if task == "volatilita" else int(tr_ > 0)
                        rows.append({"week": int(week.week), "block_id": int(week.block_id), "cutoff": cutoff,
                                     "asset": asset, "task": task, "group": group, "model": kind,
                                     "probability": float(p), "actual": actual,
                                     "train_rows": len(al), "assets_in_training": al["asset"].nunique(),
                                     **audit})
        if progress:
            progress(int(week.week))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Metriche
# --------------------------------------------------------------------------

def _metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    pos, neg = y == 1, y == 0
    tpr = float(np.mean(pred[pos] == 1)) if pos.any() else np.nan
    tnr = float(np.mean(pred[neg] == 0)) if neg.any() else np.nan
    return {"n": int(len(y)), "positives": int(pos.sum()), "accuracy": float(np.mean(pred == y)),
            "balanced_accuracy": 0.5 * (tpr + tnr), "recall_alta": tpr, "specificity": tnr,
            "auc": float(roc_auc_score(y, p)) if pos.any() and neg.any() else np.nan,
            "brier": float(np.mean((p - y) ** 2))}


def bootstrap_balanced_accuracy(p, y, weeks, reps=5000, block=4, seed=20261029) -> tuple[float, float]:
    """IC 95% con bootstrap circolare a blocchi di 4 settimane (come i replay precedenti)."""

    rng = np.random.default_rng(seed)
    unique = np.sort(np.unique(weeks))
    index = {w: np.flatnonzero(weeks == w) for w in unique}
    n = len(unique)
    values = []
    for _ in range(reps):
        starts = rng.integers(0, n, size=(n + block - 1) // block)
        chosen = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        rows = np.concatenate([index[unique[i]] for i in chosen])
        m = _metrics(p[rows], y[rows])
        values.append(m["balanced_accuracy"])
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, frame in (("BTC", detail[detail.asset == "BTCUSDT"]), ("12 asset", detail)):
        for (task, group, model), g in frame.groupby(["task", "group", "model"], sort=False):
            p, y = g["probability"].to_numpy(), g["actual"].to_numpy()
            low, high = bootstrap_balanced_accuracy(p, y, g["week"].to_numpy(), reps=2000)
            rows.append({"scope": scope, "task": task, "group": group, "model": model,
                         **_metrics(p, y), "bal_acc_ci_low": low, "bal_acc_ci_high": high})
        for task, g in frame.groupby("task"):
            g = g.drop_duplicates(["week", "asset"])
            y = g["actual"].to_numpy()
            # volatilita': "sempre bassa"; direzione: "sempre su".
            prevalence = np.full(len(y), 0.0 if task == "volatilita" else 1.0)
            rows.append({"scope": scope, "task": task, "group": "baseline_costante",
                         "model": "-", **_metrics(prevalence, y)})
    return pd.DataFrame(rows)


def haar_increment(detail: pd.DataFrame, reps: int = 5000, block: int = 4,
                   seed: int = 20261029) -> pd.DataFrame:
    """Delta appaiato (con Haar − senza Haar) di balanced accuracy e Brier, IC bootstrap."""

    rows = []
    for scope, frame in (("BTC", detail[detail.asset == "BTCUSDT"]), ("12 asset", detail)):
        for (task, model), g in frame.groupby(["task", "model"], sort=False):
            wide = g.pivot_table(index=["week", "asset"], columns="group",
                                 values="probability").dropna()
            actual = g.drop_duplicates(["week", "asset"]).set_index(["week", "asset"])["actual"]
            y = actual.loc[wide.index].to_numpy()
            weeks = wide.index.get_level_values("week").to_numpy()
            base, cand = wide["har_intraday"].to_numpy(), wide["har_intraday_haar"].to_numpy()

            def deltas(rows_):
                mb, mc = _metrics(base[rows_], y[rows_]), _metrics(cand[rows_], y[rows_])
                return (mc["balanced_accuracy"] - mb["balanced_accuracy"], mc["brier"] - mb["brier"])

            point = deltas(np.arange(len(y)))
            rng = np.random.default_rng(seed)
            unique = np.sort(np.unique(weeks))
            index = {w: np.flatnonzero(weeks == w) for w in unique}
            n = len(unique)
            samples = []
            for _ in range(reps):
                starts = rng.integers(0, n, size=(n + block - 1) // block)
                chosen = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
                samples.append(deltas(np.concatenate([index[unique[i]] for i in chosen])))
            samples = np.asarray(samples)
            rows.append({"scope": scope, "task": task, "model": model, "n": len(y),
                         "delta_balanced_accuracy": point[0],
                         "bal_acc_ci_low": np.nanquantile(samples[:, 0], 0.025),
                         "bal_acc_ci_high": np.nanquantile(samples[:, 0], 0.975),
                         "delta_brier": point[1],
                         "brier_ci_low": np.quantile(samples[:, 1], 0.025),
                         "brier_ci_high": np.quantile(samples[:, 1], 0.975)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-detail", required=True)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        print(f"{output} esiste gia': nessuna sovrascrittura.", file=sys.stderr)
        return 2
    panel = build_panel(cache_dir=Path(args.cache_dir))
    reference = pd.read_csv(args.reference_detail)
    detail = run_replay(panel, reference, progress=lambda w: print(f"settimana {w}/90", flush=True))
    output.mkdir(parents=True)
    detail.to_csv(output / "detail.csv", index=False)
    summary = summarize(detail)
    summary.to_csv(output / "summary.csv", index=False)
    increment = haar_increment(detail)
    increment.to_csv(output / "haar_increment.csv", index=False)
    counts = panel.groupby("asset").agg(days=("day", "size"), first=("day", "min"), last=("day", "max"),
                                        labelled=("target_vol", lambda s: int(s.notna().sum())))
    counts.to_csv(output / "panel_counts.csv")
    (output / "manifest.json").write_text(json.dumps({
        "symbols": list(EXTENDED_SYMBOLS), "groups": {k: list(v) for k, v in GROUPS.items()},
        "models": list(MODELS), "horizon_days": HORIZON_DAYS, "validation_days": VALIDATION_DAYS,
        "haar_window_hours": HAAR_WINDOW_HOURS, "haar_scales_hours": list(HAAR_SCALES),
        "reference_detail": args.reference_detail}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(counts.to_string())
    print(summary.round(3).to_string(index=False))
    print(increment.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Correzioni 1 e 3 alle trasformate, misurate sulla coorte congelata a 90 settimane.

Correzione 1 - WST normalizzata per volatilita'. Prima della Wavelet Scattering
ogni finestra di 256 log-rendimenti viene divisa per la propria deviazione
standard. Kymatio e' omogenea di grado uno (filtri lineari e modulo), quindi
energie e coefficienti S1 perdono soltanto il livello di volatilita', gia'
descritto dalle caratteristiche tradizionali; entropie, concentrazioni, rapporti
recenti e S2 normalizzate sul genitore restano invariati. Scopo: eliminare lo
spostamento di distribuzione fra training e test delle energie WST.

Correzione 3 - penalita' differenziata per blocchi. Ridge e logistica ricevono
una penalita' moltiplicata per ``k`` soltanto sulle colonne delle trasformate.
Dopo la standardizzazione quelle colonne vengono moltiplicate per ``1/sqrt(k)``:
per la Ridge e la logistica L2 equivale a penalizzare i loro coefficienti con
``k * alpha`` (oppure ``k / C``). ``k`` e ``alpha``/``C`` sono scelti insieme
sulla stessa validazione causale usata dagli esperimenti precedenti.

Il modulo non modifica codice, dati o risultati gia' pubblicati: riusa cache,
segmento, cutoff, split causali, soglia mediana, bootstrap e regole dei gate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from . import modeling as _m
from . import volatility as _v
from .data import load_cache, most_recent_contiguous_segment
from .fourier_wavelet_features import (
    build_fourier_wavelet_feature_store,
    build_fourier_wavelet_volatility_dataset,
)
from .fourier_wavelet_volatility_evaluation import (
    EVALUATION_WEEKS,
    _actual_volatility,
)
from .fourier_wavelet_volatility_experiment import (
    _read_reference_manifest,
    _request_from_manifest,
    _validate_reference_cohort,
    _validate_segment,
)
from .fourier_wavelet_volatility_stats import _method_series, _paired_row
from .rolling_evaluation import build_rolling_cutoffs, required_rolling_rows
from .scattering import (
    MAIN_WST_CONFIG,
    WST_FEATURE_NAMES,
    _features_from_coefficients,
    _transform_signals,
    _validate_ohlcv,
)


BLOCK_PENALTY_MULTIPLIERS: tuple[float, ...] = (1.0, 10.0, 100.0, 1_000.0, 10_000.0)
PRIMARY_CANDIDATE = "tradizionali_fourier_scattering_norm/blocchi"
PRIMARY_REFERENCE = "tradizionali/uniforme"
MIN_RELATIVE_IMPROVEMENT = 0.02
MIN_BLOCK_WINS = 2

# (gruppo, schema di penalita'). Le prime tre righe riproducono il replay del
# 29 ottobre: servono da controllo di identita' prima di leggere le correzioni.
METHODS: tuple[tuple[str, str], ...] = (
    ("tradizionali", "uniforme"),
    ("tradizionali_scattering", "uniforme"),
    ("tradizionali_fourier_scattering", "uniforme"),
    ("tradizionali_scattering_norm", "uniforme"),
    ("tradizionali_fourier_scattering_norm", "uniforme"),
    ("tradizionali_scattering", "blocchi"),
    ("tradizionali_fourier_scattering", "blocchi"),
    ("tradizionali_scattering_norm", "blocchi"),
    ("tradizionali_fourier_scattering_norm", "blocchi"),
)

# Confronti dichiarati prima del replay. Il primo e' il gate principale.
COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("correzioni_1_3_vs_tradizionali", PRIMARY_CANDIDATE, PRIMARY_REFERENCE),
    ("correzione_1_vs_tradizionali",
     "tradizionali_fourier_scattering_norm/uniforme", PRIMARY_REFERENCE),
    ("correzione_3_vs_tradizionali",
     "tradizionali_fourier_scattering/blocchi", PRIMARY_REFERENCE),
    ("correzione_1_vs_completo_originale",
     "tradizionali_fourier_scattering_norm/uniforme",
     "tradizionali_fourier_scattering/uniforme"),
    ("correzione_3_vs_completo_originale",
     "tradizionali_fourier_scattering/blocchi",
     "tradizionali_fourier_scattering/uniforme"),
    ("correzioni_1_3_vs_completo_originale", PRIMARY_CANDIDATE,
     "tradizionali_fourier_scattering/uniforme"),
    ("scattering_norm_blocchi_vs_tradizionali",
     "tradizionali_scattering_norm/blocchi", PRIMARY_REFERENCE),
)


# --------------------------------------------------------------------------
# Correzione 1: WST normalizzata per volatilita'
# --------------------------------------------------------------------------

def normalize_window_signals(signals: np.ndarray) -> np.ndarray:
    """Divide ogni riga per la sua deviazione standard (ddof=0); zero resta zero."""

    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("I segnali devono avere forma (finestre, campioni).")
    scale = np.std(values, axis=1, keepdims=True)
    return np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)


def _window_signals(frame: pd.DataFrame, window_size: int) -> np.ndarray:
    """Stessi 256 log-rendimenti causali di ``extract_wst_feature_frame``."""

    opens = frame["open"].to_numpy(dtype=np.float64, copy=True)
    closes = frame["close"].to_numpy(dtype=np.float64, copy=True)
    close_returns = np.diff(np.log(closes))
    count = len(frame) - window_size + 1
    signals = np.empty((count, window_size), dtype=np.float64)
    signals[:, 0] = np.log(closes[:count] / opens[:count])
    signals[:, 1:] = np.lib.stride_tricks.sliding_window_view(
        close_returns, window_size - 1
    )
    if not np.isfinite(signals).all():
        raise ValueError("I rendimenti logaritmici devono essere finiti.")
    return signals


def extract_normalized_wst_feature_frame(
    frame: pd.DataFrame, window_size: int = 256, *, batch_size: int = 128
) -> pd.DataFrame:
    """Le 34 caratteristiche WST calcolate sui rendimenti divisi per la loro std."""

    if window_size != MAIN_WST_CONFIG.shape:
        raise ValueError("window_size deve essere 256.")
    if len(frame) < window_size:
        raise ValueError("Servono almeno 256 righe.")
    _validate_ohlcv(frame)
    signals = normalize_window_signals(_window_signals(frame, window_size))
    rows = [
        _features_from_coefficients(_transform_signals(signals[start:start + batch_size]))
        for start in range(0, len(signals), batch_size)
    ]
    names = [f"{name}_norm" for name in WST_FEATURE_NAMES]
    return pd.DataFrame(np.vstack(rows), columns=names)


# --------------------------------------------------------------------------
# Correzione 3: penalita' differenziata per blocchi
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockLinearFit:
    scaler: StandardScaler
    weights: np.ndarray
    model: object
    smearing_factor: float = 1.0


def block_weights(transform_mask: np.ndarray, multiplier: float) -> np.ndarray:
    mask = np.asarray(transform_mask, dtype=bool)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Il moltiplicatore di penalita' deve essere positivo.")
    return np.where(mask, 1.0 / np.sqrt(multiplier), 1.0)


def _design(fit_scaler: StandardScaler, weights: np.ndarray, features) -> np.ndarray:
    return fit_scaler.transform(np.asarray(features, dtype=float)) * weights


def fit_block_ridge(features, target, transform_mask, alpha: float, multiplier: float) -> BlockLinearFit:
    """Ridge sul log-target con penalita' ``alpha*multiplier`` sulle trasformate."""

    x = np.asarray(features, dtype=float)
    y = np.log(np.asarray(target, dtype=float) + _m.LOG_TARGET_EPSILON)
    scaler = StandardScaler().fit(x)
    weights = block_weights(transform_mask, multiplier)
    design = _design(scaler, weights, x)
    model = Ridge(alpha=float(alpha)).fit(design, y)
    smear = float(np.mean(np.exp(y - model.predict(design))))
    if not np.isfinite(smear) or smear <= 0:
        raise ValueError("Fattore di Duan non finito.")
    return BlockLinearFit(scaler, weights, model, smear)


def predict_block_ridge(fit: BlockLinearFit, features) -> np.ndarray:
    raw = fit.model.predict(_design(fit.scaler, fit.weights, features))
    return np.maximum(np.exp(raw) * fit.smearing_factor - _m.LOG_TARGET_EPSILON, 0.0)


def fit_block_logistic(features, labels, transform_mask, c: float, multiplier: float) -> BlockLinearFit:
    x = np.asarray(features, dtype=float)
    scaler = StandardScaler().fit(x)
    weights = block_weights(transform_mask, multiplier)
    model = LogisticRegression(C=float(c), penalty="l2", solver="lbfgs", max_iter=2000)
    model.fit(_design(scaler, weights, x), np.asarray(labels, dtype=int))
    return BlockLinearFit(scaler, weights, model)


def predict_block_logistic(fit: BlockLinearFit, features) -> np.ndarray:
    return fit.model.predict_proba(_design(fit.scaler, fit.weights, features))[:, 1]


def _rmse(errors: np.ndarray) -> float:
    scale = float(np.max(np.abs(errors)))
    return scale * float(np.sqrt(np.mean((errors / scale) ** 2))) if scale else 0.0


def _choose(scores: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Minimo punteggio; a parita' la regolarizzazione piu' forte (k, poi alpha)."""

    finite = [item for item in scores if np.isfinite(item[0])]
    if not finite:
        raise ValueError("Nessun candidato valutabile.")
    best = min(score for score, _, _ in finite)
    tied = [item for item in finite if np.isclose(item[0], best, rtol=1e-12, atol=1e-15)]
    return max(tied, key=lambda item: (item[1], item[2]))


def select_and_forecast(
    features: pd.DataFrame,
    target: np.ndarray,
    labels: np.ndarray,
    split: _m.CausalValidationSplit,
    latest: pd.DataFrame,
    transform_mask: np.ndarray,
    scheme: str,
) -> dict[str, float]:
    """Selezione sugli stessi train/origini causali, refit su tutta la storia."""

    multipliers = (1.0,) if scheme == "uniforme" else BLOCK_PENALTY_MULTIPLIERS
    if scheme not in ("uniforme", "blocchi"):
        raise ValueError("Schema di penalita' sconosciuto.")
    x = features.to_numpy(dtype=float)
    train, origins = split.train, split.validation_origins
    reg_scores, class_scores = [], []
    for k in multipliers:
        for alpha in _m.RIDGE_ALPHA_GRID:
            fit = fit_block_ridge(x[train], target[train], transform_mask, alpha, k)
            errors = predict_block_ridge(fit, x[origins]) - target[origins]
            reg_scores.append((_rmse(errors), k, alpha))
        for c in _m.LOGISTIC_C_GRID:
            fit = fit_block_logistic(x[train], labels[train], transform_mask, c, k)
            probability = predict_block_logistic(fit, x[origins])
            # A parita' si preferisce C piu' piccolo: si ordina su -C.
            class_scores.append((float(np.mean((probability - labels[origins]) ** 2)), k, -c))
    reg_score, reg_k, alpha = _choose(reg_scores)
    class_score, class_k, negative_c = _choose(class_scores)
    ridge = fit_block_ridge(x, target, transform_mask, alpha, reg_k)
    logistic = fit_block_logistic(x, labels, transform_mask, -negative_c, class_k)
    latest_x = latest.to_numpy(dtype=float)
    return {
        "predicted_volatility": float(predict_block_ridge(ridge, latest_x)[0]),
        "probability": float(predict_block_logistic(logistic, latest_x)[0]),
        "alpha": float(alpha), "regression_multiplier": float(reg_k),
        "validation_rmse": float(reg_score),
        "C": float(-negative_c), "classification_multiplier": float(class_k),
        "validation_brier": float(class_score),
    }


# --------------------------------------------------------------------------
# Replay sulla coorte congelata
# --------------------------------------------------------------------------

def _group_frames(store, normalized: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t, f, s = store.traditional, store.fourier, store.scattering
    return {
        "tradizionali": t,
        "tradizionali_scattering": pd.concat([t, s], axis=1),
        "tradizionali_fourier_scattering": pd.concat([t, f, s], axis=1),
        "tradizionali_scattering_norm": pd.concat([t, normalized], axis=1),
        "tradizionali_fourier_scattering_norm": pd.concat([t, f, normalized], axis=1),
    }


def run_transform_fixes_replay(
    reference_manifest_path: str | Path,
    *,
    cache_dir: str | Path = "data/cache",
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    reference = _read_reference_manifest(reference_manifest_path)
    request = _request_from_manifest(reference)
    frame, cache_metadata = load_cache(request, Path(cache_dir))
    minimum = required_rolling_rows("1d", weeks=EVALUATION_WEEKS, window_size=256)
    segment = most_recent_contiguous_segment(frame, "1d", min_points=minimum).segment
    _validate_segment(reference, segment, cache_metadata)
    cutoffs = build_rolling_cutoffs(segment, "1d", weeks=EVALUATION_WEEKS, window_size=256)
    _validate_reference_cohort(reference, cutoffs)

    store = build_fourier_wavelet_feature_store(segment, "1d", 256)
    normalized = extract_normalized_wst_feature_frame(segment)
    full = build_fourier_wavelet_volatility_dataset(segment, "1d", feature_store=store)
    groups = _group_frames(store, normalized)
    traditional_count = store.traditional.shape[1]
    horizon, window = full.horizon_steps, full.window_size

    rows: list[dict] = []
    for cutoff in cutoffs.itertuples(index=False):
        prefix = int(cutoff.prefix_rows)
        labelled = prefix - window - horizon + 1
        latest_index = prefix - window
        target = full.target_volatility.iloc[:labelled].to_numpy(dtype=float)
        split = _m.build_causal_validation_split(
            full.feature_times.iloc[:labelled].reset_index(drop=True),
            full.target_end_times.iloc[:labelled].reset_index(drop=True),
            horizon,
        )
        threshold = float(np.median(target[split.train]))
        labels = (target > threshold).astype(int)
        actual = _actual_volatility(segment, cutoff)
        common = {
            "week": int(cutoff.week), "block_id": int(cutoff.block_id),
            "feature_time": cutoff.cutoff_time, "actual_volatility": actual,
            "threshold": threshold, "supervised_rows": labelled,
        }
        for group, scheme in METHODS:
            values = groups[group]
            mask = np.arange(values.shape[1]) >= traditional_count
            result = select_and_forecast(
                values.iloc[:labelled], target, labels, split,
                values.iloc[[latest_index]], mask, scheme,
            )
            method = f"{group}/{scheme}"
            actual_class = int(actual > threshold)
            rows.append({**common, "task": "regressione", "group": group, "scheme": scheme,
                         "method": method, "actual": actual,
                         "prediction": result["predicted_volatility"], "valid": True,
                         "alpha": result["alpha"], "multiplier": result["regression_multiplier"],
                         "validation_score": result["validation_rmse"]})
            rows.append({**common, "task": "classificazione", "group": group, "scheme": scheme,
                         "method": method, "actual": actual_class,
                         "prediction": result["probability"], "valid": True,
                         "C": result["C"], "multiplier": result["classification_multiplier"],
                         "validation_score": result["validation_brier"]})
        persistence = float(target[-1])
        rows.append({**common, "task": "regressione", "group": "baseline_persistenza",
                     "scheme": "-", "method": "baseline_persistenza/last_observation",
                     "actual": actual, "prediction": persistence, "valid": True})
        rows.append({**common, "task": "classificazione", "group": "baseline_prevalenza",
                     "scheme": "-", "method": "baseline_prevalenza/constant_probability",
                     "actual": int(actual > threshold), "prediction": float(labels.mean()),
                     "valid": True})
        if progress is not None:
            progress(int(cutoff.week), EVALUATION_WEEKS)

    detail = pd.DataFrame(rows)
    metadata = {
        "segment_rows": int(len(segment)),
        "segment_start_utc": pd.Timestamp(segment.open_time.iloc[0]).isoformat(),
        "segment_end_utc": pd.Timestamp(segment.open_time.iloc[-1]).isoformat(),
        "cache_csv_sha256": cache_metadata.get("csv_sha256"),
        "first_cutoff_utc": pd.Timestamp(cutoffs.cutoff_time.iloc[0]).isoformat(),
        "last_cutoff_utc": pd.Timestamp(cutoffs.cutoff_time.iloc[-1]).isoformat(),
        "weeks": EVALUATION_WEEKS,
        "block_penalty_multipliers": list(BLOCK_PENALTY_MULTIPLIERS),
        "ridge_alpha_grid": list(_m.RIDGE_ALPHA_GRID),
        "logistic_c_grid": list(_m.LOGISTIC_C_GRID),
        "methods": [f"{g}/{s}" for g, s in METHODS],
        "primary_candidate": PRIMARY_CANDIDATE,
        "primary_reference": PRIMARY_REFERENCE,
    }
    return detail, metadata


def compare(detail: pd.DataFrame, weeks: int = EVALUATION_WEEKS) -> pd.DataFrame:
    """Confronti appaiati e gate con lo stesso bootstrap del 29 ottobre."""

    baselines = {"regressione": "baseline_persistenza/last_observation",
                 "classificazione": "baseline_prevalenza/constant_probability"}
    rows = []
    for task in ("regressione", "classificazione"):
        baseline = _method_series(detail, task, baselines[task], weeks)
        for name, candidate_method, reference_method in COMPARISONS:
            candidate = _method_series(detail, task, candidate_method, weeks)
            reference = _method_series(detail, task, reference_method, weeks)
            row = _paired_row(candidate, reference, task=task, comparison=name, role="correzioni",
                              candidate_group=candidate_method.split("/")[0],
                              reference_group=reference_method.split("/")[0],
                              candidate_method=candidate_method, reference_method=reference_method)
            versus_baseline = _paired_row(candidate, baseline, task=task, comparison="baseline",
                                          role="baseline", candidate_group="", reference_group="",
                                          candidate_method=candidate_method,
                                          reference_method=baselines[task])
            row["beats_naive_baseline"] = bool(versus_baseline["delta"] < 0)
            row["gate_support"] = row["complete_support"]
            row["gate_2_percent"] = bool(row["relative_improvement"] >= MIN_RELATIVE_IMPROVEMENT)
            row["gate_ci"] = bool(row["ci_upper"] < 0)
            row["gate_blocks"] = bool(row["block_wins"] >= MIN_BLOCK_WINS)
            row["robusto"] = bool(row["gate_support"] and row["gate_2_percent"] and row["gate_ci"]
                                  and row["gate_blocks"] and row["beats_naive_baseline"])
            rows.append(row)
    keep = ["task", "comparison", "candidate_method", "reference_method", "candidate_metric",
            "reference_metric", "delta", "relative_improvement", "ci_lower", "ci_upper",
            "block_wins", "weekly_wins", "weekly_losses", "common_weeks", "beats_naive_baseline",
            "gate_support", "gate_2_percent", "gate_ci", "gate_blocks", "robusto"]
    return pd.DataFrame(rows)[keep]


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, method), part in detail.groupby(["task", "method"], sort=False):
        error = part["prediction"].to_numpy(float) - part["actual"].to_numpy(float)
        metric = _rmse(error) if task == "regressione" else float(np.mean(error ** 2))
        row = {"task": task, "method": method, "weeks": len(part),
               "metric": "rmse" if task == "regressione" else "brier", "value": metric}
        if "multiplier" in part and part["multiplier"].notna().any():
            counts = part["multiplier"].value_counts().sort_index()
            row["multiplier_counts"] = "; ".join(f"k={k:g}:{n}" for k, n in counts.items())
        rows.append(row)
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        print(f"La cartella {output} esiste gia': nessuna sovrascrittura.", file=sys.stderr)
        return 2

    def report(week: int, total: int) -> None:
        print(f"settimana {week}/{total}", flush=True)

    detail, metadata = run_transform_fixes_replay(
        args.reference_manifest, cache_dir=args.cache_dir, progress=report)
    output.mkdir(parents=True)
    tables = {"detail": detail, "summary": summarize(detail), "comparisons": compare(detail)}
    files = {}
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False)
        files[name] = {"sha256": _sha256(path), "rows": int(len(table))}
    manifest = {**metadata, "files": files,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "reference_manifest": str(args.reference_manifest)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(tables["summary"].to_string(index=False))
    print(tables["comparisons"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

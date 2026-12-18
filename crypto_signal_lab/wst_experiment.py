"""Esperimento WST riproducibile su BTCUSDT giornaliero e 90 settimane."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from typing import Callable
from uuid import uuid4

import numpy as np
import pandas as pd
import sklearn

from .data import (
    BinanceClient,
    DataRequest,
    MarketDataError,
    fetch_market_data,
    most_recent_contiguous_segment,
)
from .evaluation_stats import (
    BOOTSTRAP_BLOCK_WEEKS,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
)
from .modeling import LOGISTIC_C_GRID, RIDGE_ALPHA_GRID
from .rolling_evaluation import (
    RollingEvaluationResult,
    required_rolling_rows,
    run_wst_rolling_evaluation,
)
from .scattering import scattering_runtime_metadata
from .volatility import build_feature_store


@dataclass(frozen=True)
class WSTExperimentRun:
    request: DataRequest
    metadata: dict[str, object]
    segment: pd.DataFrame
    result: RollingEvaluationResult
    runtime: dict[str, object]


def _segment_sha256(frame: pd.DataFrame) -> str:
    canonical = frame.to_csv(
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S.%f%z",
        lineterminator="\n",
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _runtime_metadata() -> dict[str, object]:
    return {
        **scattering_runtime_metadata(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }


def _validate_result_cohort(result: RollingEvaluationResult, segment: pd.DataFrame) -> None:
    if result.weeks != 90 or len(result.cutoffs) != 90:
        raise RuntimeError("Il runner WST deve restituire esattamente 90 settimane.")
    cutoffs = result.cutoffs
    required = {"week", "block_id", "hidden_start_time", "hidden_end_time"}
    missing = required.difference(cutoffs.columns)
    if missing:
        raise RuntimeError(f"Audit dei cutoff incompleto: {', '.join(sorted(missing))}.")
    if cutoffs.week.tolist() != list(range(1, 91)):
        raise RuntimeError("Le settimane WST devono essere numerate da 1 a 90.")
    if cutoffs.groupby("block_id").size().to_dict() != {1: 30, 2: 30, 3: 30}:
        raise RuntimeError("Le 90 settimane WST devono formare tre blocchi da 30.")
    last_observation = pd.to_datetime(segment["open_time"].iloc[-1], utc=True)
    if pd.to_datetime(cutoffs["hidden_end_time"].iloc[-1], utc=True) != last_observation:
        raise RuntimeError("L'ultima settimana nascosta non termina sull'ultima candela reale.")


def run_wst_90_week_experiment(
    request: DataRequest,
    *,
    cache_dir: str | Path = "data/cache",
    client: BinanceClient | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> WSTExperimentRun:
    """Scarica dati reali e lancia il protocollo WST fisso senza fallback sintetici."""

    normalized = request.normalized()
    if normalized.symbol != "BTCUSDT" or normalized.interval != "1d":
        raise ValueError("L'esperimento fissato richiede la coppia BTCUSDT e intervallo 1d.")
    frame, source_metadata = fetch_market_data(
        normalized,
        cache_dir=cache_dir,
        client=client,
    )
    minimum = required_rolling_rows("1d", weeks=90, window_size=256)
    continuity = most_recent_contiguous_segment(frame, "1d", min_points=minimum)
    segment = continuity.segment
    metadata = {
        **source_metadata,
        "discarded_rows_before_latest_segment": int(len(frame) - len(segment)),
        "continuity_gap_count": int(len(continuity.gaps)),
        "segment_start_utc": segment["open_time"].iloc[0].isoformat(),
        "segment_end_utc": segment["open_time"].iloc[-1].isoformat(),
        "segment_rows": int(len(segment)),
        "segment_sha256": _segment_sha256(segment),
    }
    store = build_feature_store(segment, "1d", 256, include_wst=True)
    result = run_wst_rolling_evaluation(
        segment,
        "1d",
        feature_store=store,
        progress_callback=progress_callback,
    )
    _validate_result_cohort(result, segment)
    return WSTExperimentRun(
        request=normalized,
        metadata=metadata,
        segment=segment.copy(deep=True),
        result=result,
        runtime=_runtime_metadata(),
    )


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            return None
        timestamp = pd.Timestamp(value)
        timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
        return timestamp.isoformat()
    if isinstance(value, pd.Timedelta):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _serializable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy(deep=True)
    for column in result.columns:
        series = result[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype) or np.issubdtype(
            series.dtype, np.datetime64
        ):
            result[column] = series.map(_json_ready)
        elif series.dtype == "object":
            result[column] = series.map(
                lambda value: (
                    json.dumps(_json_ready(value), ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"))
                    if isinstance(value, (tuple, list, dict, set))
                    else _json_ready(value)
                )
            )
    return result


def _manifest(run: WSTExperimentRun, filenames: dict[str, str]) -> dict[str, object]:
    cutoffs = run.result.cutoffs
    segment_hash = _segment_sha256(run.segment)
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "request": asdict(run.request.normalized()),
        "source": _json_ready(run.metadata),
        "dataset": {
            "segment_rows": int(len(run.segment)),
            "segment_start_utc": pd.Timestamp(run.segment["open_time"].iloc[0]).isoformat(),
            "segment_end_utc": pd.Timestamp(run.segment["open_time"].iloc[-1]).isoformat(),
            "segment_sha256": segment_hash,
            "source_csv_sha256": run.metadata.get("csv_sha256"),
        },
        "cohort": {
            "weeks": int(run.result.weeks),
            "blocks": sorted(int(value) for value in cutoffs["block_id"].unique()),
            "hidden_start_utc": pd.Timestamp(cutoffs["hidden_start_time"].iloc[0]).isoformat(),
            "hidden_end_utc": pd.Timestamp(cutoffs["hidden_end_time"].iloc[-1]).isoformat(),
            "first_cutoff_utc": pd.Timestamp(cutoffs["cutoff_time"].iloc[0]).isoformat(),
            "last_cutoff_utc": pd.Timestamp(cutoffs["cutoff_time"].iloc[-1]).isoformat(),
        },
        "runtime": _json_ready(run.runtime),
        "protocol": {
            "window_size": 256,
            "horizon_days": 7,
            "logistic_c_grid": list(LOGISTIC_C_GRID),
            "ridge_alpha_grid": list(RIDGE_ALPHA_GRID),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
            "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        },
        "row_counts": {
            "detail": int(len(run.result.detail)),
            "summary": int(len(run.result.summary)),
            "block_metrics": int(len(run.result.block_metrics)),
            "paired_comparisons": int(len(run.result.paired_comparisons)),
            "evidence": int(len(run.result.evidence)),
        },
        "files": filenames,
    }


def save_wst_experiment(
    run: WSTExperimentRun,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Salva tabelle e manifest con sostituzione atomica di ogni file."""

    output = Path(output_dir)
    current_hash = _segment_sha256(run.segment)
    manifest_path = output / "manifest.json"
    managed_names = {
        "detail.csv", "summary.csv", "block_metrics.csv",
        "paired_comparisons.csv", "evidence.csv", "manifest.json",
    }
    if output.exists():
        if manifest_path.exists():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_hash = existing["dataset"]["segment_sha256"]
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise FileExistsError(
                    "La directory contiene un manifest non verificabile; nessun file sovrascritto."
                ) from exc
            if existing_hash != current_hash:
                raise FileExistsError(
                    "La directory contiene risultati di un dataset con hash differente."
                )
        elif any((output / name).exists() for name in managed_names):
            raise FileExistsError(
                "La directory contiene file di risultato senza un manifest verificabile."
            )
    output.mkdir(parents=True, exist_ok=True)

    tables = {
        "detail": run.result.detail,
        "summary": run.result.summary,
        "block_metrics": run.result.block_metrics,
        "paired_comparisons": run.result.paired_comparisons,
        "evidence": run.result.evidence,
    }
    paths = {name: output / f"{name}.csv" for name in tables}
    paths["manifest"] = manifest_path
    filenames = {name: path.name for name, path in paths.items()}
    manifest = _manifest(run, filenames)

    temporary: dict[str, Path] = {}
    try:
        for name, table in tables.items():
            temp = output / f".{paths[name].name}.{uuid4().hex}.tmp"
            _serializable_frame(table).to_csv(temp, index=False, lineterminator="\n")
            temporary[name] = temp
        manifest_temp = output / f".manifest.json.{uuid4().hex}.tmp"
        manifest_temp.write_text(
            json.dumps(_json_ready(manifest), indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        temporary["manifest"] = manifest_temp
        for name in tables:
            temporary[name].replace(paths[name])
        temporary["manifest"].replace(paths["manifest"])
    finally:
        for temp in temporary.values():
            if temp.exists():
                temp.unlink()
    return paths

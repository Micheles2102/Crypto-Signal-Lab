"""Cache-only replay and atomic artifacts for Fourier + Morlet volatility."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from typing import Callable
from uuid import uuid4

import pandas as pd

from .data import (
    DataRequest,
    MarketDataError,
    _file_sha256,
    load_cache,
    most_recent_contiguous_segment,
)
from .fourier_wavelet_features import (
    FOURIER_ACTIVITY_FEATURE_NAMES,
    FOURIER_WAVELET_VOLATILITY_GROUPS,
    build_fourier_wavelet_feature_store,
)
from .fourier_wavelet_volatility_evaluation import (
    FourierWaveletVolatilityResult,
    run_fourier_wavelet_volatility_90_week_evaluation,
)
from .fourier_wavelet_volatility_stats import (
    BOOTSTRAP_BLOCK_WEEKS,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
)
from .modeling import LOGISTIC_C_GRID, LOG_TARGET_EPSILON, RIDGE_ALPHA_GRID
from .rolling_evaluation import build_rolling_cutoffs, required_rolling_rows
from .scattering import WST_FEATURE_NAMES
from .volatility import TRADITIONAL_FEATURE_NAMES
from .wst_experiment import (
    _json_ready,
    _runtime_metadata,
    _segment_sha256,
    _serializable_frame,
)


_TABLE_NAMES = (
    "detail",
    "summary",
    "calibration",
    "block_metrics",
    "paired_comparisons",
    "evidence",
)
_REQUEST_KEYS = {
    "symbol",
    "interval",
    "start_date",
    "end_date",
    "max_rows",
    "use_cache",
}


@dataclass(frozen=True)
class FourierWaveletVolatilityExperimentRun:
    reference_manifest: dict[str, object]
    request: DataRequest
    metadata: dict[str, object]
    segment: pd.DataFrame
    result: FourierWaveletVolatilityResult
    runtime: dict[str, object]


def _mapping(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Il campo {name} del manifest deve essere un oggetto.")
    return value


def _required(mapping: dict, keys: set[str], name: str) -> None:
    missing = keys.difference(mapping)
    if missing:
        raise ValueError(
            f"Manifest {name} incompleto: {', '.join(sorted(missing))}."
        )


def _read_reference_manifest(path: str | Path) -> dict[str, object]:
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Manifest WST di riferimento assente o non valido.") from error
    manifest = _mapping(manifest, "radice")
    if manifest.get("schema_version") != 1:
        raise ValueError("Schema del manifest WST non supportato.")
    for name in ("request", "dataset", "cohort", "protocol"):
        _mapping(manifest.get(name), name)
    return manifest


def _request_from_manifest(manifest: dict[str, object]) -> DataRequest:
    source = _mapping(manifest["request"], "request")
    _required(source, _REQUEST_KEYS, "request")
    if set(source) != _REQUEST_KEYS:
        raise ValueError("Il manifest request contiene campi inattesi.")
    try:
        request = DataRequest(**source).normalized()
    except (TypeError, ValueError) as error:
        raise ValueError("La richiesta congelata nel manifest non è valida.") from error
    if request.symbol != "BTCUSDT":
        raise ValueError("Il replay congelato richiede il simbolo BTCUSDT.")
    if request.interval != "1d":
        raise ValueError("Il replay congelato richiede intervallo giornaliero 1d.")
    protocol = _mapping(manifest["protocol"], "protocol")
    if protocol.get("window_size") != 256 or protocol.get("horizon_days") != 7:
        raise ValueError(
            "Il protocollo congelato deve usare finestra 256 e orizzonte 7 giorni."
        )
    return request


def _utc(value, name: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
        timestamp = (
            timestamp.tz_localize("UTC")
            if timestamp.tzinfo is None
            else timestamp.tz_convert("UTC")
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Timestamp non valido nel campo {name}.") from error
    if pd.isna(timestamp):
        raise ValueError(f"Timestamp non valido nel campo {name}.")
    return timestamp


def _validate_segment(
    manifest: dict[str, object],
    segment: pd.DataFrame,
    metadata: dict[str, object],
) -> None:
    dataset = _mapping(manifest["dataset"], "dataset")
    _required(
        dataset,
        {
            "segment_rows",
            "segment_start_utc",
            "segment_end_utc",
            "segment_sha256",
            "source_csv_sha256",
        },
        "dataset",
    )
    expected_rows = dataset["segment_rows"]
    if isinstance(expected_rows, bool) or not isinstance(expected_rows, int):
        raise ValueError("Il numero di righe nel manifest non è valido.")
    if len(segment) != expected_rows:
        raise RuntimeError(
            f"Numero di righe diverso dalla coorte congelata: {len(segment)} != {expected_rows}."
        )
    actual_start = pd.to_datetime(segment["open_time"].iloc[0], utc=True)
    actual_end = pd.to_datetime(segment["open_time"].iloc[-1], utc=True)
    if actual_start != _utc(dataset["segment_start_utc"], "segment_start_utc"):
        raise RuntimeError("L'estremo di inizio del segmento non coincide.")
    if actual_end != _utc(dataset["segment_end_utc"], "segment_end_utc"):
        raise RuntimeError("L'estremo di fine del segmento non coincide.")
    if _segment_sha256(segment) != dataset["segment_sha256"]:
        raise RuntimeError("L'hash del segmento non coincide con il riferimento WST.")
    if metadata.get("csv_sha256") != dataset["source_csv_sha256"]:
        raise RuntimeError("L'hash del CSV della cache non coincide con il riferimento.")


def _validate_reference_cohort(
    manifest: dict[str, object], expected: pd.DataFrame
) -> None:
    cohort = _mapping(manifest["cohort"], "cohort")
    _required(
        cohort,
        {
            "weeks",
            "blocks",
            "hidden_start_utc",
            "hidden_end_utc",
            "first_cutoff_utc",
            "last_cutoff_utc",
        },
        "cohort",
    )
    if cohort["weeks"] != 90 or cohort["blocks"] != [1, 2, 3]:
        raise RuntimeError("La coorte deve avere 90 settimane in tre blocchi da 30.")
    expected_values = {
        "hidden_start_utc": expected["hidden_start_time"].iloc[0],
        "hidden_end_utc": expected["hidden_end_time"].iloc[-1],
        "first_cutoff_utc": expected["cutoff_time"].iloc[0],
        "last_cutoff_utc": expected["cutoff_time"].iloc[-1],
    }
    for key, value in expected_values.items():
        if _utc(cohort[key], key) != pd.to_datetime(value, utc=True):
            raise RuntimeError(
                f"La coorte congelata non coincide con settimane/cutoff: {key}."
            )


def _validate_runner_cutoffs(
    result: FourierWaveletVolatilityResult, expected: pd.DataFrame
) -> None:
    if result.interval != "1d" or result.weeks != 90 or result.horizon_steps != 7:
        raise RuntimeError("Il runner non ha restituito il protocollo 1d/90/7.")
    missing = set(expected.columns).difference(result.cutoffs.columns)
    if missing:
        raise RuntimeError(
            f"Audit dei cutoff incompleto: {', '.join(sorted(missing))}."
        )
    try:
        pd.testing.assert_frame_equal(
            result.cutoffs.loc[:, expected.columns].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise RuntimeError(
            "I cutoff restituiti non coincidono con la coorte congelata."
        ) from error
    for name in _TABLE_NAMES:
        table = getattr(result, name)
        if not isinstance(table, pd.DataFrame) or table.empty:
            raise RuntimeError(f"La tabella {name} del risultato è vuota.")


def _deepcopy_json(value):
    return json.loads(json.dumps(value))


def run_fourier_wavelet_volatility_experiment(
    reference_manifest_path: str | Path,
    *,
    cache_dir: str | Path = "data/cache",
    progress_callback: Callable[[int, int], None] | None = None,
) -> FourierWaveletVolatilityExperimentRun:
    """Replay the frozen WST cohort from its exact verified local cache only."""

    reference = _read_reference_manifest(reference_manifest_path)
    request = _request_from_manifest(reference)
    frame, cache_metadata = load_cache(request, Path(cache_dir))
    minimum = required_rolling_rows("1d", weeks=90, window_size=256)
    continuity = most_recent_contiguous_segment(
        frame, "1d", min_points=minimum
    )
    segment = continuity.segment
    _validate_segment(reference, segment, cache_metadata)
    expected_cutoffs = build_rolling_cutoffs(
        segment, "1d", weeks=90, window_size=256
    )
    _validate_reference_cohort(reference, expected_cutoffs)
    store = build_fourier_wavelet_feature_store(segment, "1d", 256)
    result = run_fourier_wavelet_volatility_90_week_evaluation(
        segment,
        feature_store=store,
        progress_callback=progress_callback,
    )
    _validate_runner_cutoffs(result, expected_cutoffs)
    metadata = {
        **cache_metadata,
        "discarded_rows_before_latest_segment": int(len(frame) - len(segment)),
        "continuity_gap_count": int(len(continuity.gaps)),
        "segment_rows": int(len(segment)),
        "segment_start_utc": pd.Timestamp(segment.open_time.iloc[0]).isoformat(),
        "segment_end_utc": pd.Timestamp(segment.open_time.iloc[-1]).isoformat(),
        "segment_sha256": _segment_sha256(segment),
    }
    return FourierWaveletVolatilityExperimentRun(
        reference_manifest=_deepcopy_json(reference),
        request=request,
        metadata=metadata,
        segment=segment.copy(deep=True),
        result=result,
        runtime=_runtime_metadata(),
    )


def _canonical_json_hash(value: dict[str, object]) -> str:
    payload = json.dumps(
        _json_ready(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _feature_record(names) -> dict[str, object]:
    values = list(names)
    return {"count": len(values), "names": values}


def _manifest_for_save(
    run: FourierWaveletVolatilityExperimentRun,
    files: dict[str, dict[str, object]],
) -> dict[str, object]:
    cutoffs = run.result.cutoffs
    full_names = (
        tuple(TRADITIONAL_FEATURE_NAMES)
        + tuple(FOURIER_ACTIVITY_FEATURE_NAMES)
        + tuple(WST_FEATURE_NAMES)
    )
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference": {
            "manifest_sha256": _canonical_json_hash(run.reference_manifest),
            "segment_sha256": run.reference_manifest["dataset"]["segment_sha256"],
        },
        "request": asdict(run.request.normalized()),
        "source": _json_ready(run.metadata),
        "dataset": {
            "segment_rows": int(len(run.segment)),
            "segment_start_utc": pd.Timestamp(
                run.segment.open_time.iloc[0]
            ).isoformat(),
            "segment_end_utc": pd.Timestamp(
                run.segment.open_time.iloc[-1]
            ).isoformat(),
            "segment_sha256": _segment_sha256(run.segment),
            "source_csv_sha256": run.metadata.get("csv_sha256"),
        },
        "cohort": {
            "weeks": int(run.result.weeks),
            "blocks": sorted(int(value) for value in cutoffs.block_id.unique()),
            "hidden_start_utc": pd.Timestamp(
                cutoffs.hidden_start_time.iloc[0]
            ).isoformat(),
            "hidden_end_utc": pd.Timestamp(
                cutoffs.hidden_end_time.iloc[-1]
            ).isoformat(),
            "first_cutoff_utc": pd.Timestamp(
                cutoffs.cutoff_time.iloc[0]
            ).isoformat(),
            "last_cutoff_utc": pd.Timestamp(
                cutoffs.cutoff_time.iloc[-1]
            ).isoformat(),
        },
        "features": {
            "tradizionali": _feature_record(TRADITIONAL_FEATURE_NAMES),
            "fourier": _feature_record(FOURIER_ACTIVITY_FEATURE_NAMES),
            "scattering": _feature_record(WST_FEATURE_NAMES),
            "tradizionali_fourier_scattering": _feature_record(full_names),
        },
        "targets": {
            "horizon_days": 7,
            "regression": "realized_volatility_7d",
            "regression_transform": "log_then_duan_smearing",
            "classification": "above_causal_training_median",
        },
        "runtime": _json_ready(run.runtime),
        "protocol": {
            "window_size": 256,
            "horizon_days": 7,
            "feature_groups": list(FOURIER_WAVELET_VOLATILITY_GROUPS),
            "model_methods": ["ridge_regression", "logistic_regression"],
            "logistic_c_grid": list(LOGISTIC_C_GRID),
            "ridge_alpha_grid": list(RIDGE_ALPHA_GRID),
            "log_target_epsilon": LOG_TARGET_EPSILON,
            "classification_threshold": "causal_training_median_realized_volatility",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
            "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        },
        "row_counts": {
            name: int(len(getattr(run.result, name))) for name in _TABLE_NAMES
        },
        "files": files,
    }


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    _serializable_frame(frame).to_csv(
        path, index=False, lineterminator="\n"
    )


def _read_generation_manifest(directory: Path) -> dict[str, object]:
    try:
        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Manifest della generazione assente o non valido.") from error
    manifest = _mapping(manifest, "generazione")
    if manifest.get("schema_version") != 1:
        raise RuntimeError("Schema della generazione non supportato.")
    return manifest


def load_verified_fourier_wavelet_volatility_generation(
    output_dir: str | Path,
) -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    """Load a complete generation only after byte hashes and rows verify."""

    directory = Path(output_dir)
    if not directory.is_dir():
        raise RuntimeError("Directory della generazione assente.")
    manifest = _read_generation_manifest(directory)
    files = _mapping(manifest.get("files"), "files")
    if set(files) != set(_TABLE_NAMES):
        raise RuntimeError("Il manifest non elenca esattamente i sei CSV attesi.")
    row_counts = _mapping(manifest.get("row_counts"), "row_counts")
    if set(row_counts) != set(_TABLE_NAMES):
        raise RuntimeError(
            "Il manifest non elenca esattamente i sei conteggi di righe attesi."
        )
    expected_names = {"manifest.json"}
    tables: dict[str, pd.DataFrame] = {}
    for name in _TABLE_NAMES:
        record = _mapping(files[name], f"files.{name}")
        _required(record, {"filename", "sha256", "rows"}, f"files.{name}")
        expected_filename = f"{name}.csv"
        if record["filename"] != expected_filename:
            raise RuntimeError("Nome CSV inatteso o non sicuro nel manifest.")
        path = directory / expected_filename
        expected_names.add(expected_filename)
        if not path.is_file() or _file_sha256(path) != record["sha256"]:
            raise RuntimeError(f"Hash del CSV {name} non valido: file manomesso.")
        try:
            table = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise RuntimeError(f"CSV {name} non leggibile.") from error
        if isinstance(record["rows"], bool) or not isinstance(record["rows"], int):
            raise RuntimeError(f"Conteggio righe non valido per {name}.")
        declared_rows = row_counts[name]
        if isinstance(declared_rows, bool) or not isinstance(declared_rows, int):
            raise RuntimeError(f"Conteggio righe globale non valido per {name}.")
        if declared_rows != record["rows"] or len(table) != record["rows"]:
            raise RuntimeError(f"Conteggio righe del CSV {name} non valido.")
        tables[name] = table
    actual_names = {path.name for path in directory.iterdir() if path.is_file()}
    if actual_names != expected_names:
        raise RuntimeError(
            "La generazione non contiene esattamente i sette file attesi."
        )
    return manifest, tables


def save_fourier_wavelet_volatility_experiment(
    run: FourierWaveletVolatilityExperimentRun,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Publish six CSVs plus manifest as one verified atomic generation."""

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(
            "La directory di output esiste già; nessun file sovrascritto."
        )
    if _segment_sha256(run.segment) != run.metadata.get("segment_sha256"):
        raise RuntimeError(
            "Il segmento del run non coincide con l'hash dei metadati."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.{uuid4().hex}.tmp"
    temporary.mkdir()
    tables = {name: getattr(run.result, name) for name in _TABLE_NAMES}
    if any(not isinstance(table, pd.DataFrame) or table.empty for table in tables.values()):
        shutil.rmtree(temporary)
        raise RuntimeError("Tutte le sei tabelle devono essere non vuote.")
    paths = {name: output / f"{name}.csv" for name in _TABLE_NAMES}
    paths["manifest"] = output / "manifest.json"
    try:
        file_records: dict[str, dict[str, object]] = {}
        for name, table in tables.items():
            temp_path = temporary / f"{name}.csv"
            _write_table(table, temp_path)
            file_records[name] = {
                "filename": temp_path.name,
                "sha256": _file_sha256(temp_path),
                "rows": int(len(table)),
            }
        manifest = _manifest_for_save(run, file_records)
        (temporary / "manifest.json").write_text(
            json.dumps(
                _json_ready(manifest),
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        load_verified_fourier_wavelet_volatility_generation(temporary)
        temporary.rename(output)
    finally:
        if temporary.exists():
            if (
                temporary.parent.resolve() != output.parent.resolve()
                or not temporary.name.startswith(f".{output.name}.")
                or not temporary.name.endswith(".tmp")
            ):
                raise RuntimeError(
                    "Directory temporanea non sicura; pulizia rifiutata."
                )
            shutil.rmtree(temporary)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay Fourier + Morlet della volatilità a 7 giorni."
    )
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        run = run_fourier_wavelet_volatility_experiment(
            args.reference_manifest,
            cache_dir=args.cache_dir,
        )
        paths = save_fourier_wavelet_volatility_experiment(
            run, args.output_dir
        )
    except (MarketDataError, OSError, RuntimeError, ValueError) as error:
        print(f"Esperimento non completato: {error}", file=sys.stderr)
        return 1
    print(f"Esperimento salvato in {paths['manifest'].parent}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI.
    raise SystemExit(main())

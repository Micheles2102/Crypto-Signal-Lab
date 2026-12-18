"""Cache-only replay and atomic artifacts for causal return stacking."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Callable
from uuid import uuid4

import pandas as pd

from .data import DataRequest, MarketDataError, _file_sha256, load_cache, most_recent_contiguous_segment
from .evaluation_stats import BOOTSTRAP_BLOCK_WEEKS, BOOTSTRAP_REPLICATIONS, BOOTSTRAP_SEED
from .modeling import LOGISTIC_C_GRID, RIDGE_ALPHA_GRID
from .return_decomposition_experiment import (
    _canonical_json_hash,
    _mapping,
    _read_reference_manifest,
    _request_from_manifest,
    _required,
    _validate_reference_cohort,
    _validate_segment,
    deepcopy_json,
)
from .return_stacking import STACK_BASE_GROUPS
from .return_stacking_evaluation import (
    CLASSIFICATION_METHODS,
    CLASSIFICATION_REFERENCE_METHOD,
    EVALUATION_WEEKS,
    LEDGER_WEEKS,
    REGRESSION_METHODS,
    REGRESSION_REFERENCE_METHOD,
    ReturnStackingResult,
    run_return_stacking_90_week_evaluation,
)
from .rolling_evaluation import WST_EXPERIMENT_GROUPS, build_rolling_cutoffs, required_rolling_rows
from .volatility import build_feature_store
from .wst_experiment import _json_ready, _runtime_metadata, _segment_sha256, _serializable_frame


_TABLE_NAMES = (
    "base_ledger",
    "detail",
    "summary",
    "block_metrics",
    "paired_comparisons",
    "evidence",
)


@dataclass(frozen=True)
class ReturnStackingExperimentRun:
    reference_manifest: dict[str, object]
    request: DataRequest
    metadata: dict[str, object]
    segment: pd.DataFrame
    result: ReturnStackingResult
    runtime: dict[str, object]


def _expected_runner_cutoffs(segment: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ledger = build_rolling_cutoffs(segment, "1d", weeks=LEDGER_WEEKS, window_size=256)
    external = build_rolling_cutoffs(segment, "1d", weeks=EVALUATION_WEEKS, window_size=256)
    return ledger, external


def _validate_runner_cohorts(
    result: ReturnStackingResult,
    ledger_expected: pd.DataFrame,
    external_expected: pd.DataFrame,
) -> None:
    if (
        result.interval != "1d"
        or result.weeks != EVALUATION_WEEKS
        or result.ledger_weeks != LEDGER_WEEKS
        or result.horizon_steps != 7
    ):
        raise RuntimeError("Il runner stacking non ha restituito il protocollo congelato 1d/180/90/7.")
    ledger_columns = {
        "ledger_week": "week",
        "block_id": "block_id",
        "cutoff_time": "cutoff_time",
        "decision_time": "hidden_start_time",
        "hidden_end_time": "hidden_end_time",
        "target_end_time": "future_end_exclusive",
        "prefix_rows": "prefix_rows",
    }
    missing = set(ledger_columns).difference(result.base_ledger.columns)
    if missing or len(result.base_ledger) != LEDGER_WEEKS:
        raise RuntimeError("Ledger stacking incompleto o con colonne di cutoff mancanti.")
    actual_ledger = result.base_ledger.loc[:, list(ledger_columns)].rename(columns=ledger_columns).reset_index(drop=True)
    expected_ledger = ledger_expected.loc[:, list(ledger_columns.values())].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual_ledger, expected_ledger, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise RuntimeError("I cutoff del ledger stacking non coincidono con la coorte causale.") from error

    external_columns = {
        "week": "week",
        "block_id": "block_id",
        "cutoff_time": "cutoff_time",
        "decision_time": "hidden_start_time",
        "hidden_end_time": "hidden_end_time",
        "target_end_time": "future_end_exclusive",
        "prefix_rows": "prefix_rows",
    }
    missing = set(external_columns).difference(result.cutoffs.columns)
    if missing or len(result.cutoffs) != EVALUATION_WEEKS:
        raise RuntimeError("Coorte esterna stacking incompleta o con cutoff mancanti.")
    actual_external = result.cutoffs.loc[:, list(external_columns)].rename(columns=external_columns).reset_index(drop=True)
    expected_external = external_expected.loc[:, list(external_columns.values())].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual_external, expected_external, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise RuntimeError("I cutoff esterni stacking non coincidono con le 90 settimane congelate.") from error


def run_return_stacking_experiment(
    reference_manifest_path: str | Path,
    *,
    cache_dir: str | Path = "data/cache",
    progress_callback: Callable[[int, int], None] | None = None,
) -> ReturnStackingExperimentRun:
    """Replay the exact WST market segment from local verified cache only."""

    _, reference = _read_reference_manifest(reference_manifest_path)
    request = _request_from_manifest(reference)
    frame, cache_metadata = load_cache(request, Path(cache_dir))
    minimum = required_rolling_rows("1d", weeks=LEDGER_WEEKS, window_size=256)
    continuity = most_recent_contiguous_segment(frame, "1d", min_points=minimum)
    segment = continuity.segment
    _validate_segment(reference, segment, cache_metadata)
    ledger_expected, external_expected = _expected_runner_cutoffs(segment)
    _validate_reference_cohort(reference, external_expected)
    store = build_feature_store(segment, "1d", 256, include_wst=True)
    result = run_return_stacking_90_week_evaluation(
        segment,
        feature_store=store,
        progress_callback=progress_callback,
    )
    _validate_runner_cohorts(result, ledger_expected, external_expected)
    metadata = {
        **cache_metadata,
        "discarded_rows_before_latest_segment": int(len(frame) - len(segment)),
        "continuity_gap_count": int(len(continuity.gaps)),
        "segment_rows": int(len(segment)),
        "segment_start_utc": pd.Timestamp(segment.open_time.iloc[0]).isoformat(),
        "segment_end_utc": pd.Timestamp(segment.open_time.iloc[-1]).isoformat(),
        "segment_sha256": _segment_sha256(segment),
    }
    return ReturnStackingExperimentRun(
        reference_manifest=deepcopy_json(reference),
        request=request,
        metadata=metadata,
        segment=segment.copy(deep=True),
        result=result,
        runtime=_runtime_metadata(),
    )


def _manifest_for_save(
    run: ReturnStackingExperimentRun,
    files: dict[str, dict[str, object]],
) -> dict[str, object]:
    ledger = run.result.base_ledger
    external = run.result.cutoffs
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
            "segment_start_utc": pd.Timestamp(run.segment.open_time.iloc[0]).isoformat(),
            "segment_end_utc": pd.Timestamp(run.segment.open_time.iloc[-1]).isoformat(),
            "segment_sha256": _segment_sha256(run.segment),
            "source_csv_sha256": run.metadata.get("csv_sha256"),
        },
        "cohort": {
            "ledger_weeks": int(run.result.ledger_weeks),
            "evaluation_weeks": int(run.result.weeks),
            "ledger_blocks": sorted(int(value) for value in ledger.block_id.unique()),
            "evaluation_blocks": sorted(int(value) for value in external.block_id.unique()),
            "ledger_hidden_start_utc": pd.Timestamp(ledger.decision_time.iloc[0]).isoformat(),
            "ledger_hidden_end_utc": pd.Timestamp(ledger.hidden_end_time.iloc[-1]).isoformat(),
            "evaluation_hidden_start_utc": pd.Timestamp(external.decision_time.iloc[0]).isoformat(),
            "evaluation_hidden_end_utc": pd.Timestamp(external.hidden_end_time.iloc[-1]).isoformat(),
            "ledger_cutoff_times_utc": [pd.Timestamp(value).isoformat() for value in ledger.cutoff_time],
            "evaluation_cutoff_times_utc": [pd.Timestamp(value).isoformat() for value in external.cutoff_time],
        },
        "runtime": _json_ready(run.runtime),
        "protocol": {
            "window_size": 256,
            "horizon_days": 7,
            "ledger_weeks": LEDGER_WEEKS,
            "evaluation_weeks": EVALUATION_WEEKS,
            "minimum_meta_rows": 60,
            "meta_train_fraction": 0.70,
            "meta_validation_fraction": 0.30,
            "feature_groups": list(WST_EXPERIMENT_GROUPS),
            "stack_base_groups": list(STACK_BASE_GROUPS),
            "regression_methods": list(REGRESSION_METHODS),
            "classification_methods": list(CLASSIFICATION_METHODS),
            "regression_reference": REGRESSION_REFERENCE_METHOD,
            "classification_reference": CLASSIFICATION_REFERENCE_METHOD,
            "logistic_c_grid": list(LOGISTIC_C_GRID),
            "ridge_alpha_grid": list(RIDGE_ALPHA_GRID),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
            "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
        },
        "row_counts": {name: int(len(getattr(run.result, name))) for name in _TABLE_NAMES},
        "files": files,
    }


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    _serializable_frame(frame).to_csv(path, index=False, lineterminator="\n")


def _read_generation_manifest(directory: Path) -> dict[str, object]:
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Manifest della generazione stacking assente o non valido.") from error
    manifest = _mapping(manifest, "generazione")
    if manifest.get("schema_version") != 1:
        raise RuntimeError("Schema della generazione stacking non supportato.")
    return manifest


def load_verified_return_stacking_generation(
    output_dir: str | Path,
) -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    """Load all six tables only after hashes, names and row counts verify."""

    directory = Path(output_dir)
    if not directory.is_dir():
        raise RuntimeError("Directory della generazione stacking assente.")
    manifest = _read_generation_manifest(directory)
    files = _mapping(manifest.get("files"), "files")
    counts = _mapping(manifest.get("row_counts"), "row_counts")
    if set(files) != set(_TABLE_NAMES) or set(counts) != set(_TABLE_NAMES):
        raise RuntimeError("Il manifest non elenca esattamente i sei CSV stacking attesi.")
    expected_names = {"manifest.json"}
    tables = {}
    for name in _TABLE_NAMES:
        record = _mapping(files[name], f"files.{name}")
        _required(record, {"filename", "sha256", "rows"}, f"files.{name}")
        expected_filename = f"{name}.csv"
        if record["filename"] != expected_filename:
            raise RuntimeError("Nome CSV stacking inatteso o non sicuro nel manifest.")
        path = directory / expected_filename
        expected_names.add(expected_filename)
        if not path.is_file() or _file_sha256(path) != record["sha256"]:
            raise RuntimeError(f"Hash del CSV {name} non valido: file manomesso o mancante.")
        try:
            table = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as error:
            raise RuntimeError(f"CSV {name} non leggibile.") from error
        rows = record["rows"]
        if isinstance(rows, bool) or not isinstance(rows, int) or counts[name] != rows or len(table) != rows:
            raise RuntimeError(f"Conteggio righe del CSV {name} non valido.")
        tables[name] = table
    actual_names = {path.name for path in directory.iterdir() if path.is_file()}
    if actual_names != expected_names:
        raise RuntimeError("La generazione stacking non contiene esattamente i sette file attesi.")
    return manifest, tables


def save_return_stacking_experiment(
    run: ReturnStackingExperimentRun,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Publish six CSVs and their manifest as one verified new directory."""

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("La directory di output esiste già; nessun file sovrascritto.")
    if _segment_sha256(run.segment) != run.metadata.get("segment_sha256"):
        raise RuntimeError("Il segmento del run stacking non coincide con l'hash dei metadati.")
    ledger_expected, external_expected = _expected_runner_cutoffs(run.segment)
    _validate_runner_cohorts(run.result, ledger_expected, external_expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.{uuid4().hex}.tmp"
    temporary.mkdir()
    tables = {name: getattr(run.result, name) for name in _TABLE_NAMES}
    paths = {name: output / f"{name}.csv" for name in _TABLE_NAMES}
    paths["manifest"] = output / "manifest.json"
    try:
        records = {}
        for name, table in tables.items():
            path = temporary / f"{name}.csv"
            _write_table(table, path)
            records[name] = {"filename": path.name, "sha256": _file_sha256(path), "rows": int(len(table))}
        manifest = _manifest_for_save(run, records)
        (temporary / "manifest.json").write_text(
            json.dumps(_json_ready(manifest), indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        load_verified_return_stacking_generation(temporary)
        temporary.rename(output)
    finally:
        if temporary.exists():
            if temporary.parent.resolve() != output.parent.resolve() or not temporary.name.startswith(f".{output.name}."):
                raise RuntimeError("Directory temporanea stacking non sicura; pulizia rifiutata.")
            shutil.rmtree(temporary)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay cache-only dello stacking causale sui rendimenti a 7 giorni.")
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        run = run_return_stacking_experiment(args.reference_manifest, cache_dir=args.cache_dir)
        paths = save_return_stacking_experiment(run, args.output_dir)
    except (MarketDataError, OSError, RuntimeError, ValueError) as error:
        print(f"Esperimento stacking non completato: {error}", file=sys.stderr)
        return 1
    print(f"Esperimento stacking salvato in {paths['manifest'].parent}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


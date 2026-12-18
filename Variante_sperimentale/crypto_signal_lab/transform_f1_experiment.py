"""Cache-only runner and atomic artifacts for the preregistered transform-F1 study."""
from __future__ import annotations

import argparse
from dataclasses import fields
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import numpy as np
import pandas as pd

from .fourier_wavelet_features import FOURIER_ACTIVITY_FEATURE_NAMES
from .scattering import WST_FEATURE_NAMES
from .transform_f1 import (
    BOOSTING_FEATURE_K_GRID,
    BOOSTING_POSITIVE_WEIGHT_GRID,
    BOOSTING_STRUCTURES,
    FEATURE_K_GRID,
    LOGISTIC_C_GRID,
    LOGISTIC_POSITIVE_WEIGHT_GRID,
    TRANSFORM_GROUPS,
    TransformF1Result,
    build_180_week_calendar,
    run_transform_f1_walk_forward,
)
from .transform_f1_stats import (
    BOOTSTRAP_BLOCK_WEEKS,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
    build_transform_f1_blocks,
    build_transform_f1_evidence,
    summarize_transform_f1,
)
from .transformer_features import SequenceDataset
from .volatility import TRADITIONAL_FEATURE_NAMES

_TABLE_NAMES = (
    "predictions",
    "inner_selection",
    "summary",
    "block_metrics",
    "evidence",
    "feature_selection",
)
_EXPECTED_FILES = {f"{name}.csv" for name in _TABLE_NAMES} | {"manifest.json"}


def _hash(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _canonical_hash(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, np.ndarray)) else False:
        return None
    return value


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        capture_output=True,
        text=True,
    )
    commit = completed.stdout.strip()
    if len(commit) != 40:
        raise RuntimeError("Git commit identity unavailable")
    return commit


def _safe_relative(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise RuntimeError(f"{label} escapes the frozen input root") from error
    return resolved


def _verify_panel_cache(config: dict, data_signature: str, root: Path) -> dict:
    request = {
        "symbols": config["symbols"],
        "end_date": config["end_date"],
        "interval": "1d",
    }
    key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    data_dir = _safe_relative(Path(config["data_dir"]), root, "data_dir")
    manifest_path = data_dir / f"panel-{key}.json"
    if not manifest_path.is_file():
        raise RuntimeError("Frozen panel manifest missing; network fallback is forbidden")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Frozen panel manifest invalid") from error
    if manifest.get("request") != request:
        raise RuntimeError("Frozen panel request differs")
    assets = manifest.get("assets")
    if not isinstance(assets, dict) or set(assets) != set(config["symbols"]):
        raise RuntimeError("Frozen panel asset cohort differs")
    files = {}
    for symbol, record in assets.items():
        path = _safe_relative(data_dir / record["file"], root, f"{symbol} CSV")
        if not path.is_file() or _hash(path) != record.get("sha256"):
            raise RuntimeError(f"Frozen panel hash differs for {symbol}")
        try:
            rows = len(pd.read_csv(path))
        except Exception as error:
            raise RuntimeError(f"Frozen panel CSV unreadable for {symbol}") from error
        if rows != record.get("rows"):
            raise RuntimeError(f"Frozen panel row count differs for {symbol}")
        files[symbol] = {
            "path": str(path),
            "sha256": record["sha256"],
            "rows": rows,
        }
    return {
        "panel_manifest": str(manifest_path),
        "panel_manifest_sha256": _hash(manifest_path),
        "assets": files,
        "data_signature": data_signature,
    }


def _load_sequence_npz(cache_dir: Path, signature: str) -> tuple[SequenceDataset, dict]:
    npz_path = cache_dir / f"sequences-{signature}.npz"
    metadata_path = npz_path.with_suffix(".json")
    if not npz_path.is_file() or not metadata_path.is_file():
        raise RuntimeError("Frozen feature cache missing; rebuilding is forbidden")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Frozen feature-cache metadata invalid") from error
    npz_hash = _hash(npz_path)
    if metadata.get("signature") != signature or metadata.get("sha256") != npz_hash:
        raise RuntimeError("Frozen feature-cache identity or hash differs")
    expected = {field.name for field in fields(SequenceDataset)}
    try:
        with np.load(npz_path, allow_pickle=False) as saved:
            if set(saved.files) != expected:
                raise RuntimeError("Frozen feature-cache fields differ")
            values = {name: saved[name] for name in expected}
    except (OSError, ValueError) as error:
        raise RuntimeError("Frozen feature cache unreadable") from error
    for name in ("decision_time", "target_end"):
        values[name] = pd.to_datetime(values[name], utc=True)
    data = SequenceDataset(**values)
    if metadata.get("rows") != len(data):
        raise RuntimeError("Frozen feature-cache row count differs")
    return data, {
        "npz_path": str(npz_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "npz_sha256": npz_hash,
        "metadata_sha256": _hash(metadata_path),
        "rows": len(data),
    }


def load_frozen_transform_f1_inputs(
    input_root: str | Path,
) -> tuple[SequenceDataset, dict]:
    """Load exact frozen real features without rebuilding or contacting a network."""

    root = Path(input_root).resolve()
    old = root / "output" / "transformer-multicrypto-2026-11-05" / "manifest.json"
    ablation = root / "output" / "input-ablation-2026-11-05" / "manifest.json"
    if not old.is_file() or not ablation.is_file():
        raise RuntimeError("Required frozen input manifest is missing")
    try:
        manifest = json.loads(old.read_text(encoding="utf-8"))
        ablation_manifest = json.loads(ablation.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Frozen input manifest is invalid") from error
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise RuntimeError("Frozen source identity missing")
    for name, digest in source.items():
        path = root / "crypto_signal_lab" / name
        if not path.is_file() or _hash(path) != digest:
            raise RuntimeError(f"Frozen source anchor differs: {name}")
    old_ledger = _safe_relative(Path(manifest["ledger_path"]), root, "old ledger")
    new_ledger = root / ".superpowers" / "sdd" / "2026-11-05-input-ablation" / "fits.json"
    if (
        _hash(old) != ablation_manifest.get("previous_manifest_sha256")
        or not old_ledger.is_file()
        or _hash(old_ledger) != ablation_manifest.get("old_ledger_sha256")
        or not new_ledger.is_file()
        or _hash(new_ledger) != ablation_manifest.get("new_ledger_sha256")
        or _hash(root / "crypto_signal_lab" / "input_ablation.py")
        != ablation_manifest.get("source_sha256")
    ):
        raise RuntimeError("Inherited frozen experiment anchors differ")
    config = manifest.get("config")
    signature = manifest.get("data_signature")
    if not isinstance(config, dict) or not isinstance(signature, str):
        raise RuntimeError("Frozen data configuration missing")
    panel_identity = _verify_panel_cache(config, signature, root)
    cache_dir = _safe_relative(Path(config["feature_cache"]), root, "feature_cache")
    data, cache_identity = _load_sequence_npz(cache_dir, signature)
    data = data.take(data.asset == "BTCUSDT")
    if not len(data) or set(data.asset) != {"BTCUSDT"}:
        raise RuntimeError("Frozen BTCUSDT sequence cohort missing")
    if not data.decision_time.is_monotonic_increasing or data.decision_time.has_duplicates:
        raise RuntimeError("Frozen BTC sequence times invalid")
    identity = {
        "input_root": str(root),
        "input_manifest_sha256": _hash(old),
        "ablation_manifest_sha256": _hash(ablation),
        "old_ledger_sha256": _hash(old_ledger),
        "new_ledger_sha256": _hash(new_ledger),
        "data_signature": signature,
        "feature_cache": cache_identity,
        "panel": panel_identity,
        "previous_source": source,
        "btc_rows": len(data),
    }
    return data, identity


def _feature_names(group: str) -> tuple[str, ...]:
    parts = {
        "fourier": TRADITIONAL_FEATURE_NAMES + FOURIER_ACTIVITY_FEATURE_NAMES,
        "scattering": TRADITIONAL_FEATURE_NAMES + WST_FEATURE_NAMES,
        "combined": (
            TRADITIONAL_FEATURE_NAMES
            + FOURIER_ACTIVITY_FEATURE_NAMES
            + WST_FEATURE_NAMES
        ),
    }
    if group not in parts:
        raise ValueError("Unknown transformed feature group")
    return tuple(parts[group])


def _feature_frequencies(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"decision_time", "block_id", "group", "feature_index"}
    if set(raw.columns) < required or raw.empty:
        raise ValueError("Feature-selection ledger is empty or invalid")
    rows = []
    for (group, index), frame in raw.groupby(["group", "feature_index"], sort=True):
        names = _feature_names(group)
        index = int(index)
        if index < 0 or index >= len(names):
            raise ValueError("Selected feature index outside frozen group")
        eligible_weeks = int(raw.loc[raw.group == group, "decision_time"].nunique())
        rows.append({
            "group": group,
            "feature_index": index,
            "feature_name": names[index],
            "selected_weeks": int(frame.decision_time.nunique()),
            "eligible_weeks": eligible_weeks,
            "selection_frequency": float(frame.decision_time.nunique() / eligible_weeks),
            "blocks_selected": int(frame.block_id.nunique()),
        })
    return pd.DataFrame(rows)


def _serializable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[column]):
            result[column] = pd.to_datetime(result[column], utc=True).map(
                lambda value: value.isoformat()
            )
        elif result[column].dtype == object:
            result[column] = result[column].map(
                lambda value: (
                    json.dumps(_json_ready(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
            )
    return result


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    _serializable_frame(frame).to_csv(path, index=False, lineterminator="\n")


def _validate_identity(identity: dict) -> None:
    required = {
        "git_commit", "data_signature", "input_manifest_sha256",
        "feature_cache", "config",
    }
    if not isinstance(identity, dict) or set(identity) < required:
        raise ValueError("Experiment identity lacks commit, data, cache, or config")
    if len(str(identity["git_commit"])) != 40:
        raise ValueError("Experiment git commit is invalid")


def load_verified_transform_f1_generation(
    output_dir: str | Path,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    directory = Path(output_dir)
    if not directory.is_dir():
        raise RuntimeError("Transform-F1 generation directory missing")
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Transform-F1 manifest missing or invalid") from error
    if manifest.get("schema_version") != 1:
        raise RuntimeError("Unsupported Transform-F1 manifest schema")
    files = manifest.get("files")
    row_counts = manifest.get("row_counts")
    if not isinstance(files, dict) or set(files) != set(_TABLE_NAMES):
        raise RuntimeError("Manifest does not list exactly six CSV files")
    if not isinstance(row_counts, dict) or set(row_counts) != set(_TABLE_NAMES):
        raise RuntimeError("Manifest row counts differ")
    actual_names = {path.name for path in directory.iterdir() if path.is_file()}
    if actual_names != _EXPECTED_FILES:
        raise RuntimeError("Generation does not contain exactly seven files")
    tables = {}
    for name in _TABLE_NAMES:
        record = files[name]
        expected_name = f"{name}.csv"
        path = directory / expected_name
        if (
            not isinstance(record, dict)
            or record.get("filename") != expected_name
            or not path.is_file()
            or _hash(path) != record.get("sha256")
        ):
            raise RuntimeError(f"Transform-F1 CSV hash invalid: {name}")
        try:
            table = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise RuntimeError(f"Transform-F1 CSV unreadable: {name}") from error
        rows = record.get("rows")
        if (
            isinstance(rows, bool)
            or not isinstance(rows, int)
            or row_counts.get(name) != rows
            or len(table) != rows
        ):
            raise RuntimeError(f"Transform-F1 row count invalid: {name}")
        tables[name] = table
    _validate_identity(manifest.get("identity"))
    return manifest, tables


def save_transform_f1_generation(
    result: TransformF1Result,
    output_dir: str | Path,
    identity: dict,
    *,
    bootstrap_replications: int = BOOTSTRAP_REPLICATIONS,
) -> dict[str, Path]:
    _validate_identity(identity)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("Output generation already exists; overwrite forbidden")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.{uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        summary = summarize_transform_f1(
            result.predictions, bootstrap_replications=bootstrap_replications
        )
        blocks = build_transform_f1_blocks(result.predictions)
        evidence = build_transform_f1_evidence(
            result.predictions, summary=summary, blocks=blocks
        )
        tables = {
            "predictions": result.predictions,
            "inner_selection": result.inner_selection,
            "summary": summary,
            "block_metrics": blocks,
            "evidence": evidence,
            "feature_selection": _feature_frequencies(result.feature_selection),
        }
        if any(not isinstance(frame, pd.DataFrame) or frame.empty for frame in tables.values()):
            raise RuntimeError("All six Transform-F1 tables must be non-empty")
        files = {}
        for name, frame in tables.items():
            path = temporary / f"{name}.csv"
            _write_table(frame, path)
            files[name] = {
                "filename": path.name,
                "sha256": _hash(path),
                "rows": int(len(frame)),
            }
        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "identity": _json_ready(identity),
            "protocol": {
                "target": "seven_day_realized_volatility_above_causal_training_median",
                "weeks": 180,
                "blocks": 6,
                "block_weeks": 30,
                "transform_groups": list(TRANSFORM_GROUPS),
                "logistic_c_grid": list(LOGISTIC_C_GRID),
                "logistic_positive_weight_grid": list(LOGISTIC_POSITIVE_WEIGHT_GRID),
                "feature_k_grid": list(FEATURE_K_GRID),
                "boosting_structures": [list(item) for item in BOOSTING_STRUCTURES],
                "boosting_positive_weight_grid": list(BOOSTING_POSITIVE_WEIGHT_GRID),
                "boosting_feature_k_grid": list(BOOSTING_FEATURE_K_GRID),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replications": int(bootstrap_replications),
                "bootstrap_block_weeks": BOOTSTRAP_BLOCK_WEEKS,
            },
            "row_counts": {name: record["rows"] for name, record in files.items()},
            "files": files,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(_json_ready(manifest), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        load_verified_transform_f1_generation(temporary)
        temporary.rename(output)
    finally:
        if temporary.exists():
            resolved = temporary.resolve()
            parent = output.parent.resolve()
            if (
                resolved.parent != parent
                or not resolved.name.startswith(f".{output.name}.")
                or not resolved.name.endswith(".tmp")
            ):
                raise RuntimeError("Unsafe temporary generation cleanup refused")
            shutil.rmtree(resolved)
    return {
        **{name: output / f"{name}.csv" for name in _TABLE_NAMES},
        "manifest": output / "manifest.json",
    }


class TransformF1AttemptStore:
    """Single preregistered attempt; interrupted or failed fits are never retried."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self):
        if not self.path.exists():
            return None
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("Attempt record invalid") from error

    def reserve(self, identity: dict) -> dict:
        if self.path.exists():
            raise RuntimeError("Attempt already reserved; automatic retry forbidden")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "status": "reserved",
            "request_sha256": _canonical_hash(identity),
            "identity": _json_ready(identity),
            "reserved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            with self.path.open("x", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True)
        except FileExistsError as error:
            raise RuntimeError("Attempt already reserved; automatic retry forbidden") from error
        return record

    def finish(self, status: str, details: dict) -> None:
        record = self.read()
        if record is None or record.get("status") != "reserved":
            raise RuntimeError("Invalid Transform-F1 attempt transition")
        if status not in {"complete", "failed"}:
            raise ValueError("Invalid Transform-F1 attempt status")
        updated = {
            **record,
            "status": status,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "details": _json_ready(details),
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(updated, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(self.path)


def _run_identity(input_identity: dict) -> dict:
    return {
        **input_identity,
        "git_commit": _git_commit(),
        "config": {
            "horizon_days": 7,
            "weeks": 180,
            "blocks": 6,
            "groups": list(TRANSFORM_GROUPS),
            "seed": BOOTSTRAP_SEED,
        },
        "implementation": {
            name: _hash(Path(__file__).parent / name)
            for name in ("transform_f1.py", "transform_f1_stats.py", "transform_f1_experiment.py")
        },
        "spec_sha256": _hash(
            Path(__file__).parent.parent
            / "docs"
            / "superpowers"
            / "specs"
            / "2026-11-05-transform-f1-optimization-design.md"
        ),
    }


def run_transform_f1_experiment(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    attempt_file: str | Path | None = None,
    progress_callback=None,
) -> dict[str, Path]:
    output = Path(output_dir)
    attempt_path = (
        Path(attempt_file)
        if attempt_file is not None
        else output.parent / f".{output.name}.attempt.json"
    )
    store = TransformF1AttemptStore(attempt_path)
    existing = store.read()
    if existing is not None:
        if existing.get("status") == "complete" and output.is_dir():
            load_verified_transform_f1_generation(output)
            return {
                **{name: output / f"{name}.csv" for name in _TABLE_NAMES},
                "manifest": output / "manifest.json",
            }
        raise RuntimeError("Interrupted or failed attempt; automatic refit forbidden")
    if output.exists():
        raise FileExistsError("Output generation already exists; overwrite forbidden")
    data, input_identity = load_frozen_transform_f1_inputs(input_root)
    identity = _run_identity(input_identity)
    calendar = build_180_week_calendar(data)
    store.reserve(identity)
    try:
        result = run_transform_f1_walk_forward(
            data, calendar, progress_callback=progress_callback
        )
        paths = save_transform_f1_generation(result, output, identity)
        store.finish("complete", {
            "output_dir": str(output.resolve()),
            "manifest_sha256": _hash(paths["manifest"]),
        })
        return paths
    except BaseException as error:
        if store.read() and store.read().get("status") == "reserved":
            store.finish("failed", {"error": f"{type(error).__name__}: {error}"})
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--attempt-file")
    args = parser.parse_args(argv)
    run_transform_f1_experiment(
        args.input_root,
        args.output_dir,
        attempt_file=args.attempt_file,
        progress_callback=lambda done, total: print(
            json.dumps({"completed_weeks": done, "total_weeks": total}),
            flush=True,
        ),
    )
    manifest, tables = load_verified_transform_f1_generation(args.output_dir)
    print(tables["summary"].to_string(index=False), flush=True)
    print(tables["evidence"].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


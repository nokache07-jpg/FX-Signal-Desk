"""Small, atomic, file-based store for version-controlled research records."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .models import validate_candidate, validate_concept, validate_experiment, validate_extraction, validate_source


VALIDATORS = {
    "sources": ("source_id", validate_source),
    "concepts": ("concept_id", validate_concept),
    "candidates": ("candidate_id", validate_candidate),
    "experiments": ("experiment_id", validate_experiment),
    "extractions": ("extraction_id", validate_extraction),
}
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def _directory(root: str | Path, collection: str) -> Path:
    if collection not in VALIDATORS:
        raise ValueError(f"unknown research collection: {collection}")
    return Path(root).expanduser() / collection


def _record_id(record: Mapping[str, Any], collection: str) -> str:
    field = VALIDATORS[collection][0]
    value = record.get(field)
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{field} is missing or unsafe")
    return value


def _check_references(root: str | Path, collection: str, record: Mapping[str, Any]) -> None:
    """Require every stored research dependency to exist and match its version."""
    if collection == "concepts":
        references = [("sources", item) for item in record.get("source_ids", [])]
    elif collection == "candidates":
        references = (
            [("sources", item) for item in record.get("source_ids", [])]
            + [("concepts", item) for item in record.get("concept_ids", [])]
        )
    elif collection == "extractions":
        source = load_record(root, "sources", record["source_id"])
        if source.get("content_sha256") != record["source_sha256"]:
            raise ValueError("extraction source hash does not match the registered source")
        from .content import load_source_content

        source_text = load_source_content(root, source)
        for section in ("concepts", "claims", "candidate_rules", "uncertainties"):
            for item in record.get(section, []):
                for evidence in item.get("evidence", []):
                    start, end = evidence["char_start"], evidence["char_end"]
                    excerpt = evidence["excerpt"]
                    if source_text[start:end] != excerpt:
                        raise ValueError("extraction evidence offsets do not match source text")
                    expected_start_line = source_text.count("\n", 0, start) + 1
                    expected_end_line = source_text.count("\n", 0, max(start, end - 1)) + 1
                    if (
                        evidence["line_start"] != expected_start_line
                        or evidence["line_end"] != expected_end_line
                    ):
                        raise ValueError("extraction evidence line offsets do not match source text")
        references = []
    elif collection == "experiments":
        candidate_id = record["candidate_id"]
        try:
            candidate = load_record(root, "candidates", candidate_id)
        except FileNotFoundError as exc:
            raise ValueError(f"experiment references missing candidate: {candidate_id}") from exc
        if candidate["strategy_id"] != record["strategy_id"]:
            raise ValueError("experiment strategy_id does not match its candidate")
        if candidate["version"] != record["strategy_version"]:
            raise ValueError("experiment strategy_version does not match its candidate")
        references = []
    else:
        references = []

    for target_collection, record_id in references:
        try:
            load_record(root, target_collection, record_id)
        except FileNotFoundError as exc:
            raise ValueError(
                f"{collection} references missing {target_collection[:-1]}: {record_id}"
            ) from exc


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save_record(
    root: str | Path,
    collection: str,
    record: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Validate and atomically save one immutable-by-default research record."""
    if collection not in VALIDATORS:
        raise ValueError(f"unknown research collection: {collection}")
    _, validator = VALIDATORS[collection]
    normalized = validator(record)
    _check_references(root, collection, normalized)
    record_id = _record_id(normalized, collection)
    path = _directory(root, collection) / f"{record_id}.json"
    if path.exists() and (not overwrite or collection in {"candidates", "experiments"}):
        raise FileExistsError(
            f"{collection} record already exists: {record_id}; create a new versioned ID"
        )
    _atomic_json(path, normalized)
    return path


def load_record(root: str | Path, collection: str, record_id: str) -> dict[str, Any]:
    if collection not in VALIDATORS:
        raise ValueError(f"unknown research collection: {collection}")
    if not isinstance(record_id, str) or not _SAFE_ID.fullmatch(record_id):
        raise ValueError("record_id is missing or unsafe")
    path = _directory(root, collection) / f"{record_id}.json"
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"invalid JSON record: {path}")
    field, validator = VALIDATORS[collection]
    normalized = validator(value)
    if normalized[field] != record_id:
        raise ValueError(f"record id does not match filename: {path}")
    return normalized


def list_records(root: str | Path, collection: str) -> list[dict[str, Any]]:
    directory = _directory(root, collection)
    if not directory.exists():
        return []
    field, validator = VALIDATORS[collection]
    records = []
    for path in sorted(directory.glob("*.json")):
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError(f"invalid JSON record: {path}")
        normalized = validator(value)
        if normalized[field] != path.stem:
            raise ValueError(f"record id does not match filename: {path}")
        records.append(normalized)
    return records


def research_status(root: str | Path = ".research") -> dict[str, Any]:
    counts = {name: len(list_records(root, name)) for name in VALIDATORS}
    source_records = list_records(root, "sources")
    ingestion_counts: dict[str, int] = {}
    for source in source_records:
        status = source.get("ingestion_status", "registered")
        ingestion_counts[status] = ingestion_counts.get(status, 0) + 1
    candidates = list_records(root, "candidates")
    status_counts: dict[str, int] = {}
    for candidate in candidates:
        status = candidate.get("status", "draft")
        status_counts[status] = status_counts.get(status, 0) + 1
    extractions = list_records(root, "extractions")
    extraction_statuses: dict[str, int] = {}
    for extraction in extractions:
        status = extraction["status"]
        extraction_statuses[status] = extraction_statuses.get(status, 0) + 1
    return {
        "root": str(Path(root)),
        "counts": counts,
        "candidate_statuses": status_counts,
        "source_ingestion_statuses": ingestion_counts,
        "extraction_statuses": extraction_statuses,
        "note": "Stored knowledge and experiments are evidence records, not proof of profitability.",
    }

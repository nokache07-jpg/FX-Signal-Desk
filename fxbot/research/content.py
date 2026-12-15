"""Verified access to privately stored research source text."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from .models import can_process_source, validate_source


def load_source_content(
    root: str | Path,
    source: Mapping[str, Any],
    *,
    max_bytes: int = 5 * 1024 * 1024,
) -> str:
    """Load only explicitly processable source text and verify its content hash.

    The content path is derived from the validated SHA-256 rather than trusting
    the path recorded in metadata. This prevents path traversal via registry data.
    """
    record = validate_source(source)
    if not can_process_source(record):
        raise PermissionError("source processing is blocked by its permission status")
    digest = record.get("content_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("source has no valid imported content hash")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    root_path = Path(root).expanduser().resolve()
    path = root_path / "content" / f"{digest}.txt"
    content_dir = (root_path / "content").resolve()
    if content_dir.parent != root_path:
        raise ValueError("research content directory must be a direct child of the research root")
    if path.resolve().parent != content_dir:
        raise ValueError("source content path is outside the research content directory")
    if not path.is_file():
        raise FileNotFoundError(f"imported content is missing for source {record['source_id']}")
    if path.stat().st_size > max_bytes:
        raise ValueError(f"stored source content exceeds {max_bytes} byte limit")

    raw = path.read_bytes()
    if len(raw) > max_bytes:
        raise ValueError(f"stored source content exceeds {max_bytes} byte limit")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest.lower():
        raise ValueError("stored source content hash does not match its source record")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("stored source content is not valid UTF-8") from exc

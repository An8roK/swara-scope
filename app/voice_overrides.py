"""Persistent per-clip manual voice-flip override store (SwaraScope v0.5.2).

Stores user-initiated Vocal <-> Violin phrase overrides in ``data/voice_overrides.jsonl``
without mutating cached audio stems or Parquet pitch files on disk.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_TARGET_VOICES = frozenset({"vocal", "violin"})


def _read_all_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("clip_id"):
            records.append(obj)
    return records


def load_voice_overrides(path: Path, clip_id: str | None = None) -> list[dict[str, Any]]:
    """Return ordered list of manual voice-flip overrides (optionally filtered by ``clip_id``)."""
    all_recs = _read_all_records(path)
    if clip_id is None:
        return all_recs
    return [r for r in all_recs if r.get("clip_id") == clip_id]


def append_voice_override(
    path: Path,
    *,
    clip_id: str,
    t_start: float,
    t_end: float,
    target_voice: str,
) -> dict[str, Any]:
    """Validate and append one manual phrase voice override to JSONL."""
    voice_norm = str(target_voice).strip().lower()
    if voice_norm not in VALID_TARGET_VOICES:
        raise ValueError(f"Unsupported target_voice '{target_voice}'. Expected 'vocal' or 'violin'.")
    if not math.isfinite(t_start) or not math.isfinite(t_end) or t_start < 0.0 or t_end <= t_start:
        raise ValueError(f"Invalid override range [{t_start}, {t_end}]: require 0 <= t_start < t_end.")

    record = {
        "id": uuid.uuid4().hex[:12],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "clip_id": str(clip_id),
        "t_start": round(float(t_start), 3),
        "t_end": round(float(t_end), 3),
        "target_voice": voice_norm,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def clear_voice_overrides(path: Path, clip_id: str) -> int:
    """Remove all manual voice overrides for ``clip_id`` and return count removed."""
    if not path.is_file():
        return 0
    existing = _read_all_records(path)
    kept = [r for r in existing if r.get("clip_id") != clip_id]
    removed = len(existing) - len(kept)
    if removed > 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(r, allow_nan=False) + "\n" for r in kept)
        path.write_text(content, encoding="utf-8")
    return removed

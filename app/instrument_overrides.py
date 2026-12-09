"""Persistent per-clip Lead / Accompaniment instrument role override store (SwaraScope v0.5.4).

Stores user-selected instrument roles in ``data/instrument_overrides.jsonl`` without
mutating cached audio stems, Parquet pitch curves, or ``metadata.json`` on disk.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.voice_attribution import TrackRoles, build_track_roles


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


def load_instrument_override(path: Path | None, clip_id: str) -> TrackRoles | None:
    """Return the latest saved ``TrackRoles`` override for ``clip_id``, or ``None``."""
    if path is None or not path.is_file():
        return None
    latest: dict[str, Any] | None = None
    for rec in _read_all_records(path):
        if rec.get("clip_id") == clip_id:
            latest = rec
    if latest is None:
        return None
    try:
        return build_track_roles(
            str(latest.get("lead_instrument", "vocal")),
            str(latest.get("accompaniment_instrument", "violin")),
            inferred_from="override",
        )
    except ValueError:
        return None


def save_instrument_override(
    path: Path,
    *,
    clip_id: str,
    lead_instrument: str,
    accompaniment_instrument: str,
) -> TrackRoles:
    """Validate and append one manual per-clip instrument role override to JSONL."""
    roles = build_track_roles(
        lead_instrument,
        accompaniment_instrument,
        inferred_from="override",
    )
    record = {
        "id": uuid.uuid4().hex[:12],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "clip_id": str(clip_id),
        "lead_instrument": roles.lead_instrument,
        "accompaniment_instrument": roles.accompaniment_instrument,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
    return roles

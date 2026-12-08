"""Append-only JSONL active-learning annotation store for SwaraScope v0.2.1.

Persists human-verified and relabeled gamaka spans alongside their standardized
25-feature tabular vectors (``core.gamaka.extract_span_features``) for v0.3 ML
model training and benchmark evaluation.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_ANNOTATION_STATUSES = frozenset({"confirmed", "relabeled", "multi_swara", "rejected"})


def span_dedup_key(record: dict[str, Any]) -> tuple[str, str, float, float]:
    """Canonical deduplication key per unique annotated span."""
    return (
        str(record["clip_id"]),
        str(record["voice"]),
        round(float(record["start_s"]), 2),
        round(float(record["end_s"]), 2),
    )


def append_annotation(
    annotations_path: Path,
    *,
    clip_id: str,
    voice: str,
    start_s: float,
    end_s: float,
    tonic_hz: float,
    raga: str,
    predicted_primitive: str,
    true_label: str,
    status: str,
    features: dict[str, float],
    notes: str | None = None,
) -> dict[str, Any]:
    """Append a single ML-ready annotation record to ``annotations_path`` (JSONL)."""
    if status not in VALID_ANNOTATION_STATUSES:
        raise ValueError(f"Invalid annotation status {status!r}; expected one of {sorted(VALID_ANNOTATION_STATUSES)}")

    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "annotation_id": uuid.uuid4().hex[:12],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "clip_id": str(clip_id),
        "voice": str(voice),
        "start_s": round(float(start_s), 3),
        "end_s": round(float(end_s), 3),
        "tonic_hz": round(float(tonic_hz), 3),
        "raga": str(raga),
        "predicted_primitive": str(predicted_primitive),
        "true_label": str(true_label),
        "status": str(status),
        "notes": notes.strip() if isinstance(notes, str) and notes.strip() else None,
        "features": {str(k): float(v) for k, v in features.items()},
    }
    line = json.dumps(record, sort_keys=True) + "\n"
    with annotations_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return record


def load_latest_annotations(
    annotations_path: Path,
    *,
    clip_id: str | None = None,
) -> list[dict[str, Any]]:
    """Read ``annotations_path`` and return the latest verdict per unique span."""
    if not annotations_path.is_file():
        return []

    latest_by_key: dict[tuple[str, str, float, float], dict[str, Any]] = {}
    with annotations_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if clip_id is not None and rec.get("clip_id") != clip_id:
                continue
            key = span_dedup_key(rec)
            latest_by_key[key] = rec

    records = list(latest_by_key.values())
    records.sort(key=lambda r: (r.get("clip_id", ""), float(r.get("start_s", 0.0)), r.get("voice", "")))
    return records


def summarize_annotations(annotations_path: Path, *, clip_id: str | None = None) -> dict[str, Any]:
    """Compute aggregate counts, heuristic agreement rate, and confusion matrix."""
    latest = load_latest_annotations(annotations_path, clip_id=clip_id)
    total = len(latest)
    status_counts = Counter(rec.get("status", "unknown") for rec in latest)
    label_counts = Counter(rec.get("true_label", "unknown") for rec in latest)

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in latest:
        pred = str(rec.get("predicted_primitive") or "none")
        truth = str(rec.get("true_label") or "unknown")
        confusion[pred][truth] += 1

    confirmed = int(status_counts.get("confirmed", 0))
    relabeled = int(status_counts.get("relabeled", 0))
    multi_swara = int(status_counts.get("multi_swara", 0))
    rejected = int(status_counts.get("rejected", 0))
    agreement_rate = round(confirmed / float(total), 4) if total > 0 else 0.0

    return {
        "total": total,
        "confirmed": confirmed,
        "relabeled": relabeled,
        "multi_swara": multi_swara,
        "rejected": rejected,
        "agreement_rate": agreement_rate,
        "label_counts": dict(sorted(label_counts.items())),
        "confusion_matrix": {pred: dict(sorted(cols.items())) for pred, cols in sorted(confusion.items())},
    }

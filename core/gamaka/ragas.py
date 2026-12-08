"""Canonical tonic-relative Carnatic raga swara rail registry for SwaraScope v0.2.1.

Provides octave-invariant scale degree rails (in cents mod 1200c) matching the
workbench presets, nearest-rail distance queries, and dwell-filtered counting of
distinct active raga scale degrees visited by a continuous melodic gesture.
"""

from __future__ import annotations

import numpy as np

RAGA_RAILS_CENTS: dict[str, tuple[float, ...]] = {
    "chromatic": (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0),
    "shanmukhapriya": (0.0, 200.0, 300.0, 600.0, 700.0, 800.0, 1000.0),
    "thodi": (0.0, 100.0, 300.0, 500.0, 700.0, 800.0, 1000.0),
    "sankarabharanam": (0.0, 200.0, 400.0, 500.0, 700.0, 900.0, 1100.0),
    "bhairavi": (0.0, 200.0, 300.0, 500.0, 700.0, 800.0, 900.0, 1000.0),
    "kalyani": (0.0, 200.0, 400.0, 600.0, 700.0, 900.0, 1100.0),
    "mayamalavagowla": (0.0, 100.0, 400.0, 500.0, 700.0, 800.0, 1100.0),
}

SWARA_NAMES_12TET: dict[int, str] = {
    0: "S",
    100: "R1",
    200: "R2",
    300: "G2",
    400: "G3",
    500: "M1",
    600: "M2",
    700: "P",
    800: "D1",
    900: "D2",
    1000: "N2",
    1100: "N3",
}


def _clean_raga_token(raga: str | None) -> str:
    if not raga:
        return ""
    return raga.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def is_known_raga(raga: str | None) -> bool:
    """Return True if ``raga`` matches a registered canonical raga key (including ``chromatic``)."""
    key = _clean_raga_token(raga)
    if key in ("none", "chromatic"):
        return True
    return key in RAGA_RAILS_CENTS


def normalize_raga_key(raga: str | None) -> str:
    """Normalize a user/API raga key, falling back cleanly to ``'chromatic'``."""
    if not raga:
        return "chromatic"
    key = _clean_raga_token(raga)
    if key in ("", "none", "auto"):
        return "chromatic"
    if key in RAGA_RAILS_CENTS:
        return key
    # Substring match for titles like "Raga Shanmukhapriya"
    for known in RAGA_RAILS_CENTS:
        if known != "chromatic" and known in key:
            return known
    return "chromatic"


def get_raga_rails(raga: str | None = "chromatic") -> tuple[float, ...]:
    """Return tonic-relative swara rails (in cents mod 1200c) for ``raga``."""
    return RAGA_RAILS_CENTS[normalize_raga_key(raga)]


def get_raga_rail_map(raga: str | None = "chromatic") -> dict[str, float]:
    """Return an ordered ``{swara_name: rail_cents}`` map for ``raga``."""
    rails = get_raga_rails(raga)
    return {
        SWARA_NAMES_12TET.get(int(round(c)) % 1200, f"{int(round(c))}c"): float(c)
        for c in sorted(rails, key=lambda v: float(v) % 1200.0)
    }


def infer_raga_from_text(text: str | None) -> str:
    """Infer a known raga key from a clip title or metadata string, defaulting to ``'chromatic'``."""
    if not text:
        return "chromatic"
    low = text.lower()
    for known in RAGA_RAILS_CENTS:
        if known != "chromatic" and known in low:
            return known
    return "chromatic"


def nearest_raga_rail_distance(cents: float, raga: str | None = "chromatic") -> float:
    """Return absolute cent distance from ``cents`` to the nearest octave-expanded raga rail."""
    if not np.isfinite(cents):
        return 0.0
    rails = np.asarray(get_raga_rails(raga), dtype=np.float64)
    mod_c = float(np.mod(cents, 1200.0))
    # Circular distance mod 1200c
    diff = np.abs(((mod_c - rails + 600.0) % 1200.0) - 600.0)
    return float(np.min(diff))


def count_distinct_swaras_crossed(
    cents_seg: np.ndarray,
    raga: str | None = "chromatic",
    *,
    tolerance_cents: float = 35.0,
    min_dwell_frames: int = 3,
) -> int:
    """Count distinct active raga scale degrees visited by a continuous cent segment.

    A scale degree ``(octave, rail_index)`` is counted only when the pitch stays
    within ``tolerance_cents`` of that rail for at least ``min_dwell_frames``
    consecutive frames (default 3 frames = 30 ms), ignoring fleeting slide pass-throughs.
    """
    arr = np.asarray(cents_seg, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0

    rails = np.asarray(get_raga_rails(raga), dtype=np.float64)
    min_oct = int(np.floor(float(np.min(arr)) / 1200.0)) - 1
    max_oct = int(np.ceil(float(np.max(arr)) / 1200.0)) + 1

    # Build octave-expanded rail grid covering the segment's exact register span
    expanded_rails: list[float] = []
    expanded_ids: list[tuple[int, int]] = []
    for oct_idx in range(min_oct, max_oct + 1):
        for r_idx, r_c in enumerate(rails):
            expanded_rails.append(oct_idx * 1200.0 + float(r_c))
            expanded_ids.append((oct_idx, r_idx))

    rail_arr = np.asarray(expanded_rails, dtype=np.float64)
    # Assign each frame to its nearest rail if within tolerance_cents, else -1
    dists = np.abs(arr[:, None] - rail_arr[None, :])
    nearest_idx = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(arr.size), nearest_idx]
    assigned = np.where(nearest_dist <= float(tolerance_cents), nearest_idx, -1)

    visited: set[tuple[int, int]] = set()
    run_id = int(assigned[0])
    run_len = 1
    for i in range(1, assigned.size):
        cur = int(assigned[i])
        if cur == run_id:
            run_len += 1
        else:
            if run_id >= 0 and run_len >= min_dwell_frames:
                visited.add(expanded_ids[run_id])
            run_id = cur
            run_len = 1
    if run_id >= 0 and run_len >= min_dwell_frames:
        visited.add(expanded_ids[run_id])

    return len(visited)

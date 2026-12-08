"""Deterministic synthetic unit tests for SwaraScope v0.4.0 core/motif_search.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.motif_search import CONTOUR_GRID_POINTS, search_motifs


def _assert_finite_json(payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def _make_motif_phrase(n_frames: int) -> np.ndarray:
    """Distinctive Shanmukhapriya-like melodic phrase spanning ~600c."""
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    return (
        300.0
        + 260.0 * np.sin(np.pi * u)
        + 140.0 * np.sin(2.5 * np.pi * u)
        - 65.0 * np.cos(4.0 * np.pi * u)
    )


def test_subsequence_dtw_recovers_time_stretched_and_octave_shifted_sangati() -> None:
    """1.3x stretched + +1200c shifted variation at t=12s is top match; self-window [2..3.5s] excluded."""
    hop_ms = 10.0
    n_total = 2800  # 28.0 s
    vocal = np.full(n_total, np.nan, dtype=np.float64)

    # Original 1.50 s phrase at t = 2.00s..3.50s (150 frames)
    phrase_orig = _make_motif_phrase(150)
    vocal[200:350] = phrase_orig

    # 1.3x time-stretched (1.95 s = 195 frames) + +1200c octave-shifted sangati at t = 12.00s..13.95s
    phrase_stretched = _make_motif_phrase(195) + 1200.0
    vocal[1200:1395] = phrase_stretched

    # Unrelated distractor at t = 22.00s..24.00s (inverted contour in different register)
    u_dist = np.linspace(0.0, 1.0, 200, dtype=np.float64)
    vocal[2200:2400] = 900.0 - 450.0 * u_dist + 40.0 * np.sin(6.0 * np.pi * u_dist)

    res = search_motifs(
        vocal,
        {"vocal": vocal},
        query_t_start=2.0,
        query_t_end=3.5,
        query_voice="vocal",
        hop_ms=hop_ms,
        top_k=5,
        max_mae_cents=160.0,
        octave_invariant=True,
    )

    assert len(res.query.aligned_contour_cents) == CONTOUR_GRID_POINTS
    assert len(res.matches) >= 1

    # Self-window [2.0s..3.5s] must be excluded
    for m in res.matches:
        overlap = max(0.0, min(m.t_end, 3.5) - max(m.t_start, 2.0))
        assert overlap < 0.40 * 1.5, f"Self-window leaked into matches: {m}"

    top = res.matches[0]
    assert top.rank == 1
    assert top.voice == "vocal"
    assert abs(top.t_start - 12.0) <= 0.2
    assert abs(top.t_end - 13.95) <= 0.2
    assert top.octave_offset == 1
    assert abs(top.duration_ratio - 1.3) <= 0.15
    assert top.dtw_mae_cents < 15.0
    assert len(top.aligned_contour_cents) == CONTOUR_GRID_POINTS
    _assert_finite_json(res.to_dict())


def test_cross_voice_motif_search_finds_violin_echo() -> None:
    """Query on vocal finds a +0.35s delayed echo on violin when searching both voices."""
    hop_ms = 10.0
    n_total = 1000  # 10.0 s
    vocal = np.full(n_total, np.nan, dtype=np.float64)
    violin = np.full(n_total, np.nan, dtype=np.float64)

    phrase = _make_motif_phrase(140)  # 1.40 s
    vocal[200:340] = phrase           # 2.00s..3.40s
    violin[235:375] = phrase + 15.0   # 2.35s..3.75s (+0.35s delayed echo, +15c microtonal color)

    res = search_motifs(
        vocal,
        {"vocal": vocal, "violin": violin},
        query_t_start=2.0,
        query_t_end=3.4,
        query_voice="vocal",
        hop_ms=hop_ms,
        top_k=5,
        max_mae_cents=160.0,
        octave_invariant=True,
    )

    assert len(res.matches) >= 1
    top = res.matches[0]
    assert top.voice == "violin"
    assert abs(top.t_start - 2.35) <= 0.15
    assert abs(top.t_end - 3.75) <= 0.15
    assert top.octave_offset == 0
    assert top.dtw_mae_cents < 25.0
    _assert_finite_json(res.to_dict())


def test_nms_suppresses_overlapping_duplicate_hits() -> None:
    """A single noisy occurrence yields one clean match rather than clustered neighboring hits."""
    hop_ms = 10.0
    rng = np.random.default_rng(42)
    n_total = 1600  # 16.0 s
    vocal = np.full(n_total, np.nan, dtype=np.float64)

    phrase = _make_motif_phrase(120)  # 1.20 s
    vocal[100:220] = phrase
    # Embed ONE slightly noisy repeat at 8.00s..9.20s (noise induces multiple local score ripples)
    vocal[800:920] = phrase + rng.normal(0.0, 6.0, size=120)

    res = search_motifs(
        vocal,
        {"vocal": vocal},
        query_t_start=1.0,
        query_t_end=2.2,
        query_voice="vocal",
        hop_ms=hop_ms,
        top_k=8,
        max_mae_cents=120.0,
        octave_invariant=True,
    )

    assert len(res.matches) == 1, f"Expected NMS to collapse single occurrence to 1 match, got {res.matches}"
    assert abs(res.matches[0].t_start - 8.0) <= 0.2
    assert abs(res.matches[0].t_end - 9.2) <= 0.2
    _assert_finite_json(res.to_dict())


def test_invalid_short_or_unvoiced_query_raises_value_error() -> None:
    """Queries shorter than 0.35s or unvoiced (<40% voiced) raise ValueError."""
    hop_ms = 10.0
    voiced_track = _make_motif_phrase(500)
    unvoiced_track = np.full(500, np.nan, dtype=np.float64)

    # Too short (0.20 s < 0.35 s)
    with pytest.raises(ValueError, match="shorter"):
        search_motifs(
            voiced_track,
            {"vocal": voiced_track},
            query_t_start=1.0,
            query_t_end=1.20,
            hop_ms=hop_ms,
        )

    # All-NaN query
    with pytest.raises(ValueError, match="voiced"):
        search_motifs(
            unvoiced_track,
            {"vocal": voiced_track},
            query_t_start=1.0,
            query_t_end=2.5,
            hop_ms=hop_ms,
        )

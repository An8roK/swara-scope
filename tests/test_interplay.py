"""Deterministic synthetic unit tests for SwaraScope v0.3 core/interplay.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.interplay import INTERPLAY_ROLES, compute_interplay


def _assert_finite_json(payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def _make_melodic_contour(n_frames: int, hop_ms: float = 10.0) -> np.ndarray:
    """Rich non-periodic melodic contour spanning ~500c so cross-correlation has a unique peak."""
    t = np.arange(n_frames, dtype=np.float64) * (hop_ms / 1000.0)
    return (
        400.0
        + 180.0 * np.sin(2.0 * np.pi * 0.43 * t)
        + 95.0 * np.sin(2.0 * np.pi * 1.17 * t + 0.7)
        + 45.0 * np.cos(2.0 * np.pi * 2.13 * t + 1.4)
    )


def test_shadowing_lag_recovers_exact_delay_across_octave() -> None:
    """Violin shifted by +250 ms and +1200c recovers lag ~250ms, octave=1, MAE < 5c, role='shadowing'."""
    hop_ms = 10.0
    n_frames = 800  # 8.0 s
    shift_frames = 25  # +250 ms

    vocal = _make_melodic_contour(n_frames, hop_ms=hop_ms)
    violin = np.full(n_frames, np.nan, dtype=np.float64)
    # Violin plays identical melody 250 ms later, one octave higher (+1200c)
    violin[shift_frames:] = vocal[:-shift_frames] + 1200.0

    res = compute_interplay(vocal, violin, hop_ms=hop_ms, window_sec=2.5, hop_sec=0.25)
    assert len(res.windows) > 10
    assert res.summary.median_shadow_lag_ms is not None
    assert abs(res.summary.median_shadow_lag_ms - 250.0) <= 15.0
    assert res.summary.median_aligned_mae_cents is not None
    assert res.summary.median_aligned_mae_cents < 5.0

    # Interior windows should all be classified as shadowing with exact octave_offset == 1
    interior = res.windows[2:-2]
    assert len(interior) > 5
    for w in interior:
        assert w.role == "shadowing"
        assert w.lag_ms is not None and abs(w.lag_ms - 250.0) <= 15.0
        assert w.corr_r is not None and w.corr_r >= 0.95
        assert w.octave_offset == 1
        assert w.aligned_mae_cents is not None and w.aligned_mae_cents < 5.0

    assert sum(res.summary.role_shares_pct.values()) == pytest.approx(100.0, abs=0.05)
    _assert_finite_json(res.to_dict())


def test_unison_vs_drone_classification() -> None:
    """Identical unshifted contour -> unison (|lag| <= 20ms); flat 700c violin -> independent_or_drone."""
    hop_ms = 10.0
    n_frames = 600  # 6.0 s
    vocal = _make_melodic_contour(n_frames, hop_ms=hop_ms)

    # Case 1: Unison (identical contour, 0 ms lag)
    res_unison = compute_interplay(vocal, vocal.copy(), hop_ms=hop_ms)
    assert len(res_unison.windows) > 5
    for w in res_unison.windows:
        assert w.role == "unison"
        assert w.lag_ms is not None and abs(w.lag_ms) <= 20.0
        assert w.octave_offset == 0
        assert w.aligned_mae_cents is not None and w.aligned_mae_cents < 5.0
    assert res_unison.summary.role_shares_pct["unison"] == pytest.approx(100.0, abs=0.05)
    assert res_unison.summary.median_shadow_lag_ms is None
    _assert_finite_json(res_unison.to_dict())

    # Case 2: Flat 700c violin drone against moving vocal -> independent_or_drone
    flat_violin = np.full(n_frames, 700.0, dtype=np.float64)
    res_drone = compute_interplay(vocal, flat_violin, hop_ms=hop_ms)
    assert len(res_drone.windows) > 5
    for w in res_drone.windows:
        assert w.role == "independent_or_drone"
        assert w.lag_ms is None
        assert w.corr_r is None
        assert w.octave_offset is None
        assert w.aligned_mae_cents is None
    assert res_drone.summary.role_shares_pct["independent_or_drone"] == pytest.approx(100.0, abs=0.05)
    _assert_finite_json(res_drone.to_dict())


def test_solo_detection_vocal_and_violin() -> None:
    """Unvoiced violin yields vocal_solo; unvoiced vocal yields violin_solo."""
    hop_ms = 10.0
    n_frames = 500  # 5.0 s
    melody = _make_melodic_contour(n_frames, hop_ms=hop_ms)
    silence = np.full(n_frames, np.nan, dtype=np.float64)

    res_voc = compute_interplay(melody, silence, hop_ms=hop_ms)
    assert len(res_voc.windows) > 0
    assert all(w.role == "vocal_solo" for w in res_voc.windows)
    assert res_voc.summary.role_shares_pct["vocal_solo"] == pytest.approx(100.0, abs=0.05)
    assert len(res_voc.role_spans) == 1
    assert res_voc.role_spans[0].role == "vocal_solo"
    _assert_finite_json(res_voc.to_dict())

    res_vln = compute_interplay(silence, melody, hop_ms=hop_ms)
    assert len(res_vln.windows) > 0
    assert all(w.role == "violin_solo" for w in res_vln.windows)
    assert res_vln.summary.role_shares_pct["violin_solo"] == pytest.approx(100.0, abs=0.05)
    assert len(res_vln.role_spans) == 1
    assert res_vln.role_spans[0].role == "violin_solo"
    _assert_finite_json(res_vln.to_dict())


def test_all_unvoiced_returns_safe_payload() -> None:
    """All-NaN contours return finite JSON-safe structure without raising."""
    n_frames = 500
    all_nan = np.full(n_frames, np.nan, dtype=np.float64)

    res = compute_interplay(all_nan, all_nan, hop_ms=10.0)
    assert res.n_frames == n_frames
    assert len(res.windows) > 0
    assert res.summary.median_shadow_lag_ms is None
    assert res.summary.median_aligned_mae_cents is None
    assert set(res.summary.role_shares_pct.keys()) == set(INTERPLAY_ROLES)
    assert sum(res.summary.role_shares_pct.values()) == pytest.approx(100.0, abs=0.05)
    assert res.summary.role_shares_pct["independent_or_drone"] == pytest.approx(100.0, abs=0.05)
    for w in res.windows:
        assert w.lag_ms is None
        assert w.corr_r is None
        assert w.octave_offset is None
        assert w.aligned_mae_cents is None
    _assert_finite_json(res.to_dict())


def test_lag_alignment_sign_verified_on_asymmetric_phrase() -> None:
    """Strongly asymmetric multi-step melody shifted +300 ms and +1200c catches any sign inversion."""
    hop_ms = 10.0
    shift_frames = 30  # +300 ms

    # Strongly asymmetric step-and-glide contour (cannot alias symmetrically under sign flip)
    vocal = np.concatenate(
        [
            np.full(80, 0.0),                        # S hold
            np.linspace(0.0, 300.0, 35),             # fast ascent to G2
            np.full(55, 300.0),                      # G2 hold
            np.linspace(300.0, 700.0, 60),           # climb to P
            np.full(90, 700.0),                      # P hold
            np.linspace(700.0, 1000.0, 25),          # sharp jump to N2
            np.linspace(1000.0, 200.0, 115),         # long slow descent to R2
            np.full(140, 200.0),                     # R2 hold
        ]
    )
    n_frames = vocal.size  # 600 frames = 6.0 s
    violin = np.full(n_frames, np.nan, dtype=np.float64)
    violin[shift_frames:] = vocal[:-shift_frames] + 1200.0

    res = compute_interplay(vocal, violin, hop_ms=hop_ms, window_sec=2.5, hop_sec=0.25)
    assert res.summary.median_shadow_lag_ms is not None
    assert abs(res.summary.median_shadow_lag_ms - 300.0) <= 15.0
    assert res.summary.median_aligned_mae_cents is not None
    assert res.summary.median_aligned_mae_cents < 5.0

    shadow_wins = [w for w in res.windows if w.role == "shadowing"]
    assert len(shadow_wins) >= 5
    for w in shadow_wins:
        assert w.lag_ms is not None and abs(w.lag_ms - 300.0) <= 15.0
        assert w.octave_offset == 1
        assert w.aligned_mae_cents is not None and w.aligned_mae_cents < 5.0
    _assert_finite_json(res.to_dict())


def test_summary_mae_excludes_drone_and_solo_windows() -> None:
    """Clips with zero shadowing/unison windows return None for summary MAE and drone/solo span MAEs."""
    hop_ms = 10.0
    n_frames = 600
    t = np.arange(n_frames, dtype=np.float64) * (hop_ms / 1000.0)
    vocal = _make_melodic_contour(n_frames, hop_ms=hop_ms)

    # First half: vocal solo (violin unvoiced). Second half: violin trails by an invalid -150 ms
    # (negative lag -> classified independent_or_drone even though corr_r >= 0.40 triggers DTW).
    violin = np.full(n_frames, np.nan, dtype=np.float64)
    violin[300:-15] = vocal[315:] + 500.0  # violin LEADS vocal by 150 ms (lag = -150 ms)

    res = compute_interplay(vocal, violin, hop_ms=hop_ms, window_sec=2.5, hop_sec=0.25)
    assert res.summary.role_shares_pct["shadowing"] == 0.0
    assert res.summary.role_shares_pct["unison"] == 0.0
    assert res.summary.median_shadow_lag_ms is None
    assert res.summary.median_aligned_mae_cents is None

    for sp in res.role_spans:
        assert sp.role in {"vocal_solo", "violin_solo", "independent_or_drone"}
        assert sp.mean_mae_cents is None
    _assert_finite_json(res.to_dict())


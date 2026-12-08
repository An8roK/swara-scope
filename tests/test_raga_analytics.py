"""Deterministic synthetic unit tests for SwaraScope v0.3 core/raga_analytics.py."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from core.gamaka.ragas import get_raga_rail_map
from core.raga_analytics import KDE_GRID_CENTS, compute_raga_profile


def _assert_all_finite_json(payload: dict) -> None:
    """Verify payload round-trips cleanly through strict JSON (rejecting NaN/Inf)."""
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_periodic_kde_wraps_across_shadjam() -> None:
    """Clusters at 1195c and 5c fuse into a single 0c peak with ~10c IQR and ~100% residence."""
    rails = get_raga_rail_map("shanmukhapriya")
    cents = np.concatenate([np.full(200, 1195.0), np.full(200, 5.0)])

    res = compute_raga_profile(cents, rails, raga="shanmukhapriya", voice="vocal", hop_ms=10.0)
    assert len(res.kde_grid_cents) == 600
    assert res.kde_grid_cents[0] == 0.0
    assert res.kde_grid_cents[-1] == 1198.0

    # Unit-area normalization on 2-cent grid
    assert sum(res.kde_all) * 2.0 == pytest.approx(1.0, abs=1e-6)
    peak_idx = int(np.argmax(res.kde_all))
    assert res.kde_grid_cents[peak_idx] == pytest.approx(0.0, abs=2.0)

    sa = next(sp for sp in res.swara_profiles if sp.swara == "S")
    assert sa.mode_offset_cents is not None
    assert abs(sa.mode_offset_cents) <= 1.0
    assert sa.residence_pct == pytest.approx(100.0, abs=0.1)
    assert sa.footprint_iqr_cents is not None
    assert sa.footprint_iqr_cents == pytest.approx(10.0, abs=0.5)
    _assert_all_finite_json(res.to_dict())


def test_directional_kde_separates_ascent_descent_despite_kampita() -> None:
    """5 Hz, 90c p2p kampita on ascending (+20c) vs descending (-20c) phrases through G2 separates cleanly."""
    rails = {"S": 0.0, "R1": 100.0, "G2": 300.0, "M1": 500.0, "P": 700.0}
    hop_ms = 10.0
    dt = hop_ms / 1000.0

    # Ascending phrase R1 -> G2(+20c) -> M1 and descending phrase M1 -> G2(-20c) -> R1,
    # each with 5 Hz, 90c p2p (+/-45c) kampita across 4 balanced starting phases.
    asc_backbone = np.concatenate(
        [
            np.linspace(100.0, 295.0, 12, endpoint=False),
            np.linspace(295.0, 345.0, 30, endpoint=False),  # centered at 320c (+20c)
            np.linspace(345.0, 500.0, 12),
        ]
    )
    desc_backbone = np.concatenate(
        [
            np.linspace(500.0, 305.0, 12, endpoint=False),
            np.linspace(305.0, 255.0, 30, endpoint=False),  # centered at 280c (-20c)
            np.linspace(255.0, 100.0, 12),
        ]
    )
    t_seg = np.arange(asc_backbone.size, dtype=np.float64) * dt
    gap = np.full(40, np.nan, dtype=np.float64)  # 400 ms breath gap

    parts: list[np.ndarray] = []
    for phase in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        kampita = 45.0 * np.sin(2.0 * np.pi * 5.0 * t_seg + phase)  # 90c peak-to-peak
        parts.extend([asc_backbone + kampita, gap, desc_backbone + kampita, gap])

    cents = np.concatenate(parts)
    res = compute_raga_profile(cents, rails, raga="synthetic", voice="vocal", hop_ms=hop_ms)

    g2 = next(sp for sp in res.swara_profiles if sp.swara == "G2")
    assert g2.dir_shift_cents is not None
    assert 20.0 <= g2.dir_shift_cents <= 55.0, f"Unexpected G2 dir_shift_cents={g2.dir_shift_cents}"

    grid = np.asarray(res.kde_grid_cents, dtype=np.float64)
    g2_band = (grid >= 225.0) & (grid <= 375.0)
    asc_vals = np.asarray(res.kde_ascent, dtype=np.float64)
    desc_vals = np.asarray(res.kde_descent, dtype=np.float64)
    assert sum(asc_vals) * 2.0 == pytest.approx(1.0, abs=1e-6)
    assert sum(desc_vals) * 2.0 == pytest.approx(1.0, abs=1e-6)

    asc_peak = float(grid[g2_band][int(np.argmax(asc_vals[g2_band]))])
    desc_peak = float(grid[g2_band][int(np.argmax(desc_vals[g2_band]))])
    assert asc_peak > desc_peak + 15.0, f"Expected asc_peak ({asc_peak}) > desc_peak ({desc_peak}) + 15c"
    _assert_all_finite_json(res.to_dict())


def test_sanchara_filters_fleeting_glitches_and_respects_phrase_gaps() -> None:
    """20 ms glitch collapses without self-loop; 350 ms gap blocks cross-phrase transitions; trigrams keep accurate spans."""
    rails = get_raga_rail_map("shanmukhapriya")
    hop_ms = 10.0

    # Phrase 1 (0.00s .. 0.82s): G2 (200ms) -> R2 (20ms glitch) -> G2 (200ms) -> M2 (200ms) -> P (200ms)
    phrase1 = np.concatenate(
        [
            np.full(20, 300.0),  # G2: [0.00, 0.20)
            np.full(2, 200.0),   # R2: 20 ms glitch (dropped)
            np.full(20, 300.0),  # G2: merged with previous -> [0.00, 0.42)
            np.full(20, 600.0),  # M2: [0.42, 0.62)
            np.full(20, 700.0),  # P:  [0.62, 0.82)
        ]
    )
    # 350 ms unvoiced gap (> 250 ms)
    gap = np.full(35, np.nan)
    # Phrase 2 (1.17s .. 1.77s): D1 (200ms) -> N2 (200ms) -> S (200ms)
    phrase2 = np.concatenate(
        [
            np.full(20, 800.0),   # D1: [1.17, 1.37)
            np.full(20, 1000.0),  # N2: [1.37, 1.57)
            np.full(20, 1200.0),  # S:  [1.57, 1.77)
        ]
    )

    cents = np.concatenate([phrase1, gap, phrase2])
    res = compute_raga_profile(cents, rails, raga="shanmukhapriya", voice="vocal", hop_ms=hop_ms)
    san = res.sanchara
    idx = {sw: i for i, sw in enumerate(san.swaras)}

    # Zero self-loops across the entire diagonal
    for i in range(len(san.swaras)):
        assert san.counts[i][i] == 0

    # 20 ms R2 glitch was filtered out cleanly
    assert san.counts[idx["G2"]][idx["R2"]] == 0
    assert san.counts[idx["R2"]][idx["G2"]] == 0

    # Valid transitions inside each phrase exist
    assert san.counts[idx["G2"]][idx["M2"]] == 1
    assert san.counts[idx["M2"]][idx["P"]] == 1
    assert san.counts[idx["D1"]][idx["N2"]] == 1
    assert san.counts[idx["N2"]][idx["S"]] == 1

    # 350 ms gap blocks cross-phrase P -> D1 transition
    assert san.counts[idx["P"]][idx["D1"]] == 0

    # Check exact trigrams and timestamps
    tg_map = {tg.phrase: tg for tg in san.top_trigrams}
    assert ("G2", "M2", "P") in tg_map
    assert tg_map[("G2", "M2", "P")].count == 1
    t0, t1 = tg_map[("G2", "M2", "P")].timestamps[0]
    assert t0 == pytest.approx(0.0, abs=0.02)
    assert t1 == pytest.approx(0.82, abs=0.02)

    assert ("D1", "N2", "S") in tg_map
    t2, t3 = tg_map[("D1", "N2", "S")].timestamps[0]
    assert t2 == pytest.approx(1.17, abs=0.02)
    assert t3 == pytest.approx(1.77, abs=0.02)

    # No cross-phrase trigram
    assert ("M2", "P", "D1") not in tg_map
    assert ("P", "D1", "N2") not in tg_map
    _assert_all_finite_json(res.to_dict())


def test_tonic_drift_tracks_linear_shift_and_handles_varjya_p() -> None:
    """+1 c/s drift over 30 s recovers [5, 15, 25] +/- 1.5c; Hindolam (no P) ignores 700c frames."""
    hop_ms = 10.0
    n_frames = 3000  # 30.0 s
    t = np.arange(n_frames, dtype=np.float64) * (hop_ms / 1000.0)
    cents_drift = 1.0 * t  # +1.0 c/s linear drift around S (0c)

    rails_with_p = get_raga_rail_map("shanmukhapriya")
    res = compute_raga_profile(cents_drift, rails_with_p, raga="shanmukhapriya", voice="vocal", hop_ms=hop_ms)

    assert len(res.tonic_drift) == 3
    expected = [5.0, 15.0, 25.0]
    for pt, exp in zip(res.tonic_drift, expected):
        assert pt.t_sec == pytest.approx(exp, abs=0.2)
        assert pt.drift_cents == pytest.approx(exp, abs=1.5)
        assert pt.n_frames == 1000

    # Hindolam-like rails (varjya-P: no rail within +/-15c of 700c)
    hindolam_rails = {"S": 0.0, "G2": 300.0, "M1": 500.0, "D1": 800.0, "N2": 1000.0}
    only_p_frames = np.full(n_frames, 712.0, dtype=np.float64)
    res_varjya = compute_raga_profile(only_p_frames, hindolam_rails, raga="hindolam", voice="vocal", hop_ms=hop_ms)
    assert res_varjya.tonic_drift == ()

    # Mix of steady S (0c) and sharp 730c frames under Hindolam: 730c must not pull drift off 0c
    mixed = np.where(np.arange(n_frames) % 2 == 0, 0.0, 730.0)
    res_mixed = compute_raga_profile(mixed, hindolam_rails, raga="hindolam", voice="vocal", hop_ms=hop_ms)
    assert len(res_mixed.tonic_drift) == 3
    for pt in res_mixed.tonic_drift:
        assert pt.drift_cents == pytest.approx(0.0, abs=0.5)
        assert pt.n_frames == 500
    _assert_all_finite_json(res_varjya.to_dict())


def test_all_unvoiced_input_returns_safe_zeros() -> None:
    """All-NaN input returns finite zeros, None statistics, and empty lists without raising."""
    rails = get_raga_rail_map("shanmukhapriya")
    cents = np.full(500, np.nan, dtype=np.float64)

    res = compute_raga_profile(cents, rails, raga="shanmukhapriya", voice="violin", hop_ms=10.0)
    assert res.n_frames == 500
    assert res.n_voiced == 0
    assert len(res.kde_grid_cents) == KDE_GRID_CENTS.size == 600
    assert all(v == 0.0 for v in res.kde_all)
    assert all(v == 0.0 for v in res.kde_ascent)
    assert all(v == 0.0 for v in res.kde_descent)

    for sp in res.swara_profiles:
        assert sp.n_frames == 0
        assert sp.residence_pct == 0.0
        assert sp.mode_offset_cents is None
        assert sp.dir_shift_cents is None
        assert sp.footprint_iqr_cents is None

    assert res.sanchara.top_trigrams == ()
    assert all(all(c == 0 for c in row) for row in res.sanchara.counts)
    assert all(all(p == 0.0 for p in row) for row in res.sanchara.probs)
    assert res.tonic_drift == ()

    payload = res.to_dict()
    _assert_all_finite_json(payload)
    assert all(math.isfinite(x) for x in payload["kde_all"])


def test_mode_offset_ignores_neighbor_voronoi_tail_spillover() -> None:
    """Dominant P cluster (700c, 1000 frames) must not pin M2 (605c, 80 frames) to +50.0c."""
    rails = get_raga_rail_map("shanmukhapriya")
    rng = np.random.default_rng(123)
    # Broad P cluster (centered at 700c, spilling its KDE tail past the 650c Voronoi boundary)
    p_cluster = np.clip(rng.normal(700.0, 20.0, size=1000), 652.0, 748.0)
    m2_cluster = rng.normal(605.0, 4.0, size=80)
    cents = np.concatenate([p_cluster, m2_cluster])

    res = compute_raga_profile(cents, rails, raga="shanmukhapriya", voice="vocal", hop_ms=10.0)
    m2 = next(sp for sp in res.swara_profiles if sp.swara == "M2")
    assert m2.mode_offset_cents is not None
    assert abs(m2.mode_offset_cents - 5.0) <= 5.0
    assert m2.mode_offset_cents < 20.0
    _assert_all_finite_json(res.to_dict())


def test_mode_offset_monotonic_tail_falls_back_to_frame_median() -> None:
    """Sparse M2 frames (610c, 12 frames) buried in P's monotonic KDE tail fall back to +10.0 +/- 1.0c."""
    from core.raga_analytics import _find_circular_kde_peaks

    rails = get_raga_rail_map("shanmukhapriya")
    # Dominant P cluster with a heavy lower shoulder staying inside P's band (> 650c)
    # so kde_all is strictly monotonically rising across M2's band [525..650] with no interior peak.
    p_core = np.full(1000, 700.0)
    p_shoulder = np.linspace(651.0, 685.0, 500)
    m2_sparse = np.full(12, 610.0)
    cents = np.concatenate([p_core, p_shoulder, m2_sparse])

    res = compute_raga_profile(cents, rails, raga="shanmukhapriya", voice="vocal", hop_ms=10.0, kde_sigma_cents=18.0)
    # Confirm there truly is no circular KDE local peak inside M2's band [525..650]
    peaks = _find_circular_kde_peaks(np.asarray(res.kde_all, dtype=np.float64))
    grid = np.asarray(res.kde_grid_cents, dtype=np.float64)
    m2_peaks = [grid[p] for p in peaks if 525.0 <= grid[p] <= 650.0]
    assert len(m2_peaks) == 0, f"Expected monotonic tail with no interior M2 peak, got {m2_peaks}"

    m2 = next(sp for sp in res.swara_profiles if sp.swara == "M2")
    assert m2.n_frames == 12
    assert m2.mode_offset_cents is not None
    assert m2.mode_offset_cents == pytest.approx(10.0, abs=1.0)
    _assert_all_finite_json(res.to_dict())


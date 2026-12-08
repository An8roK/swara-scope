"""Taxonomy integrity and synthetic composite phrase tests for SwaraScope v0.2.0."""

from __future__ import annotations

import numpy as np

from core.gamaka import (
    GAMAKA_REGISTRY,
    MacroState,
    compute_pitch_kinematics,
    export_taxonomy,
    project_label,
    segment_gamakas,
)


def test_cross_treatise_taxonomy_integrity() -> None:
    tax = export_taxonomy()
    assert tax["count"] == 25
    assert len(GAMAKA_REGISTRY) == 25

    # Dhatu must remain strictly excluded from the gamaka registry
    assert "dhatu" not in GAMAKA_REGISTRY
    assert all(p["primitive_id"] != "dhatu" for p in tax["primitives"])

    # Tiripa vs Nokku must remain strictly distinct primitives and projections
    assert "tiripa" in GAMAKA_REGISTRY and "nokku" in GAMAKA_REGISTRY
    assert GAMAKA_REGISTRY["tiripa"].macro_state == MacroState.OSCILLATION
    assert GAMAKA_REGISTRY["nokku"].macro_state == MacroState.GLIDE_ACCENT
    assert project_label("tiripa", "ratnakara") == "Tiripa"
    assert project_label("tiripa", "ssp") is None
    assert project_label("nokku", "ssp") == "Nokku"
    assert project_label("nokku", "ratnakara") is None

    # Cross-treatise mappings for Etrajāru / Irakkajāru / Dhalu / Kampita / Andolita / Sphurita
    assert project_label("etrajaru", "ratnakara") == "Ullasita"
    assert project_label("etrajaru", "dasavidha") == "Aroha"
    assert project_label("etrajaru", "ssp") == "Etrajāru"
    assert project_label("irakkajaru", "dasavidha") == "Avaroha"
    assert project_label("andolita", "dasavidha") == "Andola"
    assert project_label("dhalu", "ratnakara") is None
    assert project_label("dhalu", "dasavidha") == "Dhalu"

    # Timbral-only Ratnakara ornaments must be explicitly deferred in v0.2
    for pid in ("humphita", "mudrita", "tribhinna"):
        prim = GAMAKA_REGISTRY[pid]
        assert prim.observable_in_v02 is False
        assert prim.observable_tier == "timbral_deferred"


def _build_synthetic_composite_phrase() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Synthesize a deterministic 10 ms contour + RMS envelope with 8 stitched Carnatic gestures."""
    dt = 0.01
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    gt_parts: list[np.ndarray] = []
    boundaries_s: list[float] = []
    cursor_s = 0.0

    def append_block(
        cents_arr: np.ndarray,
        rms_arr: np.ndarray,
        gt_state: int,
        voiced_flag: bool = True,
    ) -> None:
        nonlocal cursor_s
        n = cents_arr.size
        c_parts.append(cents_arr.astype(np.float64))
        r_parts.append(rms_arr.astype(np.float64))
        v_parts.append(np.full(n, voiced_flag, dtype=bool))
        gt_parts.append(np.full(n, gt_state, dtype=np.int8))
        cursor_s += n * dt
        boundaries_s.append(cursor_s)

    def append_gap(dur_s: float = 0.14) -> None:
        n = int(round(dur_s / dt))
        append_block(np.full(n, np.nan), np.zeros(n), int(MacroState.UNVOICED), voiced_flag=False)

    # 1. 1.0s steady nyasa on S (0c)
    n1 = 100
    append_block(np.zeros(n1), np.full(n1, 0.72), int(MacroState.NYASA))

    # 2. 0.26s ascending etrajaru (0c -> +200c)
    n2 = 26
    u2 = np.linspace(0.0, 1.0, n2)
    append_block(200.0 * (0.5 - 0.5 * np.cos(np.pi * u2)), np.full(n2, 0.78), int(MacroState.GLIDE_ACCENT))

    # Brief 120 ms breath/gap before wide leap so etrajaru and dhalu are distinct gestures
    append_gap(0.12)

    # 3. 0.32s wide ascending dhalu (+200c -> +700c, 500c leap)
    n3 = 32
    u3 = np.linspace(0.0, 1.0, n3)
    append_block(200.0 + 500.0 * (0.5 - 0.5 * np.cos(np.pi * u3)), np.full(n3, 0.82), int(MacroState.GLIDE_ACCENT))

    # 4. 1.4s standard kampita on P (5.0 Hz, +/-85c) — seamlessly stitched to test is_misrita too!
    n4 = 140
    t4 = np.arange(n4) * dt
    append_block(700.0 + 85.0 * np.sin(2.0 * np.pi * 5.0 * t4), np.full(n4, 0.80), int(MacroState.OSCILLATION))

    # 5. 1.5s slow andolita on D1 (2.0 Hz, +/-95c)
    n5 = 150
    t5 = np.arange(n5) * dt
    append_block(800.0 + 95.0 * np.sin(2.0 * np.pi * 2.0 * t5), np.full(n5, 0.78), int(MacroState.OSCILLATION))

    # 6. 0.8s ultra-fast tiripa on P (8.5 Hz, +/-35c)
    n6 = 80
    t6 = np.arange(n6) * dt
    append_block(700.0 + 35.0 * np.sin(2.0 * np.pi * 8.5 * t6), np.full(n6, 0.75), int(MacroState.OSCILLATION))

    append_gap(0.14)

    # 7. 0.6s sphurita on S (two RMS pulses separated by a sharp -45c lower dip)
    n7 = 60
    t7 = np.arange(n7) * dt
    c7 = -45.0 * np.exp(-0.5 * ((t7 - 0.28) / 0.045) ** 2)
    r7 = (
        0.35
        + 0.55 * np.exp(-0.5 * ((t7 - 0.14) / 0.065) ** 2)
        + 0.55 * np.exp(-0.5 * ((t7 - 0.43) / 0.065) ** 2)
    )
    append_block(c7, np.clip(r7, 0.0, 1.0), int(MacroState.STRIKE_COMPOUND))

    append_gap(0.14)

    # 8. 0.45s nokku on G2 (300c) — sharp +120c upper-stress onset with RMS peak settling cleanly onto G2
    n8 = 45
    t8 = np.arange(n8) * dt
    c8 = 300.0 + 120.0 * np.exp(-t8 / 0.075)
    r8 = 0.52 + 0.45 * np.exp(-0.5 * ((t8 - 0.05) / 0.055) ** 2)
    append_block(c8, np.clip(r8, 0.0, 1.0), int(MacroState.GLIDE_ACCENT))

    cents = np.concatenate(c_parts)
    rms = np.concatenate(r_parts)
    voiced = np.concatenate(v_parts)
    gt_states = np.concatenate(gt_parts)
    times = np.arange(cents.size, dtype=np.float64) * dt

    # Build exclusion bands (+/-60 ms around every gesture boundary)
    edge_bands = [(b - 0.06, b + 0.06) for b in boundaries_s]
    return times, cents, rms, voiced, gt_states, edge_bands


def test_synthetic_composite_phrase_segmentation_and_lenses() -> None:
    times, cents, rms, voiced, gt_states, edge_bands = _build_synthetic_composite_phrase()
    kin = compute_pitch_kinematics(times, cents, voiced)
    res = segment_gamakas(times, cents, kin.velocity_cents_per_s, voiced, rms=rms, voice="vocal")

    # 1. Macro frame accuracy >= 85% on interior voiced frames (excluding +/-60 ms transition edges)
    interior = voiced.copy()
    for lo, hi in edge_bands:
        interior &= ~((times >= lo) & (times <= hi))
    assert np.count_nonzero(interior) > 300

    acc = float(np.mean(res.states[interior] == gt_states[interior]))
    assert acc >= 0.85, (
        f"Macro Viterbi frame accuracy {100.0 * acc:.1f}% is below 85% threshold.\n"
        f"Summary: {res.summary}\n"
        f"Events: {[(e.primitive_id, e.start_s, e.end_s) for e in res.events]}"
    )

    # 2. Distinct recovery of all 8 ground-truth acoustic primitives
    recovered = {e.primitive_id: e for e in res.events}
    expected_primitives = {
        "nyasa",
        "etrajaru",
        "dhalu",
        "kampita",
        "andolita",
        "tiripa",
        "sphurita",
        "nokku",
    }
    missing = expected_primitives - set(recovered.keys())
    assert not missing, (
        f"Missing expected primitives: {sorted(missing)}; "
        f"recovered: {[(e.primitive_id, e.macro_key, e.start_s, e.end_s, e.rate_hz, e.delta_cents) for e in res.events]}"
    )

    # 3. Verify exact cross-treatise projections attached to recovered events
    assert recovered["etrajaru"].treatise_labels["ratnakara"] == "Ullasita"
    assert recovered["etrajaru"].treatise_labels["dasavidha"] == "Aroha"
    assert recovered["etrajaru"].treatise_labels["ssp"] == "Etrajāru"

    assert recovered["tiripa"].treatise_labels["ratnakara"] == "Tiripa"
    assert recovered["tiripa"].treatise_labels["ssp"] is None

    assert recovered["nokku"].treatise_labels["ssp"] == "Nokku"
    assert recovered["nokku"].treatise_labels["ratnakara"] is None

    assert recovered["dhalu"].treatise_labels["dasavidha"] == "Dhalu"
    assert recovered["sphurita"].treatise_labels["ssp"] == "Sphurita"
    assert recovered["andolita"].treatise_labels["dasavidha"] == "Andola"

    # 4. Seamless transition from nyasa -> etrajaru or dhalu -> kampita triggers is_misrita compound flag
    assert any(e.is_misrita for e in res.events), "Expected is_misrita=True on seamlessly chained macro families"

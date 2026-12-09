"""Unit tests for pure phrase-level violin-bleed timbre re-attribution (SwaraScope v0.5.2)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.voice_attribution import (
    infer_track_roles_from_title,
    reattribute_violin_bleed,
    route_clip_instruments,
    suppress_reverse_vocal_bleed,
)

SR = 22050
HOP_MS = 10.0
TONIC_HZ = 140.0


def _synth_harmonic_phrase(
    n_samples: int,
    sr: int,
    f0_hz: float,
    *,
    mode: str,
) -> np.ndarray:
    """Synthesize a dark vocal-like or bright bowed-violin-like harmonic tone."""
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    sig = np.zeros(n_samples, dtype=np.float64)
    nyq = 0.48 * sr

    if mode == "vocal_dark":
        # 1st-3rd harmonics only (steep rolloff above ~1.1 kHz, minimal 2.5-7.5 kHz energy)
        weights = [(1, 1.0), (2, 0.55), (3, 0.22)]
        for k, amp in weights:
            freq = k * f0_hz
            if freq < min(1150.0, nyq):
                sig += amp * np.sin(2.0 * np.pi * freq * t)
    elif mode == "violin_bright":
        # Rich bowed string harmonics extending smoothly to ~6 kHz (strong 2.5-6 kHz partials)
        k = 1
        while k * f0_hz <= min(6200.0, nyq):
            freq = k * f0_hz
            # Violin bridge/body brilliance around 2.5-5.5 kHz
            brilliance = 1.6 if 2400.0 <= freq <= 5600.0 else 0.75
            amp = brilliance / (k ** 0.45)
            sig += amp * np.sin(2.0 * np.pi * freq * t + 0.37 * k)
            k += 1
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Gentle 15 ms cosine fade-in/out to avoid click artifacts
    fade = min(int(0.015 * sr), n_samples // 4)
    if fade > 1:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
        sig[:fade] *= env
        sig[-fade:] *= env[::-1]

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = 0.45 * (sig / peak)
    return sig.astype(np.float32)


def _build_alternating_clip(
    duration_s: float = 10.0,
    phrases: list[tuple[float, float, float, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float, str]]]:
    """Construct synthetic audio + vocal/violin pitch arrays with alternating phrase specs."""
    if phrases is None:
        phrases = [
            (0.4, 1.5, 140.0, "vocal_dark"),
            (1.9, 3.0, 320.0, "violin_bright"),
            (3.4, 4.5, 155.0, "vocal_dark"),
            (4.9, 6.0, 350.0, "violin_bright"),
            (6.4, 7.5, 148.0, "vocal_dark"),
            (7.9, 9.0, 330.0, "violin_bright"),
        ]

    n_samples = int(round(duration_s * SR))
    audio = np.zeros(n_samples, dtype=np.float32)

    hop_s = HOP_MS / 1000.0
    n_frames = int(round(duration_s / hop_s))
    times = np.arange(n_frames, dtype=np.float64) * hop_s
    vocal_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents = np.full(n_frames, np.nan, dtype=np.float64)

    for t0, t1, f0_hz, mode in phrases:
        s0 = max(0, int(round(t0 * SR)))
        s1 = min(n_samples, int(round(t1 * SR)))
        if s1 > s0:
            audio[s0:s1] += _synth_harmonic_phrase(s1 - s0, SR, f0_hz, mode=mode)
        mask = (times >= t0) & (times <= t1)
        cents_val = 1200.0 * np.log2(f0_hz / TONIC_HZ)
        vocal_cents[mask] = cents_val

    return audio, vocal_cents, violin_cents, phrases


def test_reattributes_bright_violin_bleed_phrases_to_violin() -> None:
    audio, vocal_cents, violin_cents, phrases = _build_alternating_clip()
    hop_s = HOP_MS / 1000.0
    times = np.arange(vocal_cents.size, dtype=np.float64) * hop_s

    res = reattribute_violin_bleed(
        vocal_cents,
        violin_cents,
        audio,
        None,
        SR,
        TONIC_HZ,
        hop_ms=HOP_MS,
    )

    assert res.report.applied is True
    assert res.report.phrases_evaluated == 6
    assert res.report.phrases_reattributed == 3
    assert res.report.delta_high_mid_ratio_db is not None and res.report.delta_high_mid_ratio_db >= 6.0
    assert res.report.delta_rolloff85_hz is not None and res.report.delta_rolloff85_hz >= 450.0
    assert res.report.violin_voiced_pct_after > 25.0
    assert res.report.vocal_voiced_pct_after < res.report.vocal_voiced_pct_before

    # Verify bright violin phrases moved to violin_cents & nulled in vocal_cents,
    # while dark vocal phrases remain untouched in vocal_cents.
    for t0, t1, _, mode in phrases:
        mid = (times >= t0 + 0.08) & (times <= t1 - 0.08)
        if mode == "violin_bright":
            assert np.all(np.isnan(res.vocal_cents[mid]))
            assert np.all(np.isfinite(res.violin_cents[mid]))
        else:
            assert np.all(np.isfinite(res.vocal_cents[mid]))
            assert np.all(np.isnan(res.violin_cents[mid]))

    # Strict finite JSON serialization
    json.dumps(res.report.to_dict(), allow_nan=False)


def test_preserves_pure_solo_vocal_without_false_split() -> None:
    # 2-octave solo vocal clip (140 Hz -> 420 Hz) with identical dark vocal rolloff
    phrases = [
        (0.4, 1.5, 140.0, "vocal_dark"),
        (1.9, 3.0, 280.0, "vocal_dark"),
        (3.4, 4.5, 165.0, "vocal_dark"),
        (4.9, 6.0, 350.0, "vocal_dark"),
        (6.4, 7.5, 185.0, "vocal_dark"),
        (7.9, 9.0, 420.0, "vocal_dark"),
    ]
    audio, vocal_cents, violin_cents, _ = _build_alternating_clip(phrases=phrases)

    res = reattribute_violin_bleed(
        vocal_cents,
        violin_cents,
        audio,
        None,
        SR,
        TONIC_HZ,
        hop_ms=HOP_MS,
    )

    assert res.report.applied is False
    assert res.report.phrases_reattributed == 0
    np.testing.assert_allclose(res.vocal_cents, vocal_cents, equal_nan=True)
    np.testing.assert_allclose(res.violin_cents, violin_cents, equal_nan=True)
    json.dumps(res.report.to_dict(), allow_nan=False)


def test_does_not_overwrite_distinct_simultaneous_violin() -> None:
    audio, vocal_cents, violin_cents, phrases = _build_alternating_clip()
    hop_s = HOP_MS / 1000.0
    times = np.arange(vocal_cents.size, dtype=np.float64) * hop_s

    # Inject a genuine simultaneous, pitch-distinct violin contour (+500c away) on the 2nd bright phrase [4.9, 6.0]
    duet_mask = (times >= 4.9) & (times <= 6.0)
    duet_vln_pitch = float(np.nanmedian(vocal_cents[duet_mask])) + 500.0
    violin_cents[duet_mask] = duet_vln_pitch

    res = reattribute_violin_bleed(
        vocal_cents,
        violin_cents,
        audio,
        None,
        SR,
        TONIC_HZ,
        hop_ms=HOP_MS,
    )

    assert res.report.applied is True
    # Only the 2 solo bright violin phrases move; the overlapping duet phrase is preserved
    assert res.report.phrases_reattributed == 2
    assert any(p.skip_reason == "duet_collision" for p in res.report.phrases)

    # Confirm the duet violin contour was NOT overwritten and vocal stayed intact there
    mid_duet = (times >= 5.0) & (times <= 5.9)
    np.testing.assert_allclose(res.violin_cents[mid_duet], duet_vln_pitch)
    assert np.all(np.isfinite(res.vocal_cents[mid_duet]))

    # Confirm the non-overlapping bright phrases DID move to violin
    for t0, t1 in ((1.9, 3.0), (7.9, 9.0)):
        mid = (times >= t0 + 0.08) & (times <= t1 - 0.08)
        assert np.all(np.isnan(res.vocal_cents[mid]))
        assert np.all(np.isfinite(res.violin_cents[mid]))


def test_short_or_unvoiced_inputs_return_safe_unchanged() -> None:
    # 1. All-NaN inputs
    n_frames = 300
    all_nan = np.full(n_frames, np.nan, dtype=np.float64)
    silence = np.zeros(int(3.0 * SR), dtype=np.float32)
    res_nan = reattribute_violin_bleed(all_nan, all_nan, silence, None, SR, TONIC_HZ, hop_ms=HOP_MS)
    assert res_nan.report.applied is False
    assert res_nan.report.phrases_evaluated == 0
    assert res_nan.report.phrases_reattributed == 0
    assert np.all(np.isnan(res_nan.vocal_cents))
    assert np.all(np.isnan(res_nan.violin_cents))
    json.dumps(res_nan.report.to_dict(), allow_nan=False)

    # 2. Empty inputs
    empty_c = np.array([], dtype=np.float64)
    empty_a = np.array([], dtype=np.float32)
    res_empty = reattribute_violin_bleed(empty_c, empty_c, empty_a, None, SR, TONIC_HZ, hop_ms=HOP_MS)
    assert res_empty.report.applied is False
    assert res_empty.vocal_cents.size == 0
    json.dumps(res_empty.report.to_dict(), allow_nan=False)

    # 3. Fewer than 4 phrases (< min_phrases gate)
    short_phrases = [
        (0.4, 1.4, 140.0, "vocal_dark"),
        (1.8, 2.8, 340.0, "violin_bright"),
    ]
    short_audio, short_voc, short_vln, _ = _build_alternating_clip(duration_s=3.5, phrases=short_phrases)
    res_short = reattribute_violin_bleed(short_voc, short_vln, short_audio, None, SR, TONIC_HZ, hop_ms=HOP_MS)
    assert res_short.report.applied is False
    assert res_short.report.phrases_reattributed == 0
    np.testing.assert_allclose(res_short.vocal_cents, short_voc, equal_nan=True)
    np.testing.assert_allclose(res_short.violin_cents, short_vln, equal_nan=True)
    json.dumps(res_short.report.to_dict(), allow_nan=False)


def _synth_plucked_veena_phrase(n_samples: int, sr: int, f0_hz: float) -> np.ndarray:
    """Synthesize a plucked Veena tone with sharp attack and -18 dB/s exponential decay."""
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    sig = np.zeros(n_samples, dtype=np.float64)
    nyq = 0.48 * sr
    # Warm plucked-string harmonics (moderate rolloff above ~1.4 kHz)
    for k, amp in ((1, 1.0), (2, 0.65), (3, 0.35), (4, 0.16), (5, 0.08)):
        freq = k * f0_hz
        if freq < min(1800.0, nyq):
            sig += amp * np.sin(2.0 * np.pi * freq * t + 0.2 * k)
    # Sharp 8 ms attack + -18 dB/s exponential decay (10^(-18*t/20))
    attack = max(1, int(0.008 * sr))
    env = np.power(10.0, (-18.0 * t) / 20.0)
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    sig *= env
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = 0.55 * (sig / peak)
    return sig.astype(np.float32)


def _synth_pure_flute_phrase(n_samples: int, sr: int, f0_hz: float) -> np.ndarray:
    """Synthesize a fundamental-dominated Carnatic flute (venu) tone."""
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    sig = 1.0 * np.sin(2.0 * np.pi * f0_hz * t) + 0.12 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
    fade = min(int(0.02 * sr), n_samples // 4)
    if fade > 1:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
        sig[:fade] *= env
        sig[-fade:] *= env[::-1]
    sig *= 0.45 / max(1e-8, float(np.max(np.abs(sig))))
    return sig.astype(np.float32)


def test_veena_vs_violin_duet_routes_plucked_phrases_to_lead() -> None:
    duration_s = 10.0
    n_samples = int(round(duration_s * SR))
    vln_audio = np.zeros(n_samples, dtype=np.float32)
    hop_s = HOP_MS / 1000.0
    n_frames = int(round(duration_s / hop_s))
    times = np.arange(n_frames, dtype=np.float64) * hop_s

    # Both Veena and Violin land in violin_cents (vocal_cents all NaN, mimicking BS-Roformer)
    vocal_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents = np.full(n_frames, np.nan, dtype=np.float64)

    phrases = [
        (0.4, 1.5, 180.0, "veena"),
        (1.9, 3.0, 310.0, "violin"),
        (3.4, 4.5, 200.0, "veena"),
        (4.9, 6.0, 340.0, "violin"),
        (6.4, 7.5, 190.0, "veena"),
        (7.9, 9.0, 325.0, "violin"),
    ]
    for t0, t1, f0_hz, kind in phrases:
        s0, s1 = int(round(t0 * SR)), int(round(t1 * SR))
        if kind == "veena":
            vln_audio[s0:s1] += _synth_plucked_veena_phrase(s1 - s0, SR, f0_hz)
        else:
            vln_audio[s0:s1] += _synth_harmonic_phrase(s1 - s0, SR, f0_hz, mode="violin_bright")
        mask = (times >= t0) & (times <= t1)
        violin_cents[mask] = 1200.0 * np.log2(f0_hz / TONIC_HZ)

    res = route_clip_instruments(
        vocal_cents,
        violin_cents,
        None,
        vln_audio,
        SR,
        TONIC_HZ,
        lead_instrument="veena",
        accompaniment_instrument="violin",
        hop_ms=HOP_MS,
    )

    assert res.report.mode == "veena_violin_duet"
    assert res.report.applied is True
    assert res.report.phrases_reattributed == 3
    assert res.report.delta_decay_slope_db_per_s is not None and res.report.delta_decay_slope_db_per_s >= 3.0
    assert res.report.vocal_voiced_pct_after > 25.0
    assert res.report.violin_voiced_pct_after < res.report.violin_voiced_pct_before

    for t0, t1, _, kind in phrases:
        mid = (times >= t0 + 0.08) & (times <= t1 - 0.08)
        if kind == "veena":
            assert np.all(np.isfinite(res.vocal_cents[mid]))
            assert np.all(np.isnan(res.violin_cents[mid]))
        else:
            assert np.all(np.isnan(res.vocal_cents[mid]))
            assert np.all(np.isfinite(res.violin_cents[mid]))

    json.dumps(res.report.to_dict(), allow_nan=False)


def test_flute_vs_violin_duet_routes_fundamental_phrases_to_lead() -> None:
    duration_s = 10.0
    n_samples = int(round(duration_s * SR))
    voc_audio = np.zeros(n_samples, dtype=np.float32)
    vln_audio = np.zeros(n_samples, dtype=np.float32)
    hop_s = HOP_MS / 1000.0
    n_frames = int(round(duration_s / hop_s))
    times = np.arange(n_frames, dtype=np.float64) * hop_s

    vocal_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents = np.full(n_frames, np.nan, dtype=np.float64)

    # Scatter Flute and Violin phrases inconsistently across both stems
    phrases = [
        (0.4, 1.5, 440.0, "flute", "violin"),   # misrouted flute -> must move to Lead
        (1.9, 3.0, 320.0, "violin", "vocal"),   # misrouted violin -> must move to Accomp
        (3.4, 4.5, 490.0, "flute", "vocal"),    # already in Lead
        (4.9, 6.0, 350.0, "violin", "violin"),  # already in Accomp
        (6.4, 7.5, 460.0, "flute", "violin"),   # misrouted flute -> must move to Lead
        (7.9, 9.0, 330.0, "violin", "vocal"),   # misrouted violin -> must move to Accomp
    ]
    for t0, t1, f0_hz, kind, init_stem in phrases:
        s0, s1 = int(round(t0 * SR)), int(round(t1 * SR))
        sig = (
            _synth_pure_flute_phrase(s1 - s0, SR, f0_hz)
            if kind == "flute"
            else _synth_harmonic_phrase(s1 - s0, SR, f0_hz, mode="violin_bright")
        )
        mask = (times >= t0) & (times <= t1)
        c_val = 1200.0 * np.log2(f0_hz / TONIC_HZ)
        if init_stem == "vocal":
            voc_audio[s0:s1] += sig
            vocal_cents[mask] = c_val
        else:
            vln_audio[s0:s1] += sig
            violin_cents[mask] = c_val

    res = route_clip_instruments(
        vocal_cents,
        violin_cents,
        voc_audio,
        vln_audio,
        SR,
        TONIC_HZ,
        lead_instrument="flute",
        accompaniment_instrument="violin",
        hop_ms=HOP_MS,
    )

    assert res.report.mode == "flute_violin_duet"
    assert res.report.applied is True
    assert res.report.phrases_reattributed == 4
    assert res.report.delta_upper_harm_db is not None and res.report.delta_upper_harm_db >= 4.0

    for t0, t1, _, kind, _ in phrases:
        mid = (times >= t0 + 0.08) & (times <= t1 - 0.08)
        if kind == "flute":
            assert np.all(np.isfinite(res.vocal_cents[mid]))
            assert np.all(np.isnan(res.violin_cents[mid]))
        else:
            assert np.all(np.isnan(res.vocal_cents[mid]))
            assert np.all(np.isfinite(res.violin_cents[mid]))

    json.dumps(res.report.to_dict(), allow_nan=False)


def test_solo_instrumental_promotes_to_lead() -> None:
    n_frames = 400
    vocal_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents[50:320] = 700.0

    res = route_clip_instruments(
        vocal_cents,
        violin_cents,
        None,
        None,
        SR,
        TONIC_HZ,
        lead_instrument="veena",
        accompaniment_instrument="none",
        hop_ms=HOP_MS,
    )
    assert res.report.mode == "solo_lead_promote"
    assert res.report.applied is True
    assert np.all(np.isfinite(res.vocal_cents[50:320]))
    assert np.all(np.isnan(res.violin_cents))
    json.dumps(res.report.to_dict(), allow_nan=False)


def test_infer_track_roles_from_title() -> None:
    r_veena_duet = infer_track_roles_from_title(
        "Anandabhairavi | Featuring C Charulatha (veena) and Madan Mohan (Violin) | MadRasana Duet"
    )
    assert r_veena_duet.lead_instrument == "veena"
    assert r_veena_duet.accompaniment_instrument == "violin"
    assert r_veena_duet.lead_label == "Veena"
    assert r_veena_duet.inferred_from == "title"

    r_veena_solo = infer_track_roles_from_title("Jayanthi Kumaresh — Saraswati Veena Solo in Kalyani")
    assert r_veena_solo.lead_instrument == "veena"
    assert r_veena_solo.accompaniment_instrument == "none"

    r_flute = infer_track_roles_from_title("Shashank Subramanyam — Carnatic Flute Concert with Violin")
    assert r_flute.lead_instrument == "flute"
    assert r_flute.accompaniment_instrument == "violin"
    assert r_flute.lead_label == "Flute"

    r_vln_solo = infer_track_roles_from_title("Lalgudi Jayaraman — Violin Solo in Bhairavi")
    assert r_vln_solo.lead_instrument == "violin"
    assert r_vln_solo.accompaniment_instrument == "none"

    r_vocal = infer_track_roles_from_title("Abhishek Raghuram | Raga Shanmukhapriya | Carnatic Vocal")
    assert r_vocal.lead_instrument == "vocal"
    assert r_vocal.accompaniment_instrument == "violin"
    assert r_vocal.inferred_from == "default"


def test_suppresses_reverse_vocal_bleed_ghost_in_violin() -> None:
    """Faint -18 dB ghost copy at matching pitch is masked; genuine -2 dB unison violin is preserved."""
    duration_s = 6.0
    n_samples = int(round(duration_s * SR))
    hop_s = HOP_MS / 1000.0
    n_frames = int(round(duration_s / hop_s))
    times = np.arange(n_frames, dtype=np.float64) * hop_s

    voc_audio = np.zeros(n_samples, dtype=np.float32)
    vln_audio = np.zeros(n_samples, dtype=np.float32)
    vocal_cents = np.full(n_frames, np.nan, dtype=np.float64)
    violin_cents = np.full(n_frames, np.nan, dtype=np.float64)

    # Phrase 1 (0.5s..2.0s): Vocal singing at 220 Hz with a faint -18 dB BS-Roformer ghost in violin_audio
    s0, s1 = int(0.5 * SR), int(2.0 * SR)
    p1 = _synth_harmonic_phrase(s1 - s0, SR, 220.0, mode="vocal_dark")
    voc_audio[s0:s1] = p1
    vln_audio[s0:s1] = (p1 * (10.0 ** (-18.0 / 20.0))).astype(np.float32)
    m1 = (times >= 0.5) & (times <= 2.0)
    c1 = 1200.0 * np.log2(220.0 / TONIC_HZ)
    vocal_cents[m1] = c1
    # Ghost contour tracks within +/-15c of vocal_cents
    violin_cents[m1] = c1 + 10.0 * np.sin(2.0 * np.pi * 2.0 * times[m1])

    # Phrase 2 (3.0s..4.5s): Genuine loud unison violin (-2 dB vs vocal) at 260 Hz
    s2, s3 = int(3.0 * SR), int(4.5 * SR)
    p2_voc = _synth_harmonic_phrase(s3 - s2, SR, 260.0, mode="vocal_dark")
    p2_vln = _synth_harmonic_phrase(s3 - s2, SR, 260.0, mode="violin_bright")
    # Calibrate RMS of p2_vln to be -2 dB relative to p2_voc
    rms_voc = float(np.sqrt(np.mean(p2_voc.astype(np.float64) ** 2)))
    rms_vln = float(np.sqrt(np.mean(p2_vln.astype(np.float64) ** 2)))
    p2_vln = (p2_vln * (rms_voc / max(rms_vln, 1e-8)) * (10.0 ** (-2.0 / 20.0))).astype(np.float32)
    voc_audio[s2:s3] = p2_voc
    vln_audio[s2:s3] = p2_vln
    m2 = (times >= 3.0) & (times <= 4.5)
    c2 = 1200.0 * np.log2(260.0 / TONIC_HZ)
    vocal_cents[m2] = c2
    violin_cents[m2] = c2 + 8.0

    cleaned_vln, n_suppressed, pct_removed = suppress_reverse_vocal_bleed(
        vocal_cents,
        violin_cents,
        voc_audio,
        vln_audio,
        SR,
        TONIC_HZ,
        hop_ms=HOP_MS,
    )

    assert n_suppressed >= 130
    assert pct_removed > 40.0

    ghost_mid = (times >= 0.60) & (times <= 1.90)
    unison_mid = (times >= 3.10) & (times <= 4.40)
    assert np.all(np.isnan(cleaned_vln[ghost_mid]))
    assert np.all(np.isfinite(cleaned_vln[unison_mid]))

    # End-to-end check through route_clip_instruments reports reverse bleed stats cleanly
    routed = route_clip_instruments(
        vocal_cents,
        violin_cents,
        voc_audio,
        vln_audio,
        SR,
        TONIC_HZ,
        lead_instrument="vocal",
        accompaniment_instrument="violin",
        hop_ms=HOP_MS,
    )
    assert routed.report.reverse_bleed_frames_suppressed >= 130
    assert routed.report.reverse_bleed_pct_removed > 40.0
    assert routed.report.applied is True
    assert np.all(np.isnan(routed.violin_cents[ghost_mid]))
    assert np.all(np.isfinite(routed.violin_cents[unison_mid]))
    json.dumps(routed.report.to_dict(), allow_nan=False)


def test_infer_track_roles_vocal_flute_jugalbandi() -> None:
    r_vf = infer_track_roles_from_title(
        "Abhishek Raghuram and Shashank (Carnatic Vocal and Flute) MIT, Cambridge, MA, USA"
    )
    assert r_vf.lead_instrument == "vocal"
    assert r_vf.accompaniment_instrument == "flute"
    assert r_vf.lead_label == "Vocal"
    assert r_vf.accompaniment_label == "Flute"
    assert r_vf.inferred_from == "title"

    r_vv = infer_track_roles_from_title("Carnatic Vocal and Veena Jugalbandi in Kalyani")
    assert r_vv.lead_instrument == "vocal"
    assert r_vv.accompaniment_instrument == "veena"
    assert r_vv.accompaniment_label == "Veena"

    # Routing vocal+flute uses vocal_flute_duet mode and never runs bright-violin reattribution
    n_frames = 300
    voc_c = np.full(n_frames, 300.0, dtype=np.float64)
    vln_c = np.full(n_frames, 700.0, dtype=np.float64)
    res = route_clip_instruments(
        voc_c,
        vln_c,
        None,
        None,
        SR,
        TONIC_HZ,
        lead_instrument="vocal",
        accompaniment_instrument="flute",
        hop_ms=HOP_MS,
    )
    assert res.report.mode == "vocal_flute_duet"
    assert res.report.phrases_reattributed == 0
    json.dumps(res.report.to_dict(), allow_nan=False)



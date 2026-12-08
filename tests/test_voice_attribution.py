"""Unit tests for pure phrase-level violin-bleed timbre re-attribution (SwaraScope v0.5.2)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.voice_attribution import reattribute_violin_bleed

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

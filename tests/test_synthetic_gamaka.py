"""Synthetic ground-truth verification tests for SwaraScope core/pitch and core/gamaka.

Synthesizes a dual-voice Carnatic vocal + delayed violin fixture with known
ground truth:
  - Tonic (shruti): C#3 = 138.59 Hz (1.5 kattai)
  - Kampita oscillation: 5.5 Hz FM modulation with +/-85 cent excursion (170c p2p)
  - Violin shadowing lag: +320 ms behind vocal

Asserts that ``core/pitch/`` and ``core/gamaka/`` recover:
  - Tonic within +/-3 cents
  - Kampita oscillation rate within +/-0.2 Hz
  - Kampita excursion within +/-5 cents
  - DTW shadowing lag within +/-20 ms
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from core.cache import CacheStore, compute_run_key
from core.gamaka import (
    analyze_kampita,
    compute_pitch_kinematics,
    compute_shadowing_lag,
)
from core.pitch import detect_tonic, extract_dual_voice_pitch, extract_f0
from core.pitch.extractor import _prune_micro_blips, _reject_octave_spikes
from core.separation import attenuate_tanpura_drone

SR = 44100
TRUE_TONIC_HZ = 138.59  # C#3 (1.5 kattai)
TRUE_KAMPITA_HZ = 5.5
TRUE_EXCURSION_CENTS = 85.0  # +/-85 cents (170 cents peak-to-peak)
TRUE_SHADOW_LAG_MS = 320.0


def _synthesize_harmonic_voice(
    f0_hz_curve: np.ndarray,
    amp_env: np.ndarray,
    sr: int,
    harmonic_weights: tuple[float, ...],
) -> np.ndarray:
    """Phase-continuous additive synthesis from an instantaneous f0(t) trajectory."""
    phase = 2.0 * np.pi * np.cumsum(f0_hz_curve / float(sr))
    sig = np.zeros_like(phase, dtype=np.float64)
    for k, w in enumerate(harmonic_weights, start=1):
        sig += w * np.sin(k * phase)
    sig *= amp_env
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = 0.7 * sig / peak
    return sig.astype(np.float32)


def _synthesize_tanpura_drone(duration_s: float, tonic_hz: float, sr: int) -> np.ndarray:
    """Synthesize a stationary Carnatic tanpura drone (mandra Sa, Sa, Pa + overtones)."""
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    drone = np.zeros_like(t)
    # Mandra Sa (0.5x), Sa (1x), Pa (1.5x)
    string_specs = [
        (0.5 * tonic_hz, 0.25, 4),
        (1.0 * tonic_hz, 0.60, 7),
        (1.5 * tonic_hz, 0.40, 5),
    ]
    for base_f, gain, n_harm in string_specs:
        for h in range(1, n_harm + 1):
            drone += (gain / (h ** 0.85)) * np.sin(2.0 * np.pi * (h * base_f) * t)
    peak = float(np.max(np.abs(drone)))
    return (0.25 * drone / max(peak, 1e-8)).astype(np.float32)


def _build_synthetic_duet() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic vocal, 320 ms-delayed violin, and tanpura drone waveforms."""
    duration_s = 6.2
    n_samples = int(round(duration_s * SR))
    t = np.arange(n_samples, dtype=np.float64) / float(SR)

    def _contour_cents_and_env(time_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cents = np.zeros_like(time_arr)
        env = np.zeros_like(time_arr)

        # Phrase segment A: sustained Sa (0.2s .. 1.2s)
        seg_a = (time_arr >= 0.20) & (time_arr < 1.20)
        cents[seg_a] = 0.0
        env[seg_a] = 1.0

        # Phrase segment B: 5.5 Hz kampita (+/-85 cents) around Ga (+300 cents) (1.2s .. 4.2s)
        seg_b = (time_arr >= 1.20) & (time_arr < 4.20)
        cents[seg_b] = 300.0 + TRUE_EXCURSION_CENTS * np.sin(
            2.0 * np.pi * TRUE_KAMPITA_HZ * (time_arr[seg_b] - 1.20)
        )
        env[seg_b] = 1.0

        # Phrase segment C: resolution back to sustained Sa (4.2s .. 5.2s)
        seg_c = (time_arr >= 4.20) & (time_arr < 5.20)
        cents[seg_c] = 0.0
        env[seg_c] = 1.0

        # Smooth 25 ms fade ramps at phrase onset/offset to avoid clicks
        fade_n = int(round(0.025 * SR))
        onset = int(round(0.20 * SR))
        offset = int(round(5.20 * SR))
        if 0 <= onset < n_samples - fade_n:
            env[onset : onset + fade_n] *= np.linspace(0.0, 1.0, fade_n)
        if fade_n <= offset <= n_samples:
            env[offset - fade_n : offset] *= np.linspace(1.0, 0.0, fade_n)

        return cents, env

    vocal_cents, vocal_env = _contour_cents_and_env(t)
    vocal_f0 = TRUE_TONIC_HZ * np.power(2.0, vocal_cents / 1200.0)
    vocal = _synthesize_harmonic_voice(
        vocal_f0,
        vocal_env,
        SR,
        harmonic_weights=(1.0, 0.65, 0.42, 0.28, 0.18, 0.10),
    )

    # Violin shadows vocal by exactly +320 ms (t_violin = t - 0.320)
    lag_s = TRUE_SHADOW_LAG_MS / 1000.0
    violin_cents, violin_env = _contour_cents_and_env(t - lag_s)
    violin_f0 = TRUE_TONIC_HZ * np.power(2.0, violin_cents / 1200.0)
    violin = _synthesize_harmonic_voice(
        violin_f0,
        violin_env,
        SR,
        harmonic_weights=(0.90, 0.80, 0.55, 0.38, 0.25, 0.16, 0.10),
    )

    drone = _synthesize_tanpura_drone(duration_s, TRUE_TONIC_HZ, SR)
    return vocal, violin, drone


@pytest.fixture(scope="module")
def synthetic_duet() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _build_synthetic_duet()


def test_tonic_recovery_within_3_cents(synthetic_duet: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    vocal, violin, drone = synthetic_duet
    mix = (0.55 * vocal + 0.45 * violin + 0.45 * drone).astype(np.float32)

    est_mix = detect_tonic(mix, SR)
    err_cents_mix = abs(1200.0 * math.log2(est_mix.tonic_hz / TRUE_TONIC_HZ))
    assert err_cents_mix <= 3.0, (
        f"Mix tonic error {err_cents_mix:.2f}c exceeds +/-3c "
        f"(detected {est_mix.tonic_hz:.3f} Hz vs {TRUE_TONIC_HZ:.3f} Hz)"
    )
    assert est_mix.note_name == "C#3"
    assert "1.5 kattai" in est_mix.kattai

    # Also verify drone-free tonic lock on a Sa-anchored vocal phrase
    t_sa = np.arange(int(2.5 * SR), dtype=np.float64) / float(SR)
    sa_f0 = np.full_like(t_sa, TRUE_TONIC_HZ)
    sa_env = np.ones_like(t_sa)
    sa_vocal = _synthesize_harmonic_voice(sa_f0, sa_env, SR, (1.0, 0.65, 0.42, 0.25, 0.15))
    est_no_drone = detect_tonic(sa_vocal, SR)
    err_cents_no_drone = abs(1200.0 * math.log2(est_no_drone.tonic_hz / TRUE_TONIC_HZ))
    assert err_cents_no_drone <= 3.0, (
        f"Drone-free tonic error {err_cents_no_drone:.2f}c exceeds +/-3c "
        f"(detected {est_no_drone.tonic_hz:.3f} Hz vs {TRUE_TONIC_HZ:.3f} Hz)"
    )


def test_dual_voice_pitch_kampita_and_shadowing_lag(
    synthetic_duet: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    vocal, violin, drone = synthetic_duet
    mix = (0.55 * vocal + 0.45 * violin + 0.45 * drone).astype(np.float32)

    tonic_est = detect_tonic(mix, SR)
    vocal_curve, violin_curve = extract_dual_voice_pitch(
        vocal,
        violin,
        SR,
        tonic_est.tonic_hz,
    )

    assert vocal_curve.voiced_percent > 70.0
    assert violin_curve.voiced_percent > 70.0

    # Savitzky-Golay kinematics sanity check
    kin = compute_pitch_kinematics(vocal_curve.times_s, vocal_curve.cents, vocal_curve.voiced)
    voiced_vel = kin.velocity_cents_per_s[vocal_curve.voiced]
    assert np.all(np.isfinite(voiced_vel))
    # Peak theoretical velocity of 5.5 Hz, +/-85c sine is 2*pi*5.5*85 ≈ 2937 cents/s
    p95_speed = float(np.percentile(np.abs(voiced_vel), 95.0))
    assert 2000.0 <= p95_speed <= 3800.0, f"Unexpected kampita pitch speed p95={p95_speed:.1f} c/s"

    # Kampita metrics on the kampita segment (and full vocal contour)
    kampita = analyze_kampita(vocal_curve.times_s, vocal_curve.cents, vocal_curve.voiced)
    assert kampita.is_kampita is True
    assert abs(kampita.oscillation_rate_hz - TRUE_KAMPITA_HZ) <= 0.2, (
        f"Kampita rate {kampita.oscillation_rate_hz:.3f} Hz outside {TRUE_KAMPITA_HZ} +/- 0.2 Hz"
    )
    assert abs(kampita.excursion_amplitude_cents - TRUE_EXCURSION_CENTS) <= 5.0, (
        f"Kampita +/-excursion {kampita.excursion_amplitude_cents:.2f}c outside "
        f"{TRUE_EXCURSION_CENTS} +/- 5c (p2p={kampita.peak_to_peak_cents:.2f}c)"
    )

    # DTW shadowing lag between Vocal and Violin
    shadow = compute_shadowing_lag(
        vocal_curve.times_s,
        vocal_curve.cents,
        vocal_curve.voiced,
        violin_curve.times_s,
        violin_curve.cents,
        violin_curve.voiced,
    )
    assert shadow.aligned_frames > 100
    assert abs(shadow.lag_ms - TRUE_SHADOW_LAG_MS) <= 20.0, (
        f"DTW shadowing lag {shadow.lag_ms:.1f} ms outside {TRUE_SHADOW_LAG_MS} +/- 20 ms"
    )


def test_tanpura_comb_attenuation_suppresses_stationary_drone(
    synthetic_duet: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    _, violin, drone = synthetic_duet
    combined = (0.65 * violin + 0.35 * drone).astype(np.float32)
    cleaned = attenuate_tanpura_drone(combined, SR, TRUE_TONIC_HZ)

    # During violin rest tail (5.6s .. 6.1s), stationary drone energy should drop >= 15 dB
    rest_slice = slice(int(5.6 * SR), int(6.1 * SR))
    rms_before = float(np.sqrt(np.mean(combined[rest_slice] ** 2)))
    rms_after = float(np.sqrt(np.mean(cleaned[rest_slice] ** 2)))
    attenuation_db = 20.0 * math.log10((rms_before + 1e-9) / (rms_after + 1e-9))
    assert attenuation_db >= 15.0, f"Expected >= 15 dB drone suppression, got {attenuation_db:.2f} dB"

    # During active violin kampita (2.0s .. 4.0s), dynamic FM melody amplitude remains strong
    active_slice = slice(int(2.0 * SR), int(4.0 * SR))
    active_rms = float(np.sqrt(np.mean(cleaned[active_slice] ** 2)))
    assert active_rms > 0.15, f"Violin signal over-attenuated during active phrase (RMS={active_rms:.4f})"


def test_stationary_drone_silence_gap_stays_unvoiced_after_gating() -> None:
    """Stationary tanpura + shruti-box drone during a violin rest must stay unvoiced after subtraction + gate."""
    duration_s = 6.0
    n_samples = int(round(duration_s * SR))
    t = np.arange(n_samples, dtype=np.float64) / float(SR)

    # Active FM-modulated violin phrase on [0.4s .. 2.6s], followed by pure drone rest [2.6s .. 6.0s]
    env = np.zeros_like(t)
    active = (t >= 0.4) & (t <= 2.6)
    env[active] = 1.0
    cents = 400.0 + 75.0 * np.sin(2.0 * np.pi * 5.0 * t)
    f0 = TRUE_TONIC_HZ * np.power(2.0, cents / 1200.0)
    violin = _synthesize_harmonic_voice(f0, env, SR, (0.9, 0.75, 0.5, 0.35, 0.2))

    # Rich tanpura + shruti-box drone (Sa, Pa, upper Sa + reed overtones)
    drone = _synthesize_tanpura_drone(duration_s, TRUE_TONIC_HZ, SR)
    shruti_upper = (0.12 * np.sin(2.0 * np.pi * (2.0 * TRUE_TONIC_HZ) * t)).astype(np.float32)
    drone_bed = drone + shruti_upper

    mix_stem = (0.70 * violin + 0.35 * drone_bed).astype(np.float32)
    cleaned = attenuate_tanpura_drone(mix_stem, SR, TRUE_TONIC_HZ)

    # Verify >= 15 dB drone suppression during the rest gap [3.2s .. 5.6s]
    gap_sl = slice(int(3.2 * SR), int(5.6 * SR))
    rms_pre = float(np.sqrt(np.mean(mix_stem[gap_sl] ** 2)))
    rms_post = float(np.sqrt(np.mean(cleaned[gap_sl] ** 2)))
    supp_db = 20.0 * math.log10((rms_pre + 1e-9) / (rms_post + 1e-9))
    assert supp_db >= 15.0, f"Expected >= 15 dB drone suppression in gap, got {supp_db:.2f} dB"

    curve = extract_f0(cleaned, SR, TRUE_TONIC_HZ)
    gap_mask = (curve.times_s >= 3.0) & (curve.times_s <= 5.6)
    active_mask = (curve.times_s >= 0.7) & (curve.times_s <= 2.3)

    gap_voiced_pct = 100.0 * float(np.mean(curve.voiced[gap_mask]))
    active_voiced_pct = 100.0 * float(np.mean(curve.voiced[active_mask]))
    assert gap_voiced_pct <= 2.0, f"Drone rest gap leaked {gap_voiced_pct:.1f}% spurious voiced frames"
    assert active_voiced_pct >= 90.0, f"Active violin phrase over-gated ({active_voiced_pct:.1f}% voiced)"

    # Unit check on micro-blip pruning (<= 3 frames) and 1-2 frame octave-spike rejection
    blip_mask = np.array([False, True, True, True, False, True, True, True, True, False])
    pruned = _prune_micro_blips(blip_mask, min_run_frames=4)
    assert pruned.tolist() == [False, False, False, False, False, True, True, True, True, False]

    spike_cents = np.array([300.0, 305.0, 1500.0, 302.0, 298.0, 1495.0, 1505.0, 300.0, 301.0])
    spike_voiced = np.ones_like(spike_cents, dtype=bool)
    cleaned_v = _reject_octave_spikes(spike_cents, spike_voiced)
    assert cleaned_v.tolist() == [True, True, False, True, True, False, False, True, True]


def test_multinote_phrase_700c_span_recovers_local_170c_kampita() -> None:
    """A 700c S-to-P multi-note phrase with embedded 5.5 Hz +/-85c kampita recovers 170 +/- 10c locally."""
    duration_s = 6.0
    n_samples = int(round(duration_s * SR))
    t = np.arange(n_samples, dtype=np.float64) / float(SR)

    cents_true = np.zeros_like(t)
    env = np.zeros_like(t)

    # 0.2s..1.4s: Sa (0c)
    m1 = (t >= 0.2) & (t < 1.4)
    cents_true[m1] = 0.0
    env[m1] = 1.0

    # 1.4s..1.7s: smooth glide S (0c) -> G2 (300c)
    m2 = (t >= 1.4) & (t < 1.7)
    cents_true[m2] = 300.0 * (t[m2] - 1.4) / 0.3
    env[m2] = 1.0

    # 1.7s..4.1s: embedded 5.5 Hz +/-85c kampita (170c p2p) around G2 (300c)
    m3 = (t >= 1.7) & (t < 4.1)
    cents_true[m3] = 300.0 + TRUE_EXCURSION_CENTS * np.sin(2.0 * np.pi * TRUE_KAMPITA_HZ * (t[m3] - 1.7))
    env[m3] = 1.0

    # 4.1s..4.4s: smooth glide G2 (300c) -> P (700c)
    m4 = (t >= 4.1) & (t < 4.4)
    cents_true[m4] = 300.0 + 400.0 * (t[m4] - 4.1) / 0.3
    env[m4] = 1.0

    # 4.4s..5.6s: sustained P (700c)
    m5 = (t >= 4.4) & (t < 5.6)
    cents_true[m5] = 700.0
    env[m5] = 1.0

    f0_true = TRUE_TONIC_HZ * np.power(2.0, cents_true / 1200.0)
    wav = _synthesize_harmonic_voice(f0_true, env, SR, (1.0, 0.65, 0.42, 0.25, 0.15))

    curve = extract_f0(wav, SR, TRUE_TONIC_HZ)
    metrics = analyze_kampita(curve.times_s, curve.cents, curve.voiced)

    assert metrics.is_kampita is True
    assert abs(metrics.oscillation_rate_hz - TRUE_KAMPITA_HZ) <= 0.2, (
        f"Expected {TRUE_KAMPITA_HZ} +/- 0.2 Hz, got {metrics.oscillation_rate_hz:.3f} Hz"
    )
    assert abs(metrics.kampita_excursion_cents - 170.0) <= 10.0, (
        f"Expected local kampita excursion 170 +/- 10c (not 700c span), got {metrics.kampita_excursion_cents:.2f}c"
    )
    assert metrics.phrase_span_cents >= 650.0, (
        f"Expected overall S-to-P phrase_span_cents >= 650c, got {metrics.phrase_span_cents:.1f}c"
    )


def test_content_addressed_cache_roundtrip(
    tmp_path: Path,
    synthetic_duet: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    vocal, violin, _ = synthetic_duet
    vocal_curve, violin_curve = extract_dual_voice_pitch(vocal, violin, SR, TRUE_TONIC_HZ)

    store = CacheStore(tmp_path / ".cache")
    run_key = compute_run_key({"fixture": "synthetic_duet", "tonic_hz": TRUE_TONIC_HZ})
    assert len(run_key) == 64

    stem_path = store.save_stem(run_key, "vocal", vocal, SR, audio_format="flac")
    parquet_path = store.save_pitch_curves(run_key, vocal_curve, violin_curve)
    meta_path = store.save_metadata(run_key, {"tonic_hz": TRUE_TONIC_HZ})

    assert stem_path.is_file()
    assert parquet_path.is_file()
    assert meta_path.is_file()
    assert store.has_complete_run(run_key)

    df = store.load_pitch_curves(run_key)
    assert len(df) == len(vocal_curve.times_s)
    assert {"time_s", "vocal_cents", "violin_cents", "vocal_voiced", "violin_voiced"}.issubset(df.columns)
    meta = store.load_metadata(run_key)
    assert meta["tonic_hz"] == TRUE_TONIC_HZ

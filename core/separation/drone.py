"""Tonic-locked harmonic comb attenuation for tanpura/shruti drone suppression.

Suppresses the temporally stationary tanpura drone (mandra Sa, Sa, Pa, and their
overtone series) while preserving temporally dynamic monophonic Violin/Flute
contours via a stationarity-aware spectral Wiener comb mask.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft


def _build_tonic_comb_weights(
    freqs: np.ndarray,
    tonic_hz: float,
    *,
    bandwidth_cents: float = 28.0,
    max_freq_hz: float = 6500.0,
) -> np.ndarray:
    """Construct a smooth Gaussian comb mask centered on tanpura Sa & Pa harmonics."""
    weights = np.zeros_like(freqs, dtype=np.float64)
    if tonic_hz <= 0.0:
        return weights

    # Tanpura open strings: lower Sa (0.5x), Sa (1x), Pa (1.5x), upper Sa (2x)
    # Harmonics of 0.5*Sa cover {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, ...}; we explicitly
    # target integer multiples of Sa (1, 2, 3, ...) and Pa (1.5, 3.0, 4.5, ...) plus 0.5*Sa.
    harmonic_centers: list[tuple[float, float]] = [(0.5 * tonic_hz, 0.85)]

    k = 1
    while k * tonic_hz <= max_freq_hz:
        # Higher harmonics attenuate slightly less aggressively so violin brilliance stays intact
        decay = 1.0 if k <= 8 else max(0.55, 1.0 - 0.03 * (k - 8))
        harmonic_centers.append((k * tonic_hz, decay))
        k += 1

    m = 1
    while m * 1.5 * tonic_hz <= max_freq_hz:
        f_pa = m * 1.5 * tonic_hz
        decay = 0.90 if m <= 6 else max(0.50, 0.90 - 0.04 * (m - 6))
        harmonic_centers.append((f_pa, decay))
        m += 1

    half_ratio = (2.0 ** (bandwidth_cents / 1200.0)) - 1.0
    for f_c, amp in harmonic_centers:
        if f_c <= 0.0 or f_c >= freqs[-1]:
            continue
        sigma_hz = max(4.5, f_c * half_ratio)
        gauss = amp * np.exp(-0.5 * ((freqs - f_c) / sigma_hz) ** 2)
        weights = np.maximum(weights, gauss)

    return weights


def _attenuate_channel(
    channel: np.ndarray,
    sample_rate: int,
    tonic_hz: float,
    *,
    strength: float,
    over_subtraction: float,
    min_gain: float,
    bandwidth_cents: float,
    highpass_hz: float,
) -> np.ndarray:
    x = np.asarray(channel, dtype=np.float64)
    if x.size == 0 or float(np.max(np.abs(x))) < 1e-8:
        return x.astype(np.float32)

    # Remove sub-tonic rumble / residual mridangam thump below highpass_hz
    if highpass_hz > 0.0 and x.size > 64 and highpass_hz < 0.45 * sample_rate:
        sos = butter(4, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
        x = sosfiltfilt(sos, x)

    n_fft = 8192 if sample_rate >= 32000 else 4096
    hop = n_fft // 8  # 1024 samples (~23 ms at 44.1 kHz)
    if x.size < n_fft:
        return x.astype(np.float32)

    freqs, _, zxx = stft(
        x,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    comb_w = _build_tonic_comb_weights(
        freqs,
        tonic_hz,
        bandwidth_cents=bandwidth_cents,
    )[:, None]

    # Estimate the stationary tanpura drone magnitude floor at every frequency bin
    # using the 35th percentile over time (continuous drone floor vs intermittent violin).
    drone_floor = np.percentile(mag, 35.0, axis=1, keepdims=True)

    # Stationarity-aware Wiener spectral attenuation locked strictly to the tonic comb:
    # - During violin rests, |X| ≈ drone_floor -> strong attenuation (down to min_gain)
    # - When violin plays dynamically above the drone floor -> signal passes cleanly
    eps = 1e-9
    noise_ratio = np.minimum(1.0, (over_subtraction * drone_floor) / (mag + eps))
    gain = np.maximum(min_gain, 1.0 - strength * comb_w * noise_ratio)

    y_spec = (mag * gain) * np.exp(1j * phase)
    _, y = istft(
        y_spec,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    y = y[: x.shape[0]]
    return y.astype(np.float32)


def attenuate_tanpura_drone(
    audio: np.ndarray,
    sample_rate: int,
    tonic_hz: float,
    *,
    strength: float = 0.92,
    over_subtraction: float = 1.65,
    min_gain: float = 0.04,
    bandwidth_cents: float = 28.0,
    highpass_hz: float = 65.0,
) -> np.ndarray:
    """Attenuate the stationary tanpura/shruti drone locked to ``tonic_hz``.

    Works on 1-D mono or 2-D stereo ``(n_samples, n_channels)`` float32 waveforms.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return _attenuate_channel(
            arr,
            sample_rate,
            tonic_hz,
            strength=strength,
            over_subtraction=over_subtraction,
            min_gain=min_gain,
            bandwidth_cents=bandwidth_cents,
            highpass_hz=highpass_hz,
        )

    out = np.empty_like(arr, dtype=np.float32)
    for ch in range(arr.shape[1]):
        out[:, ch] = _attenuate_channel(
            arr[:, ch],
            sample_rate,
            tonic_hz,
            strength=strength,
            over_subtraction=over_subtraction,
            min_gain=min_gain,
            bandwidth_cents=bandwidth_cents,
            highpass_hz=highpass_hz,
        )
    return out

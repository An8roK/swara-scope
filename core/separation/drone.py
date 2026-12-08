"""Stationary-floor STFT spectral subtraction & tonic-reinforced drone suppression.

Suppresses the time-invariant tanpura and shruti-box drone bed across all
frequency bins using a low temporal quantile (30th percentile) power estimate
combined with a smooth Wiener-style soft spectral mask (floor ~0.02), while
reinforcing attenuation at tonic (Sa) and fifth (Pa) harmonic bins where
temporal variance is low. Dynamic moving Violin/Flute phrases are preserved.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, istft, sosfiltfilt, stft


def _build_tonic_comb_weights(
    freqs: np.ndarray,
    tonic_hz: float,
    *,
    bandwidth_cents: float = 34.0,
    max_freq_hz: float = 7000.0,
) -> np.ndarray:
    """Construct a smooth Gaussian comb mask centered on tanpura Sa & Pa harmonics."""
    weights = np.zeros_like(freqs, dtype=np.float64)
    if tonic_hz <= 0.0:
        return weights

    # Mandra Sa (0.5x), Sa (1x, 2x, ...), and Pa (1.5x, 3x, 4.5x, ...)
    harmonic_centers: list[tuple[float, float]] = [(0.5 * tonic_hz, 0.90)]

    k = 1
    while k * tonic_hz <= max_freq_hz:
        decay = 1.0 if k <= 10 else max(0.55, 1.0 - 0.03 * (k - 10))
        harmonic_centers.append((k * tonic_hz, decay))
        k += 1

    m = 1
    while m * 1.5 * tonic_hz <= max_freq_hz:
        f_pa = m * 1.5 * tonic_hz
        decay = 0.95 if m <= 8 else max(0.50, 0.95 - 0.04 * (m - 8))
        harmonic_centers.append((f_pa, decay))
        m += 1

    half_ratio = (2.0 ** (bandwidth_cents / 1200.0)) - 1.0
    for f_c, amp in harmonic_centers:
        if f_c <= 0.0 or f_c >= freqs[-1]:
            continue
        sigma_hz = max(6.0, f_c * half_ratio)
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
    tonic_boost: float,
    spectral_floor: float,
    quantile_pct: float,
    bandwidth_cents: float,
    highpass_hz: float,
) -> np.ndarray:
    x = np.asarray(channel, dtype=np.float64)
    if x.size == 0 or float(np.max(np.abs(x))) < 1e-8:
        return x.astype(np.float32)

    # Remove sub-tonic rumble / residual mridangam low-end thump below highpass_hz
    if highpass_hz > 0.0 and x.size > 64 and highpass_hz < 0.45 * sample_rate:
        sos = butter(4, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
        x = sosfiltfilt(sos, x)

    # Use n_fft=4096, hop_length=512 at 44.1 kHz (~10.77 Hz bins, ~11.6 ms frames)
    n_fft = 4096 if sample_rate >= 32000 else 2048
    hop = n_fft // 8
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
    power = mag * mag
    phase = np.angle(zxx)

    # Estimate time-invariant broadband drone floor via 30th percentile across time.
    # For cyclically plucked tanpura strings (Sa, Pa, mandra Sa, upper Sa), pluck
    # crests fluctuate 6-8 dB above the 30th percentile trough; capture those
    # harmonic pluck peaks using the 65th percentile strictly inside the tonic/fifth
    # comb when the bin exhibits persistent drone presence.
    drone_power_broad = np.percentile(power, quantile_pct, axis=1, keepdims=True)
    drone_power_pluck = np.percentile(power, 65.0, axis=1, keepdims=True)

    # Bin stationarity score [0, 1]: high where temporal variance is low (drone beds)
    p_low = np.sqrt(drone_power_broad + 1e-18)
    p_high = np.percentile(mag, 85.0, axis=1, keepdims=True) + 1e-12
    stationarity = np.clip(p_low / p_high, 0.0, 1.0)

    # Reinforce spectral subtraction specifically on tonic Sa & fifth Pa harmonics
    # where temporal variance is low, while still subtracting full-band stationary
    # shruti-box/tanpura partials everywhere else.
    comb_w = _build_tonic_comb_weights(
        freqs,
        tonic_hz,
        bandwidth_cents=bandwidth_cents,
    )[:, None]
    drone_power = (1.0 - comb_w) * drone_power_broad + comb_w * np.maximum(
        drone_power_broad,
        drone_power_pluck * np.clip(stationarity / 0.25, 0.0, 1.0),
    )
    alpha = over_subtraction + tonic_boost * comb_w * (0.45 + 0.55 * stationarity)

    # Wiener-style soft power-domain spectral mask
    eps = 1e-15
    snr_residual = np.maximum(0.0, 1.0 - strength * (alpha * drone_power) / (power + eps))
    raw_gain = np.maximum(spectral_floor, np.sqrt(snr_residual))

    # Light time-frequency smoothing removes musical noise / metallic artifacts
    # without blurring violin note onsets (sigma_f=0.75 bins, sigma_t=1.2 frames ~14 ms)
    smooth_gain = gaussian_filter(raw_gain, sigma=(0.75, 1.2), mode="nearest")
    gain = np.clip(smooth_gain, spectral_floor, 1.0)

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
    strength: float = 1.0,
    over_subtraction: float = 2.2,
    tonic_boost: float = 2.6,
    spectral_floor: float = 0.02,
    quantile_pct: float = 30.0,
    bandwidth_cents: float = 34.0,
    highpass_hz: float = 65.0,
) -> np.ndarray:
    """Suppress stationary tanpura/shruti-box drone via STFT spectral subtraction.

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
            tonic_boost=tonic_boost,
            spectral_floor=spectral_floor,
            quantile_pct=quantile_pct,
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
            tonic_boost=tonic_boost,
            spectral_floor=spectral_floor,
            quantile_pct=quantile_pct,
            bandwidth_cents=bandwidth_cents,
            highpass_hz=highpass_hz,
        )
    return out

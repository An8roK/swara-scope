"""Kampita (microtonal pitch oscillation) metrics for SwaraScope."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, detrend, find_peaks, savgol_filter, sosfiltfilt

from core.gamaka.kinematics import voiced_segments


@dataclass(frozen=True)
class KampitaMetrics:
    """Summary metrics for microtonal kampita oscillation."""

    oscillation_rate_hz: float  # Dominant oscillation frequency (Hz)
    peak_to_peak_cents: float  # Peak-to-peak excursion (e.g. 170 cents for +/-85 cents)
    excursion_amplitude_cents: float  # Half peak-to-peak (+/- excursion in cents)
    dominant_segment_duration_s: float
    oscillation_cycles: float
    is_kampita: bool


def _detrend_oscillation(seg: np.ndarray, fs: float, highpass_hz: float = 1.2) -> np.ndarray:
    """Remove slow melodic drift while preserving kampita oscillations (2-10 Hz)."""
    linear_detrended = detrend(seg, type="linear")
    # Use a gentle 2nd-order zero-phase Butterworth high-pass when segment is long enough
    min_len_for_hpf = 25
    if linear_detrended.size >= min_len_for_hpf and highpass_hz < 0.4 * fs:
        sos = butter(2, highpass_hz, btype="highpass", fs=fs, output="sos")
        return sosfiltfilt(sos, linear_detrended)
    return linear_detrended


def _estimate_segment_rate_hz(
    osc: np.ndarray,
    fs: float,
    rate_min_hz: float,
    rate_max_hz: float,
) -> tuple[float, float]:
    """Estimate dominant oscillation frequency (Hz) and spectral power via zero-padded FFT."""
    n = osc.size
    window = np.hanning(n)
    windowed = osc * window
    n_fft = max(16384, 1 << int(np.ceil(np.log2(max(n * 8, 1024)))))

    spec = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    band = (freqs >= rate_min_hz) & (freqs <= rate_max_hz)
    if not np.any(band):
        return 0.0, 0.0

    band_indices = np.flatnonzero(band)
    local_peak = int(np.argmax(spec[band_indices]))
    peak_idx = int(band_indices[local_peak])
    peak_mag = float(spec[peak_idx])

    # Parabolic peak interpolation on log magnitude for sub-bin accuracy
    if 0 < peak_idx < spec.size - 1:
        y0, y1, y2 = spec[peak_idx - 1], spec[peak_idx], spec[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    df = fs / float(n_fft)
    rate_hz = float((peak_idx + delta) * df)
    # Normalize power by window sum so amplitude scales cleanly across segment lengths
    norm_amp = peak_mag / (0.5 * float(np.sum(window)) + 1e-12)
    return rate_hz, norm_amp


def _hann_aperture_gain(rate_hz: float, analysis_window_s: float) -> float:
    """Analytical attenuation factor of a Hann analysis window on sinusoidal FM at ``rate_hz``.

    A Hann window of duration ``T_w`` attenuates a sinusoidal frequency modulation
    at rate ``f_m`` by ``sinc(f_m * T_w) / (1 - (f_m * T_w)^2)``.
    """
    if analysis_window_s <= 0.0 or rate_hz <= 0.0:
        return 1.0
    u = float(rate_hz * analysis_window_s)
    if u < 1e-6:
        return 1.0
    if abs(u - 1.0) < 1e-6:
        return 0.5
    gain = float(np.sinc(u) / (1.0 - u * u))
    return float(np.clip(gain, 0.5, 1.0))


def _estimate_peak_to_peak_cents(
    osc: np.ndarray,
    rate_hz: float,
    fs: float,
    *,
    analysis_window_s: float = 0.064,
) -> tuple[float, int]:
    """Compute robust peak-to-peak cent excursion from alternating peaks and troughs."""
    if rate_hz <= 0.0 or osc.size < 5:
        return 0.0, 0

    # Cubic Savitzky-Golay (50 ms) suppresses frame jitter without rounding sinusoidal peaks
    if osc.size >= 5:
        smooth_osc = savgol_filter(osc, window_length=5, polyorder=3)
    else:
        smooth_osc = osc

    period_frames = fs / rate_hz
    min_dist = max(2, int(round(0.55 * period_frames)))

    # Fixed minimum prominence rejects tiny noise ripples on flat sustained notes
    # without letting large note-transition step jumps suppress genuine kampita cycles.
    min_prominence = 15.0

    peaks, _ = find_peaks(smooth_osc, distance=min_dist, prominence=min_prominence)
    troughs, _ = find_peaks(-smooth_osc, distance=min_dist, prominence=min_prominence)

    aperture_gain = _hann_aperture_gain(rate_hz, analysis_window_s)

    if peaks.size >= 1 and troughs.size >= 1:
        # Pair consecutive alternating extrema so transient boundary swings don't skew excursion
        extrema = sorted(
            [(int(i), 1, float(smooth_osc[i])) for i in peaks]
            + [(int(i), -1, float(smooth_osc[i])) for i in troughs],
            key=lambda item: item[0],
        )
        swings: list[float] = []
        for a, b in zip(extrema[:-1], extrema[1:]):
            if a[1] != b[1]:
                swings.append(abs(a[2] - b[2]))
        if swings:
            swings_arr = np.asarray(swings, dtype=np.float64)
            p2p = float(np.median(swings_arr)) / aperture_gain
            return p2p, min(peaks.size, troughs.size)

    # Fallback when fewer than 1 full peak-trough pair is resolved
    p2p = float(np.percentile(smooth_osc, 95.0) - np.percentile(smooth_osc, 5.0)) / aperture_gain
    return max(0.0, p2p), 0


def analyze_kampita(
    times_s: np.ndarray,
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    rate_min_hz: float = 2.0,
    rate_max_hz: float = 10.0,
    min_segment_s: float = 0.40,
    min_excursion_cents: float = 20.0,
    analysis_window_s: float = 1024.0 / 16000.0,
) -> KampitaMetrics:
    """Extract dominant kampita oscillation rate (Hz) and peak-to-peak cent excursion.

    Evaluates contiguous voiced segments lasting at least ``min_segment_s`` seconds
    and selects the strongest sustained oscillatory segment. ``analysis_window_s``
    compensates for the finite Hann mel-window aperture (default 64 ms for torchfcpe).
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(c)

    if t.size < 2:
        return KampitaMetrics(0.0, 0.0, 0.0, 0.0, 0.0, False)

    dt_s = float(np.median(np.diff(t)))
    fs = 1.0 / dt_s
    min_frames = max(10, int(round(min_segment_s * fs)))

    best_score = -1.0
    best_metrics = KampitaMetrics(0.0, 0.0, 0.0, 0.0, 0.0, False)

    for start, end in voiced_segments(v):
        seg_len = end - start
        if seg_len < min_frames:
            continue

        seg = c[start:end]
        osc = _detrend_oscillation(seg, fs=fs)
        rate_hz, spectral_amp = _estimate_segment_rate_hz(osc, fs, rate_min_hz, rate_max_hz)
        if rate_hz <= 0.0:
            continue

        p2p_cents, n_cycles = _estimate_peak_to_peak_cents(
            osc,
            rate_hz,
            fs,
            analysis_window_s=analysis_window_s,
        )
        duration_s = float(seg_len) * dt_s
        est_cycles = float(max(n_cycles, int(round(duration_s * rate_hz)))) if p2p_cents > 0 else 0.0

        # Rank segments by oscillatory amplitude * sqrt(duration) so sustained kampita wins
        score = spectral_amp * np.sqrt(duration_s)
        if score > best_score:
            best_score = score
            half_exc = 0.5 * p2p_cents
            is_kampita = (
                rate_min_hz <= rate_hz <= rate_max_hz
                and p2p_cents >= min_excursion_cents
                and est_cycles >= 1.5
            )
            best_metrics = KampitaMetrics(
                oscillation_rate_hz=rate_hz,
                peak_to_peak_cents=p2p_cents,
                excursion_amplitude_cents=half_exc,
                dominant_segment_duration_s=duration_s,
                oscillation_cycles=est_cycles,
                is_kampita=is_kampita,
            )

    return best_metrics

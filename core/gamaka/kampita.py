"""Kampita (local microtonal oscillation) vs. melodic phrase-span metrics for SwaraScope.

Clearly separates two distinct Carnatic measurements:
  1. ``kampita_excursion_cents``: true local crest-to-trough oscillation width
     within continuous voiced segments (broken at NaN or jumps > 250 cents),
     high-pass detrended above 1.5 Hz and Hann-aperture compensated.
  2. ``phrase_span_cents``: overall melodic range across the analyzed window
     (5th–95th percentile span across all voiced frames).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, detrend, find_peaks, savgol_filter, sosfiltfilt


@dataclass(frozen=True)
class KampitaMetrics:
    """Summary metrics for local microtonal kampita oscillation & overall phrase span."""

    oscillation_rate_hz: float  # Dominant local oscillation frequency (Hz)
    kampita_excursion_cents: float  # True local peak-to-peak kampita swing (e.g. 170c for +/-85c)
    peak_to_peak_cents: float  # Alias of kampita_excursion_cents for backwards compatibility
    excursion_amplitude_cents: float  # Half kampita_excursion_cents (+/- excursion in cents)
    phrase_span_cents: float  # Overall melodic range across the window (5th-95th percentile)
    dominant_segment_duration_s: float
    oscillation_cycles: float
    is_kampita: bool


def continuous_voiced_segments(
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    max_jump_cents: float = 250.0,
) -> list[tuple[int, int]]:
    """Return ``[(start, end), ...]`` voiced segments broken at NaN or jumps ``> max_jump_cents``."""
    c = np.asarray(cents, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(c)
    n = v.size
    if n == 0:
        return []

    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    for i in range(n):
        if not v[i]:
            if seg_start is not None:
                segments.append((seg_start, i))
                seg_start = None
            continue

        if seg_start is None:
            seg_start = i
        elif abs(c[i] - c[i - 1]) > max_jump_cents:
            segments.append((seg_start, i))
            seg_start = i

    if seg_start is not None:
        segments.append((seg_start, n))
    return segments


def _detrend_oscillation(seg: np.ndarray, fs: float, highpass_hz: float = 1.5) -> np.ndarray:
    """Remove slow melodic contour (< 1.5 Hz) while preserving local kampita (2–10 Hz)."""
    linear_detrended = detrend(seg, type="linear")
    min_len_for_hpf = 30
    if linear_detrended.size >= min_len_for_hpf and highpass_hz < 0.4 * fs:
        sos = butter(3, highpass_hz, btype="highpass", fs=fs, output="sos")
        return sosfiltfilt(sos, linear_detrended)
    return linear_detrended


def _estimate_segment_rate_hz(
    osc: np.ndarray,
    fs: float,
    rate_min_hz: float,
    rate_max_hz: float,
) -> tuple[float, float, float]:
    """Estimate dominant oscillation frequency (Hz), normalized amplitude, and spectral purity."""
    n = osc.size
    window = np.hanning(n)
    windowed = osc * window
    n_fft = max(16384, 1 << int(np.ceil(np.log2(max(n * 8, 1024)))))

    spec = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    band = (freqs >= rate_min_hz) & (freqs <= rate_max_hz)
    if not np.any(band):
        return 0.0, 0.0, 0.0

    band_indices = np.flatnonzero(band)
    band_spec = spec[band_indices]
    local_peak = int(np.argmax(band_spec))
    peak_idx = int(band_indices[local_peak])
    peak_mag = float(spec[peak_idx])

    if 0 < peak_idx < spec.size - 1:
        y0, y1, y2 = spec[peak_idx - 1], spec[peak_idx], spec[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    df = fs / float(n_fft)
    rate_hz = float((peak_idx + delta) * df)
    norm_amp = peak_mag / (0.5 * float(np.sum(window)) + 1e-12)

    # Spectral purity: fraction of oscillatory band power concentrated within +/-0.75 Hz of peak
    near_peak = np.abs(freqs - rate_hz) <= 0.75
    band_energy = float(np.sum(spec[band] ** 2)) + 1e-12
    peak_energy = float(np.sum(spec[band & near_peak] ** 2))
    purity = float(np.clip(peak_energy / band_energy, 0.0, 1.0))

    return rate_hz, norm_amp, purity


def _hann_aperture_gain(rate_hz: float, analysis_window_s: float) -> float:
    """Analytical attenuation factor of a Hann analysis window on sinusoidal FM at ``rate_hz``."""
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
    max_single_swing_cents: float = 500.0,
) -> tuple[float, int]:
    """Compute robust local crest-to-trough cent excursion from alternating extrema."""
    if rate_hz <= 0.0 or osc.size < 5:
        return 0.0, 0

    smooth_osc = savgol_filter(osc, window_length=5, polyorder=3) if osc.size >= 5 else osc

    period_frames = fs / rate_hz
    min_dist = max(2, int(round(0.55 * period_frames)))
    min_prominence = 15.0

    peaks, _ = find_peaks(smooth_osc, distance=min_dist, prominence=min_prominence)
    troughs, _ = find_peaks(-smooth_osc, distance=min_dist, prominence=min_prominence)
    aperture_gain = _hann_aperture_gain(rate_hz, analysis_window_s)

    if peaks.size >= 1 and troughs.size >= 1:
        extrema = sorted(
            [(int(i), 1, float(smooth_osc[i])) for i in peaks]
            + [(int(i), -1, float(smooth_osc[i])) for i in troughs],
            key=lambda item: item[0],
        )
        swings: list[float] = []
        for a, b in zip(extrema[:-1], extrema[1:]):
            if a[1] != b[1]:
                swing = abs(a[2] - b[2])
                # Reject isolated step/jaru transition transients exceeding plausible local kampita
                if swing <= max_single_swing_cents:
                    swings.append(swing)
        if swings:
            swings_arr = np.asarray(swings, dtype=np.float64)
            p2p = float(np.median(swings_arr)) / aperture_gain
            return p2p, min(peaks.size, troughs.size)

    p2p = float(np.percentile(smooth_osc, 95.0) - np.percentile(smooth_osc, 5.0)) / aperture_gain
    return float(np.clip(p2p, 0.0, max_single_swing_cents)), 0


def _iter_candidate_windows(
    seg: np.ndarray,
    fs: float,
    min_frames: int,
) -> list[np.ndarray]:
    """Yield candidate sub-windows so embedded kampita inside a multi-note phrase is isolated."""
    seg_len = seg.size
    if seg_len < min_frames:
        return []
    win_frames = int(round(1.6 * fs))
    hop_frames = max(10, int(round(0.35 * fs)))
    if seg_len <= int(round(2.1 * fs)):
        return [seg]

    windows: list[np.ndarray] = []
    start = 0
    while start + win_frames <= seg_len:
        windows.append(seg[start : start + win_frames])
        start += hop_frames
    if start < seg_len and (seg_len - start) >= min_frames:
        windows.append(seg[-win_frames:])
    return windows


def analyze_kampita(
    times_s: np.ndarray,
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    rate_min_hz: float = 2.0,
    rate_max_hz: float = 10.0,
    min_segment_s: float = 0.40,
    min_excursion_cents: float = 20.0,
    max_jump_cents: float = 250.0,
    analysis_window_s: float = 1024.0 / 16000.0,
) -> KampitaMetrics:
    """Extract true local kampita oscillation metrics alongside overall melodic phrase span.

    Splits voiced contours at both ``NaN`` and jumps ``> max_jump_cents`` (default 250c),
    high-pass detrends slow melodic motion above 1.5 Hz, and isolates the most coherent
    oscillatory window so embedded kampita width is never confused with overall phrase range.
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(c)

    valid_cents = c[v]
    phrase_span_cents = (
        float(np.percentile(valid_cents, 95.0) - np.percentile(valid_cents, 5.0))
        if valid_cents.size >= 2
        else 0.0
    )

    empty = KampitaMetrics(
        oscillation_rate_hz=0.0,
        kampita_excursion_cents=0.0,
        peak_to_peak_cents=0.0,
        excursion_amplitude_cents=0.0,
        phrase_span_cents=phrase_span_cents,
        dominant_segment_duration_s=0.0,
        oscillation_cycles=0.0,
        is_kampita=False,
    )
    if t.size < 2 or valid_cents.size < 5:
        return empty

    dt_s = float(np.median(np.diff(t)))
    fs = 1.0 / dt_s
    min_frames = max(10, int(round(min_segment_s * fs)))

    best_score = -1.0
    best_metrics = empty

    for start, end in continuous_voiced_segments(c, v, max_jump_cents=max_jump_cents):
        seg = c[start:end]
        if seg.size < min_frames:
            continue

        # Evaluate localized sliding sub-windows on long multi-note segments so
        # slow glides and note transitions do not distort local kampita swings.
        for sub_seg in _iter_candidate_windows(seg, fs, min_frames):
            osc = _detrend_oscillation(sub_seg, fs=fs, highpass_hz=1.5)
            rate_hz, spectral_amp, purity = _estimate_segment_rate_hz(osc, fs, rate_min_hz, rate_max_hz)
            if rate_hz <= 0.0:
                continue

            p2p_cents, n_cycles = _estimate_peak_to_peak_cents(
                osc,
                rate_hz,
                fs,
                analysis_window_s=analysis_window_s,
            )
            duration_s = float(sub_seg.size) * dt_s
            est_cycles = float(max(n_cycles, int(round(duration_s * rate_hz)))) if p2p_cents > 0 else 0.0

            # Favor spectrally pure, sustained local kampita cycles over broadband glides
            score = spectral_amp * (0.25 + 0.75 * purity) * np.sqrt(duration_s)
            if score > best_score:
                best_score = score
                half_exc = 0.5 * p2p_cents
                is_kampita = (
                    rate_min_hz <= rate_hz <= rate_max_hz
                    and p2p_cents >= min_excursion_cents
                    and est_cycles >= 1.5
                    and purity >= 0.20
                )
                best_metrics = KampitaMetrics(
                    oscillation_rate_hz=rate_hz,
                    kampita_excursion_cents=p2p_cents,
                    peak_to_peak_cents=p2p_cents,
                    excursion_amplitude_cents=half_exc,
                    phrase_span_cents=phrase_span_cents,
                    dominant_segment_duration_s=duration_s,
                    oscillation_cycles=est_cycles,
                    is_kampita=is_kampita,
                )

    return best_metrics

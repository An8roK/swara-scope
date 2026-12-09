"""Automatic Carnatic tonic (shruti) lock and kattai mapping for SwaraScope.

Detects the fundamental tonic frequency via stationary harmonic salience +
tanpura drone peak scoring (supporting both Sa and Pa drone strings), with
optional manual Hz or Carnatic kattai override.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft

# Standard Carnatic kattai (shruthi / pitch) mapping anchored on A4 = 440 Hz.
# Reference octave is octave 3 (C3 = 130.81 Hz .. B3 = 246.94 Hz), covering
# standard male and female concert shrutis.
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_PITCH_CLASS_TO_KATTAI = {
    0: "1 kattai (C)",
    1: "1.5 kattai (C#)",
    2: "2 kattai (D)",
    3: "2.5 kattai (D#)",
    4: "3 kattai (E)",
    5: "4 kattai (F)",
    6: "4.5 kattai (F#)",
    7: "5 kattai (G)",
    8: "5.5 kattai (G#)",
    9: "6 kattai (A)",
    10: "6.5 kattai (A#)",
    11: "7 kattai (B)",
}

_KATTAI_LABEL_TO_SEMITONE = {
    "1": 0,
    "1.5": 1,
    "2": 2,
    "2.5": 3,
    "3": 4,
    "4": 5,
    "4.5": 6,
    "5": 7,
    "5.5": 8,
    "6": 9,
    "6.5": 10,
    "7": 11,
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}


@dataclass(frozen=True)
class TonicEstimate:
    """Detected or overridden tonic (shruti) metadata."""

    tonic_hz: float
    confidence: float
    note_name: str
    kattai: str
    cent_offset_from_12tet: float
    method: str


def hz_to_note_and_kattai(freq_hz: float, a4_hz: float = 440.0) -> tuple[str, str, float]:
    """Map a frequency in Hz to its closest 12-TET note name, Carnatic kattai, and cent offset."""
    if freq_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_hz}")
    midi_float = 69.0 + 12.0 * math.log2(freq_hz / a4_hz)
    midi_nearest = int(round(midi_float))
    cent_offset = (midi_float - midi_nearest) * 100.0
    pitch_class = midi_nearest % 12
    octave = (midi_nearest // 12) - 1
    note_name = f"{_NOTE_NAMES[pitch_class]}{octave}"
    kattai = _PITCH_CLASS_TO_KATTAI[pitch_class]
    return note_name, kattai, float(cent_offset)


def kattai_to_hz(kattai_spec: str, default_octave: int = 3, a4_hz: float = 440.0) -> float:
    """Convert a Carnatic kattai or Western note string (e.g. '1.5', '1.5 kattai', 'C#3') to Hz."""
    raw = kattai_spec.strip().lower()
    raw = re.sub(r"\bkattai\b", "", raw).strip()
    if not raw:
        raise ValueError(f"Empty kattai specification: {kattai_spec!r}")

    # Match explicit note+octave such as "c#3" or "eb4"
    m = re.fullmatch(r"([a-g][#b]?)(-?\d+)", raw)
    if m:
        note_key, octave = m.group(1), int(m.group(2))
        semitone = _KATTAI_LABEL_TO_SEMITONE[note_key]
    elif raw in _KATTAI_LABEL_TO_SEMITONE:
        semitone = _KATTAI_LABEL_TO_SEMITONE[raw]
        octave = default_octave
    else:
        raise ValueError(
            f"Unrecognized kattai or note specification: {kattai_spec!r}. "
            "Use e.g. '1.5', '1.5 kattai', 'C#3', or pass --tonic-hz."
        )

    midi = (octave + 1) * 12 + semitone
    return float(a4_hz * (2.0 ** ((midi - 69) / 12.0)))


def _compute_stationary_spectrum(
    mono_16k: np.ndarray,
    sr: int = 16000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute high-resolution stationary (drone-focused) and mean magnitude spectra."""
    win_len = min(16384, max(2048, len(mono_16k)))
    n_fft = 65536  # 0.244 Hz bin spacing at 16 kHz (~3 cents at 138 Hz)
    hop = max(512, win_len // 4)

    freqs, _, zxx = stft(
        mono_16k,
        fs=sr,
        window="hann",
        nperseg=win_len,
        noverlap=win_len - hop,
        nfft=n_fft,
        boundary=None,
        padded=True,
    )
    mag = np.abs(zxx).astype(np.float64)
    if mag.shape[1] == 0:
        raise ValueError("Audio clip is too short to compute STFT for tonic detection.")

    # 35th percentile across time emphasizes the continuous tanpura/shruti drone
    # while rejecting melodic movement and percussion transients.
    p_stationary = np.percentile(mag, 35.0, axis=1)
    p_mean = np.mean(mag, axis=1)

    # Subtract local spectral floor (~35 Hz median window) to isolate tonal peaks
    bin_hz = freqs[1] - freqs[0]
    med_bins = max(11, int(round(35.0 / bin_hz)) | 1)
    s_stat = np.maximum(0.0, p_stationary - median_filter(p_stationary, size=med_bins))
    s_mean = np.maximum(0.0, p_mean - median_filter(p_mean, size=med_bins))
    return freqs, s_stat, s_mean


def detect_tonic(
    audio: np.ndarray,
    sample_rate: int,
    *,
    f_min: float = 95.0,
    f_max: float = 265.0,
    manual_tonic_hz: float | None = None,
    manual_kattai: str | None = None,
    grid_step_cents: float = 1.0,
) -> TonicEstimate:
    """Detect the Carnatic tonic (shruti) frequency via stationary harmonic salience.

    Args:
        audio: 1-D mono or 2-D multi-channel waveform.
        sample_rate: Sampling rate in Hz.
        f_min: Minimum candidate tonic frequency in Hz (default 95 Hz).
        f_max: Maximum candidate tonic frequency in Hz (default 265 Hz).
        manual_tonic_hz: Optional explicit tonic frequency override in Hz.
        manual_kattai: Optional Carnatic kattai or note name override (e.g. ``"1.5"``, ``"C#3"``).
        grid_step_cents: Resolution of candidate log-frequency search grid in cents.

    Returns:
        :class:`TonicEstimate` containing detected Hz, confidence, closest note & kattai.
    """
    if manual_tonic_hz is not None:
        if manual_tonic_hz <= 0:
            raise ValueError(f"manual_tonic_hz must be positive, got {manual_tonic_hz}")
        note_name, kattai, offset = hz_to_note_and_kattai(manual_tonic_hz)
        return TonicEstimate(
            tonic_hz=float(manual_tonic_hz),
            confidence=1.0,
            note_name=note_name,
            kattai=kattai,
            cent_offset_from_12tet=offset,
            method="manual_hz",
        )

    if manual_kattai is not None:
        hz = kattai_to_hz(manual_kattai)
        note_name, kattai, offset = hz_to_note_and_kattai(hz)
        return TonicEstimate(
            tonic_hz=hz,
            confidence=1.0,
            note_name=note_name,
            kattai=kattai,
            cent_offset_from_12tet=offset,
            method="manual_kattai",
        )

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-8:
        raise ValueError("Cannot detect tonic from silent or empty audio.")

    target_sr = 16000
    if sample_rate != target_sr:
        from core.ingest.loader import resample_audio

        mono_16k = resample_audio(mono, sample_rate, target_sr)
    else:
        mono_16k = mono
    mono_16k = mono_16k - np.mean(mono_16k)

    freqs, s_stat, s_mean = _compute_stationary_spectrum(mono_16k, sr=target_sr)

    # Blend stationary drone spectrum with mean spectrum.
    # Stationary spectrum gets dominant weight when a drone or steady pitch exists.
    stat_peak = float(np.max(s_stat)) + 1e-12
    mean_peak = float(np.max(s_mean)) + 1e-12
    drone_ratio = min(1.0, stat_peak / mean_peak)
    w_stat = 0.85 if drone_ratio > 0.15 else 0.45
    spec = w_stat * (s_stat / stat_peak) + (1.0 - w_stat) * (s_mean / mean_peak)

    # Compress dynamic range slightly so a single loud overtone cannot drown out
    # consistent multi-harmonic tonic structure.
    spec = np.log1p(25.0 * spec)

    # Candidate log-frequency grid (1-cent steps)
    span_cents = 1200.0 * math.log2(f_max / f_min)
    n_grid = int(round(span_cents / grid_step_cents)) + 1
    grid_cents = np.linspace(0.0, span_cents, n_grid)
    candidates_hz = f_min * (2.0 ** (grid_cents / 1200.0))

    # Harmonic salience: sum Sa harmonics (k=1..6) + tanpura Pa fifth (1.5, 3.0, 4.5)
    # + mild mandra-Sa sub-octave support (0.5).
    sa_harmonics = [(1, 1.00), (2, 0.88), (3, 0.75), (4, 0.62), (5, 0.50), (6, 0.40)]
    pa_harmonics = [(1.5, 0.42), (3.0, 0.30), (4.5, 0.18)]

    def _sample_peak(target_freqs: np.ndarray) -> np.ndarray:
        """Sample local max within +/- 0.8 Hz to tolerate minor tuning drift."""
        base = np.interp(target_freqs, freqs, spec, left=0.0, right=0.0)
        lo = np.interp(target_freqs - 0.5, freqs, spec, left=0.0, right=0.0)
        hi = np.interp(target_freqs + 0.5, freqs, spec, left=0.0, right=0.0)
        return np.maximum(base, 0.85 * np.maximum(lo, hi))

    salience = np.zeros_like(candidates_hz)
    odd_support = np.zeros_like(candidates_hz)
    even_support = np.zeros_like(candidates_hz)

    for k, weight in sa_harmonics:
        val = _sample_peak(k * candidates_hz)
        salience += weight * val
        if k % 2 == 1:
            odd_support += val
        else:
            even_support += val

    for mult, weight in pa_harmonics:
        salience += weight * _sample_peak(mult * candidates_hz)

    # Mild mandra-Sa bonus (only when candidate itself has real odd-harmonic presence)
    sub_oct = _sample_peak(0.5 * candidates_hz)
    salience += 0.15 * np.minimum(sub_oct, odd_support)

    # Sub-octave ghost suppression: a false sub-octave candidate (f_true / 2) has
    # strong even harmonics (2f, 4f, 6f = f_true, 2*f_true, 3*f_true) but weak odd
    # harmonics (f, 3f, 5f). Penalize candidates with weak odd-to-even ratio.
    odd_ratio = odd_support / (even_support + 1e-6)
    octave_guard = np.clip(odd_ratio / 0.45, 0.25, 1.0)
    salience *= octave_guard

    best_idx = int(np.argmax(salience))

    # Parabolic interpolation around best_idx on the 1-cent grid
    if 0 < best_idx < len(salience) - 1:
        y0, y1, y2 = salience[best_idx - 1], salience[best_idx], salience[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    best_cent = float(grid_cents[best_idx]) + delta * grid_step_cents
    tonic_hz = float(f_min * (2.0 ** (best_cent / 1200.0)))

    # Confidence: prominence of peak relative to median + 90th percentile background
    peak_val = float(salience[best_idx])
    med_val = float(np.median(salience))
    p90_val = float(np.percentile(salience, 90.0))
    confidence = float(np.clip((peak_val - p90_val) / (peak_val - med_val + 1e-9), 0.0, 1.0))

    note_name, kattai, offset = hz_to_note_and_kattai(tonic_hz)
    return TonicEstimate(
        tonic_hz=tonic_hz,
        confidence=confidence,
        note_name=note_name,
        kattai=kattai,
        cent_offset_from_12tet=offset,
        method="harmonic_salience_drone_lock",
    )

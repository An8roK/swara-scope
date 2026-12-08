"""Savitzky-Golay pitch kinematics (smoothed contour, velocity, acceleration) for SwaraScope."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class PitchKinematics:
    """Smoothed pitch contour and first/second time derivatives."""

    times_s: np.ndarray  # float64, shape (T,)
    cents_smooth: np.ndarray  # float64, shape (T,), NaN when unvoiced
    velocity_cents_per_s: np.ndarray  # float64, shape (T,), dc/dt in cents/s
    acceleration_cents_per_s2: np.ndarray  # float64, shape (T,), d2c/dt2 in cents/s^2
    dt_s: float


def voiced_segments(voiced: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[(start_idx, end_idx_exclusive), ...]`` for contiguous voiced runs."""
    mask = np.asarray(voiced, dtype=bool)
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def compute_pitch_kinematics(
    times_s: np.ndarray,
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    window_length: int = 7,
    polyorder: int = 3,
) -> PitchKinematics:
    """Compute Savitzky-Golay smoothed cents, velocity ``dc/dt``, and acceleration ``d2c/dt2``.

    Filtering is performed strictly per contiguous voiced segment so unvoiced
    ``NaN`` regions never bleed into neighboring voiced contours.
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(c)

    if t.shape != c.shape or t.shape != v.shape:
        raise ValueError("times_s, cents, and voiced must have identical shapes.")

    if t.size >= 2:
        dt_s = float(np.median(np.diff(t)))
    else:
        dt_s = 0.01

    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}")
    if polyorder >= window_length:
        raise ValueError(f"polyorder ({polyorder}) must be < window_length ({window_length})")

    smooth = np.full_like(c, np.nan, dtype=np.float64)
    vel = np.full_like(c, np.nan, dtype=np.float64)
    acc = np.full_like(c, np.nan, dtype=np.float64)

    for start, end in voiced_segments(v):
        seg = c[start:end]
        seg_len = seg.size
        if seg_len >= window_length:
            smooth[start:end] = savgol_filter(seg, window_length, polyorder, deriv=0, delta=dt_s)
            vel[start:end] = savgol_filter(seg, window_length, polyorder, deriv=1, delta=dt_s)
            acc[start:end] = savgol_filter(seg, window_length, polyorder, deriv=2, delta=dt_s)
        elif seg_len >= 3:
            # Adapt to largest valid odd window for short segments
            w = seg_len if seg_len % 2 == 1 else seg_len - 1
            p = min(polyorder, w - 1)
            smooth[start:end] = savgol_filter(seg, w, p, deriv=0, delta=dt_s)
            vel[start:end] = savgol_filter(seg, w, p, deriv=1, delta=dt_s)
            if p >= 2:
                acc[start:end] = savgol_filter(seg, w, p, deriv=2, delta=dt_s)
            else:
                acc[start:end] = np.gradient(vel[start:end], dt_s)
        elif seg_len == 2:
            smooth[start:end] = seg
            vel[start:end] = np.gradient(seg, dt_s)
            acc[start:end] = 0.0
        else:
            smooth[start:end] = seg
            vel[start:end] = 0.0
            acc[start:end] = 0.0

    return PitchKinematics(
        times_s=t,
        cents_smooth=smooth,
        velocity_cents_per_s=vel,
        acceleration_cents_per_s2=acc,
        dt_s=dt_s,
    )

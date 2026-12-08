"""Active Practice Attempt Evaluation Engine for SwaraScope v0.5.0.

Pure headless DSP/DP module (stdlib + numpy only) evaluating a user's live
microtonal practice attempt against a master reference contour:
1. Leading/trailing silence trimming, duration/voicing validation, <= 60 ms
   internal gap bridging, and common 20 ms hop resampling.
2. Octave-invariant Sakoe-Chiba banded full-sequence DTW around the scaled
   diagonal ``j = i * N / M``.
3. Honest physical telemetry (DTW MAE, signed sharp/flat median bias, octave
   offset, duration ratio, master vs. user gamaka excursion span, voiced
   coverage %).
4. 100-point DTW-aligned overlay arrays and worst 15% trouble-spot window.

Zero UI/FastAPI imports and zero NaN/Inf values in serialized JSON.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_UNVOICED_PENALTY_CENTS = 180.0
ALIGNED_GRID_POINTS = 100
WORST_WINDOW_POINTS = 15


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _finite_list(values: tuple[float | None, ...], decimals: int = 2) -> list[float | None]:
    return [None if v is None else _safe_float(v, decimals) for v in values]


@dataclass(frozen=True)
class PracticeEvalResult:
    """Physical scorecard and aligned overlay for a user practice attempt."""

    dtw_mae_cents: float
    median_bias_cents: float | None
    octave_offset: int
    duration_ratio: float
    ref_dur_sec: float
    user_active_dur_sec: float
    ref_span_cents: float | None
    user_span_cents: float | None
    voiced_coverage_pct: float
    worst_window_pct: tuple[int, int] | None
    aligned_ref_cents: tuple[float | None, ...]
    aligned_user_cents: tuple[float | None, ...]
    aligned_abs_err_cents: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtw_mae_cents": _safe_float(self.dtw_mae_cents, 2),
            "median_bias_cents": _safe_float(self.median_bias_cents, 2),
            "octave_offset": int(self.octave_offset),
            "duration_ratio": _safe_float(self.duration_ratio, 3),
            "ref_dur_sec": _safe_float(self.ref_dur_sec, 3),
            "user_active_dur_sec": _safe_float(self.user_active_dur_sec, 3),
            "ref_span_cents": _safe_float(self.ref_span_cents, 2),
            "user_span_cents": _safe_float(self.user_span_cents, 2),
            "voiced_coverage_pct": _safe_float(self.voiced_coverage_pct, 2) or 0.0,
            "worst_window_pct": (
                None
                if self.worst_window_pct is None
                else [int(self.worst_window_pct[0]), int(self.worst_window_pct[1])]
            ),
            "aligned_ref_cents": _finite_list(self.aligned_ref_cents, 2),
            "aligned_user_cents": _finite_list(self.aligned_user_cents, 2),
            "aligned_abs_err_cents": _finite_list(self.aligned_abs_err_cents, 2),
        }


def _interpolate_short_gaps(cents: np.ndarray, *, max_gap_frames: int) -> np.ndarray:
    """Linearly bridge strictly internal unvoiced NaN runs <= ``max_gap_frames``."""
    out = np.asarray(cents, dtype=np.float64).copy()
    n = out.size
    if n < 3 or max_gap_frames <= 0:
        return out

    unvoiced = ~np.isfinite(out)
    if not np.any(unvoiced):
        return out

    padded = np.concatenate(([False], unvoiced, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    for s, e in zip(starts, ends):
        gap_len = int(e - s)
        if s > 0 and e < n and gap_len <= max_gap_frames:
            v_left = float(out[s - 1])
            v_right = float(out[e])
            out[s:e] = np.linspace(v_left, v_right, gap_len + 2, dtype=np.float64)[1:-1]
    return out


def _resample_preserve_nans(arr: np.ndarray, n_out: int) -> np.ndarray:
    """Resample a 1D contour to ``n_out`` points while preserving NaN gaps."""
    src = np.asarray(arr, dtype=np.float64).reshape(-1)
    n_in = src.size
    if n_out <= 0:
        return np.empty(0, dtype=np.float64)
    if n_in == 0:
        return np.full(n_out, np.nan, dtype=np.float64)
    if n_in == 1:
        return np.full(n_out, src[0], dtype=np.float64)
    if n_in == n_out:
        return src.copy()

    pos = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    frac = pos - lo

    v_lo = src[lo]
    v_hi = src[hi]
    ok_lo = np.isfinite(v_lo)
    ok_hi = np.isfinite(v_hi)

    out = np.full(n_out, np.nan, dtype=np.float64)
    both = ok_lo & ok_hi
    out[both] = v_lo[both] * (1.0 - frac[both]) + v_hi[both] * frac[both]
    only_lo = ok_lo & ~ok_hi & (frac < 0.5)
    only_hi = ~ok_lo & ok_hi & (frac >= 0.5)
    out[only_lo] = v_lo[only_lo]
    out[only_hi] = v_hi[only_hi]
    return out


def _resample_to_hop(cents: np.ndarray, *, src_hop_ms: float, target_hop_ms: float = 20.0) -> np.ndarray:
    """Resample ``cents`` from ``src_hop_ms`` to ``target_hop_ms``."""
    arr = np.asarray(cents, dtype=np.float64).reshape(-1)
    if arr.size == 0 or abs(src_hop_ms - target_hop_ms) < 1e-6:
        return arr.copy()
    n_out = max(2, int(round(arr.size * (src_hop_ms / target_hop_ms))))
    return _resample_preserve_nans(arr, n_out)


def _compute_span_p95_p05(cents: np.ndarray) -> float | None:
    valid = cents[np.isfinite(cents)]
    if valid.size < 4:
        return None
    p95, p05 = np.percentile(valid, [95.0, 5.0])
    return float(p95 - p05)


def _banded_full_dtw(
    ref: np.ndarray,
    user_shifted: np.ndarray,
    *,
    band_width: int,
    unvoiced_penalty: float = DEFAULT_UNVOICED_PENALTY_CENTS,
) -> tuple[float, list[tuple[int, int]]]:
    """Full-sequence Sakoe-Chiba banded DTW around scaled diagonal ``j = i * N / M``.

    Returns ``(dtw_mae_cents, warping_path)`` with ``warping_path`` ordered from
    ``(0, 0)`` to ``(M-1, N-1)``.
    """
    m = int(ref.size)
    n = int(user_shifted.size)
    if m == 0 or n == 0:
        raise ValueError("DTW sequences must be non-empty.")

    w = max(int(band_width), 2)
    inf = 1e18

    ref_ok = np.isfinite(ref)
    usr_ok = np.isfinite(user_shifted)
    ref_list = ref.tolist()
    usr_list = user_shifted.tolist()
    ref_ok_list = ref_ok.tolist()
    usr_ok_list = usr_ok.tolist()

    dp = np.full((m, n), inf, dtype=np.float64)
    steps = np.zeros((m, n), dtype=np.int32)
    bt = np.full((m, n), -1, dtype=np.int8)  # 0: diag, 1: up (i-1,j), 2: left (i,j-1)

    scale = float(n - 1) / float(max(1, m - 1)) if m > 1 else 0.0
    pen = float(unvoiced_penalty)

    for i in range(m):
        j_center = int(round(i * scale))
        j_lo = max(0, j_center - w)
        j_hi = min(n - 1, j_center + w)

        ri = ref_list[i]
        ri_ok = ref_ok_list[i]
        row_dp = dp[i]
        row_steps = steps[i]
        row_bt = bt[i]
        prev_dp = dp[i - 1] if i > 0 else None
        prev_steps = steps[i - 1] if i > 0 else None

        for j in range(j_lo, j_hi + 1):
            uj_ok = usr_ok_list[j]
            if ri_ok and uj_ok:
                cost = abs(ri - usr_list[j])
            elif ri_ok or uj_ok:
                cost = pen
            else:
                cost = 0.0

            if i == 0 and j == 0:
                row_dp[0] = cost
                row_steps[0] = 1
                row_bt[0] = -1
                continue

            best_prev = inf
            best_len = 0
            best_dir = -1

            if i > 0 and j > 0:
                d_diag = prev_dp[j - 1]
                if d_diag < best_prev:
                    best_prev = d_diag
                    best_len = int(prev_steps[j - 1])
                    best_dir = 0

            if i > 0:
                d_up = prev_dp[j]
                if d_up < best_prev:
                    best_prev = d_up
                    best_len = int(prev_steps[j])
                    best_dir = 1

            if j > 0:
                d_left = row_dp[j - 1]
                if d_left < best_prev:
                    best_prev = d_left
                    best_len = int(row_steps[j - 1])
                    best_dir = 2

            if best_prev < inf:
                row_dp[j] = cost + best_prev
                row_steps[j] = best_len + 1
                row_bt[j] = best_dir

    total_cost = float(dp[m - 1, n - 1])
    path_len = int(steps[m - 1, n - 1])
    if path_len <= 0 or total_cost >= inf * 0.5 or not math.isfinite(total_cost):
        raise ValueError("Banded DTW could not find a valid warping path.")

    # Backtrack from (m-1, n-1) to (0, 0)
    path: list[tuple[int, int]] = []
    ci, cj = m - 1, n - 1
    while ci >= 0 and cj >= 0:
        path.append((ci, cj))
        move = int(bt[ci, cj])
        if move == 0:
            ci -= 1
            cj -= 1
        elif move == 1:
            ci -= 1
        elif move == 2:
            cj -= 1
        else:
            break
    path.reverse()
    return total_cost / float(path_len), path


def _find_worst_window_pct(
    aligned_abs_err: np.ndarray,
    *,
    win_len: int = WORST_WINDOW_POINTS,
    min_finite: int = 4,
) -> tuple[int, int] | None:
    """Locate the 15-point normalized progress window with highest mean abs cent error."""
    n = aligned_abs_err.size
    if n < win_len:
        return None
    best_mean = -1.0
    best_start: int | None = None
    for s in range(0, n - win_len + 1):
        seg = aligned_abs_err[s : s + win_len]
        valid = seg[np.isfinite(seg)]
        if valid.size < min_finite:
            continue
        m_err = float(np.mean(valid))
        if m_err > best_mean:
            best_mean = m_err
            best_start = s
    if best_start is None:
        return None
    return (int(best_start), int(best_start + win_len))


def evaluate_practice_attempt(
    ref_cents: np.ndarray,
    user_cents: np.ndarray,
    *,
    ref_hop_ms: float = 10.0,
    user_hop_ms: float = 20.0,
    octave_invariant: bool = True,
    band_ratio: float = 0.30,
    target_hop_ms: float = 20.0,
    min_dur_sec: float = 0.35,
    min_voiced_ratio: float = 0.35,
    max_gap_ms: float = 60.0,
    unvoiced_penalty_cents: float = DEFAULT_UNVOICED_PENALTY_CENTS,
) -> PracticeEvalResult:
    """Score a user's practice pitch attempt against a reference master phrase.

    Parameters
    ----------
    ref_cents:
        1D tonic-relative master reference pitch contour in cents (``NaN`` = unvoiced).
    user_cents:
        1D tonic-relative user pitch contour in cents (``NaN`` = unvoiced).
    ref_hop_ms, user_hop_ms:
        Frame hop intervals in milliseconds for reference and user contours.
    octave_invariant:
        Search integer octave offsets ``(-1, 0, +1)`` when ``True``, else ``(0,)``.
    band_ratio:
        Sakoe-Chiba band width as a fraction of ``max(M, N)`` (default ``0.30``).
    """
    if ref_hop_ms <= 0.0 or not math.isfinite(ref_hop_ms):
        raise ValueError(f"ref_hop_ms must be positive finite, got {ref_hop_ms!r}")
    if user_hop_ms <= 0.0 or not math.isfinite(user_hop_ms):
        raise ValueError(f"user_hop_ms must be positive finite, got {user_hop_ms!r}")

    ref_raw = np.asarray(ref_cents, dtype=np.float64).reshape(-1)
    user_raw = np.asarray(user_cents, dtype=np.float64).reshape(-1)

    if ref_raw.size == 0:
        raise ValueError("Reference phrase is empty.")
    if user_raw.size == 0:
        raise ValueError("User attempt is empty.")

    # Stage 1: Trim leading & trailing mic silence from user attempt
    user_finite_idxs = np.flatnonzero(np.isfinite(user_raw))
    if user_finite_idxs.size == 0:
        raise ValueError("User attempt contains no voiced frames.")
    user_trimmed = user_raw[int(user_finite_idxs[0]) : int(user_finite_idxs[-1]) + 1]

    ref_dur_sec = float(ref_raw.size * (ref_hop_ms / 1000.0))
    user_active_dur_sec = float(user_trimmed.size * (user_hop_ms / 1000.0))
    if ref_dur_sec < min_dur_sec - 1e-9:
        raise ValueError(f"Reference phrase ({ref_dur_sec:.3f}s) is shorter than {min_dur_sec:.2f}s.")
    if user_active_dur_sec < min_dur_sec - 1e-9:
        raise ValueError(
            f"Trimmed user attempt ({user_active_dur_sec:.3f}s) is shorter than {min_dur_sec:.2f}s."
        )

    ref_voiced_ratio = float(np.mean(np.isfinite(ref_raw)))
    user_voiced_ratio = float(np.mean(np.isfinite(user_trimmed)))
    if ref_voiced_ratio < min_voiced_ratio:
        raise ValueError(
            f"Reference voiced ratio ({ref_voiced_ratio:.1%}) is below minimum {min_voiced_ratio:.0%}."
        )
    if user_voiced_ratio < min_voiced_ratio:
        raise ValueError(
            f"User attempt voiced ratio ({user_voiced_ratio:.1%}) is below minimum {min_voiced_ratio:.0%}."
        )

    # Compute original full-resolution excursion spans before resampling
    ref_span = _compute_span_p95_p05(ref_raw)
    user_span = _compute_span_p95_p05(user_trimmed)

    # Bridge <= 60 ms internal unvoiced gaps & resample both to common ~20 ms hop
    ref_gap_f = max(0, int(round(max_gap_ms / ref_hop_ms)))
    usr_gap_f = max(0, int(round(max_gap_ms / user_hop_ms)))
    ref_interp = _interpolate_short_gaps(ref_raw, max_gap_frames=ref_gap_f)
    usr_interp = _interpolate_short_gaps(user_trimmed, max_gap_frames=usr_gap_f)

    ref_20 = _resample_to_hop(ref_interp, src_hop_ms=ref_hop_ms, target_hop_ms=target_hop_ms)
    usr_20 = _resample_to_hop(usr_interp, src_hop_ms=user_hop_ms, target_hop_ms=target_hop_ms)

    # Stage 2: Octave-invariant Sakoe-Chiba banded full-sequence DTW.
    # Align melodic shape on median-centered contours so systematic sharp/flat bias
    # does not induce bias-chasing DTW singularity collapse, then score exact raw
    # L1 cent distance across candidate octave shifts k_oct in (-1, 0, +1).
    band_w = max(10, int(round(band_ratio * max(ref_20.size, usr_20.size))))
    ref_med = float(np.nanmedian(ref_20)) if np.any(np.isfinite(ref_20)) else 0.0
    usr_med = float(np.nanmedian(usr_20)) if np.any(np.isfinite(usr_20)) else 0.0
    _, best_path = _banded_full_dtw(
        ref_20 - ref_med,
        usr_20 - usr_med,
        band_width=band_w,
        unvoiced_penalty=unvoiced_penalty_cents,
    )

    path_i = np.asarray([p[0] for p in best_path], dtype=np.int64)
    path_j = np.asarray([p[1] for p in best_path], dtype=np.int64)
    p_ref = ref_20[path_i]
    ref_voiced_p = np.isfinite(p_ref)

    candidate_octaves: tuple[int, ...] = (-1, 0, 1) if octave_invariant else (0,)
    best_mae = float("inf")
    best_oct = 0
    best_usr_shifted: np.ndarray = usr_20

    for k_oct in candidate_octaves:
        shifted = usr_20 - (1200.0 * float(k_oct))
        p_usr_cand = shifted[path_j]
        usr_voiced_cand = np.isfinite(p_usr_cand)
        both_ok = ref_voiced_p & usr_voiced_cand
        one_ok = ref_voiced_p ^ usr_voiced_cand
        step_costs = np.where(
            both_ok,
            np.abs(np.where(both_ok, p_usr_cand - p_ref, 0.0)),
            np.where(one_ok, float(unvoiced_penalty_cents), 0.0),
        )
        mae = float(np.mean(step_costs))
        if mae < best_mae:
            best_mae = mae
            best_oct = int(k_oct)
            best_usr_shifted = shifted

    # Stage 3: Physical performance telemetry along optimal warping path
    p_usr = best_usr_shifted[path_j]
    usr_voiced_p = np.isfinite(p_usr)
    co_voiced_p = ref_voiced_p & usr_voiced_p

    if np.any(co_voiced_p):
        signed_err = p_usr[co_voiced_p] - p_ref[co_voiced_p]
        median_bias: float | None = float(np.median(signed_err))
    else:
        median_bias = None

    ref_voiced_steps = int(np.count_nonzero(ref_voiced_p))
    co_voiced_steps = int(np.count_nonzero(co_voiced_p))
    voiced_cov_pct = (100.0 * co_voiced_steps / float(ref_voiced_steps)) if ref_voiced_steps > 0 else 0.0
    duration_ratio = user_active_dur_sec / ref_dur_sec

    # Stage 4: 100-point aligned overlay & worst 15% trouble-spot window
    p_abs_err = np.where(co_voiced_p, np.abs(p_usr - p_ref), np.nan)
    aligned_ref = _resample_preserve_nans(p_ref, ALIGNED_GRID_POINTS)
    aligned_usr = _resample_preserve_nans(p_usr, ALIGNED_GRID_POINTS)
    aligned_err = _resample_preserve_nans(p_abs_err, ALIGNED_GRID_POINTS)

    worst_win = _find_worst_window_pct(aligned_err)

    def _to_tuple(arr: np.ndarray) -> tuple[float | None, ...]:
        return tuple(round(float(x), 2) if math.isfinite(x) else None for x in arr)

    return PracticeEvalResult(
        dtw_mae_cents=round(float(best_mae), 2),
        median_bias_cents=None if median_bias is None else round(median_bias, 2),
        octave_offset=best_oct,
        duration_ratio=round(duration_ratio, 3),
        ref_dur_sec=round(ref_dur_sec, 3),
        user_active_dur_sec=round(user_active_dur_sec, 3),
        ref_span_cents=None if ref_span is None else round(ref_span, 2),
        user_span_cents=None if user_span is None else round(user_span, 2),
        voiced_coverage_pct=round(voiced_cov_pct, 2),
        worst_window_pct=worst_win,
        aligned_ref_cents=_to_tuple(aligned_ref),
        aligned_user_cents=_to_tuple(aligned_usr),
        aligned_abs_err_cents=_to_tuple(aligned_err),
    )

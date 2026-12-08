"""DTW shadowing lag analysis between Vocal and Violin/Flute pitch contours."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator


@dataclass(frozen=True)
class ShadowingResult:
    """Result of DTW contour alignment and shadowing lag measurement."""

    lag_ms: float  # Positive => violin lags behind vocal (e.g. +320 ms)
    lag_std_ms: float
    dtw_distance_cents: float
    octave_shift_cents: float  # Applied octave normalization (-1200, 0, or +1200)
    aligned_frames: int
    warping_path: np.ndarray  # int32 shape (K, 2) -> (vocal_idx, violin_idx)


@njit(cache=True)
def _banded_open_dtw_numba(
    vocal_c: np.ndarray,
    vocal_v: np.ndarray,
    violin_c: np.ndarray,
    violin_v: np.ndarray,
    band_radius: int,
    max_cost: float,
    uv_mismatch_cost: float,
    step_penalty: float,
) -> tuple[np.ndarray, float]:
    """Banded open-begin / open-end DTW with Sakoe-Chiba band ``|j - i| <= band_radius``."""
    n = vocal_c.shape[0]
    m = violin_c.shape[0]
    w = band_radius
    width = 2 * w + 1
    inf = 1e18

    dp = np.full((n, width), inf, dtype=np.float64)
    bt = np.full((n, width), -1, dtype=np.int8)  # 0: diag, 1: up (i-1, j), 2: left (i, j-1)

    for i in range(n):
        j_lo = i - w
        if j_lo < 0:
            j_lo = 0
        j_hi = i + w
        if j_hi >= m:
            j_hi = m - 1

        vc = vocal_c[i]
        vv = vocal_v[i]

        for j in range(j_lo, j_hi + 1):
            col = j - i + w
            if vv and violin_v[j]:
                diff = abs(vc - violin_c[j])
                cost = diff if diff < max_cost else max_cost
            elif (not vv) and (not violin_v[j]):
                cost = 0.0
            else:
                cost = uv_mismatch_cost

            # Open-begin boundary: free start along row 0 or col 0 within the band
            if i == 0 or j == 0:
                dp[i, col] = cost
                bt[i, col] = -1
                continue

            best_prev = inf
            best_dir = -1

            # Diagonal (i-1, j-1) -> same band offset col
            d_diag = dp[i - 1, col]
            if d_diag < best_prev:
                best_prev = d_diag
                best_dir = 0

            # Up (i-1, j) -> band offset col + 1
            if col + 1 < width:
                d_up = dp[i - 1, col + 1] + step_penalty
                if d_up < best_prev:
                    best_prev = d_up
                    best_dir = 1

            # Left (i, j-1) -> band offset col - 1
            if col - 1 >= 0:
                d_left = dp[i, col - 1] + step_penalty
                if d_left < best_prev:
                    best_prev = d_left
                    best_dir = 2

            dp[i, col] = cost + best_prev
            bt[i, col] = best_dir

    # Open-end termination: pick best average-cost endpoint along last row (i = n-1)
    # or last column (j = m-1) within the band.
    best_end_score = inf
    end_i = n - 1
    end_j = m - 1

    # Last row i = n - 1
    j_lo = max(0, (n - 1) - w)
    j_hi = min(m - 1, (n - 1) + w)
    for j in range(j_lo, j_hi + 1):
        col = j - (n - 1) + w
        # Normalize by overlap length to prevent trivial short corner paths
        overlap = float(min(n, j + 1))
        if overlap < 1.0:
            continue
        score = dp[n - 1, col] / overlap
        if score < best_end_score:
            best_end_score = score
            end_i = n - 1
            end_j = j

    # Last col j = m - 1
    i_lo = max(0, (m - 1) - w)
    i_hi = min(n - 1, (m - 1) + w)
    for i in range(i_lo, i_hi + 1):
        col = (m - 1) - i + w
        overlap = float(min(m, i + 1))
        if overlap < 1.0:
            continue
        score = dp[i, col] / overlap
        if score < best_end_score:
            best_end_score = score
            end_i = i
            end_j = m - 1

    # Backtrack warping path
    max_path_len = n + m
    path = np.empty((max_path_len, 2), dtype=np.int32)
    k = 0
    ci = end_i
    cj = end_j
    while ci >= 0 and cj >= 0:
        path[k, 0] = ci
        path[k, 1] = cj
        k += 1
        col = cj - ci + w
        direction = bt[ci, col]
        if direction == 0:
            ci -= 1
            cj -= 1
        elif direction == 1:
            ci -= 1
        elif direction == 2:
            cj -= 1
        else:
            break

    # Reverse path so time increases monotonically
    out = np.empty((k, 2), dtype=np.int32)
    for idx in range(k):
        out[idx, 0] = path[k - 1 - idx, 0]
        out[idx, 1] = path[k - 1 - idx, 1]
    return out, best_end_score


def _select_octave_shift(
    vocal_c: np.ndarray,
    vocal_v: np.ndarray,
    violin_c: np.ndarray,
    violin_v: np.ndarray,
) -> float:
    """Pick the octave offset (-1200, 0, or +1200 cents) minimizing median register gap."""
    if not np.any(vocal_v) or not np.any(violin_v):
        return 0.0
    v_med = float(np.median(vocal_c[vocal_v]))
    a_med = float(np.median(violin_c[violin_v]))
    best_shift = 0.0
    best_gap = abs(v_med - a_med)
    for shift in (-1200.0, 0.0, 1200.0):
        gap = abs(v_med - (a_med + shift))
        if gap < best_gap:
            best_gap = gap
            best_shift = shift
    return best_shift


def compute_shadowing_lag(
    vocal_times_s: np.ndarray,
    vocal_cents: np.ndarray,
    vocal_voiced: np.ndarray,
    violin_times_s: np.ndarray,
    violin_cents: np.ndarray,
    violin_voiced: np.ndarray,
    *,
    max_lag_ms: float = 1500.0,
    octave_invariant: bool = True,
    max_match_error_cents: float = 300.0,
) -> ShadowingResult:
    """Estimate Violin/Flute shadowing lag behind Vocal via banded open-end DTW.

    Positive ``lag_ms`` indicates that the Violin/Flute trails behind the Vocal
    (e.g. ``+320.0 ms`` for a 320 ms shadowing response).
    """
    vt = np.asarray(vocal_times_s, dtype=np.float64)
    vc = np.asarray(vocal_cents, dtype=np.float64)
    vv = np.asarray(vocal_voiced, dtype=bool) & np.isfinite(vc)

    at = np.asarray(violin_times_s, dtype=np.float64)
    ac = np.asarray(violin_cents, dtype=np.float64)
    av = np.asarray(violin_voiced, dtype=bool) & np.isfinite(ac)

    if vt.size < 2 or at.size < 2 or not np.any(vv) or not np.any(av):
        return ShadowingResult(
            lag_ms=float("nan"),
            lag_std_ms=float("nan"),
            dtw_distance_cents=float("nan"),
            octave_shift_cents=0.0,
            aligned_frames=0,
            warping_path=np.empty((0, 2), dtype=np.int32),
        )

    dt_s = float(np.median(np.diff(vt)))
    band_radius = max(5, int(round((max_lag_ms / 1000.0) / dt_s)))

    octave_shift = _select_octave_shift(vc, vv, ac, av) if octave_invariant else 0.0

    vc_clean = np.where(vv, vc, 0.0).astype(np.float64)
    ac_clean = np.where(av, ac + octave_shift, 0.0).astype(np.float64)

    path, _ = _banded_open_dtw_numba(
        vc_clean,
        vv,
        ac_clean,
        av,
        int(band_radius),
        600.0,  # cap single-frame cost at 600 cents (half-octave)
        180.0,  # voiced vs unvoiced mismatch cost
        1.5,  # mild step penalty preferring diagonal parallel lag paths
    )

    if path.shape[0] == 0:
        return ShadowingResult(
            lag_ms=float("nan"),
            lag_std_ms=float("nan"),
            dtw_distance_cents=float("nan"),
            octave_shift_cents=octave_shift,
            aligned_frames=0,
            warping_path=path,
        )

    i_idx = path[:, 0]
    j_idx = path[:, 1]
    both_voiced = vv[i_idx] & av[j_idx]

    if not np.any(both_voiced):
        return ShadowingResult(
            lag_ms=float("nan"),
            lag_std_ms=float("nan"),
            dtw_distance_cents=float("nan"),
            octave_shift_cents=octave_shift,
            aligned_frames=0,
            warping_path=path,
        )

    diffs = np.abs(vc_clean[i_idx[both_voiced]] - ac_clean[j_idx[both_voiced]])
    lags_ms = (at[j_idx[both_voiced]] - vt[i_idx[both_voiced]]) * 1000.0

    # Filter out large mismatch outliers when summarizing shadowing lag
    good = diffs <= max_match_error_cents
    if np.count_nonzero(good) >= 5:
        selected_lags = lags_ms[good]
        selected_diffs = diffs[good]
    else:
        selected_lags = lags_ms
        selected_diffs = diffs

    return ShadowingResult(
        lag_ms=float(np.median(selected_lags)),
        lag_std_ms=float(np.std(selected_lags)),
        dtw_distance_cents=float(np.mean(selected_diffs)),
        octave_shift_cents=float(octave_shift),
        aligned_frames=int(selected_lags.size),
        warping_path=path,
    )

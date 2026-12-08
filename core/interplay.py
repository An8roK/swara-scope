"""Dual-Voice Interplay & Shadowing Analytics Engine for SwaraScope v0.3 (Part 2).

Pure headless DSP/statistics module (stdlib + numpy + scipy only) analyzing the
real-time relationship between Vocal and Violin/Flute continuous pitch contours:
1. Per-segment Gaussian-smoothed pitch velocity (octave- and offset-invariant).
2. Sliding masked velocity cross-correlation tracking shadowing lag (-200..+800 ms).
3. Lag- and integer-octave-aligned Sakoe-Chiba banded DTW fidelity (MAE in cents).
4. 5-role classification (vocal_solo, violin_solo, unison, shadowing,
   independent_or_drone), 3-window flicker removal, and non-overlapping role spans.

All metrics report physical units (ms, Pearson r, integer octaves, cents, %) with
``None`` whenever undefined (solo, silence, or low-correlation windows) and guarantee
finite JSON-safe serialization.

Role accounting note: mutual-silence windows (both voices < 15% voiced) are folded
into ``independent_or_drone`` so all 5 ``role_shares_pct`` always sum to 100.0%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

INTERPLAY_ROLES: tuple[str, ...] = (
    "vocal_solo",
    "violin_solo",
    "unison",
    "shadowing",
    "independent_or_drone",
)
ALIGNED_MAE_ROLES: frozenset[str] = frozenset({"shadowing", "unison"})


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    """Return a finite Python float (optionally rounded), or ``None`` if non-finite."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[(start, end), ...]`` half-open intervals where ``mask`` is True."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


@dataclass(frozen=True)
class InterplayWindow:
    """Per-window dual-voice shadowing lag, correlation, DTW fidelity, and role."""

    t_start: float
    t_end: float
    t_center: float
    vocal_voiced_ratio: float
    violin_voiced_ratio: float
    lag_ms: float | None
    corr_r: float | None
    octave_offset: int | None
    aligned_mae_cents: float | None
    role: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start": _safe_float(self.t_start, 3),
            "t_end": _safe_float(self.t_end, 3),
            "t_center": _safe_float(self.t_center, 3),
            "vocal_voiced_ratio": _safe_float(self.vocal_voiced_ratio, 4) or 0.0,
            "violin_voiced_ratio": _safe_float(self.violin_voiced_ratio, 4) or 0.0,
            "lag_ms": _safe_float(self.lag_ms, 1),
            "corr_r": _safe_float(self.corr_r, 4),
            "octave_offset": None if self.octave_offset is None else int(self.octave_offset),
            "aligned_mae_cents": _safe_float(self.aligned_mae_cents, 2),
            "role": self.role,
        }


@dataclass(frozen=True)
class RoleSpan:
    """Contiguous non-overlapping clip interval assigned to a single interplay role."""

    t_start: float
    t_end: float
    role: str
    mean_lag_ms: float | None
    mean_mae_cents: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start": _safe_float(self.t_start, 3),
            "t_end": _safe_float(self.t_end, 3),
            "role": self.role,
            "mean_lag_ms": _safe_float(self.mean_lag_ms, 1),
            "mean_mae_cents": _safe_float(self.mean_mae_cents, 2),
        }


@dataclass(frozen=True)
class InterplaySummary:
    """Clip-level shadowing lag, DTW fidelity, and role-share percentages."""

    median_shadow_lag_ms: float | None
    median_aligned_mae_cents: float | None
    role_shares_pct: dict[str, float]
    n_windows: int
    n_shadowing_windows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "median_shadow_lag_ms": _safe_float(self.median_shadow_lag_ms, 1),
            "median_aligned_mae_cents": _safe_float(self.median_aligned_mae_cents, 2),
            "role_shares_pct": {
                role: (_safe_float(self.role_shares_pct.get(role, 0.0), 2) or 0.0)
                for role in INTERPLAY_ROLES
            },
            "n_windows": int(self.n_windows),
            "n_shadowing_windows": int(self.n_shadowing_windows),
        }


@dataclass(frozen=True)
class InterplayResult:
    """Full dual-voice interplay analysis across a clip."""

    hop_ms: float
    window_sec: float
    hop_sec: float
    n_frames: int
    summary: InterplaySummary
    windows: tuple[InterplayWindow, ...]
    role_spans: tuple[RoleSpan, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop_ms": _safe_float(self.hop_ms, 3),
            "window_sec": _safe_float(self.window_sec, 3),
            "hop_sec": _safe_float(self.hop_sec, 3),
            "n_frames": int(self.n_frames),
            "summary": self.summary.to_dict(),
            "windows": [w.to_dict() for w in self.windows],
            "role_spans": [s.to_dict() for s in self.role_spans],
        }


def _compute_smoothed_velocity(
    cents: np.ndarray,
    *,
    hop_ms: float,
    smooth_sigma_ms: float = 40.0,
) -> np.ndarray:
    """Smooth contiguous voiced segments (40 ms Gaussian) and return cents/sec velocity."""
    n = cents.size
    vel = np.full(n, np.nan, dtype=np.float64)
    voiced = np.isfinite(cents)
    hop_s = hop_ms / 1000.0
    sigma_frames = smooth_sigma_ms / hop_ms

    for start, end in _contiguous_runs(voiced):
        seg_len = end - start
        if seg_len < 2:
            continue
        seg = cents[start:end]
        smoothed = gaussian_filter1d(seg, sigma=sigma_frames, mode="nearest") if sigma_frames > 0.0 else seg
        vel[start:end] = np.gradient(smoothed, hop_s)
    return vel


def _sakoe_chiba_dtw_mae(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    *,
    band_radius: int,
) -> float | None:
    """Exact Sakoe-Chiba banded L1 DTW normalized by warping path length."""
    n = int(seq_a.size)
    m = int(seq_b.size)
    if n == 0 or m == 0:
        return None
    if n == 1 and m == 1:
        return float(abs(seq_a[0] - seq_b[0]))

    w = max(int(band_radius), abs(n - m))
    width = 2 * w + 1
    inf = 1e18

    dp = np.full((n, width), inf, dtype=np.float64)
    steps = np.zeros((n, width), dtype=np.int32)

    a_list = seq_a.tolist()
    b_list = seq_b.tolist()

    for i in range(n):
        ai = a_list[i]
        j_lo = i - w
        if j_lo < 0:
            j_lo = 0
        j_hi = i + w
        if j_hi >= m:
            j_hi = m - 1

        row_dp = dp[i]
        row_steps = steps[i]
        prev_dp = dp[i - 1] if i > 0 else None
        prev_steps = steps[i - 1] if i > 0 else None

        for j in range(j_lo, j_hi + 1):
            col = j - i + w
            cost = abs(ai - b_list[j])
            if i == 0 and j == 0:
                row_dp[col] = cost
                row_steps[col] = 1
                continue

            best_prev = inf
            best_len = 0

            # Diagonal (i-1, j-1) -> same band offset col
            if i > 0 and j > 0:
                d_diag = prev_dp[col]
                if d_diag < best_prev:
                    best_prev = d_diag
                    best_len = int(prev_steps[col])

            # Up (i-1, j) -> band offset col + 1
            if i > 0 and col + 1 < width:
                d_up = prev_dp[col + 1]
                if d_up < best_prev:
                    best_prev = d_up
                    best_len = int(prev_steps[col + 1])

            # Left (i, j-1) -> band offset col - 1
            if j > 0 and col - 1 >= 0:
                d_left = row_dp[col - 1]
                if d_left < best_prev:
                    best_prev = d_left
                    best_len = int(row_steps[col - 1])

            if best_prev < inf:
                row_dp[col] = cost + best_prev
                row_steps[col] = best_len + 1

    end_col = (m - 1) - (n - 1) + w
    total_cost = float(dp[n - 1, end_col])
    path_len = int(steps[n - 1, end_col])
    if path_len <= 0 or total_cost >= inf * 0.5 or not math.isfinite(total_cost):
        return None
    return total_cost / float(path_len)


def _classify_window_role(
    vocal_voiced_ratio: float,
    violin_voiced_ratio: float,
    lag_ms: float | None,
    corr_r: float | None,
) -> str:
    """Assign one of the 5 canonical interplay roles to a single window."""
    if vocal_voiced_ratio >= 0.40 and violin_voiced_ratio < 0.15:
        return "vocal_solo"
    if violin_voiced_ratio >= 0.40 and vocal_voiced_ratio < 0.15:
        return "violin_solo"

    co_voiced = vocal_voiced_ratio >= 0.15 and violin_voiced_ratio >= 0.15
    if co_voiced and corr_r is not None and lag_ms is not None:
        if corr_r >= 0.55 and abs(lag_ms) <= 80.0:
            return "unison"
        if corr_r >= 0.45 and 80.0 < lag_ms <= 650.0:
            return "shadowing"

    return "independent_or_drone"


def _smooth_roles_3win(roles: list[str]) -> list[str]:
    """3-window mode filter eliminating isolated single-hop role flicker."""
    n = len(roles)
    if n < 3:
        return list(roles)
    smoothed = list(roles)
    for i in range(1, n - 1):
        if roles[i - 1] == roles[i + 1] and roles[i] != roles[i - 1]:
            smoothed[i] = roles[i - 1]
    return smoothed


def _merge_role_spans(windows: list[InterplayWindow]) -> tuple[RoleSpan, ...]:
    """Merge consecutive equal-role windows into non-overlapping timeline spans."""
    n = len(windows)
    if n == 0:
        return ()

    spans: list[RoleSpan] = []
    run_start = 0

    def _emit(i_start: int, i_end: int) -> None:
        role = windows[i_start].role
        t_start = (
            windows[0].t_start
            if i_start == 0
            else 0.5 * (windows[i_start - 1].t_center + windows[i_start].t_center)
        )
        t_end = (
            windows[-1].t_end
            if i_end == n - 1
            else 0.5 * (windows[i_end].t_center + windows[i_end + 1].t_center)
        )
        lags = [w.lag_ms for w in windows[i_start : i_end + 1] if w.lag_ms is not None]
        mean_lag = float(np.mean(lags)) if lags else None
        if role in ALIGNED_MAE_ROLES:
            maes = [w.aligned_mae_cents for w in windows[i_start : i_end + 1] if w.aligned_mae_cents is not None]
            mean_mae = float(np.mean(maes)) if maes else None
        else:
            mean_mae = None
        spans.append(
            RoleSpan(
                t_start=round(float(t_start), 3),
                t_end=round(float(t_end), 3),
                role=role,
                mean_lag_ms=None if mean_lag is None else round(mean_lag, 1),
                mean_mae_cents=None if mean_mae is None else round(mean_mae, 2),
            )
        )

    for i in range(1, n):
        if windows[i].role != windows[run_start].role:
            _emit(run_start, i - 1)
            run_start = i
    _emit(run_start, n - 1)
    return tuple(spans)


def _compute_role_shares_pct(windows: list[InterplayWindow]) -> dict[str, float]:
    """Compute percentage share of all 5 roles summing exactly to 100.0% when non-empty."""
    n = len(windows)
    if n == 0:
        return {role: 0.0 for role in INTERPLAY_ROLES}

    counts = {role: 0 for role in INTERPLAY_ROLES}
    for w in windows:
        counts[w.role] = counts.get(w.role, 0) + 1

    shares = {role: round(100.0 * counts[role] / float(n), 2) for role in INTERPLAY_ROLES}
    diff = round(100.0 - sum(shares.values()), 2)
    if abs(diff) > 0.0:
        largest_role = max(INTERPLAY_ROLES, key=lambda r: counts[r])
        shares[largest_role] = round(shares[largest_role] + diff, 2)
    return shares


def compute_interplay(
    vocal_cents: np.ndarray,
    violin_cents: np.ndarray,
    *,
    hop_ms: float = 10.0,
    window_sec: float = 2.5,
    hop_sec: float = 0.25,
    smooth_sigma_ms: float = 40.0,
    min_lag_ms: float = -200.0,
    max_lag_ms: float = 800.0,
    min_overlap_ratio: float = 0.40,
    dtw_corr_threshold: float = 0.40,
    dtw_band_ms: float = 250.0,
) -> InterplayResult:
    """Compute dual-voice shadowing lag, DTW fidelity, and role segmentation.

    Parameters
    ----------
    vocal_cents, violin_cents:
        1D aligned tonic-normalized pitch contours in cents (``NaN`` = unvoiced).
    hop_ms:
        Frame hop interval in milliseconds (default ``10.0``).
    window_sec:
        Sliding analysis window duration in seconds (default ``2.5``).
    hop_sec:
        Step between consecutive windows in seconds (default ``0.25``).
    """
    if hop_ms <= 0.0 or not math.isfinite(hop_ms):
        raise ValueError(f"hop_ms must be a positive finite number, got {hop_ms!r}")
    if window_sec <= 0.0 or hop_sec <= 0.0:
        raise ValueError("window_sec and hop_sec must be strictly positive.")

    voc_arr = np.asarray(vocal_cents, dtype=np.float64).reshape(-1)
    vln_arr = np.asarray(violin_cents, dtype=np.float64).reshape(-1)
    n = int(min(voc_arr.size, vln_arr.size))
    voc_arr = voc_arr[:n]
    vln_arr = vln_arr[:n]

    if n == 0:
        empty_summary = InterplaySummary(
            median_shadow_lag_ms=None,
            median_aligned_mae_cents=None,
            role_shares_pct={role: 0.0 for role in INTERPLAY_ROLES},
            n_windows=0,
            n_shadowing_windows=0,
        )
        return InterplayResult(
            hop_ms=float(hop_ms),
            window_sec=float(window_sec),
            hop_sec=float(hop_sec),
            n_frames=0,
            summary=empty_summary,
            windows=(),
            role_spans=(),
        )

    voc_voiced = np.isfinite(voc_arr)
    vln_voiced = np.isfinite(vln_arr)
    hop_s = hop_ms / 1000.0

    # Stage 1: Per-segment Gaussian-smoothed pitch velocity (octave- & offset-invariant)
    voc_vel = _compute_smoothed_velocity(voc_arr, hop_ms=hop_ms, smooth_sigma_ms=smooth_sigma_ms)
    vln_vel = _compute_smoothed_velocity(vln_arr, hop_ms=hop_ms, smooth_sigma_ms=smooth_sigma_ms)

    win_frames = max(2, int(round((window_sec * 1000.0) / hop_ms)))
    hop_frames = max(1, int(round((hop_sec * 1000.0) / hop_ms)))

    if n <= win_frames:
        win_starts = [0]
    else:
        win_starts = list(range(0, n - win_frames + 1, hop_frames))

    min_lag_f = int(round(min_lag_ms / hop_ms))
    max_lag_f = int(round(max_lag_ms / hop_ms))
    lags = np.arange(min_lag_f, max_lag_f + 1, dtype=np.int64)

    raw_windows: list[InterplayWindow] = []
    raw_roles: list[str] = []

    # Stage 2 & 3: Sliding velocity cross-correlation + lag/octave-aligned DTW fidelity
    for w_s in win_starts:
        w_e = min(n, w_s + win_frames)
        w_len = w_e - w_s
        t_start = w_s * hop_s
        t_end = w_e * hop_s
        t_center = 0.5 * (t_start + t_end)

        voc_ratio = float(np.mean(voc_voiced[w_s:w_e])) if w_len > 0 else 0.0
        vln_ratio = float(np.mean(vln_voiced[w_s:w_e])) if w_len > 0 else 0.0

        min_overlap = max(5, int(math.ceil(min_overlap_ratio * w_len)))
        x = voc_vel[w_s:w_e]
        x_ok = np.isfinite(x)

        lag_ms: float | None = None
        corr_r: float | None = None
        best_tau: int | None = None

        if int(np.count_nonzero(x_ok)) >= min_overlap:
            # Vectorized masked Pearson correlation across all candidate lags tau
            base_idx = np.arange(w_s, w_e, dtype=np.int64)
            shifted_idx = base_idx[None, :] + lags[:, None]
            in_bounds = (shifted_idx >= 0) & (shifted_idx < n)
            safe_idx = np.clip(shifted_idx, 0, n - 1)
            y_mat = np.where(in_bounds, vln_vel[safe_idx], np.nan)

            mask = x_ok[None, :] & np.isfinite(y_mat)
            cnt = np.sum(mask, axis=1)
            safe_cnt = np.maximum(cnt, 1)

            x0 = np.where(mask, x[None, :], 0.0)
            y0 = np.where(mask, y_mat, 0.0)
            mx = np.sum(x0, axis=1) / safe_cnt
            my = np.sum(y0, axis=1) / safe_cnt

            dx = np.where(mask, x0 - mx[:, None], 0.0)
            dy = np.where(mask, y0 - my[:, None], 0.0)
            vx = np.sum(dx * dx, axis=1)
            vy = np.sum(dy * dy, axis=1)
            std_x = np.sqrt(vx / safe_cnt)
            std_y = np.sqrt(vy / safe_cnt)

            valid_lag = (cnt >= min_overlap) & (std_x > 1e-6) & (std_y > 1e-6)
            if np.any(valid_lag):
                denom = np.sqrt(np.maximum(vx * vy, 1e-30))
                r_vals = np.where(valid_lag, np.sum(dx * dy, axis=1) / denom, -np.inf)
                best_idx = int(np.argmax(r_vals))
                best_r = float(r_vals[best_idx])
                if math.isfinite(best_r):
                    best_tau = int(lags[best_idx])
                    lag_ms = round(float(best_tau * hop_ms), 1)
                    corr_r = round(float(np.clip(best_r, -1.0, 1.0)), 4)

        octave_offset: int | None = None
        aligned_mae: float | None = None

        if corr_r is not None and corr_r >= dtw_corr_threshold and best_tau is not None:
            t_idx = np.arange(w_s, w_e, dtype=np.int64)
            vln_idx = t_idx + best_tau
            in_b = (vln_idx >= 0) & (vln_idx < n)
            t_idx = t_idx[in_b]
            vln_idx = vln_idx[in_b]

            v_voc_seg = voc_arr[t_idx]
            v_vln_seg = vln_arr[vln_idx]
            co_ok = np.isfinite(v_voc_seg) & np.isfinite(v_vln_seg)
            if int(np.count_nonzero(co_ok)) >= 4:
                voc_pair = v_voc_seg[co_ok]
                vln_pair = v_vln_seg[co_ok]
                octave_offset = int(round(float(np.median(vln_pair - voc_pair)) / 1200.0))
                vln_aligned = vln_pair - 1200.0 * float(octave_offset)

                # Downsample by 2x on long pairs so banded DTW stays sub-millisecond per window
                stride = 2 if voc_pair.size > 60 else 1
                eff_hop_ms = hop_ms * float(stride)
                band_frames = max(2, int(round(dtw_band_ms / eff_hop_ms)))
                mae_val = _sakoe_chiba_dtw_mae(
                    voc_pair[::stride],
                    vln_aligned[::stride],
                    band_radius=band_frames,
                )
                if mae_val is not None and math.isfinite(mae_val):
                    aligned_mae = round(mae_val, 2)

        role = _classify_window_role(voc_ratio, vln_ratio, lag_ms, corr_r)
        raw_roles.append(role)
        raw_windows.append(
            InterplayWindow(
                t_start=round(float(t_start), 3),
                t_end=round(float(t_end), 3),
                t_center=round(float(t_center), 3),
                vocal_voiced_ratio=round(voc_ratio, 4),
                violin_voiced_ratio=round(vln_ratio, 4),
                lag_ms=lag_ms,
                corr_r=corr_r,
                octave_offset=octave_offset,
                aligned_mae_cents=aligned_mae,
                role=role,
            )
        )

    # Stage 4: 3-window flicker smoothing, span merging, and clip summary
    smoothed_roles = _smooth_roles_3win(raw_roles)
    final_windows = [
        InterplayWindow(
            t_start=w.t_start,
            t_end=w.t_end,
            t_center=w.t_center,
            vocal_voiced_ratio=w.vocal_voiced_ratio,
            violin_voiced_ratio=w.violin_voiced_ratio,
            lag_ms=w.lag_ms,
            corr_r=w.corr_r,
            octave_offset=w.octave_offset,
            aligned_mae_cents=w.aligned_mae_cents,
            role=role,
        )
        for w, role in zip(raw_windows, smoothed_roles)
    ]

    role_spans = _merge_role_spans(final_windows)

    shadow_lags = [w.lag_ms for w in final_windows if w.role == "shadowing" and w.lag_ms is not None]
    # Aggregate aligned MAE strictly over coherent shadowing/unison windows (post-flicker-filter)
    valid_maes = [
        w.aligned_mae_cents
        for w in final_windows
        if w.role in ALIGNED_MAE_ROLES and w.aligned_mae_cents is not None
    ]
    median_shadow_lag = round(float(np.median(shadow_lags)), 1) if shadow_lags else None
    median_mae = round(float(np.median(valid_maes)), 2) if valid_maes else None

    summary = InterplaySummary(
        median_shadow_lag_ms=median_shadow_lag,
        median_aligned_mae_cents=median_mae,
        role_shares_pct=_compute_role_shares_pct(final_windows),
        n_windows=len(final_windows),
        n_shadowing_windows=len(shadow_lags),
    )

    return InterplayResult(
        hop_ms=float(hop_ms),
        window_sec=float(window_sec),
        hop_sec=float(hop_sec),
        n_frames=n,
        summary=summary,
        windows=tuple(final_windows),
        role_spans=role_spans,
    )

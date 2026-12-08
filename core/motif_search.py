"""Subsequence DTW Motif Search & Sangati Evolution Engine for SwaraScope.

Pure headless DSP/DP module (stdlib + numpy + scipy only) implementing:
1. Query validation (>= 0.35 s, >= 40% voiced), short internal gap interpolation
   (<= 60 ms), and ~20 ms effective hop downsampling.
2. Octave-invariant open-start, open-end Subsequence DTW using Müller's
   slope-constrained ``{(1,1), (2,1), (1,2)}`` step set with query-frame-weighted
   costs normalized by query length ``M`` (100% vectorized per row in NumPy,
   strictly bounding local tempo warp to ``[0.5x, 2.0x]`` and eliminating
   horizontal stall dilution on held swaras).
3. Backtracking, realistic Carnatic tempo-warp duration guard (0.45x..2.2x),
   same-voice self-overlap exclusion, and greedy per-voice NMS.
4. Full-resolution Sangati evolution telemetry (pitch span, delta span, mean
   absolute velocity) and 100-point normalized progress contour resampling.

All metrics report honest physical units with ``None`` when undefined and
guarantee finite JSON-safe serialization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks

DEFAULT_UNVOICED_PENALTY_CENTS = 180.0
CONTOUR_GRID_POINTS = 100


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    """Return a finite Python float (optionally rounded), or ``None`` if non-finite."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _finite_contour_list(arr: tuple[float | None, ...], decimals: int = 2) -> list[float | None]:
    return [None if v is None else _safe_float(v, decimals) for v in arr]


@dataclass(frozen=True)
class MotifQuerySummary:
    """Physical telemetry and normalized contour for the user's motif query."""

    voice: str
    t_start: float
    t_end: float
    duration_sec: float
    voiced_ratio: float
    pitch_span_cents: float | None
    mean_abs_vel_cps: float | None
    aligned_contour_cents: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice": self.voice,
            "t_start": _safe_float(self.t_start, 3),
            "t_end": _safe_float(self.t_end, 3),
            "duration_sec": _safe_float(self.duration_sec, 3),
            "voiced_ratio": _safe_float(self.voiced_ratio, 4) or 0.0,
            "pitch_span_cents": _safe_float(self.pitch_span_cents, 2),
            "mean_abs_vel_cps": _safe_float(self.mean_abs_vel_cps, 1),
            "aligned_contour_cents": _finite_contour_list(self.aligned_contour_cents, 2),
        }


@dataclass(frozen=True)
class MotifMatch:
    """Detected recurring motif / sangati match with physical evolution deltas."""

    rank: int
    voice: str
    t_start: float
    t_end: float
    duration_sec: float
    duration_ratio: float
    octave_offset: int
    dtw_mae_cents: float
    pitch_span_cents: float | None
    delta_span_cents: float | None
    mean_abs_vel_cps: float | None
    aligned_contour_cents: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "voice": self.voice,
            "t_start": _safe_float(self.t_start, 3),
            "t_end": _safe_float(self.t_end, 3),
            "duration_sec": _safe_float(self.duration_sec, 3),
            "duration_ratio": _safe_float(self.duration_ratio, 3),
            "octave_offset": int(self.octave_offset),
            "dtw_mae_cents": _safe_float(self.dtw_mae_cents, 2),
            "pitch_span_cents": _safe_float(self.pitch_span_cents, 2),
            "delta_span_cents": _safe_float(self.delta_span_cents, 2),
            "mean_abs_vel_cps": _safe_float(self.mean_abs_vel_cps, 1),
            "aligned_contour_cents": _finite_contour_list(self.aligned_contour_cents, 2),
        }


@dataclass(frozen=True)
class MotifSearchResult:
    """Complete deterministic motif search result across target voices."""

    hop_ms: float
    effective_hop_ms: float
    top_k: int
    max_mae_cents: float
    octave_invariant: bool
    query: MotifQuerySummary
    matches: tuple[MotifMatch, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop_ms": _safe_float(self.hop_ms, 3),
            "effective_hop_ms": _safe_float(self.effective_hop_ms, 3),
            "top_k": int(self.top_k),
            "max_mae_cents": _safe_float(self.max_mae_cents, 2),
            "octave_invariant": bool(self.octave_invariant),
            "query": self.query.to_dict(),
            "matches": [m.to_dict() for m in self.matches],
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
        # Only bridge strictly internal gaps bordered by finite voiced frames on both ends
        if s > 0 and e < n and gap_len <= max_gap_frames:
            v_left = float(out[s - 1])
            v_right = float(out[e])
            out[s:e] = np.linspace(v_left, v_right, gap_len + 2, dtype=np.float64)[1:-1]

    return out


def _overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    """Temporal overlap divided by the shorter span length (0..1)."""
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    min_len = min(max(0.0, a1 - a0), max(0.0, b1 - b0))
    if min_len <= 1e-9:
        return 0.0
    return inter / min_len


def _compute_phrase_stats(
    seg_cents: np.ndarray,
    *,
    hop_ms: float,
) -> tuple[float | None, float | None]:
    """Return ``(pitch_span_cents, mean_abs_vel_cps)`` on full-resolution voiced frames."""
    arr = np.asarray(seg_cents, dtype=np.float64)
    voiced = np.isfinite(arr)
    valid = arr[voiced]

    if valid.size >= 4:
        p95, p05 = np.percentile(valid, [95.0, 5.0])
        pitch_span: float | None = float(p95 - p05)
    else:
        pitch_span = None

    if arr.size >= 2:
        adj_voiced = voiced[:-1] & voiced[1:]
        if np.any(adj_voiced):
            hop_s = hop_ms / 1000.0
            abs_vel = np.abs(np.diff(arr)[adj_voiced]) / hop_s
            mean_abs_vel: float | None = float(np.mean(abs_vel))
        else:
            mean_abs_vel = None
    else:
        mean_abs_vel = None

    return pitch_span, mean_abs_vel


def _resample_contour_100(
    seg_cents: np.ndarray,
    *,
    octave_offset: int = 0,
    n_points: int = CONTOUR_GRID_POINTS,
) -> tuple[float | None, ...]:
    """Resample a contour onto a normalized ``n_points`` progress grid (preserving NaN gaps)."""
    arr = np.asarray(seg_cents, dtype=np.float64) - (1200.0 * float(octave_offset))
    n = arr.size
    if n == 0:
        return tuple(None for _ in range(n_points))
    if n == 1:
        val = float(arr[0]) if math.isfinite(arr[0]) else None
        return tuple(val for _ in range(n_points))

    grid_pos = np.linspace(0.0, float(n - 1), n_points, dtype=np.float64)
    lo = np.floor(grid_pos).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    frac = grid_pos - lo

    v_lo = arr[lo]
    v_hi = arr[hi]
    ok_lo = np.isfinite(v_lo)
    ok_hi = np.isfinite(v_hi)

    out: list[float | None] = []
    for i in range(n_points):
        if ok_lo[i] and ok_hi[i]:
            val = float(v_lo[i] * (1.0 - frac[i]) + v_hi[i] * frac[i])
            out.append(round(val, 2))
        elif ok_lo[i] and frac[i] < 0.5:
            out.append(round(float(v_lo[i]), 2))
        elif ok_hi[i] and frac[i] >= 0.5:
            out.append(round(float(v_hi[i]), 2))
        else:
            out.append(None)
    return tuple(out)


def _subsequence_dtw_open(
    query: np.ndarray,
    target: np.ndarray,
    *,
    octave_shift: int,
    unvoiced_penalty: float = DEFAULT_UNVOICED_PENALTY_CENTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Query-normalized slope-constrained ``{(1,1), (2,1), (1,2)}`` Subsequence DTW.

    Each step adds exactly one query-frame unit of weight per row advanced:
    - ``1`` = ``(1, 1)``: ``D[i-1, j-1] + C[i, j]``
    - ``2`` = ``(2, 1)``: ``D[i-2, j-1] + C[i-1, j] + C[i, j]``
    - ``3`` = ``(1, 2)``: ``D[i-1, j-2] + 0.5 * (C[i, j-1] + C[i, j])``

    Dividing ``D[M-1, j]`` by ``M`` yields exact tempo-invariant cent MAE where
    local tempo warp is strictly bounded to ``[0.5x, 2.0x]`` and held-swara
    stalling cannot dilute melodic mismatches.
    """
    m = int(query.size)
    n = int(target.size)
    shifted_target = target - (1200.0 * float(octave_shift))

    # Pairwise cost matrix C[m, n]
    q_ok = np.isfinite(query)
    t_ok = np.isfinite(shifted_target)
    both_ok = q_ok[:, None] & t_ok[None, :]
    one_ok = q_ok[:, None] ^ t_ok[None, :]

    q_safe = np.where(q_ok, query, 0.0)
    t_safe = np.where(t_ok, shifted_target, 0.0)
    abs_diff = np.abs(q_safe[:, None] - t_safe[None, :])
    cost_mat = np.where(both_ok, abs_diff, np.where(one_ok, float(unvoiced_penalty), 0.0))

    dp = np.full((m, n), np.inf, dtype=np.float64)
    bt = np.zeros((m, n), dtype=np.int8)  # 0=start, 1=(1,1), 2=(2,1), 3=(1,2)

    # Row i = 0: open start at any target frame j
    dp[0, :] = cost_mat[0, :]
    bt[0, :] = 0

    # Row i = 1: steps (1,1) for j >= 1 and (1,2) for j >= 2
    if m >= 2:
        c1 = cost_mat[1]
        if n >= 2:
            cand1 = dp[0, :-1] + c1[1:]
            dp[1, 1:] = cand1
            bt[1, 1:] = np.where(np.isfinite(cand1), 1, 0)
        if n >= 3:
            cand3 = dp[0, :-2] + 0.5 * (c1[1:-1] + c1[2:])
            use3 = cand3 < dp[1, 2:]
            dp[1, 2:] = np.where(use3, cand3, dp[1, 2:])
            bt[1, 2:] = np.where(use3, 3, bt[1, 2:])

    # Rows i = 2 .. M - 1: fully vectorized across j (no intra-row dependency)
    for i in range(2, m):
        ci = cost_mat[i]
        ci_prev = cost_mat[i - 1]
        d_prev1 = dp[i - 1]
        d_prev2 = dp[i - 2]

        if n >= 2:
            cand1 = d_prev1[:-1] + ci[1:]
            cand2 = d_prev2[:-1] + ci_prev[1:] + ci[1:]
            use2 = cand2 < cand1
            best_d = np.where(use2, cand2, cand1)
            best_b = np.where(use2, 2, 1)
            dp[i, 1:] = best_d
            bt[i, 1:] = np.where(np.isfinite(best_d), best_b, 0)

        if n >= 3:
            cand3 = d_prev1[:-2] + 0.5 * (ci[1:-1] + ci[2:])
            use3 = cand3 < dp[i, 2:]
            dp[i, 2:] = np.where(use3, cand3, dp[i, 2:])
            bt[i, 2:] = np.where(use3, 3, bt[i, 2:])

    score = dp[m - 1, :] / float(m)
    return score, bt


def _backtrack_subsequence(
    bt: np.ndarray,
    end_j: int,
) -> int:
    """Backtrack slope-constrained path from ``(M-1, end_j)`` to row ``0`` returning ``start_j``."""
    i = int(bt.shape[0] - 1)
    j = int(end_j)
    while i > 0:
        code = int(bt[i, j])
        if code == 1:  # (1, 1)
            i -= 1
            j -= 1
        elif code == 2:  # (2, 1)
            i -= 2
            j -= 1
        elif code == 3:  # (1, 2)
            i -= 1
            j -= 2
        else:
            break
    return j


def search_motifs(
    query_cents: np.ndarray,
    target_tracks: Mapping[str, np.ndarray],
    *,
    query_t_start: float,
    query_t_end: float,
    query_voice: str = "vocal",
    hop_ms: float = 10.0,
    top_k: int = 8,
    max_mae_cents: float = 160.0,
    octave_invariant: bool = True,
    min_query_sec: float = 0.35,
    min_query_voiced_ratio: float = 0.40,
    max_gap_ms: float = 60.0,
    min_dur_ratio: float = 0.45,
    max_dur_ratio: float = 2.20,
    self_overlap_threshold: float = 0.40,
    nms_overlap_threshold: float = 0.30,
    unvoiced_penalty_cents: float = DEFAULT_UNVOICED_PENALTY_CENTS,
) -> MotifSearchResult:
    """Search for recurring melodic motifs / sangati variations via Subsequence DTW.

    Parameters
    ----------
    query_cents:
        1D tonic-normalized pitch contour of the query voice (``NaN`` = unvoiced).
    target_tracks:
        Mapping ``{voice_name: target_cents_array}`` to search across.
    query_t_start, query_t_end:
        Query time window in seconds.
    query_voice:
        Origin voice of the query (used for self-overlap exclusion).
    hop_ms:
        Source frame hop interval in milliseconds (default ``10.0``).
    top_k:
        Maximum number of non-overlapping matches to return (default ``8``).
    max_mae_cents:
        Upper DTW MAE threshold in cents for candidate matches (default ``160.0``).
    octave_invariant:
        When ``True``, search octave offsets ``(-1, 0, +1)``; else ``(0,)``.
    """
    if hop_ms <= 0.0 or not math.isfinite(hop_ms):
        raise ValueError(f"hop_ms must be a positive finite number, got {hop_ms!r}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if max_mae_cents <= 0.0 or not math.isfinite(max_mae_cents):
        raise ValueError(f"max_mae_cents must be > 0, got {max_mae_cents!r}")
    if query_t_end <= query_t_start:
        raise ValueError(f"query_t_end ({query_t_end}) must be > query_t_start ({query_t_start}).")

    q_full = np.asarray(query_cents, dtype=np.float64).reshape(-1)
    hop_s = hop_ms / 1000.0
    q_s = max(0, int(round(query_t_start / hop_s)))
    q_e = min(q_full.size, int(round(query_t_end / hop_s)))
    if q_e <= q_s:
        raise ValueError(f"Query window [{query_t_start:.3f}s, {query_t_end:.3f}s] is outside clip bounds.")

    q_raw_seg = q_full[q_s:q_e]
    query_dur = float(q_raw_seg.size * hop_s)
    if query_dur < min_query_sec - 1e-9:
        raise ValueError(
            f"Query duration ({query_dur:.3f}s) is shorter than minimum {min_query_sec:.2f}s."
        )

    q_voiced_ratio = float(np.mean(np.isfinite(q_raw_seg)))
    if q_voiced_ratio < min_query_voiced_ratio:
        raise ValueError(
            f"Query voiced ratio ({q_voiced_ratio:.2%}) is below minimum {min_query_voiced_ratio:.0%}."
        )

    # Full-resolution query telemetry & 100-point contour
    q_span, q_vel = _compute_phrase_stats(q_raw_seg, hop_ms=hop_ms)
    q_contour = _resample_contour_100(q_raw_seg, octave_offset=0)
    query_summary = MotifQuerySummary(
        voice=str(query_voice),
        t_start=round(float(q_s * hop_s), 3),
        t_end=round(float(q_e * hop_s), 3),
        duration_sec=round(query_dur, 3),
        voiced_ratio=round(q_voiced_ratio, 4),
        pitch_span_cents=None if q_span is None else round(q_span, 2),
        mean_abs_vel_cps=None if q_vel is None else round(q_vel, 1),
        aligned_contour_cents=q_contour,
    )

    # Stage 1: Interpolate internal gaps <= 60 ms & downsample to ~20 ms effective hop
    max_gap_frames = max(0, int(round(max_gap_ms / hop_ms)))
    stride = max(1, int(round(20.0 / hop_ms)))
    eff_hop_ms = hop_ms * float(stride)
    eff_hop_s = eff_hop_ms / 1000.0

    q_interp = _interpolate_short_gaps(q_raw_seg, max_gap_frames=max_gap_frames)
    q_ds = q_interp[::stride]
    if q_ds.size < 2:
        raise ValueError("Downsampled query has fewer than 2 frames.")

    candidate_octaves: tuple[int, ...] = (-1, 0, 1) if octave_invariant else (0,)

    # Stage 2 & 3: Subsequence DTW across target voices & candidate octaves + backtracking
    raw_candidates_by_voice: dict[str, list[tuple[float, str, float, float, int]]] = {}

    for voice_name, raw_target in target_tracks.items():
        t_full = np.asarray(raw_target, dtype=np.float64).reshape(-1)
        if t_full.size < 2 or not np.any(np.isfinite(t_full)):
            continue

        t_dur_total = float(t_full.size * hop_s)
        t_interp = _interpolate_short_gaps(t_full, max_gap_frames=max_gap_frames)
        t_ds = t_interp[::stride]
        if t_ds.size < 2:
            continue

        voice_cands = raw_candidates_by_voice.setdefault(str(voice_name), [])
        n_ds = int(t_ds.size)

        for k_oct in candidate_octaves:
            score, bt = _subsequence_dtw_open(
                q_ds,
                t_ds,
                octave_shift=k_oct,
                unvoiced_penalty=unvoiced_penalty_cents,
            )

            # Local minima of end-frame score profile below max_mae_cents + boundary check.
            # Replace +inf (unreachable short prefix) with a large finite sentinel for find_peaks.
            safe_score = np.where(np.isfinite(score), score, 1e12)
            min_idxs_list: list[int] = list(find_peaks(-safe_score)[0].tolist())
            if n_ds >= 2:
                if safe_score[0] < safe_score[1]:
                    min_idxs_list.append(0)
                if safe_score[-1] < safe_score[-2]:
                    min_idxs_list.append(n_ds - 1)
            elif n_ds == 1:
                min_idxs_list.append(0)

            valid_ends = [j for j in min_idxs_list if math.isfinite(score[j]) and float(score[j]) < max_mae_cents]
            valid_ends.sort(key=lambda j: float(score[j]))

            for end_j in valid_ends:
                exact_mae = float(score[end_j])
                if not math.isfinite(exact_mae) or exact_mae >= max_mae_cents:
                    continue
                start_j = _backtrack_subsequence(bt, end_j)

                m_t_start = float(start_j * eff_hop_s)
                m_t_end = min(t_dur_total, float((end_j + 1) * eff_hop_s))
                m_dur = m_t_end - m_t_start
                if m_dur <= 1e-6:
                    continue

                dur_ratio = m_dur / query_dur
                if dur_ratio < min_dur_ratio or dur_ratio > max_dur_ratio:
                    continue

                # Exclude self-overlap on the originating voice
                if str(voice_name) == str(query_voice):
                    if _overlap_ratio(m_t_start, m_t_end, query_summary.t_start, query_summary.t_end) >= self_overlap_threshold:
                        continue

                voice_cands.append((exact_mae, str(voice_name), m_t_start, m_t_end, int(k_oct)))

    # Greedy NMS per voice across all octave shifts
    kept_candidates: list[tuple[float, str, float, float, int]] = []
    for voice_name, cands in raw_candidates_by_voice.items():
        cands.sort(key=lambda item: (item[0], item[2]))
        accepted_voice: list[tuple[float, str, float, float, int]] = []
        for cand in cands:
            _, _, c_s, c_e, _ = cand
            if all(_overlap_ratio(c_s, c_e, a[2], a[3]) < nms_overlap_threshold for a in accepted_voice):
                accepted_voice.append(cand)
        kept_candidates.extend(accepted_voice)

    # Sort globally by lowest DTW MAE and cap to top_k
    kept_candidates.sort(key=lambda item: (item[0], item[2], item[1]))
    kept_candidates = kept_candidates[:top_k]

    # Stage 4: Full-resolution Sangati evolution telemetry & 100-point aligned contours
    matches: list[MotifMatch] = []
    for rank_idx, (mae_c, v_name, m_t_start, m_t_end, k_oct) in enumerate(kept_candidates, start=1):
        t_full = np.asarray(target_tracks[v_name], dtype=np.float64).reshape(-1)
        f_s = max(0, int(round(m_t_start / hop_s)))
        f_e = min(t_full.size, max(f_s + 1, int(round(m_t_end / hop_s))))
        m_raw_seg = t_full[f_s:f_e]

        m_dur = float(m_t_end - m_t_start)
        dur_ratio = m_dur / query_dur
        m_span, m_vel = _compute_phrase_stats(m_raw_seg, hop_ms=hop_ms)
        delta_span = (
            float(m_span - q_span)
            if (m_span is not None and q_span is not None)
            else None
        )
        m_contour = _resample_contour_100(m_raw_seg, octave_offset=k_oct)

        matches.append(
            MotifMatch(
                rank=rank_idx,
                voice=v_name,
                t_start=round(m_t_start, 3),
                t_end=round(m_t_end, 3),
                duration_sec=round(m_dur, 3),
                duration_ratio=round(dur_ratio, 3),
                octave_offset=int(k_oct),
                dtw_mae_cents=round(float(mae_c), 2),
                pitch_span_cents=None if m_span is None else round(m_span, 2),
                delta_span_cents=None if delta_span is None else round(delta_span, 2),
                mean_abs_vel_cps=None if m_vel is None else round(m_vel, 1),
                aligned_contour_cents=m_contour,
            )
        )

    return MotifSearchResult(
        hop_ms=float(hop_ms),
        effective_hop_ms=float(eff_hop_ms),
        top_k=int(top_k),
        max_mae_cents=float(max_mae_cents),
        octave_invariant=bool(octave_invariant),
        query=query_summary,
        matches=tuple(matches),
    )

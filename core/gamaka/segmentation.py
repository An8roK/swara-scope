"""Two-tier kinematic + RMS gamaka segmentation engine for SwaraScope v0.2.1.

Layer 1: Pure-NumPy sticky 5-state Viterbi macro decoder assigning every voiced
         10 ms frame to ``NYASA`` (1), ``OSCILLATION`` (2), ``GLIDE_ACCENT`` (3),
         ``STRIKE_COMPOUND`` (4), or ``TRANSITION`` (5) (with ``UNVOICED`` = 0).
         Uses slope-aware ramp continuity (preserving steep slides up to 420c/10ms
         when adjacent slopes align) and separates natural 50-70c vibrato from
         true Carnatic kampita (>= 80c local excursion).
Layer 2: Raga-rail-aware fine-grained acoustic-primitive sub-classifier that
         splits stitched blocks at kinematic regime shifts, guards against
         labeling multi-swara sweeps (>= 3 raga swaras or >= 280c multi-degree
         phrases) as single-swara kampita, emits transparent physical telemetry
         (no uncalibrated heuristic confidence percentages), and attaches
         cross-treatise projections and secondary ``is_misrita`` flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import detrend, find_peaks

from core.gamaka.ragas import count_distinct_swaras_crossed, normalize_raga_key
from core.gamaka.taxonomy import (
    MACRO_STATE_META,
    MacroState,
    project_all_lenses,
)

LABEL_SOURCE_HEURISTIC = "heuristic_v021"

_SWARA_LABELS = ("S", "R₁", "R₂", "G₂", "G₃", "M₁", "M₂", "P", "D₁", "D₂", "N₂", "N₃")
_TARA_MAP = {"S": "Ṡ", "R": "Ṙ", "G": "Ġ", "M": "Ṁ", "P": "Ṗ", "D": "Ḋ", "N": "Ṅ"}
_MANDRA_MAP = {"S": "Ṣ", "R": "Ṛ", "G": "G̣", "M": "Ṃ", "P": "P̣", "D": "Ḍ", "N": "Ṇ"}


@dataclass(frozen=True)
class GamakaEvent:
    """Single detected acoustic-primitive gamaka event with transparent physical telemetry."""

    voice: str
    primitive_id: str
    macro_state: int
    macro_key: str
    start_s: float
    end_s: float
    duration_s: float
    start_cents: float
    end_cents: float
    anchor_cents: float
    anchor_swara: str
    delta_cents: float
    excursion_cents: float
    total_span_cents: float
    rate_hz: float
    swaras_crossed: int
    rms_pulses: int
    is_multi_swara: bool
    is_misrita: bool
    confidence: float | None
    label_source: str
    treatise_labels: dict[str, str | None]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GamakaSegmentationResult:
    """Frame-level macro states, macro distribution percentages, and fine-grained events."""

    states: np.ndarray  # int8 shape (T,), values 0..5 (MacroState)
    events: list[GamakaEvent]
    summary: dict[str, float]


def cents_to_carnatic_swara(cents: float) -> str:
    """Map a tonic-normalized cent value to its nearest Carnatic swara label with register dot."""
    if not np.isfinite(cents):
        return "--"
    semi = int(round(cents / 100.0))
    pc = semi % 12
    oct_idx = semi // 12
    base = _SWARA_LABELS[pc]
    head, rest = base[0], base[1:]
    if oct_idx >= 1:
        return f"{_TARA_MAP.get(head, head)}{rest}"
    if oct_idx <= -1:
        return f"{_MANDRA_MAP.get(head, head)}{rest}"
    return base


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _slope_aware_voiced_segments(
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    base_jump_cents: float = 250.0,
    steep_glide_jump_cents: float = 420.0,
) -> list[tuple[int, int]]:
    """Split voiced contours at NaN and discontinuous jumps while preserving steep monotonic slides.

    Allows steps between ``base_jump_cents`` (250c) and ``steep_glide_jump_cents``
    (420c per 10 ms frame) *only* when the adjacent pitch step shares consistent
    slope direction (continuous steep slide like Ṗ -> Ṡ), while breaking isolated
    octave jumps (> 420c) or non-monotonic glitches cleanly.
    """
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
            continue

        step = c[i] - c[i - 1]
        abs_step = abs(step)
        if abs_step <= base_jump_cents:
            continue

        if abs_step <= steep_glide_jump_cents:
            # Keep intact only if adjacent step shares consistent slope direction
            prev_aligned = (i - 2 >= seg_start) and ((c[i - 1] - c[i - 2]) * step > 0.0) and abs(c[i - 1] - c[i - 2]) >= 25.0
            next_aligned = (i + 1 < n) and v[i + 1] and ((c[i + 1] - c[i]) * step > 0.0) and abs(c[i + 1] - c[i]) >= 25.0
            if prev_aligned or next_aligned:
                continue

        segments.append((seg_start, i))
        seg_start = i

    if seg_start is not None:
        segments.append((seg_start, n))
    return segments


def _compute_segment_features(
    c: np.ndarray,
    v: np.ndarray,
    rms_seg: np.ndarray | None,
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Compute sliding-window kinematic + RMS features for Layer 1 Viterbi emissions."""
    n = c.size
    c_smooth = gaussian_filter1d(c, sigma=1.0, mode="nearest") if n >= 5 else c.copy()
    v_smooth = gaussian_filter1d(v, sigma=1.2, mode="nearest") if n >= 5 else v.copy()
    abs_vel_s = uniform_filter1d(np.abs(v_smooth), size=min(15, max(3, n)), mode="nearest")
    # Crisp 90 ms local velocity captures fast steep glides (e.g. 0.12-0.18s Ṗ -> Ṡ drops)
    abs_vel_fast = uniform_filter1d(np.abs(v_smooth), size=min(9, max(3, n)), mode="nearest")

    # Short window (~190 ms) captures crisp glides, accents, and fast tiripa
    w_s = min(19, max(5, n | 1))
    h_s = w_s // 2
    span_s = maximum_filter1d(c_smooth, size=w_s, mode="nearest") - minimum_filter1d(
        c_smooth, size=w_s, mode="nearest"
    )
    idx = np.arange(n)
    i_lo_s = np.clip(idx - h_s, 0, n - 1)
    i_hi_s = np.clip(idx + h_s, 0, n - 1)
    net_disp_s = np.abs(c_smooth[i_hi_s] - c_smooth[i_lo_s])
    mono_s = net_disp_s / (span_s + 1e-6)

    # Compact 110 ms directional ramp window for steep continuous slides (Ṗ -> Ṡ)
    w_r = min(11, max(5, n | 1))
    h_r = w_r // 2
    span_r = maximum_filter1d(c_smooth, size=w_r, mode="nearest") - minimum_filter1d(
        c_smooth, size=w_r, mode="nearest"
    )
    net_disp_r = np.abs(c_smooth[np.clip(idx + h_r, 0, n - 1)] - c_smooth[np.clip(idx - h_r, 0, n - 1)])
    mono_r = net_disp_r / (span_r + 1e-6)

    # Medium window (~450 ms) captures slower andolita (1.2-3.0 Hz) oscillations
    w_m = min(45, max(9, n | 1))
    h_m = w_m // 2
    span_m = maximum_filter1d(c_smooth, size=w_m, mode="nearest") - minimum_filter1d(
        c_smooth, size=w_m, mode="nearest"
    )
    i_lo_m = np.clip(idx - h_m, 0, n - 1)
    i_hi_m = np.clip(idx + h_m, 0, n - 1)
    net_disp_m = np.abs(c_smooth[i_hi_m] - c_smooth[i_lo_m])
    rev_m = 1.0 - np.clip(net_disp_m / (span_m + 1e-6), 0.0, 1.0)

    # Significant velocity sign-changes (ignore micro-jitter below 90 c/s)
    v_sign = np.zeros(n, dtype=np.int8)
    v_sign[v_smooth > 90.0] = 1
    v_sign[v_smooth < -90.0] = -1
    last_s = 0
    for k in range(n):
        if v_sign[k] != 0:
            last_s = int(v_sign[k])
        else:
            v_sign[k] = last_s
    zc = np.zeros(n, dtype=np.float64)
    if n > 1:
        zc[1:] = (v_sign[1:] * v_sign[:-1] < 0).astype(np.float64)

    zc_short = uniform_filter1d(zc, size=w_s, mode="constant") * w_s
    zc_med = uniform_filter1d(zc, size=w_m, mode="constant") * w_m

    # RMS-assisted strike (sphurita/tripuccha) & upper-stress accent (nokku) features
    strike_score = np.zeros(n, dtype=np.float64)
    nokku_score = np.zeros(n, dtype=np.float64)

    if rms_seg is not None and rms_seg.size == n and n >= 12:
        rms_s = gaussian_filter1d(rms_seg.astype(np.float64), sigma=1.5, mode="nearest")
        rms_peaks, _ = find_peaks(rms_s, prominence=0.07, distance=max(6, int(round(0.10 / dt_s))))
        rms_valleys, _ = find_peaks(-rms_s, prominence=0.07, distance=max(6, int(round(0.08 / dt_s))))

        if rms_peaks.size >= 2 and rms_valleys.size >= 1:
            for p_idx in range(rms_peaks.size - 1):
                p1 = int(rms_peaks[p_idx])
                p2 = int(rms_peaks[p_idx + 1])
                gap_s = (p2 - p1) * dt_s
                if 0.12 <= gap_s <= 0.45:
                    between = rms_valleys[(rms_valleys > p1) & (rms_valleys < p2)]
                    if between.size >= 1:
                        lo_w = max(0, p1 - 12)
                        hi_w = min(n, p2 + 16)
                        if abs(c_smooth[p2] - c_smooth[p1]) <= 95.0:
                            v_mid = int(between[0])
                            dip_c = min(c_smooth[p1], c_smooth[p2]) - float(np.min(c_smooth[p1 : p2 + 1]))
                            val_depth = min(rms_s[p1], rms_s[p2]) - float(rms_s[v_mid])
                            if dip_c >= 18.0 or val_depth >= 0.16:
                                strike_score[lo_w:hi_w] = np.maximum(
                                    strike_score[lo_w:hi_w],
                                    min(1.0, 0.68 + 0.008 * dip_c + 0.6 * val_depth),
                                )

        for pk in rms_peaks:
            pk_i = int(pk)
            tail_end = min(n, pk_i + int(round(0.38 / dt_s)))
            if tail_end - pk_i < 12:
                continue
            head_start = max(0, pk_i - int(round(0.10 / dt_s)))
            c_peak = float(np.max(c_smooth[head_start : min(n, pk_i + 8)]))
            tail_slice = c_smooth[min(n - 1, pk_i + int(round(0.16 / dt_s))) : tail_end]
            if tail_slice.size < 5:
                continue
            c_tail = float(np.median(tail_slice))
            tail_std = float(np.std(tail_slice))
            overshoot = c_peak - c_tail
            if overshoot >= 50.0 and tail_std <= 22.0 and zc_med[min(n - 1, pk_i + 6)] <= 1.5:
                nokku_score[head_start:tail_end] = np.maximum(
                    nokku_score[head_start:tail_end],
                    min(1.0, 0.72 + 0.003 * overshoot),
                )

    return {
        "c_smooth": c_smooth,
        "v_smooth": v_smooth,
        "abs_vel_s": abs_vel_s,
        "abs_vel_fast": abs_vel_fast,
        "span_s": span_s,
        "net_disp_s": net_disp_s,
        "mono_s": mono_s,
        "span_r": span_r,
        "net_disp_r": net_disp_r,
        "mono_r": mono_r,
        "span_m": span_m,
        "net_disp_m": net_disp_m,
        "rev_m": rev_m,
        "zc_short": zc_short,
        "zc_med": zc_med,
        "strike_score": strike_score,
        "nokku_score": nokku_score,
    }


def _viterbi_decode_segment(feats: dict[str, np.ndarray]) -> np.ndarray:
    """Run a sticky 5-state Viterbi decoder on a continuous voiced segment."""
    n = feats["c_smooth"].size
    if n == 0:
        return np.empty(0, dtype=np.int8)

    abs_vel = feats["abs_vel_s"]
    abs_vel_fast = feats["abs_vel_fast"]
    span_s = feats["span_s"]
    net_disp_s = feats["net_disp_s"]
    mono_s = feats["mono_s"]
    net_disp_r = feats["net_disp_r"]
    mono_r = feats["mono_r"]
    span_m = feats["span_m"]
    net_disp_m = feats["net_disp_m"]
    rev_m = feats["rev_m"]
    zc_s = feats["zc_short"]
    zc_m = feats["zc_med"]
    strike = feats["strike_score"]
    nokku = feats["nokku_score"]

    # Build smooth emission log-likelihoods for the 5 active states:
    # idx 0: NYASA, 1: OSCILLATION, 2: GLIDE_ACCENT, 3: STRIKE_COMPOUND, 4: TRANSITION
    emit = np.full((n, 5), -3.5, dtype=np.float64)

    # Ultra-fast tiripa micro-flutter (>= 7.0 Hz -> >= 2.6 zero-crossings in 190 ms, >= 40c excursion)
    tiripa_fast = _sigmoid((zc_s - 2.35) / 0.35) * _sigmoid((span_m - 42.0) / 8.0)

    # Steep high-velocity directional ramp (e.g. Ṗ -> Ṡ -500c over 0.14s, |dc_dt| >= 1100 c/s)
    steep_ramp = (
        _sigmoid((mono_r - 0.78) / 0.08)
        * _sigmoid((net_disp_r - 115.0) / 25.0)
        * _sigmoid((abs_vel_fast - 1050.0) / 180.0)
    )

    # 0: NYASA — steady anchor hold; tolerates gentle 50-70c natural bow/vocal vibrato
    # (span_m < 80c and low net drift) while rejecting steep ramps and fast >= 7 Hz tiripa.
    p_nyasa = (
        _sigmoid((78.0 - span_m) / 10.0)
        * _sigmoid((74.0 - span_s) / 10.0)
        * _sigmoid((48.0 - net_disp_m) / 12.0)
        * (1.0 - 0.90 * tiripa_fast)
        * (1.0 - 0.90 * steep_ramp)
        * (1.0 - 0.85 * strike)
        * (1.0 - 0.78 * nokku)
    )
    emit[:, 0] = np.log(np.clip(p_nyasa, 1e-4, 1.0))

    # 1: OSCILLATION — genuine Carnatic kampita/andolita (>= 80c local swing) OR
    # ultra-fast tiripa flutter (>= 7.0 Hz, >= 40c). Gentle 50-70c vibrato stays NYASA.
    osc_reversals = _sigmoid((zc_m - 1.35) / 0.45) * _sigmoid((rev_m - 0.36) / 0.12)
    osc_span = _sigmoid((span_m - 82.0) / 10.0)
    p_osc = (
        np.maximum(osc_reversals * osc_span, tiripa_fast)
        * (1.0 - 0.90 * steep_ramp)
        * (1.0 - 0.85 * strike)
        * (1.0 - 0.80 * nokku)
    )
    emit[:, 1] = np.log(np.clip(p_osc, 1e-4, 1.0))

    # 2: GLIDE_ACCENT — smooth monotonic glide, steep high-velocity slide, or upper-stress nokku
    p_glide = (
        _sigmoid((mono_s - 0.68) / 0.10)
        * _sigmoid((net_disp_s - 52.0) / 18.0)
        * _sigmoid((abs_vel - 190.0) / 70.0)
        * _sigmoid((1.2 - zc_s) / 0.35)
    )
    p_glide_accent = np.maximum(np.maximum(p_glide, steep_ramp), nokku) * (1.0 - 0.70 * strike)
    emit[:, 2] = np.log(np.clip(p_glide_accent, 1e-4, 1.0))

    # 3: STRIKE_COMPOUND — multi-pulse RMS valleys / lower-dip repeated swara strikes
    p_strike = _sigmoid((strike - 0.45) / 0.12)
    emit[:, 3] = np.log(np.clip(p_strike, 1e-4, 1.0))

    # 4: TRANSITION — modest fallback for brief ambiguous connectors
    emit[:, 4] = -1.95

    # Sticky transition matrix (rows = prev state, cols = next state)
    stay_probs = np.array([0.94, 0.95, 0.86, 0.92, 0.72], dtype=np.float64)
    trans = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        off = (1.0 - stay_probs[i]) / 4.0
        trans[i, :] = np.log(off)
        trans[i, i] = np.log(stay_probs[i])

    # Forward Viterbi DP
    dp = np.empty((n, 5), dtype=np.float64)
    bp = np.zeros((n, 5), dtype=np.int8)
    dp[0] = emit[0]

    for t in range(1, n):
        scores = dp[t - 1][:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        dp[t] = scores[best_prev, np.arange(5)] + emit[t]
        bp[t] = best_prev

    # Backtrack
    path_idx = np.empty(n, dtype=np.int8)
    path_idx[n - 1] = int(np.argmax(dp[n - 1]))
    for t in range(n - 2, -1, -1):
        path_idx[t] = bp[t + 1, path_idx[t + 1]]

    states = (path_idx + 1).astype(np.int8)
    return _cleanup_micro_runs(states)


def _cleanup_micro_runs(states: np.ndarray) -> np.ndarray:
    """Merge tiny flickering runs into adjacent macro states (minimum-duration cleanup)."""
    out = states.copy()
    n = out.size
    if n < 6:
        return out

    min_len_map = {
        int(MacroState.NYASA): 12,
        int(MacroState.OSCILLATION): 14,
        int(MacroState.GLIDE_ACCENT): 8,
        int(MacroState.STRIKE_COMPOUND): 10,
        int(MacroState.TRANSITION): 5,
    }

    for _ in range(2):
        runs: list[tuple[int, int, int]] = []
        s = 0
        for i in range(1, n):
            if out[i] != out[s]:
                runs.append((s, i, int(out[s])))
                s = i
        runs.append((s, n, int(out[s])))
        if len(runs) <= 1:
            break

        changed = False
        for r_idx, (a, b, st) in enumerate(runs):
            if (b - a) < min_len_map.get(st, 8):
                left_st = runs[r_idx - 1][2] if r_idx > 0 else None
                right_st = runs[r_idx + 1][2] if r_idx + 1 < len(runs) else None
                if left_st is not None and right_st is not None:
                    if left_st == right_st:
                        target = left_st
                    else:
                        left_len = runs[r_idx - 1][1] - runs[r_idx - 1][0]
                        right_len = runs[r_idx + 1][1] - runs[r_idx + 1][0]
                        target = left_st if left_len >= right_len else right_st
                else:
                    target = left_st if left_st is not None else right_st
                if target is not None and target != st:
                    out[a:b] = target
                    changed = True
        if not changed:
            break

    return out


def _estimate_local_osc_rate(c_seg: np.ndarray, fs: float) -> tuple[float, float]:
    """Estimate oscillation frequency (Hz) and peak-to-peak excursion (cents) of a segment."""
    n = c_seg.size
    if n < 12:
        return 0.0, 0.0
    osc = detrend(c_seg, type="linear")
    win = np.hanning(n)
    n_fft = max(8192, 1 << int(np.ceil(np.log2(n * 8))))
    spec = np.abs(np.fft.rfft(osc * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    band = (freqs >= 1.0) & (freqs <= 12.0)
    if not np.any(band):
        return 0.0, 0.0
    b_idx = np.flatnonzero(band)
    p_local = int(b_idx[int(np.argmax(spec[b_idx]))])
    if 0 < p_local < spec.size - 1:
        y0, y1, y2 = spec[p_local - 1], spec[p_local], spec[p_local + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    rate_hz = float((p_local + delta) * (fs / float(n_fft)))

    period = fs / max(rate_hz, 1.0)
    min_dist = max(2, int(round(0.45 * period)))
    pks, _ = find_peaks(osc, distance=min_dist, prominence=10.0)
    trs, _ = find_peaks(-osc, distance=min_dist, prominence=10.0)
    if pks.size >= 1 and trs.size >= 1:
        p2p = float(np.median(osc[pks]) - np.median(osc[trs]))
    else:
        p2p = float(np.percentile(osc, 95.0) - np.percentile(osc, 5.0))
    return rate_hz, max(0.0, p2p)


def _split_oscillation_regimes(c_seg: np.ndarray, fs: float) -> list[tuple[int, int]]:
    """Sub-segment long stitched oscillation blocks when anchor swara or rate regime shifts."""
    n = c_seg.size
    if n < int(round(1.1 * fs)):
        return [(0, n)]

    win_n = int(round(0.55 * fs))
    hop_n = int(round(0.10 * fs))
    regimes: list[tuple[int, int, float]] = []

    for start in range(0, n - win_n + 1, hop_n):
        sub = c_seg[start : start + win_n]
        rate_hz, _ = _estimate_local_osc_rate(sub, fs)
        anchor = float(np.median(sub))
        if rate_hz >= 6.8:
            reg = 2  # tiripa
        elif rate_hz >= 2.85:
            reg = 1  # kampita
        else:
            reg = 0  # andolita / plavita
        regimes.append((start + win_n // 2, reg, anchor))

    if len(regimes) < 3:
        return [(0, n)]

    reg_arr = np.array([r[1] for r in regimes], dtype=np.int32)
    anc_arr = np.array([r[2] for r in regimes], dtype=np.float64)
    smooth_reg = reg_arr.copy()
    for i in range(1, len(reg_arr) - 1):
        if reg_arr[i - 1] == reg_arr[i + 1]:
            smooth_reg[i] = reg_arr[i - 1]

    splits = [0]
    min_sub = int(round(0.45 * fs))
    for i in range(1, len(regimes)):
        rate_changed = smooth_reg[i] != smooth_reg[i - 1]
        anchor_jumped = abs(anc_arr[i] - anc_arr[i - 1]) >= 75.0
        if rate_changed or anchor_jumped:
            cand = regimes[i][0]
            if cand - splits[-1] >= min_sub and (n - cand) >= min_sub:
                splits.append(cand)
    splits.append(n)
    return [(splits[k], splits[k + 1]) for k in range(len(splits) - 1)]


def _split_glide_block(c_seg: np.ndarray, v_seg: np.ndarray, fs: float) -> list[tuple[int, int]]:
    """Sub-segment stitched glide/accent blocks at clear velocity minima or sign reversals."""
    n = c_seg.size
    if n < int(round(0.42 * fs)):
        return [(0, n)]

    v_s = gaussian_filter1d(v_seg, sigma=1.8, mode="nearest")
    abs_v = np.abs(v_s)
    min_sub = int(round(0.16 * fs))

    sign_changes = np.flatnonzero(v_s[1:] * v_s[:-1] < 0)
    for sc in sign_changes:
        idx = int(sc) + 1
        if idx >= min_sub and (n - idx) >= min_sub:
            if abs(c_seg[idx] - c_seg[0]) >= 60.0 and abs(c_seg[-1] - c_seg[idx]) >= 60.0:
                return [(0, idx), (idx, n)]

    if n >= int(round(0.48 * fs)):
        interior = abs_v[min_sub : n - min_sub]
        if interior.size > 0:
            v_min_rel = int(np.argmin(interior))
            v_min_idx = min_sub + v_min_rel
            left_peak = float(np.max(abs_v[:v_min_idx]))
            right_peak = float(np.max(abs_v[v_min_idx:]))
            valley = float(abs_v[v_min_idx])
            if valley < 0.48 * min(left_peak, right_peak) and min(left_peak, right_peak) > 350.0:
                return [(0, v_min_idx), (v_min_idx, n)]

    return [(0, n)]


def _count_rms_pulses(rms_seg: np.ndarray | None, dt_s: float) -> int:
    if rms_seg is None or rms_seg.size < 6:
        return 0
    rms_s = gaussian_filter1d(rms_seg.astype(np.float64), sigma=1.5, mode="nearest")
    pks, _ = find_peaks(rms_s, prominence=0.07, distance=max(6, int(round(0.10 / dt_s))))
    return int(pks.size)


def _classify_primitive(
    macro_state: int,
    c_seg: np.ndarray,
    v_seg: np.ndarray,
    rms_seg: np.ndarray | None,
    dt_s: float,
    *,
    raga_key: str = "chromatic",
) -> tuple[str, int, float, float, float, int, int, bool]:
    """Classify a contiguous macro sub-segment with raga-rail multi-swara & vibrato guards.

    Returns ``(primitive_id, final_macro_state, rate_hz, excursion_c, total_span_c,
    swaras_crossed, rms_pulses, is_multi_swara)``.
    """
    n = c_seg.size
    fs = 1.0 / dt_s
    dur_s = float(n) * dt_s
    start_c = float(np.median(c_seg[: min(3, n)]))
    end_c = float(np.median(c_seg[-min(3, n) :]))
    delta_c = end_c - start_c
    abs_delta = abs(delta_c)
    total_span_c = (
        float(np.percentile(c_seg, 95.0) - np.percentile(c_seg, 5.0))
        if n >= 6
        else (float(np.max(c_seg) - np.min(c_seg)) if n else 0.0)
    )
    swaras_crossed = count_distinct_swaras_crossed(c_seg, raga=raga_key)
    rms_pulses = _count_rms_pulses(rms_seg, dt_s)

    diffs = np.diff(c_seg)
    path_len = float(np.sum(np.abs(diffs))) if diffs.size else 0.0
    mono_ratio = abs_delta / (path_len + 1e-6) if path_len > 1e-6 else 0.0

    # --- 1. NYASA ---
    if macro_state == int(MacroState.NYASA):
        return "nyasa", int(MacroState.NYASA), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False

    # --- 2. OSCILLATION (with Vibrato Floor & Raga-Rail Multi-Swara Guard) ---
    if macro_state == int(MacroState.OSCILLATION):
        rate_hz, p2p_c = _estimate_local_osc_rate(c_seg, fs)
        cycles = dur_s * rate_hz

        # Multi-Swara Guard: a sweeping contour crossing >= 3 raga swaras (with span >= 240c)
        # or spanning >= 280c across multiple scale degrees is NOT single-swara kampita.
        is_multi_swara = (swaras_crossed >= 3 and total_span_c >= 240.0) or (
            total_span_c >= 280.0 and swaras_crossed >= 2
        )
        if is_multi_swara:
            prim = "murchana" if mono_ratio >= 0.55 else "vali_kurula"
            return (
                prim,
                int(MacroState.STRIKE_COMPOUND),
                rate_hz,
                p2p_c,
                total_span_c,
                swaras_crossed,
                rms_pulses,
                True,
            )

        # Tiripa strictly requires ultra-fast >= 7.0 Hz, >= 40c excursion, and >= 3 cycles
        if rate_hz >= 7.0 and p2p_c >= 40.0 and p2p_c <= 130.0 and cycles >= 3.0:
            return "tiripa", int(MacroState.OSCILLATION), rate_hz, p2p_c, total_span_c, swaras_crossed, rms_pulses, False

        # Natural Vibrato & Gliding-Ripple Guard: true kampita/andolita unconditionally
        # requires >= 80c local detrended oscillation. Segments below 80c are either
        # monotonic glides (if |delta| >= 80c) or held notes with natural vibrato (NYASA).
        if p2p_c < 80.0:
            if abs_delta >= 350.0:
                return "dhalu", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, swaras_crossed >= 3
            if delta_c >= 80.0:
                return "etrajaru", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, False
            if delta_c <= -80.0:
                return "irakkajaru", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, False
            return "nyasa", int(MacroState.NYASA), 0.0, p2p_c, total_span_c, swaras_crossed, rms_pulses, False

        osc = detrend(c_seg, type="linear")
        half = max(4, n // 2)
        first_std = float(np.std(osc[:half])) + 1e-6
        second_std = float(np.std(osc[half:]))
        tail_std = float(np.std(c_seg[-max(4, n // 3) :]))
        decay_ratio = second_std / first_std

        if dur_s >= 0.65 and decay_ratio < 0.42 and tail_std < 18.0 and first_std >= 22.0:
            return "lina", int(MacroState.OSCILLATION), rate_hz, p2p_c, total_span_c, swaras_crossed, rms_pulses, False
        if dur_s >= 1.85 and rate_hz < 1.75:
            return "plavita", int(MacroState.OSCILLATION), rate_hz, p2p_c, total_span_c, swaras_crossed, rms_pulses, False
        if 1.0 <= rate_hz < 3.0:
            return "andolita", int(MacroState.OSCILLATION), rate_hz, p2p_c, total_span_c, swaras_crossed, rms_pulses, False
        return "kampita", int(MacroState.OSCILLATION), rate_hz, p2p_c, total_span_c, swaras_crossed, rms_pulses, False

    # --- 3. GLIDE_ACCENT ---
    if macro_state == int(MacroState.GLIDE_ACCENT):
        # Multi-swara non-monotonic curved sweep (e.g. down-and-up 430c curl across 3+ swaras)
        # belongs to STRIKE_COMPOUND (vali_kurula), not a subtle single-swara accent.
        if swaras_crossed >= 3 and total_span_c >= 240.0 and mono_ratio < 0.55:
            return (
                "vali_kurula",
                int(MacroState.STRIKE_COMPOUND),
                0.0,
                total_span_c,
                total_span_c,
                swaras_crossed,
                rms_pulses,
                True,
            )

        max_idx = int(np.argmax(c_seg))
        peak_above_end = float(np.max(c_seg)) - end_c
        peak_above_start = float(np.max(c_seg)) - start_c
        tail_std = float(np.std(c_seg[-max(4, int(round(0.35 * n))) :]))
        peak_speed = float(np.max(np.abs(v_seg))) if v_seg.size else 0.0

        rms_head = float(np.max(rms_seg[: max(4, n // 2)])) if rms_seg is not None else 0.5
        rms_tail = float(np.mean(rms_seg[-max(4, n // 3) :])) if rms_seg is not None else 0.5
        has_rms_attack = (rms_seg is not None) and (rms_head >= rms_tail * 1.15)
        has_rms_fall = (rms_seg is not None) and (rms_tail <= rms_head * 0.78)

        # Wide multi-swara leap/glide (>= 350c)
        if abs_delta >= 350.0:
            return "dhalu", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, True

        # Nokku: single sharp upper-stress attack with RMS accent settling cleanly onto anchor
        if (
            peak_above_end >= 55.0
            and max_idx <= int(round(0.50 * n))
            and tail_std <= 24.0
            and (has_rms_attack or (abs_delta < 120.0 and peak_above_end >= 75.0))
        ):
            return "nokku", int(MacroState.GLIDE_ACCENT), 0.0, peak_above_end, total_span_c, swaras_crossed, rms_pulses, False

        # Smooth ascending / descending glides (+80c .. <350c / -80c .. >-350c)
        if delta_c >= 80.0:
            return "etrajaru", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, False
        if delta_c <= -80.0:
            if has_rms_fall and abs_delta < 180.0:
                return "namita", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, False
            return "irakkajaru", int(MacroState.GLIDE_ACCENT), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, False

        # Brief ornamental accents (< 80c net displacement)
        if dur_s <= 0.34 and total_span_c >= 90.0 and peak_speed >= 1600.0:
            return "ravai_khandippu", int(MacroState.GLIDE_ACCENT), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        if peak_above_start >= 40.0 and dur_s <= 0.38:
            return "orikkai", int(MacroState.GLIDE_ACCENT), 0.0, peak_above_start, total_span_c, swaras_crossed, rms_pulses, False
        if delta_c <= -25.0 and has_rms_fall:
            return "namita", int(MacroState.GLIDE_ACCENT), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        if delta_c <= -25.0:
            return "odukkal", int(MacroState.GLIDE_ACCENT), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        return (
            ("etrajaru" if delta_c >= 0 else "irakkajaru"),
            int(MacroState.GLIDE_ACCENT),
            0.0,
            total_span_c,
            total_span_c,
            swaras_crossed,
            rms_pulses,
            False,
        )

    # --- 4. STRIKE_COMPOUND ---
    if macro_state == int(MacroState.STRIKE_COMPOUND):
        anchor = float(np.median(c_seg))
        lower_dip = anchor - float(np.min(c_seg))
        is_multi = (swaras_crossed >= 3 and total_span_c >= 240.0) or (total_span_c >= 280.0 and swaras_crossed >= 2)

        if is_multi:
            prim = "murchana" if mono_ratio >= 0.55 else "vali_kurula"
            return prim, int(MacroState.STRIKE_COMPOUND), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, True
        if rms_pulses >= 3 and abs_delta < 110.0:
            return "tripuccha", int(MacroState.STRIKE_COMPOUND), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        if (rms_pulses == 2 or lower_dip >= 22.0) and abs_delta < 95.0:
            return "sphurita", int(MacroState.STRIKE_COMPOUND), 0.0, max(lower_dip, total_span_c), total_span_c, swaras_crossed, rms_pulses, False
        if delta_c >= 220.0 and dur_s >= 0.35:
            return "murchana", int(MacroState.STRIKE_COMPOUND), 0.0, abs_delta, total_span_c, swaras_crossed, rms_pulses, swaras_crossed >= 3
        if delta_c >= 50.0:
            return "ahata", int(MacroState.STRIKE_COMPOUND), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        if delta_c <= -50.0:
            return "pratyahata", int(MacroState.STRIKE_COMPOUND), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False
        return "vali_kurula", int(MacroState.STRIKE_COMPOUND), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False

    # --- 5. TRANSITION ---
    return "transition", int(MacroState.TRANSITION), 0.0, total_span_c, total_span_c, swaras_crossed, rms_pulses, False


def segment_gamakas(
    times_s: np.ndarray,
    cents: np.ndarray,
    dc_dt: np.ndarray,
    voiced: np.ndarray,
    rms: np.ndarray | None = None,
    *,
    voice: str = "vocal",
    raga: str | None = None,
    max_jump_cents: float = 250.0,
) -> GamakaSegmentationResult:
    """Run raga-aware two-tier macro Viterbi + fine-grained gamaka segmentation.

    Args:
        times_s: 1-D timestamp grid in seconds (typically 10 ms hop).
        cents: 1-D tonic-normalized cent contour (NaN where unvoiced).
        dc_dt: 1-D pitch velocity in cents/sec.
        voiced: 1-D boolean voicing mask.
        rms: Optional 1-D normalized ``[0, 1]`` RMS loudness envelope on the same grid.
        voice: Voice identifier (``"vocal"`` or ``"violin"``).
        raga: Optional raga key (e.g. ``"shanmukhapriya"``, ``"thodi"``); defaults to ``"chromatic"``.
        max_jump_cents: Base discontinuous jump threshold (steep monotonic slides up to 420c are preserved).

    Returns:
        :class:`GamakaSegmentationResult` with frame states, summary percentages, and events.
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.nan_to_num(np.asarray(dc_dt, dtype=np.float64), nan=0.0)
    mask = np.asarray(voiced, dtype=bool) & np.isfinite(c)
    rms_arr = np.asarray(rms, dtype=np.float64) if rms is not None else None
    raga_key = normalize_raga_key(raga)

    n = t.size
    dt_s = float(np.median(np.diff(t))) if n >= 2 else 0.01
    fs = 1.0 / max(dt_s, 1e-6)

    states = np.zeros(n, dtype=np.int8)
    raw_events: list[GamakaEvent] = []

    for seg_start, seg_end in _slope_aware_voiced_segments(
        c, mask, base_jump_cents=max_jump_cents, steep_glide_jump_cents=420.0
    ):
        seg_len = seg_end - seg_start
        if seg_len < 4:
            continue

        c_seg = c[seg_start:seg_end]
        v_seg = v[seg_start:seg_end]
        r_seg = rms_arr[seg_start:seg_end] if rms_arr is not None else None

        feats = _compute_segment_features(c_seg, v_seg, r_seg, dt_s)
        seg_states = _viterbi_decode_segment(feats)
        states[seg_start:seg_end] = seg_states

        run_start = 0
        macro_runs: list[tuple[int, int, int]] = []
        for idx in range(1, seg_len):
            if seg_states[idx] != seg_states[run_start]:
                macro_runs.append((run_start, idx, int(seg_states[run_start])))
                run_start = idx
        macro_runs.append((run_start, seg_len, int(seg_states[run_start])))

        for r_a, r_b, m_state in macro_runs:
            sub_c = c_seg[r_a:r_b]
            sub_v = v_seg[r_a:r_b]

            if m_state == int(MacroState.OSCILLATION):
                sub_spans = _split_oscillation_regimes(sub_c, fs)
            elif m_state == int(MacroState.GLIDE_ACCENT):
                sub_spans = _split_glide_block(sub_c, sub_v, fs)
            else:
                sub_spans = [(0, r_b - r_a)]

            for sa, sb in sub_spans:
                g_a = seg_start + r_a + sa
                g_b = seg_start + r_a + sb
                dur_s = float(g_b - g_a) * dt_s

                min_dur = 0.14 if m_state in (int(MacroState.NYASA), int(MacroState.OSCILLATION)) else 0.08
                if dur_s < min_dur:
                    continue

                ev_c = c[g_a:g_b]
                ev_v = v[g_a:g_b]
                ev_r = rms_arr[g_a:g_b] if rms_arr is not None else None

                (
                    prim_id,
                    final_macro,
                    rate_hz,
                    exc_c,
                    total_span_c,
                    swaras_crossed,
                    rms_pulses,
                    is_multi_swara,
                ) = _classify_primitive(m_state, ev_c, ev_v, ev_r, dt_s, raga_key=raga_key)

                # Keep frame-level macro ribbon synchronized when Layer 2 guards reclassify
                # vibrato holds -> NYASA or multi-swara sweeps -> STRIKE_COMPOUND.
                if final_macro != m_state:
                    states[g_a:g_b] = final_macro

                s_c = float(np.median(ev_c[: min(3, ev_c.size)]))
                e_c = float(np.median(ev_c[-min(3, ev_c.size) :]))
                anchor_c = float(np.median(ev_c))

                raw_events.append(
                    GamakaEvent(
                        voice=voice,
                        primitive_id=prim_id,
                        macro_state=final_macro,
                        macro_key=MACRO_STATE_META[final_macro]["key"],
                        start_s=round(float(t[g_a]), 3),
                        end_s=round(float(t[min(n - 1, g_b - 1)] + dt_s), 3),
                        duration_s=round(dur_s, 3),
                        start_cents=round(s_c, 1),
                        end_cents=round(e_c, 1),
                        anchor_cents=round(anchor_c, 1),
                        anchor_swara=cents_to_carnatic_swara(anchor_c),
                        delta_cents=round(e_c - s_c, 1),
                        excursion_cents=round(exc_c, 1),
                        total_span_cents=round(total_span_c, 1),
                        rate_hz=round(rate_hz, 2),
                        swaras_crossed=int(swaras_crossed),
                        rms_pulses=int(rms_pulses),
                        is_multi_swara=bool(is_multi_swara),
                        is_misrita=False,
                        confidence=None,
                        label_source=LABEL_SOURCE_HEURISTIC,
                        treatise_labels=project_all_lenses(prim_id),
                    )
                )

    primary_macros = {
        int(MacroState.NYASA),
        int(MacroState.OSCILLATION),
        int(MacroState.GLIDE_ACCENT),
        int(MacroState.STRIKE_COMPOUND),
    }
    misrita_flags = [False] * len(raw_events)
    for i in range(len(raw_events) - 1):
        ev_a = raw_events[i]
        ev_b = raw_events[i + 1]
        if (
            ev_a.macro_state in primary_macros
            and ev_b.macro_state in primary_macros
            and ev_a.macro_state != ev_b.macro_state
            and (ev_b.start_s - ev_a.end_s) <= 0.060
        ):
            misrita_flags[i] = True
            misrita_flags[i + 1] = True

    events = [
        GamakaEvent(
            voice=ev.voice,
            primitive_id=ev.primitive_id,
            macro_state=ev.macro_state,
            macro_key=ev.macro_key,
            start_s=ev.start_s,
            end_s=ev.end_s,
            duration_s=ev.duration_s,
            start_cents=ev.start_cents,
            end_cents=ev.end_cents,
            anchor_cents=ev.anchor_cents,
            anchor_swara=ev.anchor_swara,
            delta_cents=ev.delta_cents,
            excursion_cents=ev.excursion_cents,
            total_span_cents=ev.total_span_cents,
            rate_hz=ev.rate_hz,
            swaras_crossed=ev.swaras_crossed,
            rms_pulses=ev.rms_pulses,
            is_multi_swara=ev.is_multi_swara,
            is_misrita=flag,
            confidence=ev.confidence,
            label_source=ev.label_source,
            treatise_labels=ev.treatise_labels,
        )
        for ev, flag in zip(raw_events, misrita_flags)
    ]

    summary = summarize_macro_states(states)
    return GamakaSegmentationResult(states=states, events=events, summary=summary)


def summarize_macro_states(states: np.ndarray) -> dict[str, float]:
    """Compute voiced-frame macro percentages across the 5 active gamaka states."""
    st = np.asarray(states, dtype=np.int8)
    voiced_total = int(np.count_nonzero(st > 0))
    if voiced_total == 0:
        return {
            "nyasa_pct": 0.0,
            "oscillation_pct": 0.0,
            "glide_accent_pct": 0.0,
            "strike_compound_pct": 0.0,
            "transition_pct": 0.0,
            "voiced_frames": 0,
        }
    return {
        "nyasa_pct": round(100.0 * float(np.count_nonzero(st == int(MacroState.NYASA))) / voiced_total, 2),
        "oscillation_pct": round(100.0 * float(np.count_nonzero(st == int(MacroState.OSCILLATION))) / voiced_total, 2),
        "glide_accent_pct": round(100.0 * float(np.count_nonzero(st == int(MacroState.GLIDE_ACCENT))) / voiced_total, 2),
        "strike_compound_pct": round(100.0 * float(np.count_nonzero(st == int(MacroState.STRIKE_COMPOUND))) / voiced_total, 2),
        "transition_pct": round(100.0 * float(np.count_nonzero(st == int(MacroState.TRANSITION))) / voiced_total, 2),
        "voiced_frames": voiced_total,
    }


def extract_gamaka_events(
    times_s: np.ndarray,
    cents: np.ndarray,
    dc_dt: np.ndarray,
    voiced: np.ndarray,
    rms: np.ndarray | None = None,
    *,
    voice: str = "vocal",
    raga: str | None = None,
    max_jump_cents: float = 250.0,
) -> list[GamakaEvent]:
    """Convenience wrapper returning the fine-grained :class:`GamakaEvent` list."""
    return segment_gamakas(
        times_s,
        cents,
        dc_dt,
        voiced,
        rms=rms,
        voice=voice,
        raga=raga,
        max_jump_cents=max_jump_cents,
    ).events

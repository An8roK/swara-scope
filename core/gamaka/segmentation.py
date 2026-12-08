"""Two-tier kinematic + RMS gamaka segmentation engine for SwaraScope v0.2.0.

Layer 1: Pure-NumPy sticky 5-state Viterbi macro decoder assigning every voiced
         10 ms frame to ``NYASA`` (1), ``OSCILLATION`` (2), ``GLIDE_ACCENT`` (3),
         ``STRIKE_COMPOUND`` (4), or ``TRANSITION`` (5) (with ``UNVOICED`` = 0).
Layer 2: Fine-grained acoustic-primitive sub-classifier that splits stitched
         same-macro blocks at kinematic regime shifts and classifies each event
         into one of the observable primitives in :mod:`core.gamaka.taxonomy`,
         attaching cross-treatise projections and secondary ``is_misrita`` flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import detrend, find_peaks

from core.gamaka.kampita import continuous_voiced_segments
from core.gamaka.taxonomy import (
    MACRO_STATE_META,
    MacroState,
    project_all_lenses,
)

_SWARA_LABELS = ("S", "R₁", "R₂", "G₂", "G₃", "M₁", "M₂", "P", "D₁", "D₂", "N₂", "N₃")
_TARA_MAP = {"S": "Ṡ", "R": "Ṙ", "G": "Ġ", "M": "Ṁ", "P": "Ṗ", "D": "Ḋ", "N": "Ṅ"}
_MANDRA_MAP = {"S": "Ṣ", "R": "Ṛ", "G": "G̣", "M": "Ṃ", "P": "P̣", "D": "Ḍ", "N": "Ṇ"}

_ACTIVE_STATES = (
    int(MacroState.NYASA),
    int(MacroState.OSCILLATION),
    int(MacroState.GLIDE_ACCENT),
    int(MacroState.STRIKE_COMPOUND),
    int(MacroState.TRANSITION),
)


@dataclass(frozen=True)
class GamakaEvent:
    """Single detected acoustic-primitive gamaka event with cross-treatise labels."""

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
    rate_hz: float
    confidence: float
    is_misrita: bool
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
    # Propagate last non-zero sign so zero-plateaus between half-cycles count cleanly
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

        # Mark multi-pulse strike neighborhoods where 2+ RMS peaks bracket a clear valley
        # on a near-repeated swara anchor (net displacement < 90c across the strike span).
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
                        # Confirm repeated/paired anchor (not a long continuous multi-cycle kampita)
                        if abs(c_smooth[p2] - c_smooth[p1]) <= 95.0:
                            # Check for lower-neighbor micro-dip OR distinct amplitude valley
                            v_mid = int(between[0])
                            dip_c = min(c_smooth[p1], c_smooth[p2]) - float(np.min(c_smooth[p1 : p2 + 1]))
                            val_depth = min(rms_s[p1], rms_s[p2]) - float(rms_s[v_mid])
                            if dip_c >= 18.0 or val_depth >= 0.16:
                                strike_score[lo_w:hi_w] = np.maximum(
                                    strike_score[lo_w:hi_w],
                                    min(1.0, 0.68 + 0.008 * dip_c + 0.6 * val_depth),
                                )

        # Detect nokku-like single upper-stress attacks: sharp RMS peak coinciding with
        # an upper pitch excursion (>= +50c above settling tail) that descends monotonically
        # onto a steady anchor without rebounding into periodic oscillation.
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
            # Nokku settles cleanly (low tail_std, few zero-crossings after drop)
            if overshoot >= 50.0 and tail_std <= 22.0 and zc_med[min(n - 1, pk_i + 6)] <= 1.5:
                nokku_score[head_start:tail_end] = np.maximum(
                    nokku_score[head_start:tail_end],
                    min(1.0, 0.72 + 0.003 * overshoot),
                )

    return {
        "c_smooth": c_smooth,
        "v_smooth": v_smooth,
        "abs_vel_s": abs_vel_s,
        "span_s": span_s,
        "net_disp_s": net_disp_s,
        "mono_s": mono_s,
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
    span_s = feats["span_s"]
    net_disp_s = feats["net_disp_s"]
    mono_s = feats["mono_s"]
    span_m = feats["span_m"]
    rev_m = feats["rev_m"]
    zc_s = feats["zc_short"]
    zc_m = feats["zc_med"]
    strike = feats["strike_score"]
    nokku = feats["nokku_score"]

    # Build smooth emission log-likelihoods for the 5 active states:
    # idx 0: NYASA, 1: OSCILLATION, 2: GLIDE_ACCENT, 3: STRIKE_COMPOUND, 4: TRANSITION
    emit = np.full((n, 5), -3.5, dtype=np.float64)

    # 0: NYASA — low velocity, low short & medium span (allowing natural human
    # breath micro-drift on karvai holds), no strike/nokku burst.
    p_nyasa = (
        _sigmoid((210.0 - abs_vel) / 50.0)
        * _sigmoid((46.0 - span_s) / 12.0)
        * _sigmoid((72.0 - span_m) / 16.0)
        * (1.0 - 0.85 * strike)
        * (1.0 - 0.75 * nokku)
    )
    emit[:, 0] = np.log(np.clip(p_nyasa, 1e-4, 1.0))

    # 1: OSCILLATION — genuine pitch reversals (zc >= 1.5 in 450ms or fast zc in 190ms)
    # with meaningful oscillation span and non-monotonic reversal ratio.
    osc_reversals = np.maximum(
        _sigmoid((zc_m - 1.35) / 0.45) * _sigmoid((rev_m - 0.36) / 0.12),
        _sigmoid((zc_s - 1.15) / 0.35),
    )
    osc_span = _sigmoid((span_m - 46.0) / 12.0)
    p_osc = osc_reversals * osc_span * (1.0 - 0.85 * strike) * (1.0 - 0.80 * nokku)
    emit[:, 1] = np.log(np.clip(p_osc, 1e-4, 1.0))

    # 2: GLIDE_ACCENT — strong monotonic displacement OR upper-stress nokku attack
    p_glide = (
        _sigmoid((mono_s - 0.68) / 0.10)
        * _sigmoid((net_disp_s - 48.0) / 18.0)
        * _sigmoid((abs_vel - 190.0) / 70.0)
        * _sigmoid((1.2 - zc_s) / 0.35)
    )
    p_glide_accent = np.maximum(p_glide, nokku) * (1.0 - 0.70 * strike)
    emit[:, 2] = np.log(np.clip(p_glide_accent, 1e-4, 1.0))

    # 3: STRIKE_COMPOUND — multi-pulse RMS valleys / lower-dip repeated swara strikes
    p_strike = _sigmoid((strike - 0.45) / 0.12)
    emit[:, 3] = np.log(np.clip(p_strike, 1e-4, 1.0))

    # 4: TRANSITION — modest fallback for brief ambiguous connectors
    emit[:, 4] = -1.85

    # Sticky transition matrix (rows = prev state, cols = next state)
    stay_probs = np.array([0.94, 0.95, 0.87, 0.92, 0.72], dtype=np.float64)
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
        scores = dp[t - 1][:, None] + trans  # (5, 5)
        best_prev = np.argmax(scores, axis=0)
        dp[t] = scores[best_prev, np.arange(5)] + emit[t]
        bp[t] = best_prev

    # Backtrack
    path_idx = np.empty(n, dtype=np.int8)
    path_idx[n - 1] = int(np.argmax(dp[n - 1]))
    for t in range(n - 2, -1, -1):
        path_idx[t] = bp[t + 1, path_idx[t + 1]]

    # Map indices 0..4 -> MacroState values 1..5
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
                    # Prefer matching neighbor, else longer neighbor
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

    # Robust crest-to-trough excursion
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
    regimes: list[tuple[int, int, float]] = []  # (center_idx, rate_regime_id, anchor_cents)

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

    # Smooth regime labels slightly (3-point median) to avoid single-hop flicker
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

    # Check for clear direction reversal (e.g. ascending glide followed by descending accent)
    sign_changes = np.flatnonzero(v_s[1:] * v_s[:-1] < 0)
    for sc in sign_changes:
        idx = int(sc) + 1
        if idx >= min_sub and (n - idx) >= min_sub:
            if abs(c_seg[idx] - c_seg[0]) >= 60.0 and abs(c_seg[-1] - c_seg[idx]) >= 60.0:
                return [(0, idx), (idx, n)]

    # Check for an internal velocity valley (e.g. etrajaru -> brief inflection -> wide dhalu)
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


def _classify_primitive(
    macro_state: int,
    c_seg: np.ndarray,
    v_seg: np.ndarray,
    rms_seg: np.ndarray | None,
    dt_s: float,
) -> tuple[str, float, float, float]:
    """Classify a contiguous macro sub-segment into ``(primitive_id, confidence, rate_hz, excursion_c)``."""
    n = c_seg.size
    fs = 1.0 / dt_s
    dur_s = float(n) * dt_s
    start_c = float(np.median(c_seg[: min(4, n)]))
    end_c = float(np.median(c_seg[-min(4, n) :]))
    delta_c = end_c - start_c
    abs_delta = abs(delta_c)
    span_c = float(np.max(c_seg) - np.min(c_seg)) if n else 0.0

    # --- 1. NYASA ---
    if macro_state == int(MacroState.NYASA):
        std_c = float(np.std(c_seg))
        conf = float(np.clip(1.0 - std_c / 40.0, 0.50, 0.98))
        return "nyasa", conf, 0.0, span_c

    # --- 2. OSCILLATION ---
    if macro_state == int(MacroState.OSCILLATION):
        rate_hz, p2p_c = _estimate_local_osc_rate(c_seg, fs)
        osc = detrend(c_seg, type="linear")
        half = max(4, n // 2)
        first_std = float(np.std(osc[:half])) + 1e-6
        second_std = float(np.std(osc[half:]))
        tail_std = float(np.std(c_seg[-max(4, n // 3) :]))
        decay_ratio = second_std / first_std

        if dur_s >= 0.65 and decay_ratio < 0.42 and tail_std < 18.0 and first_std >= 18.0:
            return "lina", 0.80, rate_hz, p2p_c
        if rate_hz >= 7.0 and p2p_c <= 130.0:
            return "tiripa", float(np.clip(0.75 + 0.04 * (rate_hz - 7.0), 0.72, 0.96)), rate_hz, p2p_c
        if dur_s >= 1.85 and rate_hz < 1.75:
            return "plavita", 0.82, rate_hz, p2p_c
        if 1.0 <= rate_hz < 3.0:
            return "andolita", float(np.clip(0.75 + 0.002 * p2p_c, 0.72, 0.95)), rate_hz, p2p_c
        return "kampita", float(np.clip(0.76 + 0.0015 * p2p_c, 0.72, 0.96)), rate_hz, p2p_c

    # --- 3. GLIDE_ACCENT ---
    if macro_state == int(MacroState.GLIDE_ACCENT):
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
            return "dhalu", float(np.clip(0.80 + 0.0003 * (abs_delta - 350.0), 0.80, 0.96)), 0.0, abs_delta

        # Nokku: single sharp upper-stress attack with RMS accent settling cleanly onto anchor
        if (
            peak_above_end >= 55.0
            and max_idx <= int(round(0.50 * n))
            and tail_std <= 24.0
            and (has_rms_attack or (abs_delta < 120.0 and peak_above_end >= 75.0))
        ):
            return "nokku", 0.86 if has_rms_attack else 0.76, 0.0, peak_above_end

        # Smooth ascending / descending glides (+80c .. <350c / -80c .. >-350c)
        if delta_c >= 80.0:
            return "etrajaru", float(np.clip(0.78 + 0.0006 * delta_c, 0.75, 0.95)), 0.0, abs_delta
        if delta_c <= -80.0:
            if has_rms_fall and abs_delta < 180.0:
                return "namita", 0.78, 0.0, abs_delta
            return "irakkajaru", float(np.clip(0.78 + 0.0006 * abs_delta, 0.75, 0.95)), 0.0, abs_delta

        # Brief ornamental accents (< 80c net displacement)
        if dur_s <= 0.34 and span_c >= 90.0 and peak_speed >= 1600.0:
            return "ravai_khandippu", 0.74, 0.0, span_c
        if peak_above_start >= 40.0 and dur_s <= 0.38:
            return "orikkai", 0.75, 0.0, peak_above_start
        if delta_c <= -25.0 and has_rms_fall:
            return "namita", 0.74, 0.0, span_c
        if delta_c <= -25.0:
            return "odukkal", 0.72, 0.0, span_c
        return ("etrajaru" if delta_c >= 0 else "irakkajaru"), 0.65, 0.0, span_c

    # --- 4. STRIKE_COMPOUND ---
    if macro_state == int(MacroState.STRIKE_COMPOUND):
        n_pulses = 0
        if rms_seg is not None and rms_seg.size == n:
            rms_s = gaussian_filter1d(rms_seg.astype(np.float64), sigma=1.5, mode="nearest")
            pks, _ = find_peaks(rms_s, prominence=0.07, distance=max(6, int(round(0.10 / dt_s))))
            n_pulses = int(pks.size)

        anchor = float(np.median(c_seg))
        lower_dip = anchor - float(np.min(c_seg))
        if n_pulses >= 3 and abs_delta < 110.0:
            return "tripuccha", 0.85, 0.0, span_c
        if (n_pulses == 2 or lower_dip >= 22.0) and abs_delta < 95.0:
            return "sphurita", 0.88 if (n_pulses == 2 and lower_dip >= 22.0) else 0.78, 0.0, max(lower_dip, span_c)
        if delta_c >= 220.0 and dur_s >= 0.35:
            return "murchana", 0.75, 0.0, abs_delta
        if delta_c >= 50.0:
            return "ahata", 0.76, 0.0, span_c
        if delta_c <= -50.0:
            return "pratyahata", 0.76, 0.0, span_c
        return "vali_kurula", 0.74, 0.0, span_c

    # --- 5. TRANSITION ---
    return "transition", 0.65, 0.0, span_c


def segment_gamakas(
    times_s: np.ndarray,
    cents: np.ndarray,
    dc_dt: np.ndarray,
    voiced: np.ndarray,
    rms: np.ndarray | None = None,
    *,
    voice: str = "vocal",
    max_jump_cents: float = 250.0,
) -> GamakaSegmentationResult:
    """Run two-tier macro Viterbi + fine-grained acoustic-primitive segmentation.

    Args:
        times_s: 1-D timestamp grid in seconds (typically 10 ms hop).
        cents: 1-D tonic-normalized cent contour (NaN where unvoiced).
        dc_dt: 1-D pitch velocity in cents/sec.
        voiced: 1-D boolean voicing mask.
        rms: Optional 1-D normalized ``[0, 1]`` RMS loudness envelope on the same grid.
        voice: Voice identifier (``"vocal"`` or ``"violin"``).
        max_jump_cents: Break continuous pitch runs at jumps exceeding this threshold.

    Returns:
        :class:`GamakaSegmentationResult` with frame states, summary percentages, and events.
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.nan_to_num(np.asarray(dc_dt, dtype=np.float64), nan=0.0)
    mask = np.asarray(voiced, dtype=bool) & np.isfinite(c)
    rms_arr = np.asarray(rms, dtype=np.float64) if rms is not None else None

    n = t.size
    dt_s = float(np.median(np.diff(t))) if n >= 2 else 0.01
    fs = 1.0 / max(dt_s, 1e-6)

    states = np.zeros(n, dtype=np.int8)
    raw_events: list[GamakaEvent] = []

    for seg_start, seg_end in continuous_voiced_segments(c, mask, max_jump_cents=max_jump_cents):
        seg_len = seg_end - seg_start
        if seg_len < 4:
            continue

        c_seg = c[seg_start:seg_end]
        v_seg = v[seg_start:seg_end]
        r_seg = rms_arr[seg_start:seg_end] if rms_arr is not None else None

        feats = _compute_segment_features(c_seg, v_seg, r_seg, dt_s)
        seg_states = _viterbi_decode_segment(feats)
        states[seg_start:seg_end] = seg_states

        # Extract contiguous macro runs inside this voiced segment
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

            # Sub-segment stitched same-macro gestures at internal regime boundaries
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

                # Filter noisy micro-blips per spec
                min_dur = 0.14 if m_state in (int(MacroState.NYASA), int(MacroState.OSCILLATION)) else 0.08
                if dur_s < min_dur:
                    continue

                ev_c = c[g_a:g_b]
                ev_v = v[g_a:g_b]
                ev_r = rms_arr[g_a:g_b] if rms_arr is not None else None

                prim_id, conf, rate_hz, exc_c = _classify_primitive(m_state, ev_c, ev_v, ev_r, dt_s)
                s_c = float(np.median(ev_c[: min(3, ev_c.size)]))
                e_c = float(np.median(ev_c[-min(3, ev_c.size) :]))
                anchor_c = float(np.median(ev_c))

                raw_events.append(
                    GamakaEvent(
                        voice=voice,
                        primitive_id=prim_id,
                        macro_state=m_state,
                        macro_key=MACRO_STATE_META[m_state]["key"],
                        start_s=round(float(t[g_a]), 3),
                        end_s=round(float(t[min(n - 1, g_b - 1)] + dt_s), 3),
                        duration_s=round(dur_s, 3),
                        start_cents=round(s_c, 1),
                        end_cents=round(e_c, 1),
                        anchor_cents=round(anchor_c, 1),
                        anchor_swara=cents_to_carnatic_swara(anchor_c),
                        delta_cents=round(e_c - s_c, 1),
                        excursion_cents=round(exc_c, 1),
                        rate_hz=round(rate_hz, 2),
                        confidence=round(conf, 3),
                        is_misrita=False,
                        treatise_labels=project_all_lenses(prim_id),
                    )
                )

    # Tag secondary is_misrita compound flag whenever distinct primary macro families
    # (Nyasa / Oscillation / Glide & Accent / Strike & Compound) chain within <= 60 ms.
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
            rate_hz=ev.rate_hz,
            confidence=ev.confidence,
            is_misrita=flag,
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
        max_jump_cents=max_jump_cents,
    ).events

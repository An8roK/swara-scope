"""Pure context-aware ML feature builder for SwaraScope v0.7.0.

Strictly UI- and ML-framework-free (stdlib + numpy + core/ only):
combines the 19 instrument-invariant pitch kinematics (``PITCH_ONLY_FEATURE_KEYS``)
with 6 chronological musical-context features computed per ``(clip_id, voice)``
sequence, with strict finite sanitization and zero label leakage.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from core.gamaka_clusters import FEATURE_DISPLAY_LABELS, PITCH_ONLY_FEATURE_KEYS, REQUIRED_SPAN_FEATURES

CONTEXT_FEATURE_KEYS: tuple[str, ...] = (
    "prev_gap_s",
    "next_gap_s",
    "prev_pitch_jump_cents",
    "next_pitch_jump_cents",
    "prev_span_dur_s",
    "next_span_dur_s",
)

ML_FEATURE_KEYS: tuple[str, ...] = PITCH_ONLY_FEATURE_KEYS + CONTEXT_FEATURE_KEYS

ML_FEATURE_DISPLAY_LABELS: dict[str, str] = {
    **FEATURE_DISPLAY_LABELS,
    "prev_gap_s": "Prev Gap (s)",
    "next_gap_s": "Next Gap (s)",
    "prev_pitch_jump_cents": "Prev Jump (¢)",
    "next_pitch_jump_cents": "Next Jump (¢)",
    "prev_span_dur_s": "Prev Dur (s)",
    "next_span_dur_s": "Next Dur (s)",
}


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _span_start_end_times(sp: dict[str, Any]) -> tuple[float, float]:
    t0 = _finite_or_none(sp.get("t_start"))
    if t0 is None:
        t0 = _finite_or_none(sp.get("start_s"))
    t1 = _finite_or_none(sp.get("t_end"))
    if t1 is None:
        t1 = _finite_or_none(sp.get("end_s"))
    t0_f = 0.0 if t0 is None else t0
    t1_f = t0_f if t1 is None else t1
    return t0_f, t1_f


def _span_boundary_cents(sp: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return ``(start_cents, end_cents)`` from span metadata when available."""
    sc = _finite_or_none(sp.get("start_cents"))
    ec = _finite_or_none(sp.get("end_cents"))
    if sc is None and ec is None:
        anc = _finite_or_none(sp.get("anchor_cents"))
        if anc is not None:
            feats = sp.get("features") if isinstance(sp.get("features"), dict) else {}
            net = _finite_or_none(feats.get("net_delta_cents")) or 0.0
            sc = anc - 0.5 * net
            ec = anc + 0.5 * net
    elif sc is None:
        sc = ec
    elif ec is None:
        ec = sc
    return sc, ec


def compute_span_context_features(spans: Sequence[dict[str, Any]]) -> list[dict[str, float]]:
    """Compute the 6 chronological boundary/context features per span within each ``(clip_id, voice)``."""
    n = len(spans)
    out: list[dict[str, float]] = [
        {
            "prev_gap_s": 2.0,
            "next_gap_s": 2.0,
            "prev_pitch_jump_cents": 0.0,
            "next_pitch_jump_cents": 0.0,
            "prev_span_dur_s": 0.0,
            "next_span_dur_s": 0.0,
        }
        for _ in range(n)
    ]

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, sp in enumerate(spans):
        cid = str(sp.get("clip_id") or "")
        voice = str(sp.get("voice") or "vocal")
        groups[(cid, voice)].append(idx)

    for idxs in groups.values():
        # Order chronologically by (t_start, t_end) within each (clip_id, voice)
        ordered = sorted(idxs, key=lambda i: _span_start_end_times(spans[i]))
        m = len(ordered)
        times = [_span_start_end_times(spans[i]) for i in ordered]
        bounds = [_span_boundary_cents(spans[i]) for i in ordered]
        durs = [max(0.0, t1 - t0) for t0, t1 in times]

        for pos, orig_idx in enumerate(ordered):
            t0, t1 = times[pos]
            sc, ec = bounds[pos]
            ctx = out[orig_idx]

            # Predecessor context
            if pos > 0:
                _, prev_t1 = times[pos - 1]
                _, prev_ec = bounds[pos - 1]
                raw_gap = max(0.0, t0 - prev_t1)
                prev_gap = min(2.0, raw_gap)
                ctx["prev_gap_s"] = round(prev_gap, 4)
                if raw_gap <= 1.0:
                    ctx["prev_span_dur_s"] = round(durs[pos - 1], 4)
                    if sc is not None and prev_ec is not None:
                        ctx["prev_pitch_jump_cents"] = round(float(sc - prev_ec), 2)

            # Successor context
            if pos + 1 < m:
                next_t0, _ = times[pos + 1]
                next_sc, _ = bounds[pos + 1]
                raw_gap = max(0.0, next_t0 - t1)
                next_gap = min(2.0, raw_gap)
                ctx["next_gap_s"] = round(next_gap, 4)
                if raw_gap <= 1.0:
                    ctx["next_span_dur_s"] = round(durs[pos + 1], 4)
                    if ec is not None and next_sc is not None:
                        ctx["next_pitch_jump_cents"] = round(float(next_sc - ec), 2)

    return out


def build_contextual_feature_matrix(
    spans: Sequence[dict[str, Any]],
    *,
    min_duration_s: float = 0.08,
    mad_clip: float = 6.0,
    clip_bounds: Sequence[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, tuple[str, ...], list[int]]:
    """Build a strictly finite ``(N_valid, 25)`` contextual pitch-kinematic feature matrix.

    Returns ``(X, feature_names, valid_indices)`` where ``valid_indices[row]`` indexes back
    into ``spans``. Never inspects ground-truth or heuristic label fields (zero label leakage).
    """
    n_feat = len(ML_FEATURE_KEYS)
    if not spans:
        return np.empty((0, n_feat), dtype=np.float64), ML_FEATURE_KEYS, []

    ctx_list = compute_span_context_features(spans)
    valid_indices: list[int] = []
    rows: list[list[float]] = []

    for idx, sp in enumerate(spans):
        feats = sp.get("features")
        if not isinstance(feats, dict):
            continue

        t0, t1 = _span_start_end_times(sp)
        dur_f = _finite_or_none(feats.get("duration_s"))
        if dur_f is None:
            dur_f = t1 - t0
        if dur_f < min_duration_s:
            continue

        req_ok = True
        for rk in REQUIRED_SPAN_FEATURES:
            if _finite_or_none(feats.get(rk)) is None:
                req_ok = False
                break
        if not req_ok:
            continue

        ctx = ctx_list[idx]
        row: list[float] = []
        for k in PITCH_ONLY_FEATURE_KEYS:
            fv = _finite_or_none(feats.get(k))
            row.append(math.nan if fv is None else fv)
        for k in CONTEXT_FEATURE_KEYS:
            fv = _finite_or_none(ctx.get(k))
            row.append(0.0 if fv is None else fv)

        valid_indices.append(idx)
        rows.append(row)

    if not rows:
        return np.empty((0, n_feat), dtype=np.float64), ML_FEATURE_KEYS, []

    mat = np.asarray(rows, dtype=np.float64)

    # Column-wise median imputation + robust +/-6 sigma MAD clipping for finite stability
    for j in range(n_feat):
        col = mat[:, j]
        finite_mask = np.isfinite(col)
        if not np.all(finite_mask):
            med_imp = float(np.median(col[finite_mask])) if np.any(finite_mask) else 0.0
            col[~finite_mask] = med_imp

        if clip_bounds is not None and j < len(clip_bounds):
            lo, hi = clip_bounds[j]
            col = np.clip(col, float(lo), float(hi))
        else:
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med)))
            if mad > 1e-9:
                sigma = 1.4826 * mad
                col = np.clip(col, med - mad_clip * sigma, med + mad_clip * sigma)
            else:
                c_std = float(np.std(col))
                if c_std > 1e-9:
                    c_mean = float(np.mean(col))
                    col = np.clip(col, c_mean - mad_clip * c_std, c_mean + mad_clip * c_std)
        mat[:, j] = col

    # Final defensive finiteness guarantee
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, ML_FEATURE_KEYS, valid_indices

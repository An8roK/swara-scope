"""Raga Grammar & Microtonal Analytics Engine for SwaraScope v0.3 (Part 1).

Pure headless DSP/statistics module (stdlib + numpy + scipy only) computing:
1. Kampita-suppressed macro-velocity via edge-extrapolated Gaussian smoothing.
2. Exact periodic octave-folded KDE (all, ascent, descent) on a 2-cent grid.
3. Per-swara circular Voronoi micro-profiles (residence %, mode offset,
   ascent-vs-descent directional shift, and interquartile footprint width).
4. Phrase-bounded, glitch-filtered Sanchara transition matrices & top trigrams.
5. Windowed S/P tonic drift monitor respecting varjya-P (Panchama-less) ragas.

All outputs report raw physical units (cents, %, counts, seconds) with ``None``
whenever sample counts are insufficient — never fabricated zeros or heuristic
scores — and guarantee finite JSON-safe values.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

KDE_STEP_CENTS = 2.0
KDE_GRID_CENTS = np.arange(0.0, 1200.0, KDE_STEP_CENTS, dtype=np.float64)


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    """Return a finite Python float (optionally rounded), or ``None`` if non-finite."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _circular_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """Signed circular distance from ``b`` to ``a`` modulo 1200 cents in ``[-600, +600)``."""
    return ((a - b + 600.0) % 1200.0) - 600.0


def _linear_slope(values: np.ndarray) -> float:
    """Ordinary least-squares slope (units per sample) over a 1D finite segment."""
    n = values.size
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    xm = 0.5 * (n - 1)
    dx = x - xm
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        return 0.0
    ym = float(np.mean(values))
    return float(np.dot(dx, values - ym) / denom)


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
class SwaraMicroProfile:
    """Microtonal intonation statistics for a single raga scale degree."""

    swara: str
    rail_cents: float
    n_frames: int
    residence_pct: float
    mode_offset_cents: float | None
    dir_shift_cents: float | None
    footprint_iqr_cents: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "swara": self.swara,
            "rail_cents": _safe_float(self.rail_cents, 2),
            "n_frames": int(self.n_frames),
            "residence_pct": _safe_float(self.residence_pct, 2) or 0.0,
            "mode_offset_cents": _safe_float(self.mode_offset_cents, 2),
            "dir_shift_cents": _safe_float(self.dir_shift_cents, 2),
            "footprint_iqr_cents": _safe_float(self.footprint_iqr_cents, 2),
        }


@dataclass(frozen=True)
class SancharaTrigram:
    """Recurring 3-swara melodic motif with occurrence count and time spans."""

    phrase: tuple[str, str, str]
    count: int
    timestamps: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": list(self.phrase),
            "count": int(self.count),
            "timestamps": [
                [round(float(t0), 3), round(float(t1), 3)]
                for t0, t1 in self.timestamps
            ],
        }


@dataclass(frozen=True)
class SancharaMatrix:
    """First-order swara transition counts, row-normalized probabilities, and top trigrams."""

    swaras: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]
    probs: tuple[tuple[float, ...], ...]
    top_trigrams: tuple[SancharaTrigram, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "swaras": list(self.swaras),
            "counts": [list(row) for row in self.counts],
            "probs": [[round(float(p), 4) for p in row] for row in self.probs],
            "top_trigrams": [tg.to_dict() for tg in self.top_trigrams],
        }


@dataclass(frozen=True)
class TonicDriftPoint:
    """Windowed median tonic drift measured from S (and P when present in raga)."""

    t_sec: float
    drift_cents: float
    n_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_sec": _safe_float(self.t_sec, 2),
            "drift_cents": _safe_float(self.drift_cents, 2),
            "n_frames": int(self.n_frames),
        }


@dataclass(frozen=True)
class RagaProfileResult:
    """Complete deterministic raga grammar & microtonal profile for a voice contour."""

    raga: str
    voice: str
    hop_ms: float
    n_frames: int
    n_voiced: int
    kde_grid_cents: tuple[float, ...]
    kde_all: tuple[float, ...]
    kde_ascent: tuple[float, ...]
    kde_descent: tuple[float, ...]
    swara_profiles: tuple[SwaraMicroProfile, ...]
    sanchara: SancharaMatrix
    tonic_drift: tuple[TonicDriftPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "raga": self.raga,
            "voice": self.voice,
            "hop_ms": _safe_float(self.hop_ms, 3),
            "n_frames": int(self.n_frames),
            "n_voiced": int(self.n_voiced),
            "kde_grid_cents": [round(float(x), 1) for x in self.kde_grid_cents],
            "kde_all": [round(float(x), 8) for x in self.kde_all],
            "kde_ascent": [round(float(x), 8) for x in self.kde_ascent],
            "kde_descent": [round(float(x), 8) for x in self.kde_descent],
            "swara_profiles": [sp.to_dict() for sp in self.swara_profiles],
            "sanchara": self.sanchara.to_dict(),
            "tonic_drift": [pt.to_dict() for pt in self.tonic_drift],
        }


def _normalize_rails(
    rails: Mapping[str, float] | Sequence[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Sort swara rail definitions by cent value modulo 1200 cents."""
    items = list(rails.items()) if isinstance(rails, Mapping) else list(rails)
    normalized = [(str(name), float(val) % 1200.0) for name, val in items]
    normalized.sort(key=lambda kv: kv[1])
    return normalized


def _compute_macro_velocity(
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    hop_ms: float,
    macro_sigma_ms: float = 90.0,
) -> np.ndarray:
    """Compute kampita-suppressed macro pitch velocity (cents/sec) per frame.

    Linearly extrapolates contiguous voiced boundaries before Gaussian smoothing
    so phrase edges do not flatten toward zero slope.
    """
    n = cents.size
    macro_vel = np.full(n, np.nan, dtype=np.float64)
    hop_s = hop_ms / 1000.0
    sigma_frames = macro_sigma_ms / hop_ms

    for start, end in _contiguous_runs(voiced):
        seg_len = end - start
        if seg_len < 5:
            macro_vel[start:end] = 0.0
            continue

        seg = cents[start:end]
        pad = min(int(round(3.0 * sigma_frames)), seg_len - 1)
        if pad > 0:
            # Fit linear trend across ~3*sigma edge window so fast kampita cycles
            # average out and do not bias the extrapolated boundary slope.
            fit_len = min(seg_len, max(5, pad + 1))
            slope_l = _linear_slope(seg[:fit_len])
            slope_r = _linear_slope(seg[-fit_len:])
            left_pad = seg[0] + slope_l * np.arange(-pad, 0, dtype=np.float64)
            right_pad = seg[-1] + slope_r * np.arange(1, pad + 1, dtype=np.float64)
            extended = np.concatenate([left_pad, seg, right_pad])
            smoothed = gaussian_filter1d(extended, sigma=sigma_frames, mode="nearest")[pad : pad + seg_len]
        else:
            smoothed = gaussian_filter1d(seg, sigma=sigma_frames, mode="nearest")

        macro_vel[start:end] = np.gradient(smoothed, hop_s)

    return macro_vel


def _compute_periodic_folded_kde(
    cents_subset: np.ndarray,
    *,
    sigma_cents: float = 10.0,
) -> np.ndarray:
    """Exact circularly wrapped 1-cent KDE sampled on ``[0, 2, ..., 1198]`` (unit area)."""
    if cents_subset.size == 0:
        return np.zeros(KDE_GRID_CENTS.size, dtype=np.float64)

    bins = np.floor(np.mod(cents_subset, 1200.0) + 0.5).astype(np.int64) % 1200
    counts = np.bincount(bins, minlength=1200).astype(np.float64)
    smoothed = gaussian_filter1d(counts, sigma=float(sigma_cents), mode="wrap")
    sampled = smoothed[::2].copy()
    area = float(np.sum(sampled) * KDE_STEP_CENTS)
    if area > 0.0 and math.isfinite(area):
        sampled /= area
    else:
        sampled.fill(0.0)
    return sampled


def _find_circular_kde_peaks(kde_all: np.ndarray) -> np.ndarray:
    """Return all true circular local-maximum bin indices of ``kde_all`` via 3x tiling."""
    g = int(kde_all.size)
    if g < 3 or float(np.max(kde_all)) <= 0.0:
        return np.empty(0, dtype=np.int64)
    kde_3 = np.concatenate([kde_all, kde_all, kde_all])
    raw_peaks, _ = find_peaks(kde_3)
    central = raw_peaks[(raw_peaks >= g) & (raw_peaks < 2 * g)] - g
    return np.unique(central.astype(np.int64))


def _voronoi_band_peak_offset(
    kde_all: np.ndarray,
    circular_peaks: np.ndarray,
    band_mask: np.ndarray,
    rail_cents: float,
    swara_signed_diffs: np.ndarray,
) -> float | None:
    """Circular cent offset from ``rail_cents`` to the true KDE peak in its Voronoi band.

    Prevents neighbor-tail spillover across Voronoi edges by selecting only among
    verified circular local maxima inside ``band_mask``. When no interior local
    maximum exists (e.g., sparse swara buried in a dominant neighbor's monotonic
    skirt), falls back honestly to the empirical median offset of frames assigned
    to that swara.
    """
    if swara_signed_diffs.size == 0:
        return None

    in_band_peaks = circular_peaks[band_mask[circular_peaks]] if circular_peaks.size > 0 else np.empty(0, dtype=np.int64)
    if in_band_peaks.size == 0:
        return float(np.median(swara_signed_diffs))

    best_idx = int(in_band_peaks[int(np.argmax(kde_all[in_band_peaks]))])
    peak_val = float(kde_all[best_idx])
    if peak_val <= 0.0 or not math.isfinite(peak_val):
        return float(np.median(swara_signed_diffs))

    # Sub-bin circular parabolic refinement around the verified interior local maximum
    n_grid = kde_all.size
    y0 = float(kde_all[(best_idx - 1) % n_grid])
    y1 = peak_val
    y2 = float(kde_all[(best_idx + 1) % n_grid])
    delta_bins = 0.0
    if y1 >= y0 and y1 >= y2 and (y1 > y0 or y1 > y2):
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            delta_bins = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    peak_cents = (float(KDE_GRID_CENTS[best_idx]) + delta_bins * KDE_STEP_CENTS) % 1200.0
    return float(_circular_diff(peak_cents, rail_cents))


def _compute_sanchara_matrix(
    frame_swara: np.ndarray,
    voiced: np.ndarray,
    swara_names: list[str],
    *,
    hop_ms: float,
    phrase_gap_ms: float = 250.0,
    min_run_ms: float = 35.0,
    top_n_trigrams: int = 10,
) -> SancharaMatrix:
    """Build phrase-bounded, glitch-filtered first-order transition matrix and top trigrams."""
    k = len(swara_names)
    counts = np.zeros((k, k), dtype=np.int64)
    trigram_spans: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)

    n = frame_swara.size
    hop_s = hop_ms / 1000.0

    # Split clip into phrases wherever an unvoiced gap strictly exceeds phrase_gap_ms
    gap_splits: list[tuple[int, int]] = [
        (s, e)
        for s, e in _contiguous_runs(~voiced)
        if (e - s) * hop_ms > phrase_gap_ms
    ]
    phrases: list[tuple[int, int]] = []
    cursor = 0
    for g_start, g_end in gap_splits:
        if g_start > cursor:
            phrases.append((cursor, g_start))
        cursor = g_end
    if cursor < n:
        phrases.append((cursor, n))

    for p_start, p_end in phrases:
        seg = frame_swara[p_start:p_end]
        if seg.size == 0:
            continue

        # Run-length encode assigned swara indices within this phrase
        raw_runs: list[tuple[int, int, int]] = []
        run_val = int(seg[0])
        run_s = p_start
        for offset in range(1, seg.size):
            val = int(seg[offset])
            if val != run_val:
                raw_runs.append((run_val, run_s, p_start + offset))
                run_val = val
                run_s = p_start + offset
        raw_runs.append((run_val, run_s, p_end))

        # Drop unassigned/transit runs (-1) and fleeting runs < min_run_ms
        filtered_runs = [
            (sw_idx, r_s, r_e)
            for sw_idx, r_s, r_e in raw_runs
            if sw_idx >= 0 and (r_e - r_s) * hop_ms >= min_run_ms
        ]
        if not filtered_runs:
            continue

        # Merge consecutive identical swaras left adjacent after glitch removal (zero self-loops)
        merged_runs: list[tuple[int, int, int]] = [filtered_runs[0]]
        for sw_idx, r_s, r_e in filtered_runs[1:]:
            prev_idx, prev_s, _ = merged_runs[-1]
            if sw_idx == prev_idx:
                merged_runs[-1] = (prev_idx, prev_s, r_e)
            else:
                merged_runs.append((sw_idx, r_s, r_e))

        # Accumulate first-order transitions
        for i in range(len(merged_runs) - 1):
            a_idx = merged_runs[i][0]
            b_idx = merged_runs[i + 1][0]
            counts[a_idx, b_idx] += 1

        # Accumulate 3-swara trigrams with exact time spans
        for i in range(len(merged_runs) - 2):
            r0, r1, r2 = merged_runs[i], merged_runs[i + 1], merged_runs[i + 2]
            key = (swara_names[r0[0]], swara_names[r1[0]], swara_names[r2[0]])
            trigram_spans[key].append((r0[1] * hop_s, r2[2] * hop_s))

    # Row-normalize counts into probabilities (rounded to 4 decimals; 0.0 for zero rows)
    probs_rows: list[tuple[float, ...]] = []
    for r in range(k):
        row_sum = int(np.sum(counts[r]))
        if row_sum > 0:
            probs_rows.append(tuple(round(float(counts[r, c]) / row_sum, 4) for c in range(k)))
        else:
            probs_rows.append(tuple(0.0 for _ in range(k)))

    sorted_trigrams = sorted(
        trigram_spans.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )[:top_n_trigrams]

    top_trigrams = tuple(
        SancharaTrigram(
            phrase=phrase,
            count=len(spans),
            timestamps=tuple((round(t0, 3), round(t1, 3)) for t0, t1 in spans),
        )
        for phrase, spans in sorted_trigrams
    )

    return SancharaMatrix(
        swaras=tuple(swara_names),
        counts=tuple(tuple(int(x) for x in row) for row in counts),
        probs=tuple(probs_rows),
        top_trigrams=top_trigrams,
    )


def _compute_tonic_drift(
    cents: np.ndarray,
    voiced: np.ndarray,
    sorted_rails: list[tuple[str, float]],
    *,
    hop_ms: float,
    window_s: float = 10.0,
    band_cents: float = 50.0,
    min_frames: int = 10,
) -> tuple[TonicDriftPoint, ...]:
    """Track windowed median tonic drift using S (0c) and optionally P (700c) anchors."""
    n = cents.size
    if n == 0:
        return ()

    hop_s = hop_ms / 1000.0
    times = np.arange(n, dtype=np.float64) * hop_s
    dur_s = float(n * hop_s)

    # Include P (700c) as a secondary anchor only if the raga actually contains Panchama
    has_p = any(abs(float(_circular_diff(rc, 700.0))) <= 15.0 for _, rc in sorted_rails)

    points: list[TonicDriftPoint] = []
    n_windows = int(math.ceil(dur_s / window_s))
    for w_idx in range(n_windows):
        w_start = w_idx * window_s
        w_end = (w_idx + 1) * window_s
        in_win = voiced & (times >= w_start) & (times < w_end)
        if not np.any(in_win):
            continue

        folded_w = np.mod(cents[in_win], 1200.0)
        s_off = _circular_diff(folded_w, 0.0)
        anchor_offsets = [s_off[np.abs(s_off) <= band_cents]]
        if has_p:
            p_off = _circular_diff(folded_w, 700.0)
            anchor_offsets.append(p_off[np.abs(p_off) <= band_cents])

        combined = np.concatenate(anchor_offsets) if anchor_offsets else np.empty(0, dtype=np.float64)
        if combined.size < min_frames:
            continue

        t_mid = 0.5 * (w_start + min(w_end, dur_s))
        points.append(
            TonicDriftPoint(
                t_sec=round(float(t_mid), 2),
                drift_cents=round(float(np.median(combined)), 2),
                n_frames=int(combined.size),
            )
        )

    return tuple(points)


def compute_raga_profile(
    cents: np.ndarray,
    rails: Mapping[str, float] | Sequence[tuple[str, float]],
    *,
    raga: str = "unknown",
    voice: str = "vocal",
    hop_ms: float = 10.0,
    macro_sigma_ms: float = 90.0,
    vel_threshold_cps: float = 120.0,
    kde_sigma_cents: float = 10.0,
    max_rail_dist_cents: float = 75.0,
    min_dir_frames: int = 5,
    min_iqr_frames: int = 4,
    phrase_gap_ms: float = 250.0,
    min_run_ms: float = 35.0,
    top_n_trigrams: int = 10,
    drift_window_s: float = 10.0,
    drift_band_cents: float = 50.0,
    min_drift_frames: int = 10,
) -> RagaProfileResult:
    """Compute a complete deterministic raga grammar & microtonal profile.

    Parameters
    ----------
    cents:
        1D tonic-normalized pitch contour in cents (``NaN`` / non-finite = unvoiced).
    rails:
        Mapping ``{swara_name: cents_mod_1200}`` or sequence of ``(swara, cents)`` pairs.
    raga:
        Canonical raga identifier for metadata reporting.
    voice:
        Voice label (``"vocal"`` or ``"violin"``).
    hop_ms:
        Frame hop interval in milliseconds (default ``10.0``).
    """
    if hop_ms <= 0.0 or not math.isfinite(hop_ms):
        raise ValueError(f"hop_ms must be a positive finite number, got {hop_ms!r}")

    cents_arr = np.asarray(cents, dtype=np.float64).reshape(-1)
    n_frames = int(cents_arr.size)
    voiced = np.isfinite(cents_arr)
    n_voiced = int(np.sum(voiced))

    sorted_rails = _normalize_rails(rails)
    swara_names = [name for name, _ in sorted_rails]
    rail_vals = np.asarray([val for _, val in sorted_rails], dtype=np.float64)
    k = len(sorted_rails)

    # Stage 1: Kampita-suppressed macro-velocity & directional classification
    macro_vel = _compute_macro_velocity(
        cents_arr,
        voiced,
        hop_ms=hop_ms,
        macro_sigma_ms=macro_sigma_ms,
    )
    ascent_mask = voiced & np.isfinite(macro_vel) & (macro_vel >= vel_threshold_cps)
    descent_mask = voiced & np.isfinite(macro_vel) & (macro_vel <= -vel_threshold_cps)

    # Stage 2: Exact periodic folded KDE on 2-cent circular grid [0, 2, ..., 1198]
    kde_all = _compute_periodic_folded_kde(cents_arr[voiced], sigma_cents=kde_sigma_cents)
    kde_ascent = _compute_periodic_folded_kde(cents_arr[ascent_mask], sigma_cents=kde_sigma_cents)
    kde_descent = _compute_periodic_folded_kde(cents_arr[descent_mask], sigma_cents=kde_sigma_cents)

    # Stage 3: Circular Voronoi swara assignment (capped at +/- max_rail_dist_cents) & micro-profiles
    frame_swara = np.full(n_frames, -1, dtype=np.int64)
    frame_signed_diff = np.full(n_frames, np.nan, dtype=np.float64)

    if n_voiced > 0 and k > 0:
        voiced_idxs = np.flatnonzero(voiced)
        folded_v = np.mod(cents_arr[voiced_idxs], 1200.0)
        diffs_v = _circular_diff(folded_v[:, None], rail_vals[None, :])
        nearest_k = np.argmin(np.abs(diffs_v), axis=1)
        nearest_signed = diffs_v[np.arange(n_voiced), nearest_k]
        within_cap = np.abs(nearest_signed) <= max_rail_dist_cents

        assigned_k = np.where(within_cap, nearest_k, -1)
        frame_swara[voiced_idxs] = assigned_k
        frame_signed_diff[voiced_idxs[within_cap]] = nearest_signed[within_cap]

    # Precompute circular Voronoi bands & true circular local maxima on the 2-cent KDE grid
    circular_peaks = _find_circular_kde_peaks(kde_all)
    if k > 0:
        grid_diffs = _circular_diff(KDE_GRID_CENTS[:, None], rail_vals[None, :])
        grid_nearest = np.argmin(np.abs(grid_diffs), axis=1)
        grid_abs_dist = np.abs(grid_diffs[np.arange(KDE_GRID_CENTS.size), grid_nearest])
    else:
        grid_nearest = np.empty(0, dtype=np.int64)
        grid_abs_dist = np.empty(0, dtype=np.float64)

    profiles: list[SwaraMicroProfile] = []
    for idx, (sw_name, rail_c) in enumerate(sorted_rails):
        k_mask = frame_swara == idx
        k_count = int(np.sum(k_mask))
        residence_pct = (100.0 * k_count / float(n_voiced)) if n_voiced > 0 else 0.0

        if k_count == 0:
            mode_offset = None
            dir_shift = None
            iqr = None
        else:
            band_mask = (grid_nearest == idx) & (grid_abs_dist <= max_rail_dist_cents)
            mode_offset = _voronoi_band_peak_offset(
                kde_all,
                circular_peaks,
                band_mask,
                rail_c,
                frame_signed_diff[k_mask],
            )

            asc_diffs = frame_signed_diff[k_mask & ascent_mask]
            desc_diffs = frame_signed_diff[k_mask & descent_mask]
            if asc_diffs.size >= min_dir_frames and desc_diffs.size >= min_dir_frames:
                dir_shift = float(np.median(asc_diffs) - np.median(desc_diffs))
            else:
                dir_shift = None

            if k_count >= min_iqr_frames:
                q75, q25 = np.percentile(frame_signed_diff[k_mask], [75.0, 25.0])
                iqr = float(q75 - q25)
            else:
                iqr = None

        profiles.append(
            SwaraMicroProfile(
                swara=sw_name,
                rail_cents=float(rail_c),
                n_frames=k_count,
                residence_pct=round(residence_pct, 2),
                mode_offset_cents=None if mode_offset is None else round(mode_offset, 2),
                dir_shift_cents=None if dir_shift is None else round(dir_shift, 2),
                footprint_iqr_cents=None if iqr is None else round(iqr, 2),
            )
        )

    # Stage 4: Phrase-bounded Sanchara transition matrix & top trigrams
    sanchara = _compute_sanchara_matrix(
        frame_swara,
        voiced,
        swara_names,
        hop_ms=hop_ms,
        phrase_gap_ms=phrase_gap_ms,
        min_run_ms=min_run_ms,
        top_n_trigrams=top_n_trigrams,
    )

    # Stage 5: Windowed tonic drift monitor (S and conditionally P)
    tonic_drift = _compute_tonic_drift(
        cents_arr,
        voiced,
        sorted_rails,
        hop_ms=hop_ms,
        window_s=drift_window_s,
        band_cents=drift_band_cents,
        min_frames=min_drift_frames,
    )

    return RagaProfileResult(
        raga=str(raga),
        voice=str(voice),
        hop_ms=float(hop_ms),
        n_frames=n_frames,
        n_voiced=n_voiced,
        kde_grid_cents=tuple(float(x) for x in KDE_GRID_CENTS),
        kde_all=tuple(float(x) for x in kde_all),
        kde_ascent=tuple(float(x) for x in kde_ascent),
        kde_descent=tuple(float(x) for x in kde_descent),
        swara_profiles=tuple(profiles),
        sanchara=sanchara,
        tonic_drift=tonic_drift,
    )

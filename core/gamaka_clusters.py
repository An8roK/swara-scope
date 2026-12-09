"""Pure NumPy/SciPy gamaka feature-matrix prep, PCA+Ward clustering, and cluster interpretation (v0.6.0).

Strictly UI- and ML-framework-free (stdlib + numpy + scipy + core/ only):
- Robust MAD-clipped standardization of the canonical 25-feature span matrix
- Exact SVD PCA + Ward hierarchical clustering fallback (``cluster_spans_pca_ward``)
- Shared physical-signature cluster interpreter & medoid exemplar selector (``summarize_clusters``)
  reused by both ``pca_ward`` and the ``app/ml/cluster_engine.py`` UMAP + HDBSCAN engine.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist

from core.gamaka.features import SPAN_FEATURE_KEYS

VALID_FEATURE_SPACES: frozenset[str] = frozenset({"all", "pitch_only"})

PITCH_ONLY_FEATURE_KEYS: tuple[str, ...] = tuple(
    k
    for k in SPAN_FEATURE_KEYS
    if not k.startswith("rms_")
    and not k.startswith("envelope_damping")
    and k != "voiced_fraction"
)


def resolve_feature_keys(feature_space: str = "all") -> tuple[str, tuple[str, ...]]:
    """Validate ``feature_space`` and return ``(normalized_space, feature_keys)``."""
    fs = str(feature_space).strip().lower()
    if fs not in VALID_FEATURE_SPACES:
        raise ValueError(
            f"Unsupported feature_space '{feature_space}'. Expected one of {sorted(VALID_FEATURE_SPACES)}."
        )
    keys = SPAN_FEATURE_KEYS if fs == "all" else PITCH_ONLY_FEATURE_KEYS
    return fs, keys

REQUIRED_SPAN_FEATURES: tuple[str, ...] = (
    "duration_s",
    "local_excursion_cents",
    "total_span_cents",
)

FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "duration_s": "Duration",
    "voiced_fraction": "Voiced Frac",
    "local_excursion_cents": "Excursion",
    "total_span_cents": "Total Span",
    "net_delta_cents": "Net Disp",
    "abs_delta_cents": "|Net Disp|",
    "monotonic_path_ratio": "Monotonicity",
    "oscillation_rate_hz": "Kampita Hz",
    "vel_zcr_hz": "Vel ZCR",
    "oscillation_cycles": "Osc Cycles",
    "swing_asymmetry_cents": "Swing Asym",
    "envelope_damping_ratio": "Damping",
    "vel_abs_mean_cps": "Mean |Vel|",
    "vel_abs_p90_cps": "P90 |Vel|",
    "vel_abs_max_cps": "Peak |Vel|",
    "vel_skewness": "Vel Skew",
    "onset_slope_80ms_cps": "Onset Slope",
    "swaras_crossed": "Swaras Crossed",
    "start_rail_dist_cents": "Start Rail Δ",
    "end_rail_dist_cents": "End Rail Δ",
    "anchor_rail_dist_cents": "Anchor Rail Δ",
    "rms_pulse_count": "RMS Pulses",
    "rms_valley_depth_db": "RMS Valley",
    "rms_attack_sustain_ratio": "Attack/Sustain",
    "rms_pitch_corr": "RMS–Pitch r",
}


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _safe_num(val: float, decimals: int = 3, default: float = 0.0) -> float:
    f = float(val)
    if not math.isfinite(f):
        f = float(default)
    return round(f, decimals)


@dataclass(frozen=True)
class PreparedSpanMatrix:
    """Cleaned, outlier-clipped, standardized span feature matrix."""

    spans: tuple[dict[str, Any], ...]
    active_keys: tuple[str, ...]
    raw_matrix: np.ndarray  # (N, len(raw_keys)) finite raw values
    z_matrix: np.ndarray  # (N, len(active_keys)) standardized finite z-scores
    raw_keys: tuple[str, ...] = SPAN_FEATURE_KEYS
    feature_space: str = "all"


@dataclass(frozen=True)
class SpanClusterPoint:
    """Single clustered gamaka span point for 2D scatter visualization & auditioning."""

    id: int
    clip_id: str
    clip_label: str
    voice: str
    instrument: str
    raga: str
    t_start: float
    t_end: float
    x: float
    y: float
    cluster_id: int
    prob: float
    heuristic_label: str
    verified_label: str | None
    duration_ms: float
    excursion_cents: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "clip_id": self.clip_id,
            "clip_label": self.clip_label,
            "voice": self.voice,
            "instrument": self.instrument,
            "raga": self.raga,
            "t_start": _safe_num(self.t_start, 3),
            "t_end": _safe_num(self.t_end, 3),
            "x": _safe_num(self.x, 4),
            "y": _safe_num(self.y, 4),
            "cluster_id": int(self.cluster_id),
            "prob": _safe_num(self.prob, 4),
            "heuristic_label": self.heuristic_label,
            "verified_label": self.verified_label,
            "duration_ms": _safe_num(self.duration_ms, 1),
            "excursion_cents": _safe_num(self.excursion_cents, 1),
        }


@dataclass(frozen=True)
class ClusterSummary:
    """Physical acoustic interpretation, label mix, and medoid exemplars for one cluster."""

    cluster_id: int
    is_noise: bool
    size: int
    share_pct: float
    mean_prob: float
    top_deviations: tuple[dict[str, Any], ...]
    median_duration_ms: float
    median_excursion_cents: float
    median_kampita_hz: float
    median_net_disp_cents: float
    heuristic_breakdown: tuple[dict[str, Any], ...]
    instrument_breakdown: tuple[dict[str, Any], ...]
    exemplar_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": int(self.cluster_id),
            "is_noise": bool(self.is_noise),
            "size": int(self.size),
            "share_pct": _safe_num(self.share_pct, 2),
            "mean_prob": _safe_num(self.mean_prob, 4),
            "top_deviations": [dict(d) for d in self.top_deviations],
            "median_duration_ms": _safe_num(self.median_duration_ms, 1),
            "median_excursion_cents": _safe_num(self.median_excursion_cents, 1),
            "median_kampita_hz": _safe_num(self.median_kampita_hz, 2),
            "median_net_disp_cents": _safe_num(self.median_net_disp_cents, 1),
            "heuristic_breakdown": [dict(h) for h in self.heuristic_breakdown],
            "instrument_breakdown": [dict(i) for i in self.instrument_breakdown],
            "exemplar_ids": [int(i) for i in self.exemplar_ids],
        }


@dataclass(frozen=True)
class ClusterExploreResult:
    """Complete JSON-safe unsupervised gamaka clustering payload."""

    method: str
    effective_method: str
    n_clips: int
    n_spans: int
    n_clusters: int
    noise_pct: float
    silhouette_score: float | None
    axis_info: dict[str, Any]
    clusters: tuple[ClusterSummary, ...]
    points: tuple[SpanClusterPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "effective_method": self.effective_method,
            "n_clips": int(self.n_clips),
            "n_spans": int(self.n_spans),
            "n_clusters": int(self.n_clusters),
            "noise_pct": _safe_num(self.noise_pct, 2),
            "silhouette_score": _safe_float(self.silhouette_score, 4),
            "axis_info": self.axis_info,
            "clusters": [c.to_dict() for c in self.clusters],
            "points": [p.to_dict() for p in self.points],
        }


def prepare_span_feature_matrix(
    spans: Sequence[dict[str, Any]],
    *,
    feature_space: str = "all",
    feature_keys: tuple[str, ...] | None = None,
    min_duration_s: float = 0.08,
    mad_clip: float = 6.0,
) -> PreparedSpanMatrix:
    """Filter degenerate spans, impute medians, MAD-clip outliers, and standardize columns."""
    fs_norm, resolved_keys = resolve_feature_keys(feature_space)
    eff_keys = feature_keys if feature_keys is not None else resolved_keys
    kept: list[dict[str, Any]] = []
    raw_rows: list[list[float]] = []

    for sp in spans:
        feats = sp.get("features")
        if not isinstance(feats, dict):
            continue

        # Duration & required core kinematic checks
        t_start = float(sp.get("t_start", 0.0))
        t_end = float(sp.get("t_end", 0.0))
        dur_val = feats.get("duration_s", t_end - t_start)
        try:
            dur_f = float(dur_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(dur_f) or dur_f < min_duration_s:
            continue

        required_ok = True
        for rk in REQUIRED_SPAN_FEATURES:
            rv = feats.get(rk)
            if rv is None:
                required_ok = False
                break
            try:
                rf = float(rv)
            except (TypeError, ValueError):
                required_ok = False
                break
            if not math.isfinite(rf):
                required_ok = False
                break
        if not required_ok:
            continue

        row: list[float] = []
        for k in eff_keys:
            v = feats.get(k)
            if v is None:
                row.append(math.nan)
            else:
                try:
                    fv = float(v)
                    row.append(fv if math.isfinite(fv) else math.nan)
                except (TypeError, ValueError):
                    row.append(math.nan)
        kept.append(sp)
        raw_rows.append(row)

    n_kept = len(kept)
    n_feat = len(eff_keys)
    if n_kept == 0:
        return PreparedSpanMatrix(
            spans=(),
            active_keys=(),
            raw_matrix=np.empty((0, n_feat), dtype=np.float64),
            z_matrix=np.empty((0, 0), dtype=np.float64),
            raw_keys=eff_keys,
            feature_space=fs_norm,
        )

    raw_mat = np.asarray(raw_rows, dtype=np.float64)

    # Column-wise median imputation for rare missing optional features
    for j in range(n_feat):
        col = raw_mat[:, j]
        finite_mask = np.isfinite(col)
        if not np.all(finite_mask):
            med = float(np.median(col[finite_mask])) if np.any(finite_mask) else 0.0
            col[~finite_mask] = med
            raw_mat[:, j] = col

    # Robust MAD-scaled outlier clipping at +/- mad_clip sigma, then zero-mean unit-std scaling
    clipped = raw_mat.copy()
    active_indices: list[int] = []
    z_cols: list[np.ndarray] = []

    for j in range(n_feat):
        col = clipped[:, j]
        med = float(np.median(col))
        mad = float(np.median(np.abs(col - med)))
        if mad > 1e-9:
            robust_sigma = 1.4826 * mad
            lo = med - mad_clip * robust_sigma
            hi = med + mad_clip * robust_sigma
            col = np.clip(col, lo, hi)
        else:
            c_std = float(np.std(col))
            if c_std > 1e-9:
                c_mean = float(np.mean(col))
                col = np.clip(col, c_mean - mad_clip * c_std, c_mean + mad_clip * c_std)

        mean_val = float(np.mean(col))
        std_val = float(np.std(col))
        if std_val <= 1e-9:
            continue
        active_indices.append(j)
        z_cols.append((col - mean_val) / std_val)

    active_keys = tuple(eff_keys[j] for j in active_indices)
    z_mat = np.column_stack(z_cols) if z_cols else np.zeros((n_kept, 0), dtype=np.float64)

    return PreparedSpanMatrix(
        spans=tuple(kept),
        active_keys=active_keys,
        raw_matrix=raw_mat,
        z_matrix=z_mat,
        raw_keys=eff_keys,
        feature_space=fs_norm,
    )


def compute_exact_silhouette(
    coords: np.ndarray,
    labels: np.ndarray,
    *,
    max_samples: int = 2500,
) -> float | None:
    """Compute exact Euclidean silhouette score on non-noise points (subsampling deterministically if > max_samples)."""
    non_noise = labels >= 0
    if int(np.sum(non_noise)) < 3:
        return None
    x = coords[non_noise]
    y = labels[non_noise]
    uniq = np.unique(y)
    if uniq.size < 2 or uniq.size >= x.shape[0]:
        return None

    if x.shape[0] > max_samples:
        step = max(1, x.shape[0] // max_samples)
        idx = np.arange(0, x.shape[0], step)[:max_samples]
        x = x[idx]
        y = y[idx]
        uniq = np.unique(y)
        if uniq.size < 2:
            return None

    dist_mat = cdist(x, x, metric="euclidean")
    n = x.shape[0]
    s_vals = np.zeros(n, dtype=np.float64)

    cluster_masks = {int(c): (y == c) for c in uniq}
    cluster_counts = {int(c): int(np.sum(m)) for c, m in cluster_masks.items()}

    for i in range(n):
        ci = int(y[i])
        cnt_i = cluster_counts[ci]
        if cnt_i <= 1:
            s_vals[i] = 0.0
            continue
        a_i = float(np.sum(dist_mat[i, cluster_masks[ci]]) / float(cnt_i - 1))
        b_i = math.inf
        for cj, m_j in cluster_masks.items():
            if cj == ci:
                continue
            mean_d = float(np.mean(dist_mat[i, m_j]))
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        s_vals[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0

    val = float(np.mean(s_vals))
    return val if math.isfinite(val) else None


def summarize_clusters(
    prepared: PreparedSpanMatrix,
    coords_2d: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    method: str,
    effective_method: str,
    axis_info: dict[str, Any],
    silhouette_score: float | None,
    feature_keys: tuple[str, ...] | None = None,
) -> ClusterExploreResult:
    """Build physical cluster signatures, label/instrument mixes, medoid exemplars, and 2D points."""
    spans = prepared.spans
    n = len(spans)
    raw_keys = feature_keys if feature_keys is not None else prepared.raw_keys
    key_to_raw_idx = {k: idx for idx, k in enumerate(raw_keys)}

    dur_idx = key_to_raw_idx.get("duration_s", 0)
    exc_idx = key_to_raw_idx.get("local_excursion_cents", 2)
    rate_idx = key_to_raw_idx.get("oscillation_rate_hz", 7)
    net_idx = key_to_raw_idx.get("net_delta_cents", 4)

    points: list[SpanClusterPoint] = []
    clip_ids_seen: set[str] = set()

    for i, sp in enumerate(spans):
        cid = str(sp.get("clip_id", ""))
        clip_ids_seen.add(cid)
        dur_ms = float(prepared.raw_matrix[i, dur_idx]) * 1000.0
        exc_c = float(prepared.raw_matrix[i, exc_idx])
        points.append(
            SpanClusterPoint(
                id=i,
                clip_id=cid,
                clip_label=str(sp.get("clip_label") or cid[:10]),
                voice=str(sp.get("voice") or "vocal"),
                instrument=str(sp.get("instrument") or sp.get("voice") or "vocal"),
                raga=str(sp.get("raga") or "chromatic"),
                t_start=float(sp.get("t_start", 0.0)),
                t_end=float(sp.get("t_end", 0.0)),
                x=float(coords_2d[i, 0]),
                y=float(coords_2d[i, 1]),
                cluster_id=int(labels[i]),
                prob=float(probs[i]),
                heuristic_label=str(sp.get("heuristic_label") or "unknown"),
                verified_label=sp.get("verified_label"),
                duration_ms=dur_ms,
                excursion_cents=exc_c,
            )
        )

    unique_ids = sorted({int(c) for c in labels})
    summaries: list[ClusterSummary] = []

    for cid_num in unique_ids:
        member_idxs = np.flatnonzero(labels == cid_num)
        size = int(member_idxs.size)
        if size == 0:
            continue
        is_noise = cid_num < 0
        share_pct = 100.0 * size / float(max(1, n))
        mean_prob = float(np.mean(probs[member_idxs]))

        # Top 4 distinguishing physical deviations in standardized z-units
        top_devs: list[dict[str, Any]] = []
        if prepared.z_matrix.shape[1] > 0:
            z_sub = prepared.z_matrix[member_idxs]
            z_means = np.mean(z_sub, axis=0)
            order = np.argsort(-np.abs(z_means))
            for feat_pos in order[:4]:
                fkey = prepared.active_keys[int(feat_pos)]
                z_val = float(z_means[int(feat_pos)])
                top_devs.append(
                    {
                        "feature": fkey,
                        "label": FEATURE_DISPLAY_LABELS.get(fkey, fkey),
                        "z_score": _safe_num(z_val, 2),
                    }
                )

            # 3 medoid exemplars closest to cluster centroid in standardized feature space
            centroid = z_means[None, :]
            dists = np.linalg.norm(z_sub - centroid, axis=1)
            medoid_order = np.argsort(dists)[:3]
            exemplar_ids = tuple(int(member_idxs[int(m)]) for m in medoid_order)
        else:
            exemplar_ids = tuple(int(member_idxs[m]) for m in range(min(3, size)))

        raw_sub = prepared.raw_matrix[member_idxs]
        med_dur_ms = float(np.median(raw_sub[:, dur_idx])) * 1000.0
        med_exc_c = float(np.median(raw_sub[:, exc_idx]))
        med_rate_hz = float(np.median(raw_sub[:, rate_idx]))
        med_net_c = float(np.median(raw_sub[:, net_idx]))

        heur_counts = Counter(points[int(i)].heuristic_label for i in member_idxs)
        heuristic_breakdown = tuple(
            {
                "label": lbl,
                "count": int(cnt),
                "pct": _safe_num(100.0 * cnt / float(size), 1),
            }
            for lbl, cnt in heur_counts.most_common(3)
        )

        inst_counts = Counter(points[int(i)].instrument for i in member_idxs)
        instrument_breakdown = tuple(
            {
                "instrument": inst,
                "count": int(cnt),
                "pct": _safe_num(100.0 * cnt / float(size), 1),
            }
            for inst, cnt in inst_counts.most_common()
        )

        summaries.append(
            ClusterSummary(
                cluster_id=cid_num,
                is_noise=is_noise,
                size=size,
                share_pct=share_pct,
                mean_prob=mean_prob,
                top_deviations=tuple(top_devs),
                median_duration_ms=med_dur_ms,
                median_excursion_cents=med_exc_c,
                median_kampita_hz=med_rate_hz,
                median_net_disp_cents=med_net_c,
                heuristic_breakdown=heuristic_breakdown,
                instrument_breakdown=instrument_breakdown,
                exemplar_ids=exemplar_ids,
            )
        )

    # Sort non-noise clusters by size descending, keeping noise (-1) last
    summaries.sort(key=lambda c: (1 if c.is_noise else 0, -c.size, c.cluster_id))

    non_noise_clusters = sum(1 for c in summaries if not c.is_noise)
    noise_count = int(np.sum(labels < 0))
    noise_pct = 100.0 * noise_count / float(max(1, n))

    return ClusterExploreResult(
        method=method,
        effective_method=effective_method,
        n_clips=len(clip_ids_seen),
        n_spans=n,
        n_clusters=non_noise_clusters,
        noise_pct=noise_pct,
        silhouette_score=silhouette_score,
        axis_info=axis_info,
        clusters=tuple(summaries),
        points=tuple(points),
    )


def _format_pc_loadings(
    vt_row: np.ndarray,
    active_keys: tuple[str, ...],
    *,
    top_k: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    order_desc = np.argsort(-vt_row)
    order_asc = np.argsort(vt_row)
    pos = [
        {
            "feature": active_keys[int(j)],
            "label": FEATURE_DISPLAY_LABELS.get(active_keys[int(j)], active_keys[int(j)]),
            "loading": _safe_num(float(vt_row[int(j)]), 3),
        }
        for j in order_desc[:top_k]
        if float(vt_row[int(j)]) > 0.0
    ]
    neg = [
        {
            "feature": active_keys[int(j)],
            "label": FEATURE_DISPLAY_LABELS.get(active_keys[int(j)], active_keys[int(j)]),
            "loading": _safe_num(float(vt_row[int(j)]), 3),
        }
        for j in order_asc[:top_k]
        if float(vt_row[int(j)]) < 0.0
    ]
    return {"positive": pos, "negative": neg}


def cluster_spans_pca_ward(
    spans: Sequence[dict[str, Any]],
    *,
    n_clusters: int = 10,
    feature_space: str = "all",
    variance_target: float = 0.85,
    max_cluster_pcs: int = 10,
    requested_method: str = "pca_ward",
) -> ClusterExploreResult:
    """Pure NumPy/SciPy exact SVD PCA + Ward hierarchical clustering over span features."""
    prepared = prepare_span_feature_matrix(spans, feature_space=feature_space)
    n_samples = len(prepared.spans)
    if n_samples < 4:
        raise ValueError(f"Need at least 4 valid gamaka spans for clustering, got {n_samples}.")
    if prepared.z_matrix.shape[1] == 0:
        raise ValueError("All span features have zero variance; cannot run PCA + Ward clustering.")

    z = prepared.z_matrix
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    scores = u * s[None, :]
    var_sq = s * s
    tot_var = float(np.sum(var_sq))
    evr = (var_sq / tot_var) if tot_var > 1e-12 else np.zeros_like(var_sq)

    rank = scores.shape[1]
    coords_2d = np.zeros((n_samples, 2), dtype=np.float64)
    coords_2d[:, 0] = scores[:, 0]
    if rank >= 2:
        coords_2d[:, 1] = scores[:, 1]

    # Select minimum PCs capturing >= variance_target (capped at max_cluster_pcs)
    cum_evr = np.cumsum(evr)
    hits = np.flatnonzero(cum_evr >= variance_target)
    d_pcs = int(hits[0] + 1) if hits.size > 0 else rank
    d_pcs = max(min(2, rank), min(max_cluster_pcs, d_pcs, rank))

    k = max(2, min(int(n_clusters), n_samples - 1))
    cluster_space = scores[:, :d_pcs]
    if float(np.max(pdist(cluster_space))) <= 1e-12:
        labels = np.zeros(n_samples, dtype=np.int32)
    else:
        z_link = linkage(cluster_space, method="ward")
        labels = (fcluster(z_link, t=k, criterion="maxclust") - 1).astype(np.int32)

    probs = np.ones(n_samples, dtype=np.float64)
    sil = compute_exact_silhouette(cluster_space, labels)

    pc1_pct = round(100.0 * float(evr[0]), 1) if rank >= 1 else 0.0
    pc2_pct = round(100.0 * float(evr[1]), 1) if rank >= 2 else 0.0
    axis_info: dict[str, Any] = {
        "type": "pca",
        "feature_space": prepared.feature_space,
        "n_features_used": int(prepared.z_matrix.shape[1]),
        "x_label": f"PC1 ({pc1_pct:.1f}%)",
        "y_label": f"PC2 ({pc2_pct:.1f}%)",
        "cluster_pcs_used": int(d_pcs),
        "explained_variance_ratio": [_safe_num(float(v), 4) for v in evr[: min(10, rank)]],
        "pc1_loadings": _format_pc_loadings(vt[0], prepared.active_keys) if rank >= 1 else {"positive": [], "negative": []},
        "pc2_loadings": _format_pc_loadings(vt[1], prepared.active_keys) if rank >= 2 else {"positive": [], "negative": []},
    }

    return summarize_clusters(
        prepared,
        coords_2d,
        labels,
        probs,
        method=requested_method,
        effective_method="pca_ward",
        axis_info=axis_info,
        silhouette_score=sil,
    )

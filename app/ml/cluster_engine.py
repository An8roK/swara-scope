"""Two-stage UMAP + scikit-learn HDBSCAN gamaka archetype clustering engine (SwaraScope v0.6.0).

Lives under ``app/ml/`` so ``core/`` stays 100% pure (zero scikit-learn or umap-learn imports).
Falls back gracefully to pure NumPy/SciPy ``cluster_spans_pca_ward`` if ``umap-learn`` or
``scikit-learn`` is unavailable in a stripped environment.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Sequence

import numpy as np

from core.gamaka_clusters import (
    ClusterExploreResult,
    VALID_FEATURE_SPACES,
    cluster_spans_pca_ward,
    compute_exact_silhouette,
    prepare_span_feature_matrix,
    resolve_feature_keys,
    summarize_clusters,
)

VALID_CLUSTER_METHODS: frozenset[str] = frozenset({"umap_hdbscan", "pca_ward"})


def _load_umap_and_hdbscan() -> tuple[Any | None, Any | None]:
    """Lazily import ``umap.UMAP`` and ``sklearn.cluster.HDBSCAN`` without noisy optional warnings."""
    try:
        from sklearn.cluster import HDBSCAN
    except Exception:
        return None, None

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ImportWarning, module=r"umap.*")
            import umap  # type: ignore[import-untyped]
        umap_cls = umap.UMAP
    except Exception:
        return None, HDBSCAN

    return umap_cls, HDBSCAN


def _build_umap_estimator(
    umap_cls: Any,
    *,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    random_state: int | None,
) -> Any:
    """Instantiate UMAP with version-aware kwargs (UMAP >= 0.6 Adam layout, zero FutureWarnings)."""
    sig_params = inspect.signature(umap_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "n_components": int(n_components),
        "n_neighbors": int(n_neighbors),
        "min_dist": float(min_dist),
        "metric": "euclidean",
        "random_state": random_state,
    }
    if random_state is not None and "n_jobs" in sig_params:
        kwargs["n_jobs"] = 1
    if "compatibility_layout" in sig_params:
        kwargs["compatibility_layout"] = False
    if "optimizer" in sig_params:
        kwargs["optimizer"] = "adam"
    return umap_cls(**kwargs)


def run_gamaka_clustering(
    spans: Sequence[dict[str, Any]],
    *,
    method: str = "umap_hdbscan",
    feature_space: str = "all",
    min_cluster_size: int = 25,
    min_samples: int | None = 8,
    n_neighbors: int = 25,
    n_clusters: int = 10,
    random_state: int = 42,
) -> ClusterExploreResult:
    """Run unsupervised gamaka archetype clustering via UMAP+HDBSCAN or PCA+Ward."""
    method_norm = str(method).strip().lower()
    if method_norm not in VALID_CLUSTER_METHODS:
        raise ValueError(
            f"Unsupported clustering method '{method}'. Expected one of {sorted(VALID_CLUSTER_METHODS)}."
        )
    fs_norm, _ = resolve_feature_keys(feature_space)

    if method_norm == "pca_ward":
        return cluster_spans_pca_ward(
            spans,
            n_clusters=int(n_clusters),
            feature_space=fs_norm,
            requested_method="pca_ward",
        )

    prepared = prepare_span_feature_matrix(spans, feature_space=fs_norm)
    n_samples = len(prepared.spans)
    n_features = prepared.z_matrix.shape[1]
    if n_samples < 15:
        raise ValueError(
            f"Need at least 15 valid gamaka spans for UMAP + HDBSCAN clustering, got {n_samples}. "
            "Use PCA + Ward or include more clips."
        )
    if n_features < 2:
        raise ValueError("Insufficient non-constant span features for UMAP + HDBSCAN clustering.")

    umap_cls, hdbscan_cls = _load_umap_and_hdbscan()
    if umap_cls is None or hdbscan_cls is None:
        # Clean graceful fallback when umap-learn or scikit-learn is absent
        return cluster_spans_pca_ward(
            spans,
            n_clusters=int(n_clusters),
            feature_space=fs_norm,
            requested_method="umap_hdbscan",
        )

    z = prepared.z_matrix.astype(np.float32, copy=False)
    eff_neighbors = max(3, min(int(n_neighbors), n_samples - 2))
    cluster_dims = max(2, min(8, n_features, n_samples - 3))
    eff_min_cluster_size = max(5, min(int(min_cluster_size), max(5, n_samples // 3)))
    if min_samples is None:
        eff_min_samples = max(2, min(8, eff_min_cluster_size))
    else:
        eff_min_samples = max(2, min(int(min_samples), eff_min_cluster_size))

    # Stage 1: Compact manifold embedding optimized for density clustering (min_dist=0.0)
    umap_cluster = _build_umap_estimator(
        umap_cls,
        n_components=cluster_dims,
        n_neighbors=eff_neighbors,
        min_dist=0.0,
        random_state=random_state,
    )
    emb_cluster = np.asarray(umap_cluster.fit_transform(z), dtype=np.float64)

    # Stage 2: Density clustering via sklearn.cluster.HDBSCAN
    hdb_kwargs: dict[str, Any] = {
        "min_cluster_size": eff_min_cluster_size,
        "min_samples": eff_min_samples,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
    }
    if "copy" in inspect.signature(hdbscan_cls.__init__).parameters:
        hdb_kwargs["copy"] = True
    hdb = hdbscan_cls(**hdb_kwargs)
    hdb.fit(emb_cluster)
    labels = np.asarray(hdb.labels_, dtype=np.int32)
    probs = np.asarray(getattr(hdb, "probabilities_", np.ones(n_samples, dtype=np.float64)), dtype=np.float64)
    probs = np.where(np.isfinite(probs), np.clip(probs, 0.0, 1.0), 0.0)

    # Stage 3: 2D visualization embedding (min_dist=0.12 for legible cluster spread)
    umap_2d = _build_umap_estimator(
        umap_cls,
        n_components=2,
        n_neighbors=eff_neighbors,
        min_dist=0.12,
        random_state=random_state,
    )
    coords_2d = np.asarray(umap_2d.fit_transform(z), dtype=np.float64)

    # Silhouette score on non-noise points in the compact clustering embedding
    sil = compute_exact_silhouette(emb_cluster, labels)

    axis_info: dict[str, Any] = {
        "type": "umap",
        "feature_space": prepared.feature_space,
        "n_features_used": int(n_features),
        "x_label": "UMAP-1",
        "y_label": "UMAP-2",
        "cluster_embedding_dims": int(cluster_dims),
        "n_neighbors": int(eff_neighbors),
        "min_cluster_size": int(eff_min_cluster_size),
        "min_samples": int(eff_min_samples),
    }

    return summarize_clusters(
        prepared,
        coords_2d,
        labels,
        probs,
        method="umap_hdbscan",
        effective_method="umap_hdbscan",
        axis_info=axis_info,
        silhouette_score=sil,
    )

"""Deterministic tests for pure PCA+Ward and UMAP+HDBSCAN gamaka clustering (SwaraScope v0.6.0)."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import adjusted_rand_score

from app.ml.cluster_engine import run_gamaka_clustering
from core.gamaka.features import SPAN_FEATURE_KEYS
from core.gamaka_clusters import cluster_spans_pca_ward


def _make_synthetic_span(
    idx: int,
    archetype: str,
    rng: np.random.Generator,
) -> tuple[dict[str, object], int]:
    """Build one synthetic 25-feature span record belonging to one of 3 distinct archetypes or outlier."""
    base = {k: 0.0 for k in SPAN_FEATURE_KEYS}
    base["voiced_fraction"] = float(np.clip(rng.normal(0.95, 0.03), 0.7, 1.0))

    if archetype == "nyasa":
        true_id = 0
        base["duration_s"] = float(max(0.25, rng.normal(0.85, 0.08)))
        base["local_excursion_cents"] = float(max(2.0, rng.normal(18.0, 4.0)))
        base["total_span_cents"] = float(max(5.0, rng.normal(28.0, 5.0)))
        base["net_delta_cents"] = float(rng.normal(0.0, 8.0))
        base["abs_delta_cents"] = abs(base["net_delta_cents"])
        base["monotonic_path_ratio"] = float(np.clip(rng.normal(0.12, 0.04), 0.0, 1.0))
        base["oscillation_rate_hz"] = float(max(0.0, rng.normal(0.6, 0.25)))
        base["vel_zcr_hz"] = float(max(0.0, rng.normal(1.5, 0.4)))
        base["oscillation_cycles"] = float(max(0.0, rng.normal(0.4, 0.2)))
        base["vel_abs_mean_cps"] = float(max(10.0, rng.normal(90.0, 20.0)))
        base["vel_abs_p90_cps"] = float(max(20.0, rng.normal(180.0, 30.0)))
        base["vel_abs_max_cps"] = float(max(30.0, rng.normal(260.0, 40.0)))
        base["swaras_crossed"] = 1.0
        inst = "vocal"
    elif archetype == "kampita":
        true_id = 1
        base["duration_s"] = float(max(0.25, rng.normal(0.62, 0.07)))
        base["local_excursion_cents"] = float(max(80.0, rng.normal(185.0, 14.0)))
        base["total_span_cents"] = float(max(100.0, rng.normal(210.0, 16.0)))
        base["net_delta_cents"] = float(rng.normal(5.0, 12.0))
        base["abs_delta_cents"] = abs(base["net_delta_cents"])
        base["monotonic_path_ratio"] = float(np.clip(rng.normal(0.08, 0.03), 0.0, 1.0))
        base["oscillation_rate_hz"] = float(max(2.5, rng.normal(5.4, 0.35)))
        base["vel_zcr_hz"] = float(max(4.0, rng.normal(10.8, 0.6)))
        base["oscillation_cycles"] = float(max(1.5, rng.normal(3.4, 0.3)))
        base["vel_abs_mean_cps"] = float(max(400.0, rng.normal(1250.0, 90.0)))
        base["vel_abs_p90_cps"] = float(max(800.0, rng.normal(2100.0, 130.0)))
        base["vel_abs_max_cps"] = float(max(1000.0, rng.normal(2600.0, 180.0)))
        base["swaras_crossed"] = 2.0
        inst = "violin"
    elif archetype == "jaru":
        true_id = 2
        base["duration_s"] = float(max(0.14, rng.normal(0.24, 0.03)))
        base["local_excursion_cents"] = float(max(10.0, rng.normal(32.0, 6.0)))
        base["total_span_cents"] = float(max(200.0, rng.normal(420.0, 25.0)))
        base["net_delta_cents"] = float(rng.normal(390.0, 22.0))
        base["abs_delta_cents"] = abs(base["net_delta_cents"])
        base["monotonic_path_ratio"] = float(np.clip(rng.normal(0.92, 0.03), 0.0, 1.0))
        base["oscillation_rate_hz"] = float(max(0.0, rng.normal(0.2, 0.1)))
        base["vel_zcr_hz"] = float(max(0.0, rng.normal(0.4, 0.2)))
        base["oscillation_cycles"] = 0.0
        base["vel_abs_mean_cps"] = float(max(800.0, rng.normal(1750.0, 110.0)))
        base["vel_abs_p90_cps"] = float(max(1200.0, rng.normal(2450.0, 140.0)))
        base["vel_abs_max_cps"] = float(max(1500.0, rng.normal(2900.0, 170.0)))
        base["onset_slope_80ms_cps"] = float(rng.normal(1850.0, 140.0))
        base["swaras_crossed"] = 3.0
        inst = "veena"
    else:
        # Far multi-dimensional anomaly (extreme across duration, span, velocity, and RMS)
        true_id = -1
        sign = 1.0 if idx % 2 == 0 else -1.0
        base["duration_s"] = float(2.8 + 0.15 * (idx % 5))
        base["local_excursion_cents"] = float(480.0 + 35.0 * (idx % 4))
        base["total_span_cents"] = float(980.0 + 60.0 * (idx % 4))
        base["net_delta_cents"] = float(sign * (820.0 + 40.0 * (idx % 3)))
        base["abs_delta_cents"] = abs(base["net_delta_cents"])
        base["monotonic_path_ratio"] = 0.55
        base["oscillation_rate_hz"] = float(9.2 + 0.4 * (idx % 3))
        base["vel_zcr_hz"] = 18.5
        base["oscillation_cycles"] = 12.0
        base["vel_abs_mean_cps"] = 3900.0
        base["vel_abs_p90_cps"] = 5800.0
        base["vel_abs_max_cps"] = 7200.0
        base["rms_pulse_count"] = float(7 + (idx % 4))
        base["rms_valley_depth_db"] = 22.0
        base["swaras_crossed"] = 6.0
        inst = "flute"

    # Mild independent noise on remaining secondary features so no unintended degeneracy occurs
    for k in ("swing_asymmetry_cents", "envelope_damping_ratio", "vel_skewness",
              "start_rail_dist_cents", "end_rail_dist_cents", "anchor_rail_dist_cents",
              "rms_attack_sustain_ratio", "rms_pitch_corr"):
        base[k] = float(rng.normal(0.0, 0.25))

    rec: dict[str, object] = {
        "clip_id": f"clip_{idx % 3}",
        "clip_label": f"Clip {idx % 3}",
        "voice": "violin" if inst == "violin" else "vocal",
        "instrument": inst,
        "raga": "shanmukhapriya",
        "t_start": round(0.5 * idx, 3),
        "t_end": round(0.5 * idx + base["duration_s"], 3),
        "heuristic_label": archetype if archetype != "outlier" else "vali_kurula",
        "verified_label": None,
        "features": base,
    }
    return rec, true_id


def test_pca_ward_recovers_three_synthetic_gamaka_archetypes() -> None:
    rng = np.random.default_rng(12345)
    spans: list[dict[str, object]] = []
    truth: list[int] = []
    for idx in range(90):
        arch = ("nyasa", "kampita", "jaru")[idx // 30]
        rec, tid = _make_synthetic_span(idx, arch, rng)
        spans.append(rec)
        truth.append(tid)

    res = cluster_spans_pca_ward(spans, n_clusters=3)
    payload = res.to_dict()
    json.dumps(payload, allow_nan=False)

    assert res.effective_method == "pca_ward"
    assert res.n_spans == 90
    assert res.n_clusters == 3
    assert res.noise_pct == 0.0
    assert res.silhouette_score is not None and res.silhouette_score > 0.50

    pred = [pt.cluster_id for pt in res.points]
    ari = float(adjusted_rand_score(truth, pred))
    assert ari >= 0.90

    # Verify each cluster has 3 medoid exemplars and meaningful top z-deviations
    assert len(res.clusters) == 3
    for cl in res.clusters:
        assert cl.is_noise is False
        assert len(cl.exemplar_ids) == 3
        assert len(cl.top_deviations) >= 3
        assert abs(cl.top_deviations[0]["z_score"]) >= 0.8

    assert "pc1_loadings" in res.axis_info and "pc2_loadings" in res.axis_info
    assert len(res.axis_info["explained_variance_ratio"]) >= 2


def test_umap_hdbscan_recovers_clusters_and_isolates_outliers() -> None:
    rng = np.random.default_rng(98765)
    spans: list[dict[str, object]] = []
    truth: list[int] = []
    for idx in range(150):
        arch = ("nyasa", "kampita", "jaru")[idx // 50]
        rec, tid = _make_synthetic_span(idx, arch, rng)
        spans.append(rec)
        truth.append(tid)
    # Append 10 far outliers that HDBSCAN should isolate as noise (-1)
    for j in range(10):
        rec, tid = _make_synthetic_span(150 + j, "outlier", rng)
        spans.append(rec)
        truth.append(tid)

    res = run_gamaka_clustering(
        spans,
        method="umap_hdbscan",
        min_cluster_size=15,
        min_samples=5,
        n_neighbors=15,
        random_state=42,
    )
    payload = res.to_dict()
    json.dumps(payload, allow_nan=False)

    assert res.effective_method == "umap_hdbscan"
    assert res.n_spans == 160
    assert res.n_clusters >= 3
    assert res.silhouette_score is not None and res.silhouette_score > 0.40

    # Core 150 points cleanly separated across the 3 archetypes with high core membership probability
    core_pts = res.points[:150]
    core_non_noise = [i for i, pt in enumerate(core_pts) if pt.cluster_id >= 0]
    assert len(core_non_noise) >= 135
    ari_core = float(
        adjusted_rand_score(
            [truth[i] for i in core_non_noise],
            [core_pts[i].cluster_id for i in core_non_noise],
        )
    )
    assert ari_core >= 0.90
    assert sum(1 for pt in core_pts if pt.cluster_id >= 0 and pt.prob >= 0.70) >= 125

    # Far outliers isolated from core clusters: either explicit HDBSCAN noise (-1)
    # or ultra-low leaf-rim membership probability (< 0.25), never passing the 0.70 bulk-label gate
    outlier_pts = res.points[150:]
    isolated = sum(1 for pt in outlier_pts if pt.cluster_id == -1 or pt.prob < 0.25)
    assert isolated >= 7
    assert all(pt.prob < 0.70 for pt in outlier_pts)

    # Also verify summarize_clusters explicitly places HDBSCAN noise (-1) last with is_noise=True
    from core.gamaka_clusters import prepare_span_feature_matrix, summarize_clusters

    prep = prepare_span_feature_matrix(spans)
    coords = np.zeros((len(prep.spans), 2), dtype=np.float64)
    synth_labels = np.array([0] * 50 + [1] * 50 + [2] * 50 + [-1] * 10, dtype=np.int32)
    synth_probs = np.array([0.95] * 150 + [0.0] * 10, dtype=np.float64)
    summ = summarize_clusters(
        prep,
        coords,
        synth_labels,
        synth_probs,
        method="umap_hdbscan",
        effective_method="umap_hdbscan",
        axis_info={"type": "umap"},
        silhouette_score=0.8,
    )
    assert summ.n_clusters == 3
    assert summ.noise_pct == 6.25
    assert summ.clusters[-1].is_noise is True
    assert summ.clusters[-1].cluster_id == -1
    assert summ.clusters[-1].size == 10


def test_pitch_only_feature_space_excludes_rms_and_envelope() -> None:
    from core.gamaka_clusters import PITCH_ONLY_FEATURE_KEYS, prepare_span_feature_matrix

    # Verify excluded keys are absent and pitch kinematic keys are retained
    assert len(PITCH_ONLY_FEATURE_KEYS) == 19
    for k in PITCH_ONLY_FEATURE_KEYS:
        assert not k.startswith("rms_")
        assert not k.startswith("envelope_damping")
        assert k != "voiced_fraction"
    assert "local_excursion_cents" in PITCH_ONLY_FEATURE_KEYS
    assert "oscillation_rate_hz" in PITCH_ONLY_FEATURE_KEYS
    assert "monotonic_path_ratio" in PITCH_ONLY_FEATURE_KEYS
    assert "vel_abs_p90_cps" in PITCH_ONLY_FEATURE_KEYS

    rng = np.random.default_rng(2026)
    spans = [_make_synthetic_span(idx, ("nyasa", "kampita", "jaru")[idx // 30], rng)[0] for idx in range(90)]

    prep = prepare_span_feature_matrix(spans, feature_space="pitch_only")
    assert prep.feature_space == "pitch_only"
    assert len(prep.active_keys) <= len(PITCH_ONLY_FEATURE_KEYS)
    for k in prep.active_keys:
        assert k in PITCH_ONLY_FEATURE_KEYS

    res = cluster_spans_pca_ward(spans, n_clusters=3, feature_space="pitch_only")
    payload = res.to_dict()
    json.dumps(payload, allow_nan=False)

    assert res.n_clusters == 3
    assert res.axis_info["feature_space"] == "pitch_only"
    assert res.axis_info["n_features_used"] == len(prep.active_keys)
    # Confirm no excluded feature leaks into cluster top_deviations or PC loadings
    for cl in res.clusters:
        for dev in cl.top_deviations:
            assert dev["feature"] in PITCH_ONLY_FEATURE_KEYS
    for side in ("positive", "negative"):
        for item in res.axis_info["pc1_loadings"][side]:
            assert item["feature"] in PITCH_ONLY_FEATURE_KEYS


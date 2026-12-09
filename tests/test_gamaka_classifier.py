"""Deterministic tests for pure contextual ML features & Champion-vs-Challenger pipeline (SwaraScope v0.7.0)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml.gamaka_classifier import (
    load_challenger_artifact,
    load_ml_status,
    predict_clip_spans,
    train_and_evaluate_challenger,
)
from core.gamaka.features import SPAN_FEATURE_KEYS
from core.gamaka_ml_features import (
    CONTEXT_FEATURE_KEYS,
    ML_FEATURE_KEYS,
    build_contextual_feature_matrix,
)


def _make_contextual_span(
    idx: int,
    *,
    clip_id: str,
    video_id: str,
    voice: str,
    t_start: float,
    t_end: float,
    start_cents: float,
    end_cents: float,
    true_label: str,
    heuristic_label: str,
    rng: np.random.Generator,
) -> dict[str, object]:
    feats = {k: 0.0 for k in SPAN_FEATURE_KEYS}
    dur = max(0.12, t_end - t_start)
    feats["duration_s"] = dur
    feats["voiced_fraction"] = 0.96

    if true_label == "nyasa":
        feats["local_excursion_cents"] = float(max(3.0, rng.normal(20.0, 5.0)))
        feats["total_span_cents"] = float(max(8.0, rng.normal(32.0, 6.0)))
        feats["net_delta_cents"] = float(rng.normal(0.0, 10.0))
        feats["abs_delta_cents"] = abs(feats["net_delta_cents"])
        feats["monotonic_path_ratio"] = float(np.clip(rng.normal(0.14, 0.05), 0.0, 1.0))
        feats["oscillation_rate_hz"] = float(max(0.0, rng.normal(0.7, 0.25)))
        feats["oscillation_cycles"] = float(max(0.0, rng.normal(0.4, 0.2)))
        feats["vel_abs_mean_cps"] = float(max(15.0, rng.normal(95.0, 22.0)))
        feats["vel_abs_p90_cps"] = float(max(30.0, rng.normal(190.0, 35.0)))
        feats["vel_abs_max_cps"] = float(max(45.0, rng.normal(280.0, 45.0)))
        feats["swaras_crossed"] = 1.0
    elif true_label == "kampita":
        feats["local_excursion_cents"] = float(max(85.0, rng.normal(190.0, 18.0)))
        feats["total_span_cents"] = float(max(110.0, rng.normal(225.0, 20.0)))
        feats["net_delta_cents"] = float(rng.normal(5.0, 18.0))
        feats["abs_delta_cents"] = abs(feats["net_delta_cents"])
        feats["monotonic_path_ratio"] = float(np.clip(rng.normal(0.10, 0.04), 0.0, 1.0))
        feats["oscillation_rate_hz"] = float(max(2.5, rng.normal(5.3, 0.4)))
        feats["oscillation_cycles"] = float(max(1.5, rng.normal(3.2, 0.4)))
        feats["vel_abs_mean_cps"] = float(max(400.0, rng.normal(1280.0, 110.0)))
        feats["vel_abs_p90_cps"] = float(max(800.0, rng.normal(2150.0, 150.0)))
        feats["vel_abs_max_cps"] = float(max(1000.0, rng.normal(2750.0, 200.0)))
        feats["swaras_crossed"] = 2.0
    else:  # dhalu
        feats["local_excursion_cents"] = float(max(15.0, rng.normal(42.0, 9.0)))
        feats["total_span_cents"] = float(max(220.0, rng.normal(460.0, 35.0)))
        feats["net_delta_cents"] = float(rng.normal(420.0, 30.0))
        feats["abs_delta_cents"] = abs(feats["net_delta_cents"])
        feats["monotonic_path_ratio"] = float(np.clip(rng.normal(0.88, 0.05), 0.0, 1.0))
        feats["oscillation_rate_hz"] = float(max(0.0, rng.normal(0.3, 0.15)))
        feats["oscillation_cycles"] = 0.0
        feats["vel_abs_mean_cps"] = float(max(700.0, rng.normal(1750.0, 140.0)))
        feats["vel_abs_p90_cps"] = float(max(1100.0, rng.normal(2550.0, 180.0)))
        feats["vel_abs_max_cps"] = float(max(1400.0, rng.normal(3100.0, 220.0)))
        feats["onset_slope_80ms_cps"] = float(rng.normal(1700.0, 180.0))
        feats["swaras_crossed"] = 3.0

    return {
        "clip_id": clip_id,
        "video_id": video_id,
        "clip_label": f"Clip {clip_id}",
        "voice": voice,
        "instrument": "violin" if voice == "violin" else "vocal",
        "raga": "shanmukhapriya",
        "t_start": round(t_start, 3),
        "t_end": round(t_end, 3),
        "start_cents": round(start_cents, 2),
        "end_cents": round(end_cents, 2),
        "heuristic_label": heuristic_label,
        "features": feats,
    }


def test_contextual_features_have_zero_nan_and_capture_neighbor_jumps() -> None:
    rng = np.random.default_rng(101)
    # Intentionally supply out-of-order spans inside the same (clip_id, voice)
    sp2 = _make_contextual_span(
        2,
        clip_id="c1",
        video_id="v1",
        voice="vocal",
        t_start=1.20,
        t_end=1.80,
        start_cents=700.0,
        end_cents=720.0,
        true_label="kampita",
        heuristic_label="kampita",
        rng=rng,
    )
    sp0 = _make_contextual_span(
        0,
        clip_id="c1",
        video_id="v1",
        voice="vocal",
        t_start=0.10,
        t_end=0.60,
        start_cents=300.0,
        end_cents=350.0,
        true_label="nyasa",
        heuristic_label="nyasa",
        rng=rng,
    )
    sp1 = _make_contextual_span(
        1,
        clip_id="c1",
        video_id="v1",
        voice="vocal",
        t_start=0.75,
        t_end=1.05,
        start_cents=500.0,
        end_cents=550.0,
        true_label="dhalu",
        heuristic_label="dhalu",
        rng=rng,
    )
    # Inject a NaN optional feature on sp1 to verify strict finite imputation
    sp1["features"]["vel_skewness"] = float("nan")  # type: ignore[index]

    # Far-away span (> 1.0 s gap) should zero out neighbor jump & prev_span_dur_s and cap gap at 2.0
    sp3 = _make_contextual_span(
        3,
        clip_id="c1",
        video_id="v1",
        voice="vocal",
        t_start=5.50,
        t_end=6.00,
        start_cents=1200.0,
        end_cents=1200.0,
        true_label="nyasa",
        heuristic_label="nyasa",
        rng=rng,
    )

    spans = [sp2, sp0, sp1, sp3]
    x_mat, f_names, valid_idxs = build_contextual_feature_matrix(spans)

    assert f_names == ML_FEATURE_KEYS
    assert len(f_names) == 25
    assert all(k in f_names for k in CONTEXT_FEATURE_KEYS)
    assert x_mat.shape == (4, 25)
    assert valid_idxs == [0, 1, 2, 3]
    assert np.all(np.isfinite(x_mat))

    col = {k: i for i, k in enumerate(f_names)}

    # Row 1 is sp0 (first chronologically: 0.10..0.60 -> next sp1 at 0.75..1.05)
    assert x_mat[1, col["prev_gap_s"]] == pytest.approx(2.0, abs=1e-4)
    assert x_mat[1, col["next_gap_s"]] == pytest.approx(0.15, abs=1e-4)
    assert x_mat[1, col["prev_pitch_jump_cents"]] == pytest.approx(0.0, abs=1e-4)
    assert x_mat[1, col["next_pitch_jump_cents"]] == pytest.approx(150.0, abs=1e-2)  # 500 - 350

    # Row 2 is sp1 (0.75..1.05; prev sp0 ended at 0.60 / 350c, next sp2 starts at 1.20 / 700c)
    assert x_mat[2, col["prev_gap_s"]] == pytest.approx(0.15, abs=1e-4)
    assert x_mat[2, col["next_gap_s"]] == pytest.approx(0.15, abs=1e-4)
    assert x_mat[2, col["prev_pitch_jump_cents"]] == pytest.approx(150.0, abs=1e-2)  # 500 - 350
    assert x_mat[2, col["next_pitch_jump_cents"]] == pytest.approx(150.0, abs=1e-2)  # 700 - 550
    assert x_mat[2, col["prev_span_dur_s"]] == pytest.approx(0.50, abs=1e-4)
    assert x_mat[2, col["next_span_dur_s"]] == pytest.approx(0.60, abs=1e-4)

    # Row 3 is sp3 (gap = 3.70 s -> capped at 2.0, jump/dur zeroed)
    assert x_mat[3, col["prev_gap_s"]] == pytest.approx(2.0, abs=1e-4)
    assert x_mat[3, col["prev_pitch_jump_cents"]] == pytest.approx(0.0, abs=1e-4)
    assert x_mat[3, col["prev_span_dur_s"]] == pytest.approx(0.0, abs=1e-4)


def test_champion_vs_challenger_group_cv_and_uncertain_queue(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    classes = ("nyasa", "kampita", "dhalu")
    videos = ("vid_A", "vid_B", "vid_C", "vid_D")

    corpus_spans: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []

    # 120 verified spans across 4 independent video_id groups (10 per class per video)
    # Give rules Champion deliberate 40% error rate so Challenger decisively wins on OOF Macro-F1
    t_cursor = {v: 0.2 for v in videos}
    idx = 0
    for vid in videos:
        for cls in classes:
            for j in range(10):
                t0 = t_cursor[vid]
                dur = 0.55 if cls != "dhalu" else 0.30
                t1 = t0 + dur
                t_cursor[vid] = t1 + 0.12
                heur = cls if (j % 5 >= 2) else ("vali_kurula" if cls == "kampita" else "nyasa")
                sp = _make_contextual_span(
                    idx,
                    clip_id=f"clip_{vid}",
                    video_id=vid,
                    voice="vocal",
                    t_start=t0,
                    t_end=t1,
                    start_cents=300.0 + 100.0 * (j % 3),
                    end_cents=300.0 + 100.0 * ((j + 1) % 3),
                    true_label=cls,
                    heuristic_label=heur,
                    rng=rng,
                )
                corpus_spans.append(sp)
                annotations.append(
                    {
                        "clip_id": sp["clip_id"],
                        "voice": "vocal",
                        "start_s": sp["t_start"],
                        "end_s": sp["t_end"],
                        "predicted_primitive": heur,
                        "true_label": cls,
                        "status": "confirmed" if heur == cls else "relabeled",
                    }
                )
                idx += 1

    # Add 35 unverified spans (including borderline mixtures) for the Active-Learning Queue
    for u in range(35):
        vid = videos[u % len(videos)]
        t0 = t_cursor[vid]
        t1 = t0 + 0.45
        t_cursor[vid] = t1 + 0.15
        sp = _make_contextual_span(
            idx + u,
            clip_id=f"clip_{vid}",
            video_id=vid,
            voice="vocal",
            t_start=t0,
            t_end=t1,
            start_cents=500.0,
            end_cents=620.0,
            true_label=classes[u % 3],
            heuristic_label="nyasa",
            rng=rng,
        )
        # Make half of them ambiguous borderline spans between nyasa & kampita
        if u % 2 == 0:
            sp["features"]["local_excursion_cents"] = 95.0  # type: ignore[index]
            sp["features"]["oscillation_rate_hz"] = 2.8  # type: ignore[index]
        corpus_spans.append(sp)

    model_dir = tmp_path / "ml_models"
    assert load_ml_status(model_dir)["trained"] is False

    report = train_and_evaluate_challenger(
        annotations,
        corpus_spans,
        model_dir=model_dir,
        random_state=42,
    )
    json.dumps(report, allow_nan=False)

    assert report["backend"] in {"lightgbm", "hist_gbdt"}
    assert "StratifiedGroupKFold" in report["cv_strategy"]
    assert "group=video_id" in report["cv_strategy"]
    assert report["n_video_groups"] == 4
    assert report["n_train_spans"] == 120
    assert report["n_classes"] == 3
    assert report["challenger"]["oof_macro_f1"] >= 0.90
    assert report["delta_macro_f1"] >= 0.03
    assert report["verdict"] == "challenger_wins"
    assert len(report["feature_importances"]) == 10
    assert len(report["uncertain_queue"]) == 25
    # Verify queue is sorted by entropy descending
    ents = [q["entropy"] for q in report["uncertain_queue"]]
    assert ents == sorted(ents, reverse=True)

    # Verify saved artifacts & inference helper
    status = load_ml_status(model_dir)
    assert status["trained"] is True
    assert len(status["uncertain_queue"]) == 25

    artifact = load_challenger_artifact(model_dir)
    assert artifact is not None
    preds = predict_clip_spans(corpus_spans[:10], artifact)
    assert len(preds) == 10
    for p in preds.values():
        assert p["ml_label"] in classes
        assert 0.0 <= p["ml_confidence"] <= 1.0
        assert len(p["ml_top2"]) == 2

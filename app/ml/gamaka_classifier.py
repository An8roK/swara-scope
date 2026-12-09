"""Champion-vs-Challenger Gamaka ML Pipeline & Active-Learning Queue (SwaraScope v0.7.0).

Lives under ``app/ml/`` so ``core/`` remains 100% pure (zero scikit-learn or LightGBM imports).
- Matches verified annotations (``data/annotations.jsonl``) to corpus spans without label leakage.
- Runs anti-leakage ``StratifiedGroupKFold`` by ``video_id`` (with graceful fallbacks) comparing
  the v0.2.1 rules Champion against a balanced Histogram-GBDT Challenger (LightGBM if installed,
  else ``sklearn.ensemble.HistGradientBoostingClassifier``).
- Persists ``gamaka_challenger.pkl`` and ``gamaka_eval_report.json`` atomically to ``data/models/``.
- Produces a Top-25 highest-entropy uncertain span queue for prioritized future auditing.
"""

from __future__ import annotations

import json
import math
import os
import pickle
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from core.gamaka_ml_features import (
    ML_FEATURE_DISPLAY_LABELS,
    ML_FEATURE_KEYS,
    build_contextual_feature_matrix,
)

MODEL_FILENAME = "gamaka_challenger.pkl"
REPORT_FILENAME = "gamaka_eval_report.json"

_ARTIFACT_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _safe_num(val: float, decimals: int = 4, default: float = 0.0) -> float:
    f = float(val)
    if not math.isfinite(f):
        f = float(default)
    return round(f, decimals)


def _interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0.0:
        return 0.0
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 1e-9 else 0.0


def _span_times(rec: dict[str, Any]) -> tuple[float, float]:
    t0 = rec.get("t_start") if rec.get("t_start") is not None else rec.get("start_s", 0.0)
    t1 = rec.get("t_end") if rec.get("t_end") is not None else rec.get("end_s", t0)
    return float(t0), float(t1)


def _create_challenger_estimator(random_state: int) -> tuple[str, Any]:
    """Use LightGBM when pre-installed, otherwise scikit-learn HistGradientBoostingClassifier."""
    try:
        from lightgbm import LGBMClassifier  # type: ignore[import-untyped]

        est = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample_for_bin=50000,
            class_weight="balanced",
            random_state=int(random_state),
            verbose=-1,
            n_jobs=1,
        )
        return "lightgbm", est
    except Exception:
        est = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=int(random_state),
        )
        return "hist_gbdt", est


def _compute_metrics_block(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
) -> dict[str, Any]:
    """Compute finite macro-F1, weighted-F1, accuracy, per-class metrics, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0.0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0.0))
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1_arr, supp = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0.0,
    )
    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls in enumerate(classes):
        per_class[cls] = {
            "precision": _safe_num(float(prec[idx]), 4),
            "recall": _safe_num(float(rec[idx]), 4),
            "f1": _safe_num(float(f1_arr[idx]), 4),
            "support": int(supp[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    oov_count = sum(1 for p in y_pred if p not in set(classes))

    return {
        "oof_macro_f1": _safe_num(macro_f1, 4),
        "oof_weighted_f1": _safe_num(weighted_f1, 4),
        "oof_accuracy": _safe_num(acc, 4),
        "per_class": per_class,
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
        "out_of_vocab_predictions": int(oov_count),
    }


def _select_cv_splits(
    y: np.ndarray,
    video_groups: np.ndarray,
    clip_groups: np.ndarray,
    classes: list[str],
    *,
    random_state: int,
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Build leak-free CV splits prioritizing video_id grouping -> clip_id grouping -> StratifiedKFold."""
    n_videos = int(len(set(video_groups.tolist())))
    n_clips = int(len(set(clip_groups.tolist())))
    min_cls_count = int(min(Counter(y.tolist()).values()))
    n_classes = len(classes)

    def _try_group_cv(groups: np.ndarray, group_name: str, max_k: int) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]] | None:
        for k in range(min(5, max_k), 1, -1):
            sgkf = StratifiedGroupKFold(n_splits=k)
            splits = list(sgkf.split(np.zeros(len(y)), y, groups))
            # Ensure every training fold contains at least 2 classes (ideally all classes)
            if all(len(set(y[tr].tolist())) == n_classes and len(va) > 0 for tr, va in splits):
                return f"StratifiedGroupKFold(n_splits={k}, group={group_name})", splits
        for k in range(min(5, max_k), 1, -1):
            sgkf = StratifiedGroupKFold(n_splits=k)
            splits = list(sgkf.split(np.zeros(len(y)), y, groups))
            if all(len(set(y[tr].tolist())) >= 2 and len(va) > 0 for tr, va in splits):
                return f"StratifiedGroupKFold(n_splits={k}, group={group_name})", splits
        return None

    if n_videos >= 3:
        res = _try_group_cv(video_groups, "video_id", n_videos)
        if res is not None:
            return res

    if n_clips >= 3:
        res = _try_group_cv(clip_groups, "clip_id", n_clips)
        if res is not None:
            return res

    k_strat = max(2, min(5, min_cls_count))
    skf = StratifiedKFold(n_splits=k_strat, shuffle=True, random_state=int(random_state))
    splits = list(skf.split(np.zeros(len(y)), y))
    return f"StratifiedKFold(n_splits={k_strat})", splits


def _compute_training_clip_bounds(x_mat: np.ndarray, mad_clip: float = 6.0) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for j in range(x_mat.shape[1]):
        col = x_mat[:, j]
        med = float(np.median(col))
        mad = float(np.median(np.abs(col - med)))
        if mad > 1e-9:
            sigma = 1.4826 * mad
            bounds.append((med - mad_clip * sigma, med + mad_clip * sigma))
        else:
            c_std = float(np.std(col))
            c_mean = float(np.mean(col))
            if c_std > 1e-9:
                bounds.append((c_mean - mad_clip * c_std, c_mean + mad_clip * c_std))
            else:
                bounds.append((med - 1e6, med + 1e6))
    return bounds


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj, indent=2, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(path, raw)


def train_and_evaluate_challenger(
    annotated_spans: Sequence[dict[str, Any]],
    all_corpus_spans: Sequence[dict[str, Any]],
    *,
    model_dir: str | Path,
    random_state: int = 42,
    min_samples_per_class: int = 5,
    min_total_matched: int = 20,
    uncertain_top_k: int = 25,
) -> dict[str, Any]:
    """Train & evaluate the ML Challenger vs. v0.2.1 Rules Champion using anti-leakage group CV."""
    if not all_corpus_spans:
        raise ValueError("No corpus spans available for ML training. Analyze or cache clips first.")
    if not annotated_spans:
        raise ValueError("No verified annotations found. Verify at least 20 spans across 2+ classes first.")

    # Stage 1: Compute contextual features over the full ordered corpus (zero label leakage)
    x_all, feature_names, valid_indices = build_contextual_feature_matrix(all_corpus_spans)
    if x_all.shape[0] == 0:
        raise ValueError("No valid feature-bearing spans could be built from the corpus.")

    # Index valid corpus rows by (clip_id, voice)
    corpus_by_cv: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row_idx, span_idx in enumerate(valid_indices):
        sp = all_corpus_spans[span_idx]
        corpus_by_cv[(str(sp.get("clip_id", "")), str(sp.get("voice", "vocal")))].append(row_idx)

    # Match verified annotations to corpus spans via IoU >= 0.5 or mutual midpoint overlap
    matched_pairs: list[tuple[int, dict[str, Any]]] = []
    used_rows: set[int] = set()

    for ann in annotated_spans:
        true_lbl = str(ann.get("true_label") or "").strip().lower()
        if not true_lbl:
            continue
        cid = str(ann.get("clip_id") or "")
        voice = str(ann.get("voice") or "vocal")
        a0, a1 = _span_times(ann)
        if a1 <= a0:
            continue
        a_mid = 0.5 * (a0 + a1)

        best_row: int | None = None
        best_score = -1.0
        for row_idx in corpus_by_cv.get((cid, voice), ()):
            if row_idx in used_rows:
                continue
            sp = all_corpus_spans[valid_indices[row_idx]]
            s0, s1 = _span_times(sp)
            iou = _interval_iou(a0, a1, s0, s1)
            s_mid = 0.5 * (s0 + s1)
            mutual_mid = (s0 <= a_mid <= s1) and (a0 <= s_mid <= a1)
            if iou >= 0.5 or mutual_mid:
                score = iou + (0.05 if mutual_mid else 0.0)
                if score > best_score:
                    best_score = score
                    best_row = row_idx

        if best_row is not None:
            used_rows.add(best_row)
            matched_pairs.append((best_row, ann))

    if not matched_pairs:
        raise ValueError(
            "Could not match verified annotations to extracted corpus spans "
            "(check that the annotated clips exist in .cache/)."
        )

    # Stage 2: Class hygiene (keep classes with >= min_samples_per_class)
    raw_class_counts = Counter(str(ann["true_label"]).strip().lower() for _, ann in matched_pairs)
    eligible_classes = sorted(cls for cls, cnt in raw_class_counts.items() if cnt >= min_samples_per_class)
    excluded_classes = {
        cls: int(cnt) for cls, cnt in sorted(raw_class_counts.items()) if cnt < min_samples_per_class
    }

    eligible_pairs = [
        (row_idx, ann)
        for row_idx, ann in matched_pairs
        if str(ann["true_label"]).strip().lower() in eligible_classes
    ]

    if len(eligible_classes) < 2 or len(eligible_pairs) < min_total_matched:
        raise ValueError(
            f"Insufficient verified training data: found {len(eligible_pairs)} matched spans across "
            f"{len(eligible_classes)} eligible class(es) (min {min_samples_per_class}/class, "
            f"need >= 2 classes and >= {min_total_matched} matched spans)."
        )

    train_rows = np.asarray([row_idx for row_idx, _ in eligible_pairs], dtype=np.int64)
    x_train = x_all[train_rows]
    y_train = np.asarray([str(ann["true_label"]).strip().lower() for _, ann in eligible_pairs], dtype=object)

    rules_pred: list[str] = []
    video_groups_list: list[str] = []
    clip_groups_list: list[str] = []
    inst_counts: Counter[str] = Counter()

    for row_idx, ann in eligible_pairs:
        sp = all_corpus_spans[valid_indices[int(row_idx)]]
        h_lbl = str(sp.get("heuristic_label") or ann.get("predicted_primitive") or "unknown").strip().lower()
        rules_pred.append(h_lbl)
        cid = str(sp.get("clip_id") or ann.get("clip_id") or "")
        vid = str(sp.get("video_id") or cid)
        video_groups_list.append(vid)
        clip_groups_list.append(cid)
        inst_counts[str(sp.get("instrument") or sp.get("voice") or "vocal")] += 1

    video_groups = np.asarray(video_groups_list, dtype=object)
    clip_groups = np.asarray(clip_groups_list, dtype=object)
    n_video_groups = len(set(video_groups_list))
    n_clip_groups = len(set(clip_groups_list))

    # Stage 3: Anti-leakage CV (StratifiedGroupKFold by video_id -> clip_id -> StratifiedKFold)
    cv_strategy, splits = _select_cv_splits(
        y_train,
        video_groups,
        clip_groups,
        eligible_classes,
        random_state=random_state,
    )

    backend_name, _ = _create_challenger_estimator(random_state)
    cls_to_idx = {c: i for i, c in enumerate(eligible_classes)}
    n_train = len(y_train)
    n_cls = len(eligible_classes)
    oof_probs = np.zeros((n_train, n_cls), dtype=np.float64)
    oof_covered = np.zeros(n_train, dtype=bool)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        _, est = _create_challenger_estimator(random_state + fold_idx)
        est.fit(x_train[tr_idx], y_train[tr_idx])
        fold_proba = np.asarray(est.predict_proba(x_train[va_idx]), dtype=np.float64)
        est_classes = [str(c) for c in est.classes_]
        for col_i, c_name in enumerate(est_classes):
            if c_name in cls_to_idx:
                oof_probs[va_idx, cls_to_idx[c_name]] = fold_proba[:, col_i]
        oof_covered[va_idx] = True

    ml_oof_pred = [eligible_classes[int(np.argmax(oof_probs[i]))] for i in range(n_train)]
    y_true_list = [str(v) for v in y_train.tolist()]

    champion_metrics = _compute_metrics_block(y_true_list, rules_pred, eligible_classes)
    challenger_metrics = _compute_metrics_block(y_true_list, ml_oof_pred, eligible_classes)

    delta_macro_f1 = float(challenger_metrics["oof_macro_f1"] - champion_metrics["oof_macro_f1"])
    delta_weighted_f1 = float(challenger_metrics["oof_weighted_f1"] - champion_metrics["oof_weighted_f1"])
    delta_accuracy = float(challenger_metrics["oof_accuracy"] - champion_metrics["oof_accuracy"])

    if delta_macro_f1 >= 0.03 and n_video_groups >= 3 and n_cls >= 3:
        verdict = "challenger_wins"
        verdict_reason = (
            f"Challenger beats Rules by +{delta_macro_f1:.3f} OOF Macro-F1 across "
            f"{n_video_groups} independent videos and {n_cls} classes."
        )
    elif delta_macro_f1 < -0.03:
        verdict = "keep_rules_champion"
        verdict_reason = (
            f"Rules Champion outperforms ML Challenger by {abs(delta_macro_f1):.3f} OOF Macro-F1; "
            "keep Rules as default and audit high-entropy spans."
        )
    else:
        verdict = "tie_or_insufficient_diversity"
        if n_video_groups < 3 or n_cls < 3:
            verdict_reason = (
                f"Need >= 3 video groups and >= 3 classes for promotion "
                f"(currently {n_video_groups} videos, {n_cls} classes; Δ Macro-F1 = {delta_macro_f1:+.3f})."
            )
        else:
            verdict_reason = (
                f"Champion and Challenger are within ±0.03 OOF Macro-F1 ({delta_macro_f1:+.3f}); "
                "keep Rules default while auditing uncertain spans."
            )

    # Stage 4: Final model on all eligible verified spans + permutation feature importance
    _, final_model = _create_challenger_estimator(random_state)
    final_model.fit(x_train, y_train)

    perm = permutation_importance(
        final_model,
        x_train,
        y_train,
        scoring="f1_macro",
        n_repeats=5,
        random_state=int(random_state),
        n_jobs=1,
    )
    imp_means = np.asarray(perm.importances_mean, dtype=np.float64)
    imp_stds = np.asarray(perm.importances_std, dtype=np.float64)
    imp_order = np.argsort(-imp_means)
    feature_importances = [
        {
            "feature": feature_names[int(j)],
            "label": ML_FEATURE_DISPLAY_LABELS.get(feature_names[int(j)], feature_names[int(j)]),
            "importance_mean": _safe_num(float(imp_means[int(j)]), 4),
            "importance_std": _safe_num(float(imp_stds[int(j)]), 4),
        }
        for j in imp_order[:10]
    ]

    # Stage 5: Active-learning Top-25 highest-entropy uncertain spans on all unverified corpus spans
    unverified_rows = np.asarray([r for r in range(x_all.shape[0]) if r not in used_rows], dtype=np.int64)
    uncertain_queue: list[dict[str, Any]] = []
    if unverified_rows.size > 0:
        x_unv = x_all[unverified_rows]
        unv_proba = np.asarray(final_model.predict_proba(x_unv), dtype=np.float64)
        final_classes = [str(c) for c in final_model.classes_]
        clipped_p = np.clip(unv_proba, 1e-12, 1.0)
        entropies = -np.sum(clipped_p * np.log(clipped_p), axis=1)
        order_ent = np.argsort(-entropies)

        for rank_i, pos in enumerate(order_ent[:uncertain_top_k]):
            row_idx = int(unverified_rows[int(pos)])
            sp = all_corpus_spans[valid_indices[row_idx]]
            probs_row = unv_proba[int(pos)]
            top_cols = np.argsort(-probs_row)[:2]
            top2 = [
                {
                    "label": final_classes[int(c_i)],
                    "prob": _safe_num(float(probs_row[int(c_i)]), 4),
                }
                for c_i in top_cols
            ]
            s0, s1 = _span_times(sp)
            uncertain_queue.append(
                {
                    "rank": rank_i + 1,
                    "clip_id": str(sp.get("clip_id") or ""),
                    "clip_label": str(sp.get("clip_label") or str(sp.get("clip_id") or "")[:10]),
                    "voice": str(sp.get("voice") or "vocal"),
                    "instrument": str(sp.get("instrument") or sp.get("voice") or "vocal"),
                    "raga": str(sp.get("raga") or "chromatic"),
                    "t_start": _safe_num(s0, 3),
                    "t_end": _safe_num(s1, 3),
                    "heuristic_label": str(sp.get("heuristic_label") or "unknown"),
                    "top2_probs": top2,
                    "entropy": _safe_num(float(entropies[int(pos)]), 4),
                }
            )

    trained_utc = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "schema_version": "v0.7.0",
        "trained_utc": trained_utc,
        "backend": backend_name,
        "cv_strategy": cv_strategy,
        "n_annotations_input": int(len(annotated_spans)),
        "n_matched_total": int(len(matched_pairs)),
        "n_train_spans": int(n_train),
        "n_unverified_scored": int(unverified_rows.size),
        "n_classes": int(n_cls),
        "classes": list(eligible_classes),
        "excluded_classes": excluded_classes,
        "n_video_groups": int(n_video_groups),
        "n_clip_groups": int(n_clip_groups),
        "instrument_counts": dict(inst_counts.most_common()),
        "n_features": int(len(feature_names)),
        "feature_names": list(feature_names),
        "champion": champion_metrics,
        "challenger": challenger_metrics,
        "delta_macro_f1": _safe_num(delta_macro_f1, 4),
        "delta_weighted_f1": _safe_num(delta_weighted_f1, 4),
        "delta_accuracy": _safe_num(delta_accuracy, 4),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "feature_importances": feature_importances,
        "uncertain_queue": uncertain_queue,
    }

    # Stage 6: Persist model artifact & JSON report atomically
    out_dir = Path(model_dir)
    clip_bounds = _compute_training_clip_bounds(x_all)
    artifact = {
        "schema_version": "v0.7.0",
        "trained_utc": trained_utc,
        "backend": backend_name,
        "classes": [str(c) for c in final_model.classes_],
        "feature_names": list(feature_names),
        "clip_bounds": clip_bounds,
        "model": final_model,
    }
    _atomic_write_bytes(out_dir / MODEL_FILENAME, pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL))
    _atomic_write_json(out_dir / REPORT_FILENAME, report)

    # Clear artifact cache for this directory so next inference loads fresh weights
    resolved_dir = str(out_dir.resolve())
    for k in [k for k in _ARTIFACT_CACHE if k[0] == resolved_dir]:
        _ARTIFACT_CACHE.pop(k, None)

    return report


def load_ml_status(model_dir: str | Path) -> dict[str, Any]:
    """Return ``{"trained": bool, "report": ..., "uncertain_queue": [...]}`` safely even if untrained."""
    out_dir = Path(model_dir)
    model_path = out_dir / MODEL_FILENAME
    report_path = out_dir / REPORT_FILENAME
    if not model_path.is_file() or not report_path.is_file():
        return {"trained": False, "report": None, "uncertain_queue": []}
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return {"trained": False, "report": None, "uncertain_queue": []}
        queue = report.get("uncertain_queue")
        return {
            "trained": True,
            "report": report,
            "uncertain_queue": queue if isinstance(queue, list) else [],
        }
    except Exception:
        return {"trained": False, "report": None, "uncertain_queue": []}


def load_challenger_artifact(model_dir: str | Path) -> dict[str, Any] | None:
    """Load cached challenger model artifact from ``model_dir`` if present."""
    out_dir = Path(model_dir)
    model_path = out_dir / MODEL_FILENAME
    if not model_path.is_file():
        return None
    mtime_ns = model_path.stat().st_mtime_ns
    key = (str(out_dir.resolve()), int(mtime_ns))
    cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        artifact = pickle.loads(model_path.read_bytes())
        if not isinstance(artifact, dict) or "model" not in artifact:
            return None
        _ARTIFACT_CACHE[key] = artifact
        return artifact
    except Exception:
        return None


def predict_clip_spans(
    spans: Sequence[dict[str, Any]],
    artifact: dict[str, Any] | None,
) -> dict[int, dict[str, Any]]:
    """Predict soft ML probabilities per valid span index without mutating original heuristic fields."""
    if not spans or artifact is None:
        return {}
    model = artifact.get("model")
    if model is None:
        return {}

    clip_bounds = artifact.get("clip_bounds")
    x_mat, _, valid_indices = build_contextual_feature_matrix(spans, clip_bounds=clip_bounds)
    if x_mat.shape[0] == 0:
        return {}

    proba = np.asarray(model.predict_proba(x_mat), dtype=np.float64)
    classes = [str(c) for c in artifact.get("classes", getattr(model, "classes_", []))]
    if not classes or proba.shape[1] != len(classes):
        return {}

    preds: dict[int, dict[str, Any]] = {}
    for row_i, span_idx in enumerate(valid_indices):
        row_p = proba[row_i]
        top_cols = np.argsort(-row_p)[:2]
        top2 = [
            {
                "label": classes[int(c_i)],
                "prob": _safe_num(float(row_p[int(c_i)]), 4),
            }
            for c_i in top_cols
        ]
        preds[int(span_idx)] = {
            "ml_label": top2[0]["label"],
            "ml_confidence": top2[0]["prob"],
            "ml_top2": top2,
        }
    return preds

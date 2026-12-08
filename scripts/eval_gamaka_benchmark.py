"""SwaraScope v0.2.1 Gamaka Benchmark Evaluation CLI.

Reads an append-only JSONL annotation file (``data/annotations.jsonl``),
deduplicates latest verdicts per unique ``(clip_id, voice, start_s, end_s)``
span, computes macro & fine-grained precision/recall/F1 and overall heuristic
agreement rate, and prints an ASCII confusion matrix (predicted rows vs. true columns).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.annotations import load_latest_annotations, summarize_annotations
from core import __brand__
from core.gamaka import GAMAKA_REGISTRY, MACRO_STATE_META


def _label_to_macro_key(label: str) -> str:
    if label in GAMAKA_REGISTRY:
        return MACRO_STATE_META[int(GAMAKA_REGISTRY[label].macro_state)]["key"]
    if label == "multi_swara":
        return "strike_compound"
    if label in ("not_an_ornament", "rejected", "unvoiced"):
        return "rejected"
    return "other"


def _compute_prf1(pairs: list[tuple[str, str]]) -> dict[str, dict[str, float | int]]:
    """Compute per-class precision, recall, F1, and support from ``(pred, truth)`` pairs."""
    labels = sorted({p for p, _ in pairs} | {t for _, t in pairs})
    stats: dict[str, dict[str, float | int]] = {}
    for lbl in labels:
        tp = sum(1 for p, t in pairs if p == lbl and t == lbl)
        fp = sum(1 for p, t in pairs if p == lbl and t != lbl)
        fn = sum(1 for p, t in pairs if p != lbl and t == lbl)
        support = tp + fn
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        stats[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    return stats


def _format_ascii_confusion(confusion: dict[str, dict[str, int]]) -> str:
    row_labels = sorted(confusion.keys())
    col_labels = sorted({c for row in confusion.values() for c in row.keys()})
    if not row_labels or not col_labels:
        return "  (no annotations to tabulate)"

    col_w = max(8, max(len(c) for c in col_labels) + 2)
    row_w = max(14, max(len(r) for r in row_labels) + 2)

    header = f"  {'pred \\ truth':<{row_w}s}" + "".join(f"{c:>{col_w}s}" for c in col_labels)
    sep = "  " + "-" * (row_w + col_w * len(col_labels))
    lines = [header, sep]
    for r in row_labels:
        row_cells = "".join(f"{confusion[r].get(c, 0):>{col_w}d}" for c in col_labels)
        lines.append(f"  {r:<{row_w}s}{row_cells}")
    return "\n".join(lines)


def evaluate_annotations_file(annotations_path: Path) -> dict[str, Any]:
    """Compute full macro/fine metrics and confusion matrix for ``annotations_path``."""
    latest = load_latest_annotations(annotations_path)
    summary = summarize_annotations(annotations_path)

    fine_pairs = [
        (str(rec.get("predicted_primitive") or "none"), str(rec.get("true_label") or "unknown"))
        for rec in latest
    ]
    macro_pairs = [(_label_to_macro_key(p), _label_to_macro_key(t)) for p, t in fine_pairs]

    macro_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for mp, mt in macro_pairs:
        macro_confusion[mp][mt] += 1

    return {
        "summary": summary,
        "fine_metrics": _compute_prf1(fine_pairs),
        "macro_metrics": _compute_prf1(macro_pairs),
        "macro_confusion": {k: dict(v) for k, v in macro_confusion.items()},
    }


def print_report(annotations_path: Path, report: dict[str, Any]) -> None:
    s = report["summary"]
    print("=" * 78)
    print(f"  {__brand__} v0.2.1 — Gamaka Benchmark Evaluation")
    print(f"  Annotations: {annotations_path}")
    print("=" * 78)
    print(
        f"  Total Unique Spans : {s['total']} "
        f"(Confirmed: {s['confirmed']}, Relabeled: {s['relabeled']}, "
        f"Multi-Swara: {s['multi_swara']}, Rejected: {s['rejected']})"
    )
    print(f"  Heuristic Agreement: {100.0 * s['agreement_rate']:.2f}%")

    if s["total"] == 0:
        print("\n  No annotations found yet. Verify/relabel spans in the Workbench UI to populate.")
        print("=" * 78)
        return

    print("\n--- Macro Family Precision / Recall / F1 ---")
    print(f"  {'Macro Family':<18s} {'Prec':>8s} {'Recall':>8s} {'F1':>8s} {'Support':>9s}")
    for lbl, m in report["macro_metrics"].items():
        print(f"  {lbl:<18s} {m['precision']:8.3f} {m['recall']:8.3f} {m['f1']:8.3f} {m['support']:9d}")

    print("\n--- Fine-Grained Primitive Precision / Recall / F1 ---")
    print(f"  {'Primitive':<18s} {'Prec':>8s} {'Recall':>8s} {'F1':>8s} {'Support':>9s}")
    for lbl, m in report["fine_metrics"].items():
        print(f"  {lbl:<18s} {m['precision']:8.3f} {m['recall']:8.3f} {m['f1']:8.3f} {m['support']:9d}")

    print("\n--- Fine-Grained Confusion Matrix (Predicted Rows vs. True Label Columns) ---")
    print(_format_ascii_confusion(s["confusion_matrix"]))
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="eval_gamaka_benchmark.py",
        description=f"{__brand__} v0.2.1 — Evaluate heuristic gamaka segmentation against verified JSONL annotations",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=REPO_ROOT / "data" / "annotations.jsonl",
        help="Path to append-only JSONL annotations file",
    )
    args = parser.parse_args()
    report = evaluate_annotations_file(args.annotations)
    print_report(args.annotations, report)


if __name__ == "__main__":
    main()

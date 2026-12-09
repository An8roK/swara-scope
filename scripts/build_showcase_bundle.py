"""Build a non-destructive, compacted public showcase bundle in ``deploy_bundle/``.

Reads all cached clips from ``.cache/`` and artifacts from ``data/`` WITHOUT modifying
any source files:
  1. Ensures fresh portable ``attributed_cache.json`` and ``spans_cache.json`` per clip.
  2. Transcodes browser playback stems (``mix``, ``vocal``, ``violin``, plus ``drone`` if present)
     into compact 96 kbps ``.mp3`` via ``ffmpeg`` (skipping unused intermediate stems).
  3. Copies ``annotations.jsonl``, overrides, and ``data/models/`` into ``deploy_bundle/data/``.
  4. Pre-bakes default ``UMAP + HDBSCAN`` explorer payloads (``all`` & ``pitch_only``) into
     ``deploy_bundle/data/prebuilt_clusters/`` for sub-250 ms Cloud Run cold renders.

Run:
    .venv\\Scripts\\python.exe scripts/build_showcase_bundle.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.analysis import (
    PREBUILT_INSTRUMENT_SCOPES,
    _collect_clip_gamaka_spans,
    compute_cluster_explore_payload,
    compute_prebuilt_cluster_signature,
    list_cached_clips,
    load_attributed_clip_contours,
    prebuilt_cluster_filename,
    resolve_stem_file,
)

PLAYBACK_STEMS: tuple[str, ...] = ("mix", "vocal", "violin", "drone")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _transcode_to_mp3(ffmpeg_bin: str, src: Path, dst: Path, bitrate: str = "96k") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-ar",
        "44100",
        "-loglevel",
        "error",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"ffmpeg failed for {src} -> {dst}: {res.stderr.strip()}")


def build_showcase_bundle(
    *,
    src_cache: Path,
    src_data: Path,
    out_dir: Path,
    bitrate: str = "96k",
    workers: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg to transcode showcase MP3 stems.")

    voice_ov = src_data / "voice_overrides.jsonl"
    inst_ov = src_data / "instrument_overrides.jsonl"
    ann_path = src_data / "annotations.jsonl"

    clips = list_cached_clips(src_cache, instrument_overrides_path=inst_ov)
    if not clips:
        raise RuntimeError(f"No cached clips found in {src_cache}")

    bundle_cache = out_dir / "cache"
    bundle_data = out_dir / "data"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    bundle_cache.mkdir(parents=True, exist_ok=True)
    bundle_data.mkdir(parents=True, exist_ok=True)

    print(f"Building SwaraScope showcase bundle for {len(clips)} clips -> {out_dir}", flush=True)

    # Step 1: Ensure attributed_cache.json & spans_cache.json exist on lossless source stems,
    # then copy metadata + parquet + caches into deploy_bundle/cache/<clip_id>/
    transcode_jobs: list[tuple[Path, Path]] = []
    for idx, c in enumerate(clips, start=1):
        cid = c["clip_id"]
        src_clip_dir = src_cache / cid
        dst_clip_dir = bundle_cache / cid
        dst_clip_dir.mkdir(parents=True, exist_ok=True)

        # Hydrate or generate lossless attributed_cache.json and spans_cache.json
        load_attributed_clip_contours(
            src_cache,
            cid,
            auto_reattribute=True,
            voice_overrides_path=voice_ov if voice_ov.is_file() else None,
            instrument_overrides_path=inst_ov if inst_ov.is_file() else None,
            need_kinematics=False,
        )
        _collect_clip_gamaka_spans(
            src_cache,
            cid,
            auto_reattribute=True,
            voice_overrides_path=voice_ov if voice_ov.is_file() else None,
            instrument_overrides_path=inst_ov if inst_ov.is_file() else None,
        )

        for fname in ("metadata.json", "pitch_curves.parquet", "attributed_cache.json", "spans_cache.json"):
            src_f = src_clip_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_clip_dir / fname)

        for stem_name in PLAYBACK_STEMS:
            stem_src = resolve_stem_file(src_cache, cid, stem_name)
            if stem_src is not None:
                stem_dst = dst_clip_dir / "stems" / f"{stem_name}.mp3"
                transcode_jobs.append((stem_src, stem_dst))

        if idx % 10 == 0 or idx == len(clips):
            print(f"  Prepared metadata & caches for {idx}/{len(clips)} clips", flush=True)

    # Step 2: Parallel ffmpeg MP3 transcoding (96 kbps)
    print(f"  Transcoding {len(transcode_jobs)} playback stems to {bitrate} MP3…", flush=True)
    done_stems = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_transcode_to_mp3, ffmpeg_bin, s, d, bitrate) for s, d in transcode_jobs]
        for fut in as_completed(futs):
            fut.result()
            done_stems += 1
            if done_stems % 25 == 0 or done_stems == len(transcode_jobs):
                print(f"    Transcoded {done_stems}/{len(transcode_jobs)} stems", flush=True)

    # Step 3: Copy data files (annotations, overrides, trained ML challenger artifacts)
    for fname in ("annotations.jsonl", "voice_overrides.jsonl", "instrument_overrides.jsonl"):
        src_f = src_data / fname
        if src_f.is_file():
            shutil.copy2(src_f, bundle_data / fname)

    src_models = src_data / "models"
    if src_models.is_dir():
        dst_models = bundle_data / "models"
        dst_models.mkdir(parents=True, exist_ok=True)
        for fname in ("gamaka_challenger.pkl", "gamaka_eval_report.json"):
            mf = src_models / fname
            if mf.is_file():
                shutil.copy2(mf, dst_models / fname)

    # Step 4: Pre-bake default UMAP + HDBSCAN explorer payloads across both feature spaces
    # and all 5 instrument scopes ("all", "vocal", "violin", "veena", "flute") -> 10 files total
    prebuilt_dir = bundle_data / "prebuilt_clusters"
    prebuilt_dir.mkdir(parents=True, exist_ok=True)
    b_ann = bundle_data / "annotations.jsonl"
    b_vov = bundle_data / "voice_overrides.jsonl"
    b_iov = bundle_data / "instrument_overrides.jsonl"
    bundle_clips = list_cached_clips(bundle_cache, instrument_overrides_path=b_iov if b_iov.is_file() else None)
    if len(bundle_clips) != len(clips):
        raise RuntimeError(f"Clip count mismatch in bundle: expected {len(clips)}, got {len(bundle_clips)}")

    target_ids = [c["clip_id"] for c in bundle_clips]
    prebuilt_stats: dict[str, Any] = {}
    for fs in ("all", "pitch_only"):
        for scope in PREBUILT_INSTRUMENT_SCOPES:
            ts = time.perf_counter()
            inst_arg = None if scope == "all" else [scope]
            payload = compute_cluster_explore_payload(
                bundle_cache,
                method="umap_hdbscan",
                feature_space=fs,
                instruments=inst_arg,
                min_cluster_size=25,
                n_clusters=10,
                auto_reattribute=True,
                annotations_path=b_ann if b_ann.is_file() else None,
                voice_overrides_path=b_vov if b_vov.is_file() else None,
                instrument_overrides_path=b_iov if b_iov.is_file() else None,
                prebuilt_clusters_dir=None,
                public_demo=False,
            )
            sig = compute_prebuilt_cluster_signature(
                target_ids,
                method="umap_hdbscan",
                feature_space=fs,
                scope=scope,
                min_cluster_size=25,
                auto_reattribute=True,
                annotations_path=b_ann if b_ann.is_file() else None,
                voice_overrides_path=b_vov if b_vov.is_file() else None,
                instrument_overrides_path=b_iov if b_iov.is_file() else None,
            )
            out_file = prebuilt_dir / prebuilt_cluster_filename(fs, scope)
            out_file.write_text(
                json.dumps({"signature": sig, "payload": payload}, separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )
            key = f"{fs}:{scope}"
            prebuilt_stats[key] = {
                "clusters": payload["n_clusters"],
                "spans": payload["n_spans"],
                "size_kb": round(out_file.stat().st_size / 1024.0, 1),
                "build_sec": round(time.perf_counter() - ts, 2),
            }
            print(
                f"  Pre-baked UMAP ({fs} / {scope}): {payload['n_clusters']} clusters, "
                f"{payload['n_spans']} spans -> {out_file.name} ({prebuilt_stats[key]['size_kb']} KB)",
                flush=True,
            )

    raw_mb = _dir_size_bytes(src_cache) / (1024.0 * 1024.0)
    bundle_mb = _dir_size_bytes(out_dir) / (1024.0 * 1024.0)
    stems_mb = sum(f.stat().st_size for f in bundle_cache.rglob("*.mp3")) / (1024.0 * 1024.0)
    parquet_mb = sum(f.stat().st_size for f in bundle_cache.rglob("*.parquet")) / (1024.0 * 1024.0)
    data_mb = _dir_size_bytes(bundle_data) / (1024.0 * 1024.0)

    manifest = {
        "clips_bundled": len(bundle_clips),
        "stems_transcoded": len(transcode_jobs),
        "raw_cache_mb": round(raw_mb, 2),
        "deploy_bundle_mb": round(bundle_mb, 2),
        "compression_ratio": round(raw_mb / max(bundle_mb, 1e-6), 2),
        "breakdown_mb": {
            "mp3_stems": round(stems_mb, 2),
            "parquet": round(parquet_mb, 2),
            "json_caches_meta": round(max(0.0, bundle_mb - stems_mb - parquet_mb - data_mb), 2),
            "data_models_prebuilt": round(data_mb, 2),
        },
        "prebuilt_clusters": prebuilt_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    print("\n=== SHOWCASE BUNDLE MANIFEST ===")
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SwaraScope Cloud Run public showcase bundle.")
    parser.add_argument("--src-cache", type=Path, default=REPO_ROOT / ".cache")
    parser.add_argument("--src-data", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "deploy_bundle")
    parser.add_argument("--bitrate", type=str, default="96k")
    parser.add_argument("--workers", type=int, default=min(6, max(2, os.cpu_count() or 2)))
    args = parser.parse_args()

    build_showcase_bundle(
        src_cache=args.src_cache,
        src_data=args.src_data,
        out_dir=args.out_dir,
        bitrate=args.bitrate,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

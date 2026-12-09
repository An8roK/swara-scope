"""FastAPI routes for the SwaraScope Interactive Visual Workbench.

Provides cached clip listing, full/downsampled pitch & KDE analysis with live
shruti nudging, HTTP 206 Range-capable stem audio streaming, interactive phrase
microscope diagnostics, and single-concurrency local GPU / CPU analysis jobs.
"""

from __future__ import annotations

import asyncio
import mimetypes
import re
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import __version__ as APP_VERSION
from app.analysis import (
    PRACTICE_STEM_ORDER,
    build_clip_analysis_payload,
    compute_cluster_explore_payload,
    compute_interplay_payload,
    compute_motif_search_payload,
    compute_phrase_metrics_payload,
    compute_practice_eval_payload,
    compute_raga_profile_payload,
    compute_span_features_for_clip,
    get_audio_media_type,
    get_gamaka_ml_status_payload,
    invalidate_clip_caches,
    invalidate_cluster_cache,
    list_cached_clips,
    load_attributed_clip_contours,
    resolve_stem_file,
    train_gamaka_challenger_payload,
)
from app.annotations import (
    append_annotation,
    load_latest_annotations,
    span_dedup_key,
    summarize_annotations,
)
from app.instrument_overrides import save_instrument_override
from app.voice_overrides import (
    append_voice_override,
    clear_voice_overrides,
)
from app.youtube_meta import (
    backfill_cached_clip_titles,
    resolve_youtube_metadata,
)
from core import __version__ as CORE_VERSION
from core.gamaka import (
    GAMAKA_REGISTRY,
    analyze_kampita,
    compute_pitch_kinematics,
    compute_shadowing_lag,
    export_raga_catalog,
    export_taxonomy,
)

# NOTE: Heavy GPU / ingest modules (core.ingest, core.pitch.extractor, core.separation)
# are imported lazily inside _run_pipeline_sync / post_analyze so the showcase container
# boots cleanly on CPU without torch, demucs, audio-separator, torchfcpe, or yt-dlp.

_RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,128}$")
_STREAM_CHUNK_BYTES = 64 * 1024


class PhraseMetricsRequest(BaseModel):
    start_s: float = Field(..., ge=0.0, description="Loop start time in seconds")
    end_s: float = Field(..., gt=0.0, description="Loop end time in seconds")
    tonic_hz: float | None = Field(default=None, gt=0.0, description="Optional live shruti Hz override")
    raga: str | None = Field(default=None, description="Optional raga key for raga-rail gamaka segmentation")
    auto_reattribute: bool = Field(default=True, description="Apply automatic violin-bleed phrase re-attribution")


class MotifSearchRequest(BaseModel):
    voice: str = Field(default="vocal", description="Query voice ('vocal' or 'violin')")
    target_voices: list[str] = Field(
        default_factory=lambda: ["vocal", "violin"],
        description="Target voices to search across",
    )
    t_start: float = Field(..., description="Query start time in seconds")
    t_end: float = Field(..., description="Query end time in seconds")
    top_k: int = Field(default=8, description="Max number of matches (1..25)")
    max_mae_cents: float = Field(default=160.0, description="DTW MAE upper bound in cents")
    octave_invariant: bool = Field(default=True, description="Search octave offsets (-1, 0, +1)")
    tonic_hz: float | None = Field(default=None, gt=0.0, description="Optional live shruti Hz override")
    auto_reattribute: bool = Field(default=True, description="Apply automatic violin-bleed phrase re-attribution")


class PracticeEvalRequest(BaseModel):
    voice: str = Field(default="vocal", description="Reference voice ('vocal' or 'violin')")
    t_start: float = Field(..., description="Reference phrase start time in seconds")
    t_end: float = Field(..., description="Reference phrase end time in seconds")
    user_cents: list[float | None] = Field(..., description="Tonic-relative cents captured by client mic")
    user_hop_ms: float = Field(default=20.0, description="User contour hop interval in ms (5..100)")
    octave_invariant: bool = Field(default=True, description="Evaluate octave offsets (-1, 0, +1)")
    tonic_hz: float | None = Field(default=None, gt=0.0, description="Optional live shruti Hz override")
    auto_reattribute: bool = Field(default=True, description="Apply automatic violin-bleed phrase re-attribution")


class VoiceOverrideRequest(BaseModel):
    t_start: float = Field(..., description="Override start time in seconds")
    t_end: float = Field(..., description="Override end time in seconds")
    target_voice: str = Field(..., description="Target voice ('vocal' or 'violin')")
    auto_reattribute: bool = Field(default=True, description="Whether automatic violin-bleed re-attribution is enabled")


class InstrumentOverrideRequest(BaseModel):
    lead_instrument: str = Field(..., description="Lead instrument slug (vocal, veena, flute, violin, ...)")
    accompaniment_instrument: str = Field(..., description="Accompaniment instrument slug (violin, flute, vocal, veena, or none)")


class ClusterExploreRequest(BaseModel):
    method: str = Field(default="umap_hdbscan", description="'umap_hdbscan' or 'pca_ward'")
    feature_space: str = Field(default="all", description="'all' (25 features) or 'pitch_only' (19 pitch kinematics)")
    clip_ids: list[str] | None = Field(default=None, description="Optional subset of clip IDs; None pools all cached clips")
    instruments: list[str] | None = Field(default=None, description="Optional instrument filter list")
    min_cluster_size: int = Field(default=25, description="HDBSCAN min_cluster_size (5..200)")
    n_clusters: int = Field(default=10, description="Ward cluster count K (2..24)")
    auto_reattribute: bool = Field(default=True, description="Use auto-routed contours")


class BulkLabelItem(BaseModel):
    clip_id: str = Field(..., min_length=4)
    voice: Literal["vocal", "violin"] = Field(...)
    t_start: float = Field(..., ge=0.0)
    t_end: float = Field(..., gt=0.0)
    predicted_primitive: str | None = Field(default=None)


class BulkLabelRequest(BaseModel):
    items: list[BulkLabelItem] = Field(..., description="Span items to label")
    label: str = Field(..., min_length=1, description="Canonical gamaka taxonomy label")
    cluster_id: int | None = Field(default=None)
    source: str = Field(default="cluster_bulk_v0.6")
    auto_reattribute: bool = Field(default=True)


class AnnotationCreateRequest(BaseModel):
    clip_id: str = Field(..., min_length=4)
    voice: Literal["vocal", "violin"] = Field(...)
    start_s: float = Field(..., ge=0.0)
    end_s: float = Field(..., gt=0.0)
    tonic_hz: float = Field(..., gt=0.0)
    raga: str = Field(default="chromatic")
    predicted_primitive: str = Field(..., min_length=1)
    true_label: str = Field(..., min_length=1)
    status: Literal["confirmed", "relabeled", "multi_swara", "rejected"] = Field(...)
    notes: str | None = Field(default=None)
    auto_reattribute: bool = Field(default=True)


class AnalyzeClipRequest(BaseModel):
    url: str = Field(..., min_length=8, description="YouTube concert URL")
    start: str = Field(..., min_length=1, description="Clip start timestamp (e.g. 00:00:28)")
    end: str = Field(..., min_length=1, description="Clip end timestamp (e.g. 00:01:15)")
    tonic_hz: float | None = Field(default=None, gt=0.0, description="Optional manual tonic override (Hz)")
    kattai: str | None = Field(default=None, description="Optional Carnatic kattai override (e.g. '1.5')")


def _validate_clip_id(clip_id: str, cache_dir: Path) -> Path:
    if not _SAFE_ID_RE.match(clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip_id format.")
    run_dir = (cache_dir / clip_id).resolve()
    if not run_dir.is_dir() or run_dir.parent != cache_dir.resolve():
        raise HTTPException(status_code=404, detail=f"Cached clip not found: {clip_id}")
    if not (run_dir / "metadata.json").is_file() or not (run_dir / "pitch_curves.parquet").is_file():
        raise HTTPException(status_code=404, detail=f"Incomplete cached clip: {clip_id}")
    return run_dir


def _iter_file_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _build_range_response(path: Path, range_header: str | None) -> StreamingResponse:
    file_size = path.stat().st_size
    media_type = get_audio_media_type(path)
    if media_type == "application/octet-stream":
        media_type = mimetypes.guess_type(str(path))[0] or "audio/wav"

    if not range_header:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "public, max-age=3600",
        }
        return StreamingResponse(
            _iter_file_range(path, 0, max(0, file_size - 1)),
            status_code=200,
            media_type=media_type,
            headers=headers,
        )

    match = _RANGE_HEADER_RE.match(range_header.strip())
    if not match:
        raise HTTPException(
            status_code=416,
            detail="Malformed Range header.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    start_str, end_str = match.group(1), match.group(2)
    if start_str == "" and end_str == "":
        raise HTTPException(
            status_code=416,
            detail="Empty byte range.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    if start_str == "":
        # Suffix range: bytes=-N
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str != "" else file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested byte range not satisfiable.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(content_length),
        "Cache-Control": "public, max-age=3600",
    }
    return StreamingResponse(
        _iter_file_range(path, start, end),
        status_code=206,
        media_type=media_type,
        headers=headers,
    )


def create_api_router(
    cache_dir: Path,
    model_dir: Path,
    annotations_path: Path | None = None,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
    ml_model_dir: Path | None = None,
    *,
    prebuilt_clusters_dir: Path | None = None,
    public_demo: bool = False,
) -> APIRouter:
    """Create the FastAPI router bound to ``cache_dir``, ``model_dir``, and JSONL stores."""
    router = APIRouter(prefix="/api", tags=["swarascope"])
    resolved_cache = cache_dir.resolve()
    resolved_models = model_dir.resolve()
    resolved_ml_models = (
        ml_model_dir.resolve()
        if ml_model_dir is not None
        else (Path(__file__).resolve().parents[1] / "data" / "models")
    )
    resolved_prebuilt = (
        prebuilt_clusters_dir.resolve()
        if prebuilt_clusters_dir is not None
        else (resolved_ml_models.parent / "prebuilt_clusters")
    )
    is_public_demo = bool(public_demo)

    def _require_writable() -> None:
        if is_public_demo:
            raise HTTPException(status_code=403, detail="Disabled in public read-only showcase")
    resolved_annotations = (
        annotations_path.resolve()
        if annotations_path is not None
        else (Path(__file__).resolve().parents[1] / "data" / "annotations.jsonl")
    )
    resolved_voice_overrides = (
        voice_overrides_path.resolve()
        if voice_overrides_path is not None
        else (Path(__file__).resolve().parents[1] / "data" / "voice_overrides.jsonl")
    )
    resolved_instrument_overrides = (
        instrument_overrides_path.resolve()
        if instrument_overrides_path is not None
        else (Path(__file__).resolve().parents[1] / "data" / "instrument_overrides.jsonl")
    )

    # Enforce strictly single-concurrency local GPU / CPU execution so peak VRAM stays < 5.5 GiB
    gpu_lock = asyncio.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    @router.get("/config")
    async def get_config() -> dict[str, Any]:
        clips = list_cached_clips(
            resolved_cache,
            instrument_overrides_path=resolved_instrument_overrides,
        )
        return {
            "version": APP_VERSION,
            "public_demo": is_public_demo,
            "clip_count": len(clips),
        }

    @router.get("/taxonomy")
    async def get_taxonomy() -> dict[str, Any]:
        return export_taxonomy()

    @router.get("/ragas")
    async def get_ragas() -> dict[str, Any]:
        return export_raga_catalog()

    @router.get("/clips")
    async def get_clips() -> dict[str, Any]:
        clips = list_cached_clips(
            resolved_cache,
            instrument_overrides_path=resolved_instrument_overrides,
        )
        return {"clips": clips, "count": len(clips)}

    @router.post("/clips/refresh_titles")
    async def post_refresh_clip_titles(force: bool = Query(default=False)) -> dict[str, Any]:
        _require_writable()
        results = await asyncio.to_thread(
            backfill_cached_clip_titles,
            resolved_cache,
            force=force,
        )
        updated = sum(1 for r in results if r.get("updated"))
        clips = list_cached_clips(
            resolved_cache,
            instrument_overrides_path=resolved_instrument_overrides,
        )
        return {"updated": updated, "results": results, "clips": clips, "count": len(clips)}

    @router.post("/clips/{clip_id}/instruments")
    async def post_clip_instruments(clip_id: str, body: InstrumentOverrideRequest) -> dict[str, Any]:
        _require_writable()
        _validate_clip_id(clip_id, resolved_cache)
        try:
            roles = save_instrument_override(
                resolved_instrument_overrides,
                clip_id=clip_id,
                lead_instrument=body.lead_instrument,
                accompaniment_instrument=body.accompaniment_instrument,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        invalidate_clip_caches(resolved_cache, clip_id)
        return {
            "clip_id": clip_id,
            "track_roles": roles.to_dict(),
        }

    @router.get("/clips/{clip_id}/analysis")
    async def get_clip_analysis(
        clip_id: str,
        tonic_hz: float | None = Query(default=None, gt=0.0),
        raga: str | None = Query(default=None),
        max_points: int | None = Query(default=None, ge=100, le=50000),
        auto_reattribute: bool = Query(default=True),
        classifier: str = Query(default="rules"),
    ) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        try:
            return build_clip_analysis_payload(
                resolved_cache,
                clip_id,
                tonic_hz=tonic_hz,
                raga=raga,
                max_points=max_points,
                auto_reattribute=auto_reattribute,
                classifier=classifier,
                ml_model_dir=resolved_ml_models,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load clip analysis: {exc}") from exc

    @router.get("/clips/{clip_id}/raga_profile")
    async def get_clip_raga_profile(
        clip_id: str,
        raga: str | None = Query(default=None),
        voice: str = Query(default="vocal"),
        tonic_hz: float | None = Query(default=None, gt=0.0),
        auto_reattribute: bool = Query(default=True),
    ) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        try:
            return compute_raga_profile_payload(
                resolved_cache,
                clip_id,
                raga=raga,
                voice=voice,
                tonic_hz=tonic_hz,
                auto_reattribute=auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to compute raga profile: {exc}") from exc

    @router.get("/clips/{clip_id}/interplay")
    async def get_clip_interplay(
        clip_id: str,
        tonic_hz: float | None = Query(default=None, gt=0.0),
        auto_reattribute: bool = Query(default=True),
    ) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        try:
            return compute_interplay_payload(
                resolved_cache,
                clip_id,
                tonic_hz=tonic_hz,
                auto_reattribute=auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to compute interplay: {exc}") from exc

    @router.post("/clips/{clip_id}/voice_override")
    async def post_voice_override(clip_id: str, body: VoiceOverrideRequest) -> dict[str, Any]:
        _require_writable()
        _validate_clip_id(clip_id, resolved_cache)
        try:
            record = append_voice_override(
                resolved_voice_overrides,
                clip_id=clip_id,
                t_start=body.t_start,
                t_end=body.t_end,
                target_voice=body.target_voice,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        invalidate_clip_caches(resolved_cache, clip_id)
        clip = load_attributed_clip_contours(
            resolved_cache,
            clip_id,
            auto_reattribute=body.auto_reattribute,
            voice_overrides_path=resolved_voice_overrides,
            instrument_overrides_path=resolved_instrument_overrides,
            need_kinematics=False,
        )
        n_frames = clip["n_frames"]
        voc_pct = round(100.0 * float(clip["vocal_voiced"].mean()), 2) if n_frames else 0.0
        vln_pct = round(100.0 * float(clip["violin_voiced"].mean()), 2) if n_frames else 0.0
        return {
            "clip_id": clip_id,
            "override": record,
            "overrides": clip["voice_overrides"],
            "vocal_voiced_pct": voc_pct,
            "violin_voiced_pct": vln_pct,
        }

    @router.delete("/clips/{clip_id}/voice_override")
    async def delete_voice_overrides(
        clip_id: str,
        auto_reattribute: bool = Query(default=True),
    ) -> dict[str, Any]:
        _require_writable()
        _validate_clip_id(clip_id, resolved_cache)
        cleared = clear_voice_overrides(resolved_voice_overrides, clip_id)
        invalidate_clip_caches(resolved_cache, clip_id)
        clip = load_attributed_clip_contours(
            resolved_cache,
            clip_id,
            auto_reattribute=auto_reattribute,
            voice_overrides_path=resolved_voice_overrides,
            instrument_overrides_path=resolved_instrument_overrides,
            need_kinematics=False,
        )
        n_frames = clip["n_frames"]
        voc_pct = round(100.0 * float(clip["vocal_voiced"].mean()), 2) if n_frames else 0.0
        vln_pct = round(100.0 * float(clip["violin_voiced"].mean()), 2) if n_frames else 0.0
        return {
            "clip_id": clip_id,
            "cleared": int(cleared),
            "overrides": clip["voice_overrides"],
            "vocal_voiced_pct": voc_pct,
            "violin_voiced_pct": vln_pct,
        }

    @router.get("/clips/{clip_id}/audio")
    async def stream_clip_audio_query(
        clip_id: str,
        stem: str = Query(default="mix"),
    ) -> FileResponse:
        _validate_clip_id(clip_id, resolved_cache)
        stem_norm = stem.strip().lower()
        if stem_norm not in set(PRACTICE_STEM_ORDER):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid stem '{stem}'. Expected one of {list(PRACTICE_STEM_ORDER)}.",
            )
        stem_file = resolve_stem_file(resolved_cache, clip_id, stem_norm)
        if stem_file is None:
            raise HTTPException(
                status_code=404,
                detail=f"Audio stem '{stem_norm}' not found for clip '{clip_id}'.",
            )
        media_type = get_audio_media_type(stem_file)
        if media_type == "application/octet-stream":
            media_type = mimetypes.guess_type(str(stem_file))[0] or "audio/wav"
        return FileResponse(
            stem_file,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"},
        )

    @router.get("/clips/{clip_id}/audio/{stem}")
    async def stream_clip_audio(clip_id: str, stem: str, request: Request) -> StreamingResponse:
        _validate_clip_id(clip_id, resolved_cache)
        stem_file = resolve_stem_file(resolved_cache, clip_id, stem)
        if stem_file is None:
            raise HTTPException(
                status_code=404,
                detail=f"Audio stem '{stem}' not found for clip '{clip_id}'. Use original, vocal, or violin.",
            )
        return _build_range_response(stem_file, request.headers.get("range"))

    @router.post("/clips/{clip_id}/phrase_metrics")
    async def post_phrase_metrics(clip_id: str, body: PhraseMetricsRequest) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        if body.end_s <= body.start_s:
            raise HTTPException(status_code=422, detail="end_s must be strictly greater than start_s.")
        try:
            return compute_phrase_metrics_payload(
                resolved_cache,
                clip_id,
                body.start_s,
                body.end_s,
                tonic_hz=body.tonic_hz,
                raga=body.raga,
                auto_reattribute=body.auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/clips/{clip_id}/motif_search")
    async def post_motif_search(clip_id: str, body: MotifSearchRequest) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        try:
            return compute_motif_search_payload(
                resolved_cache,
                clip_id,
                voice=body.voice,
                target_voices=body.target_voices,
                t_start=body.t_start,
                t_end=body.t_end,
                top_k=body.top_k,
                max_mae_cents=body.max_mae_cents,
                octave_invariant=body.octave_invariant,
                tonic_hz=body.tonic_hz,
                auto_reattribute=body.auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to run motif search: {exc}") from exc

    @router.post("/clips/{clip_id}/practice_eval")
    async def post_practice_eval(clip_id: str, body: PracticeEvalRequest) -> dict[str, Any]:
        _validate_clip_id(clip_id, resolved_cache)
        try:
            return compute_practice_eval_payload(
                resolved_cache,
                clip_id,
                voice=body.voice,
                t_start=body.t_start,
                t_end=body.t_end,
                user_cents=body.user_cents,
                user_hop_ms=body.user_hop_ms,
                octave_invariant=body.octave_invariant,
                tonic_hz=body.tonic_hz,
                auto_reattribute=body.auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to evaluate practice attempt: {exc}") from exc

    @router.post("/annotations", status_code=201)
    async def post_annotation(body: AnnotationCreateRequest) -> dict[str, Any]:
        _require_writable()
        _validate_clip_id(body.clip_id, resolved_cache)
        if body.end_s <= body.start_s:
            raise HTTPException(status_code=422, detail="end_s must be strictly greater than start_s.")
        try:
            features, eff_tonic_hz, eff_raga = compute_span_features_for_clip(
                resolved_cache,
                body.clip_id,
                voice=body.voice,
                start_s=body.start_s,
                end_s=body.end_s,
                tonic_hz=body.tonic_hz,
                raga=body.raga,
                auto_reattribute=body.auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
            record = append_annotation(
                resolved_annotations,
                clip_id=body.clip_id,
                voice=body.voice,
                start_s=body.start_s,
                end_s=body.end_s,
                tonic_hz=eff_tonic_hz,
                raga=eff_raga,
                predicted_primitive=body.predicted_primitive,
                true_label=body.true_label,
                status=body.status,
                features=features,
                notes=body.notes,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to save annotation: {exc}") from exc
        invalidate_cluster_cache(resolved_cache)
        summary = summarize_annotations(resolved_annotations)
        return {"annotation": record, "summary": summary}

    @router.get("/ml/status")
    async def get_ml_status() -> dict[str, Any]:
        return get_gamaka_ml_status_payload(resolved_ml_models)

    @router.post("/ml/train")
    async def post_ml_train(auto_reattribute: bool = Query(default=True)) -> dict[str, Any]:
        _require_writable()
        try:
            return await asyncio.to_thread(
                train_gamaka_challenger_payload,
                resolved_cache,
                annotations_path=resolved_annotations,
                ml_model_dir=resolved_ml_models,
                auto_reattribute=auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to train ML challenger: {exc}") from exc

    @router.post("/clusters/explore")
    async def post_clusters_explore(body: ClusterExploreRequest) -> dict[str, Any]:
        if body.clip_ids is not None:
            for cid in body.clip_ids:
                _validate_clip_id(cid, resolved_cache)
        try:
            return await asyncio.to_thread(
                compute_cluster_explore_payload,
                resolved_cache,
                method=body.method,
                feature_space=body.feature_space,
                clip_ids=body.clip_ids,
                instruments=body.instruments,
                min_cluster_size=body.min_cluster_size,
                n_clusters=body.n_clusters,
                auto_reattribute=body.auto_reattribute,
                annotations_path=resolved_annotations,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
                prebuilt_clusters_dir=resolved_prebuilt,
                public_demo=is_public_demo,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to run gamaka clustering: {exc}") from exc

    @router.post("/clusters/bulk_label")
    async def post_clusters_bulk_label(body: BulkLabelRequest) -> dict[str, Any]:
        _require_writable()
        valid_labels = set(GAMAKA_REGISTRY.keys()) | {"multi_swara", "not_an_ornament"}
        label_norm = body.label.strip().lower()
        if label_norm not in valid_labels:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid gamaka label '{body.label}'. Expected canonical primitive or structural label.",
            )
        if not body.items:
            raise HTTPException(status_code=400, detail="Bulk label request must contain at least one span item.")

        existing_map = {
            span_dedup_key(rec): str(rec.get("true_label", ""))
            for rec in load_latest_annotations(resolved_annotations)
        }

        added = 0
        skipped = 0
        seen_batch: set[tuple[str, str, float, float]] = set()
        note_str = f"{body.source} (cluster={body.cluster_id})" if body.cluster_id is not None else body.source

        for item in body.items:
            _validate_clip_id(item.clip_id, resolved_cache)
            if item.t_end <= item.t_start:
                skipped += 1
                continue
            dedup_k = (item.clip_id, item.voice, round(float(item.t_start), 2), round(float(item.t_end), 2))
            if dedup_k in seen_batch or existing_map.get(dedup_k) == label_norm:
                skipped += 1
                continue
            seen_batch.add(dedup_k)

            feats, eff_tonic_hz, eff_raga = compute_span_features_for_clip(
                resolved_cache,
                item.clip_id,
                voice=item.voice,
                start_s=item.t_start,
                end_s=item.t_end,
                auto_reattribute=body.auto_reattribute,
                voice_overrides_path=resolved_voice_overrides,
                instrument_overrides_path=resolved_instrument_overrides,
            )
            predicted = item.predicted_primitive or "cluster_span"
            if label_norm == "multi_swara":
                status = "multi_swara"
            elif label_norm == "not_an_ornament":
                status = "rejected"
            elif predicted == label_norm:
                status = "confirmed"
            else:
                status = "relabeled"

            append_annotation(
                resolved_annotations,
                clip_id=item.clip_id,
                voice=item.voice,
                start_s=item.t_start,
                end_s=item.t_end,
                tonic_hz=eff_tonic_hz,
                raga=eff_raga,
                predicted_primitive=predicted,
                true_label=label_norm,
                status=status,
                features=feats,
                notes=note_str,
            )
            existing_map[dedup_k] = label_norm
            added += 1

        invalidate_cluster_cache(resolved_cache)
        summary = summarize_annotations(resolved_annotations)
        return {
            "added": added,
            "skipped": skipped,
            "total_verified": summary["total"],
            "summary": summary,
        }

    @router.get("/annotations")
    async def get_annotations(clip_id: str | None = Query(default=None)) -> dict[str, Any]:
        records = load_latest_annotations(resolved_annotations, clip_id=clip_id)
        summary = summarize_annotations(resolved_annotations, clip_id=clip_id)
        return {
            "annotations": records,
            "total": summary["total"],
            "confirmed": summary["confirmed"],
            "relabeled": summary["relabeled"],
            "multi_swara": summary["multi_swara"],
            "rejected": summary["rejected"],
        }

    @router.get("/annotations/summary")
    async def get_annotations_summary(clip_id: str | None = Query(default=None)) -> dict[str, Any]:
        return summarize_annotations(resolved_annotations, clip_id=clip_id)

    def _run_pipeline_sync(job_id: str, req: AnalyzeClipRequest) -> None:
        from core.cache import CacheStore, compute_file_sha256, compute_run_key
        from core.ingest import download_youtube_clip, load_wav, parse_timestamp_to_seconds
        from core.pitch import extract_dual_voice_pitch
        from core.separation import (
            DEFAULT_PERCUSSION_MODEL,
            DEFAULT_VOCAL_MODEL,
            DEFAULT_VRAM_BUDGET_GB,
            SeparationConfig,
            release_vram,
            reset_vram_peak,
            separate_stems,
            snapshot_vram,
        )

        job = jobs[job_id]
        t_start = time.perf_counter()
        store = CacheStore(resolved_cache)

        def _set_stage(stage: str, message: str, progress: int) -> None:
            job["stage"] = stage
            job["message"] = message
            job["progress_pct"] = progress
            job["elapsed_s"] = round(time.perf_counter() - t_start, 2)

        with tempfile.TemporaryDirectory(prefix="swarascope_job_") as work_dir:
            work_path = Path(work_dir)
            _set_stage("ingest", f"Downloading clip slice {req.start}–{req.end} via yt-dlp + ffmpeg…", 10)
            start_s = parse_timestamp_to_seconds(req.start)
            end_s = parse_timestamp_to_seconds(req.end)
            mix_wav = work_path / "mix.wav"
            download_youtube_clip(req.url, start_s, end_s, mix_wav, sample_rate=44100, channels=2)
            yt_meta = resolve_youtube_metadata(req.url, prefer_ytdlp=True, timeout_s=5.0)
            mix_clip = load_wav(mix_wav)
            mix_sha256 = compute_file_sha256(mix_wav)

            run_key = compute_run_key(
                {
                    "mix_sha256": mix_sha256,
                    "vocal_model": DEFAULT_VOCAL_MODEL,
                    "percussion_model": DEFAULT_PERCUSSION_MODEL,
                    "manual_tonic_hz": req.tonic_hz,
                    "manual_kattai": req.kattai,
                    "engine_version": CORE_VERSION,
                }
            )
            if store.has_complete_run(run_key):
                job["clip_id"] = run_key
                _set_stage("completed", "Loaded identical clip from SHA-256 cache.", 100)
                return

            _set_stage("separation", "Running VRAM-guarded BS-Roformer + Demucs + Tanpura comb…", 35)
            sep_cfg = SeparationConfig(
                model_dir=resolved_models,
                vocal_model=DEFAULT_VOCAL_MODEL,
                percussion_model=DEFAULT_PERCUSSION_MODEL,
                use_autocast=True,
                batch_size=1,
                vram_budget_gb=DEFAULT_VRAM_BUDGET_GB,
            )
            sep_res = separate_stems(
                mix_wav,
                work_path / "stems",
                manual_tonic_hz=req.tonic_hz,
                manual_kattai=req.kattai,
                config=sep_cfg,
            )

            _set_stage("pitch_extraction", "Extracting dual-voice continuous f0 via torchfcpe…", 75)
            vocal_clip = load_wav(sep_res.vocal_path)
            violin_clip = load_wav(sep_res.violin_path)
            release_vram()
            reset_vram_peak()
            vocal_curve, violin_curve = extract_dual_voice_pitch(
                vocal_clip.samples,
                violin_clip.samples,
                vocal_clip.sample_rate,
                sep_res.tonic.tonic_hz,
            )
            pitch_vram = snapshot_vram("pitch_extraction", budget_gb=DEFAULT_VRAM_BUDGET_GB)
            release_vram()

            _set_stage("gamaka_analysis", "Computing Savitzky-Golay kinematics, kampita & DTW lag…", 88)
            vocal_kin = compute_pitch_kinematics(vocal_curve.times_s, vocal_curve.cents, vocal_curve.voiced)
            violin_kin = compute_pitch_kinematics(violin_curve.times_s, violin_curve.cents, violin_curve.voiced)
            vocal_kampita = analyze_kampita(vocal_curve.times_s, vocal_curve.cents, vocal_curve.voiced)
            violin_kampita = analyze_kampita(violin_curve.times_s, violin_curve.cents, violin_curve.voiced)
            shadowing = compute_shadowing_lag(
                vocal_curve.times_s,
                vocal_curve.cents,
                vocal_curve.voiced,
                violin_curve.times_s,
                violin_curve.cents,
                violin_curve.voiced,
            )

            _set_stage("cache_persist", "Persisting FLAC stems, Parquet curves, and JSON metadata…", 95)
            cached_stems = {
                "mix": str(store.save_stem_from_file(run_key, "mix", mix_wav, audio_format="flac")),
                "vocal": str(store.save_stem_from_file(run_key, "vocal", sep_res.vocal_path, audio_format="flac")),
                "instrumental": str(store.save_stem_from_file(run_key, "instrumental", sep_res.instrumental_path, audio_format="flac")),
                "violin": str(store.save_stem_from_file(run_key, "violin", sep_res.violin_path, audio_format="flac")),
            }
            parquet_path = store.save_pitch_curves(
                run_key,
                vocal_curve,
                violin_curve,
                vocal_kinematics=vocal_kin,
                violin_kinematics=violin_kin,
            )

            stage_vram_report = {
                stg: {
                    "peak_allocated_mb": round(snap.peak_allocated_mb, 2),
                    "peak_allocated_gb": round(snap.peak_allocated_gb, 3),
                    "peak_reserved_gb": round(snap.peak_reserved_gb, 3),
                    "within_budget": snap.within_budget,
                }
                for stg, snap in sep_res.stage_vram.items()
            }
            stage_vram_report["pitch_extraction"] = {
                "peak_allocated_mb": round(pitch_vram.peak_allocated_mb, 2),
                "peak_allocated_gb": round(pitch_vram.peak_allocated_gb, 3),
                "peak_reserved_gb": round(pitch_vram.peak_reserved_gb, 3),
                "within_budget": pitch_vram.within_budget,
            }
            overall_peak_gb = max((float(v["peak_allocated_gb"]) for v in stage_vram_report.values()), default=0.0)

            metadata = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": {
                    "url": req.url,
                    "video_id": yt_meta.get("video_id"),
                    "youtube_title": yt_meta.get("youtube_title"),
                    "channel": yt_meta.get("channel"),
                    "wav": None,
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": round(mix_clip.duration_s, 3),
                    "sample_rate": mix_clip.sample_rate,
                    "mix_sha256": mix_sha256,
                },
                "device": {
                    "overall_peak_allocated_gb": round(overall_peak_gb, 3),
                    "vram_budget_gb": DEFAULT_VRAM_BUDGET_GB,
                    "vram_spillover": overall_peak_gb >= DEFAULT_VRAM_BUDGET_GB,
                },
                "tonic": {
                    "tonic_hz": round(sep_res.tonic.tonic_hz, 3),
                    "note_name": sep_res.tonic.note_name,
                    "kattai": sep_res.tonic.kattai,
                    "cent_offset_from_12tet": round(sep_res.tonic.cent_offset_from_12tet, 2),
                    "confidence": round(sep_res.tonic.confidence, 4),
                    "method": sep_res.tonic.method,
                },
                "pitch_coverage": {
                    "frames": int(vocal_curve.times_s.shape[0]),
                    "vocal_voiced_pct": round(vocal_curve.voiced_percent, 2),
                    "violin_voiced_pct": round(violin_curve.voiced_percent, 2),
                },
                "gamaka": {
                    "vocal_kampita_rate_hz": round(vocal_kampita.oscillation_rate_hz, 3),
                    "vocal_kampita_excursion_cents": round(vocal_kampita.kampita_excursion_cents, 2),
                    "vocal_kampita_p2p_cents": round(vocal_kampita.peak_to_peak_cents, 2),
                    "vocal_phrase_span_cents": round(vocal_kampita.phrase_span_cents, 2),
                    "violin_kampita_rate_hz": round(violin_kampita.oscillation_rate_hz, 3),
                    "violin_kampita_excursion_cents": round(violin_kampita.kampita_excursion_cents, 2),
                    "violin_kampita_p2p_cents": round(violin_kampita.peak_to_peak_cents, 2),
                    "violin_phrase_span_cents": round(violin_kampita.phrase_span_cents, 2),
                    "shadowing_lag_ms": None if shadowing.aligned_frames == 0 else round(shadowing.lag_ms, 2),
                    "shadowing_lag_std_ms": None if shadowing.aligned_frames == 0 else round(shadowing.lag_std_ms, 2),
                    "shadowing_octave_shift_cents": shadowing.octave_shift_cents,
                    "shadowing_dtw_distance_cents": None if shadowing.aligned_frames == 0 else round(shadowing.dtw_distance_cents, 2),
                    "shadowing_aligned_frames": shadowing.aligned_frames,
                },
                "stage_timings_s": {k: round(v, 3) for k, v in sep_res.stage_timings_s.items()},
                "stage_vram": stage_vram_report,
                "artifacts": {
                    "stems": cached_stems,
                    "pitch_curves_parquet": str(parquet_path),
                },
            }
            store.save_metadata(run_key, metadata)
            job["clip_id"] = run_key
            job["peak_vram_gb"] = round(overall_peak_gb, 3)
            _set_stage("completed", "Analysis complete and cached.", 100)

    async def _run_job_guarded(job_id: str, req: AnalyzeClipRequest) -> None:
        job = jobs[job_id]
        try:
            async with gpu_lock:
                job["status"] = "running"
                await asyncio.to_thread(_run_pipeline_sync, job_id, req)
                job["status"] = "completed"
        except Exception as exc:
            job["status"] = "failed"
            job["stage"] = "failed"
            job["error"] = str(exc)
            job["message"] = f"Job failed: {exc}"

    @router.post("/analyze", status_code=202)
    async def post_analyze(req: AnalyzeClipRequest) -> dict[str, Any]:
        _require_writable()
        from core.ingest import parse_timestamp_to_seconds

        try:
            start_s = parse_timestamp_to_seconds(req.start)
            end_s = parse_timestamp_to_seconds(req.end)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if end_s <= start_s:
            raise HTTPException(status_code=422, detail="Clip end timestamp must be greater than start.")
        if (end_s - start_s) > 300.0:
            raise HTTPException(status_code=422, detail="Clip duration exceeds 300s safety limit for local analysis.")

        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": "Waiting for local GPU / CPU lock…",
            "progress_pct": 0,
            "elapsed_s": 0.0,
            "clip_id": None,
            "peak_vram_gb": None,
            "error": None,
            "request": req.model_dump(),
        }
        asyncio.create_task(_run_job_guarded(job_id, req))
        return {"job_id": job_id, "status": "queued"}

    @router.get("/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return jobs[job_id]

    return router

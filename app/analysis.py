"""Backend analysis helpers bridging SwaraScope core/ artifacts to the Workbench API.

Computes on-the-fly 10 ms loudness/RMS envelopes from cached stems, fast
histogram-smoothed Gaussian KDE curves, live shruti cent re-centering, and
selected-window gamaka microscope diagnostics using ``core/gamaka/``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from app.annotations import load_latest_annotations
from app.config import env_flag
from app.instrument_overrides import load_instrument_override
from app.ml.cluster_engine import VALID_CLUSTER_METHODS, run_gamaka_clustering
from app.ml.gamaka_classifier import (
    load_challenger_artifact,
    load_ml_status,
    predict_clip_spans,
    train_and_evaluate_challenger,
)
from app.voice_overrides import load_voice_overrides
from core.gamaka_clusters import VALID_FEATURE_SPACES
from app.youtube_meta import (
    extract_youtube_video_id,
    is_placeholder_youtube_title,
    truncate_dropdown_title,
)
from core.gamaka import (
    LEGACY_RAGA_SLUGS,
    GamakaSegmentationResult,
    MacroState,
    analyze_kampita,
    compute_pitch_kinematics,
    compute_shadowing_lag,
    extract_span_features,
    get_raga_rail_map,
    infer_raga_from_text,
    is_known_raga,
    normalize_raga_key,
    segment_gamakas,
    summarize_macro_states,
)
from core.interplay import compute_interplay
from core.motif_search import search_motifs
from core.pitch.tonic import hz_to_note_and_kattai
from core.practice_eval import evaluate_practice_attempt
from core.raga_analytics import compute_raga_profile
from core.voice_attribution import (
    TrackRoles,
    infer_track_roles_from_title,
    route_clip_instruments,
)

PRACTICE_STEM_ORDER: tuple[str, ...] = ("mix", "vocal", "violin", "drone")
PREBUILT_INSTRUMENT_SCOPES: tuple[str, ...] = ("all", "vocal", "violin", "veena", "flute")
_FULL_INSTRUMENT_SET: frozenset[str] = frozenset({"vocal", "violin", "veena", "flute"})
SUPPORTED_AUDIO_EXTS: tuple[str, ...] = (".flac", ".mp3", ".ogg", ".wav")
AUDIO_MEDIA_TYPES: dict[str, str] = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
}
VALID_CLASSIFIER_MODES: frozenset[str] = frozenset({"rules", "ml"})
_SPAN_SCHEMA_VERSION = "v0.7.0"
_ATTRIBUTION_ALGO_VERSION = "v0.6.1"


def get_audio_media_type(path: Path) -> str:
    """Return accurate MIME media type for supported audio stem formats."""
    return AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


@lru_cache(maxsize=256)
def _cached_file_sha256(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    """Fast memoized SHA-256 of small metadata/parquet files (portable across Docker COPY)."""
    p = Path(path_str)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:24]


def _file_content_hash(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    st = path.stat()
    return _cached_file_sha256(str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))

# Known reference concert titles for clean display in the Clip Drawer
_KNOWN_YOUTUBE_TITLES: dict[str, str] = {
    "-MJ06Vu688k": "Abhishek Raghuram — Raga Shanmukhapriya",
}

KDE_MIN_CENTS = -1400.0
KDE_MAX_CENTS = 3800.0
KDE_STEP_CENTS = 5.0
KDE_GRID_CENTS = np.arange(KDE_MIN_CENTS, KDE_MAX_CENTS + 1e-6, KDE_STEP_CENTS, dtype=np.float64)

FOLDED_KDE_STEP_CENTS = 5.0
FOLDED_KDE_GRID_CENTS = np.arange(0.0, 1200.0 + 1e-6, FOLDED_KDE_STEP_CENTS, dtype=np.float64)

_SWARA_12_BINS: tuple[tuple[str, float], ...] = (
    ("S", 0.0),
    ("R1", 100.0),
    ("R2", 200.0),
    ("G2", 300.0),
    ("G3", 400.0),
    ("M1", 500.0),
    ("M2", 600.0),
    ("P", 700.0),
    ("D1", 800.0),
    ("D2", 900.0),
    ("N2", 1000.0),
    ("N3", 1100.0),
)


def _format_short_ts(seconds: float) -> str:
    """Format seconds concisely as ``MM:SS`` (or ``H:MM:SS`` when >= 1 hour)."""
    total_s = max(0, int(round(seconds)))
    hours, rem = divmod(total_s, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _extract_youtube_id(url: str | None) -> str | None:
    return extract_youtube_video_id(url)


def _build_clip_title(meta: dict[str, Any], clip_id: str) -> tuple[str, str]:
    """Return ``(full_title, slice_label)`` for display in the workbench clip selector."""
    source = meta.get("source") or {}
    url = source.get("url")
    wav = source.get("wav")
    start_s = source.get("start_s")
    end_s = source.get("end_s")

    if start_s is not None and end_s is not None:
        slice_label = f"{_format_short_ts(float(start_s))}–{_format_short_ts(float(end_s))}"
    else:
        dur = float(source.get("duration_s") or 0.0)
        slice_label = f"00:00–{_format_short_ts(dur)}"

    stored_yt_title = source.get("youtube_title")
    vid = source.get("video_id") or _extract_youtube_id(url)
    if stored_yt_title and not is_placeholder_youtube_title(stored_yt_title):
        base_title = str(stored_yt_title).strip()
    elif vid and vid in _KNOWN_YOUTUBE_TITLES:
        base_title = _KNOWN_YOUTUBE_TITLES[vid]
    elif vid:
        base_title = f"YouTube ({vid})"
    elif wav:
        base_title = Path(str(wav)).stem
    else:
        base_title = f"Clip {clip_id[:8]}"

    return base_title, slice_label


def resolve_clip_track_roles(
    meta: dict[str, Any],
    clip_id: str,
    instrument_overrides_path: Path | None = None,
) -> TrackRoles:
    """Resolve effective Lead / Accompaniment instrument roles from manual override or clip title."""
    override = load_instrument_override(instrument_overrides_path, clip_id)
    if override is not None:
        return override
    title, _ = _build_clip_title(meta, clip_id)
    return infer_track_roles_from_title(title)


def compute_dynamic_y_bounds(
    vocal_cents: np.ndarray,
    vocal_voiced: np.ndarray,
    violin_cents: np.ndarray,
    violin_voiced: np.ndarray,
) -> tuple[float, float]:
    """Compute robust multi-octave vertical bounds with generous headroom (ignoring 1-2 frame spikes)."""
    cleaned_parts: list[np.ndarray] = []
    for arr, voiced in ((vocal_cents, vocal_voiced), (violin_cents, violin_voiced)):
        valid_mask = voiced & np.isfinite(arr)
        idxs = np.flatnonzero(valid_mask)
        if idxs.size == 0:
            continue
        vals = arr[idxs]
        if vals.size >= 5:
            # Drop isolated 1-2 frame octave glitches (> 600c away from both immediate neighbors)
            keep = np.ones(vals.size, dtype=bool)
            for i in range(1, vals.size - 1):
                if abs(vals[i] - vals[i - 1]) > 600.0 and abs(vals[i] - vals[i + 1]) > 600.0:
                    keep[i] = False
            filtered = vals[keep]
            cleaned_parts.append(filtered if filtered.size >= 3 else vals)
        else:
            cleaned_parts.append(vals)

    if not cleaned_parts:
        return -250.0, 2650.0
    all_valid = np.concatenate(cleaned_parts)
    if all_valid.size < 5:
        return -250.0, 2650.0

    data_min = float(np.percentile(all_valid, 0.5))
    data_max = float(np.percentile(all_valid, 99.5))
    y_lo = max(-1400.0, min(-250.0, math.floor((data_min - 200.0) / 100.0) * 100.0))
    y_hi = min(3800.0, max(2650.0, math.ceil((data_max + 250.0) / 100.0) * 100.0))
    return float(y_lo), float(y_hi)


def list_cached_clips(
    cache_dir: Path,
    *,
    instrument_overrides_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Scan ``cache_dir`` for completed SwaraScope runs and return sorted summaries."""
    if not cache_dir.is_dir():
        return []

    clips: list[dict[str, Any]] = []
    for run_dir in cache_dir.iterdir():
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "metadata.json"
        parquet_path = run_dir / "pitch_curves.parquet"
        if not (meta_path.is_file() and parquet_path.is_file()):
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        clip_id = run_dir.name
        title, slice_label = _build_clip_title(meta, clip_id)
        roles = resolve_clip_track_roles(meta, clip_id, instrument_overrides_path)
        source = meta.get("source") or {}
        tonic = meta.get("tonic") or {}
        coverage = meta.get("pitch_coverage") or {}
        gamaka = meta.get("gamaka") or {}
        available_stems = list_available_practice_stems(cache_dir, clip_id)

        clips.append(
            {
                "clip_id": clip_id,
                "title": title,
                "slice_label": slice_label,
                "display_label": f"[{slice_label}] {truncate_dropdown_title(title, 62)}",
                "track_roles": roles.to_dict(),
                "video_id": source.get("video_id") or _extract_youtube_id(source.get("url")),
                "channel": source.get("channel"),
                "url": source.get("url"),
                "wav": source.get("wav"),
                "start_s": source.get("start_s"),
                "end_s": source.get("end_s"),
                "duration_s": float(source.get("duration_s") or 0.0),
                "tonic_hz": float(tonic.get("tonic_hz") or 138.59),
                "note_name": tonic.get("note_name") or "C#3",
                "kattai": tonic.get("kattai") or "1.5 kattai (C#)",
                "tonic_confidence": float(tonic.get("confidence") or 0.0),
                "cent_offset_from_12tet": float(tonic.get("cent_offset_from_12tet") or 0.0),
                "vocal_voiced_pct": float(coverage.get("vocal_voiced_pct") or 0.0),
                "violin_voiced_pct": float(coverage.get("violin_voiced_pct") or 0.0),
                "shadowing_lag_ms": gamaka.get("shadowing_lag_ms"),
                "shadowing_dtw_distance_cents": gamaka.get("shadowing_dtw_distance_cents"),
                "available_stems": available_stems,
                "created_utc": meta.get("created_utc"),
            }
        )

    # Sort deterministically so Slice 1 (earliest start_s on the Shanmukhapriya concert) loads first
    clips.sort(
        key=lambda c: (
            0 if _extract_youtube_id(c.get("url")) in _KNOWN_YOUTUBE_TITLES else 1,
            float(c["start_s"]) if c.get("start_s") is not None else 1e9,
            c.get("created_utc") or "",
            c["clip_id"],
        )
    )
    return clips


def list_available_practice_stems(cache_dir: Path, clip_id: str) -> list[str]:
    """Return ordered subset of ``['mix', 'vocal', 'violin', 'drone']`` present on disk."""
    stems_dir = cache_dir / clip_id / "stems"
    if not stems_dir.is_dir():
        return []
    present: list[str] = []
    for name in PRACTICE_STEM_ORDER:
        if any((stems_dir / f"{name}{ext}").is_file() for ext in SUPPORTED_AUDIO_EXTS):
            present.append(name)
    return present


def resolve_stem_file(cache_dir: Path, clip_id: str, stem: str) -> Path | None:
    """Resolve an API stem name (``original``/``mix``, ``vocal``, ``violin``, ``drone``, ``instrumental``) on disk."""
    canonical = "mix" if stem.lower() == "original" else stem.lower()
    if canonical not in {"mix", "vocal", "violin", "drone", "instrumental"}:
        return None
    stems_dir = cache_dir / clip_id / "stems"
    if not stems_dir.is_dir():
        return None
    for ext in SUPPORTED_AUDIO_EXTS:
        candidate = stems_dir / f"{canonical}{ext}"
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=64)
def _cached_rms_envelope(
    stem_path_str: str,
    mtime_ns: int,
    n_frames: int,
    hop_s: float,
) -> tuple[float, ...]:
    """Compute and memoize a normalized [0, 1] perceptual 10 ms loudness envelope."""
    try:
        samples, sr = sf.read(stem_path_str, dtype="float32", always_2d=False)
    except Exception:
        return tuple(0.5 for _ in range(max(0, n_frames)))
    if samples.ndim > 1:
        mono = np.mean(samples, axis=1, dtype=np.float32)
    else:
        mono = np.asarray(samples, dtype=np.float32)

    if mono.size == 0 or n_frames <= 0:
        return tuple(0.0 for _ in range(max(0, n_frames)))

    hop_samples = max(1, int(round(hop_s * sr)))
    win_samples = max(hop_samples, int(round(0.030 * sr)))  # 30 ms sliding RMS window
    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))

    centers = (np.arange(n_frames, dtype=np.int64) * hop_samples)
    starts = np.clip(centers - win_samples // 2, 0, mono.size)
    ends = np.clip(starts + win_samples, starts + 1, mono.size)
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / np.maximum(1, ends - starts)))

    # Convert to perceptual dB scale mapped onto [0, 1] over a 48 dB dynamic range
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 1e-9:
        return tuple(0.0 for _ in range(n_frames))

    db_rel = 20.0 * np.log10(np.maximum(rms / peak, 1e-6))
    norm = np.clip((db_rel + 48.0) / 48.0, 0.0, 1.0)
    return tuple(round(float(x), 4) for x in norm)


def compute_stem_rms_envelope(
    stem_path: Path | None,
    n_frames: int,
    hop_s: float = 0.01,
) -> np.ndarray:
    """Return a float64 ``[0, 1]`` loudness envelope aligned with the 10 ms pitch grid."""
    if stem_path is None or not stem_path.is_file():
        return np.ones(n_frames, dtype=np.float64) * 0.5
    stat = stem_path.stat()
    values = _cached_rms_envelope(str(stem_path.resolve()), stat.st_mtime_ns, int(n_frames), float(hop_s))
    return np.asarray(values, dtype=np.float64)


def compute_voicing_confidence(voiced: np.ndarray, rms: np.ndarray) -> np.ndarray:
    """Combine binary voicing mask and loudness into a smooth ``[0, 1]`` ribbon confidence."""
    v = np.asarray(voiced, dtype=bool)
    conf = np.where(v, np.clip(0.35 + 0.65 * rms, 0.0, 1.0), 0.0)
    return conf


def compute_kde_curve(
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    grid_cents: np.ndarray = KDE_GRID_CENTS,
    bandwidth_cents: float = 16.0,
) -> np.ndarray:
    """Compute a normalized ``[0, 1]`` Gaussian pitch density curve on ``grid_cents``.

    Uses fine 1-cent histogram binning followed by Gaussian smoothing (identical to
    Gaussian KDE on the grid while running in < 0.5 ms for interactive loop dragging).
    """
    c = np.asarray(cents, dtype=np.float64)
    v = np.asarray(voiced, dtype=bool) & np.isfinite(c)
    valid = c[v]
    if valid.size == 0:
        return np.zeros_like(grid_cents, dtype=np.float64)

    lo = float(grid_cents[0])
    hi = float(grid_cents[-1])
    fine_bins = int(round(hi - lo))
    hist, edges = np.histogram(valid, bins=fine_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    smoothed = gaussian_filter1d(hist.astype(np.float64), sigma=bandwidth_cents, mode="constant")
    sampled = np.interp(grid_cents, centers, smoothed, left=0.0, right=0.0)
    peak = float(np.max(sampled))
    if peak > 1e-12:
        sampled = sampled / peak
    return sampled


def compute_folded_kde(
    cents_array: np.ndarray,
    voiced_mask: np.ndarray,
    *,
    sigma_cents: float = 12.0,
    grid_cents: np.ndarray = FOLDED_KDE_GRID_CENTS,
) -> np.ndarray:
    """Compute a periodic octave-folded (``mod 1200c``) Gaussian KDE on ``[0, 1200]`` cents.

    Pads samples circularly across the ``0c``/``1200c`` wrap boundary (±120c)
    before Gaussian smoothing so tonic ``S`` peaks never suffer edge drop-off.
    """
    c = np.asarray(cents_array, dtype=np.float64)
    v = np.asarray(voiced_mask, dtype=bool) & np.isfinite(c)
    valid = c[v]
    if valid.size == 0:
        return np.zeros_like(grid_cents, dtype=np.float64)

    folded = np.mod(valid, 1200.0)

    # Tile wrap-boundary samples (+/-120c) across 0c and 1200c before 1-cent histogramming
    pad_c = 120.0
    left_wrap = folded[folded >= (1200.0 - pad_c)] - 1200.0
    right_wrap = folded[folded <= pad_c] + 1200.0
    extended = np.concatenate([left_wrap, folded, right_wrap])

    lo = -pad_c
    hi = 1200.0 + pad_c
    fine_bins = int(round(hi - lo))
    hist, edges = np.histogram(extended, bins=fine_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    smoothed = gaussian_filter1d(hist.astype(np.float64), sigma=float(sigma_cents), mode="nearest")

    sampled = np.interp(grid_cents, centers, smoothed, left=0.0, right=0.0)
    # Enforce exact periodic closure at 0c and 1200c
    edge_val = 0.5 * (sampled[0] + sampled[-1])
    sampled[0] = edge_val
    sampled[-1] = edge_val

    peak = float(np.max(sampled))
    if peak > 1e-12:
        sampled = sampled / peak
    return sampled


def _find_local_circular_peak(
    density: np.ndarray,
    grid_cents: np.ndarray,
    nominal_cents: float,
    half_window_cents: float = 45.0,
    min_density: float = 0.08,
) -> tuple[float | None, float | None]:
    """Locate the sub-bin KDE peak within ``nominal_cents +/- half_window_cents`` (mod 1200c)."""
    # Exclude duplicate endpoint 1200c (identical to 0c) when computing circular distances
    g = grid_cents[:-1]
    d = density[:-1]
    n = g.size
    if n < 3:
        return None, None

    # Shortest signed circular offset in [-600, +600)
    rel = ((g - nominal_cents + 600.0) % 1200.0) - 600.0
    in_win = np.abs(rel) <= half_window_cents
    if not np.any(in_win):
        return None, None

    idxs = np.flatnonzero(in_win)
    # Prefer true local maxima inside the bin so sloping skirts of a loud adjacent
    # swara (e.g. P's skirt entering D1 at -45c) do not emit fake boundary peaks.
    local_max_idxs = [
        int(i)
        for i in idxs
        if d[i] >= d[(i - 1) % n] and d[i] >= d[(i + 1) % n] and d[i] >= min_density
    ]
    if not local_max_idxs:
        return None, None

    local_best = max(local_max_idxs, key=lambda i: float(d[i]))
    peak_val = float(d[local_best])

    # Parabolic sub-bin refinement using circular neighbors
    y0 = float(d[(local_best - 1) % n])
    y1 = peak_val
    y2 = float(d[(local_best + 1) % n])
    denom = y0 - 2.0 * y1 + y2
    step = float(grid_cents[1] - grid_cents[0])
    delta_bins = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    delta_bins = float(np.clip(delta_bins, -0.5, 0.5))

    offset = float(rel[local_best]) + delta_bins * step
    peak_cents = nominal_cents + offset
    return round(peak_cents, 1), round(offset, 1)


def compute_folded_kde_payload(
    vocal_cents: np.ndarray,
    vocal_voiced: np.ndarray,
    violin_cents: np.ndarray,
    violin_voiced: np.ndarray,
    *,
    sigma_cents: float = 12.0,
    min_density: float = 0.08,
) -> dict[str, Any]:
    """Build periodic 1-octave folded KDE arrays plus per-swara microtonal peak drift summary."""
    vocal_density = compute_folded_kde(vocal_cents, vocal_voiced, sigma_cents=sigma_cents)
    violin_density = compute_folded_kde(violin_cents, violin_voiced, sigma_cents=sigma_cents)

    swara_peaks: list[dict[str, Any]] = []
    for swara, nominal in _SWARA_12_BINS:
        v_peak, v_off = _find_local_circular_peak(
            vocal_density, FOLDED_KDE_GRID_CENTS, nominal, min_density=min_density
        )
        a_peak, a_off = _find_local_circular_peak(
            violin_density, FOLDED_KDE_GRID_CENTS, nominal, min_density=min_density
        )
        if v_peak is None and a_peak is None:
            continue
        delta = round(a_off - v_off, 1) if (v_off is not None and a_off is not None) else None
        swara_peaks.append(
            {
                "swara": swara,
                "nominal_cents": nominal,
                "vocal_peak_cents": v_peak,
                "violin_peak_cents": a_peak,
                "vocal_offset_cents": v_off,
                "violin_offset_cents": a_off,
                "delta_cents": delta,
            }
        )

    return {
        "grid_cents": [round(float(x), 1) for x in FOLDED_KDE_GRID_CENTS],
        "vocal_density": [round(float(x), 4) for x in vocal_density],
        "violin_density": [round(float(x), 4) for x in violin_density],
        "swara_peaks": swara_peaks,
    }


def _nan_to_none_list(arr: np.ndarray, decimals: int = 2) -> list[float | None]:
    """Convert a float array to JSON-safe Python list replacing NaN/Inf with ``None``."""
    out: list[float | None] = []
    for val in arr:
        f = float(val)
        out.append(round(f, decimals) if math.isfinite(f) else None)
    return out


def _apply_tonic_shift(
    cents: np.ndarray,
    base_tonic_hz: float,
    target_tonic_hz: float | None,
) -> tuple[np.ndarray, float]:
    """Shift cent curve when user live-nudges shruti without re-running GPU inference."""
    if target_tonic_hz is None or target_tonic_hz <= 0.0 or abs(target_tonic_hz - base_tonic_hz) < 1e-6:
        return cents, float(base_tonic_hz)
    delta_cents = 1200.0 * math.log2(float(base_tonic_hz) / float(target_tonic_hz))
    return cents + delta_cents, float(target_tonic_hz)


def find_default_phrase_window(
    df: pd.DataFrame,
    window_s: float = 5.0,
) -> tuple[float, float]:
    """Select an active ~5 s phrase, preferring overlapping Vocal + Violin motion.

    Requires genuine melodic pitch movement (not stationary drone or tacet gaps)
    and falls back cleanly to peak Vocal activity when Violin is silent.
    """
    times = df["time_s"].to_numpy(dtype=np.float64)
    if times.size < 2:
        return 0.0, 0.0
    duration_s = float(times[-1])
    if duration_s <= window_s:
        return 0.0, round(duration_s, 2)

    dt_s = float(np.median(np.diff(times)))
    win_frames = max(10, int(round(window_s / dt_s)))
    vv = df["vocal_voiced"].to_numpy(dtype=bool)
    av = df["violin_voiced"].to_numpy(dtype=bool)
    v_vel = np.nan_to_num(df["vocal_velocity_cps"].to_numpy(dtype=np.float64), nan=0.0)
    a_vel = np.nan_to_num(df["violin_velocity_cps"].to_numpy(dtype=np.float64), nan=0.0)

    # Smooth melodic motion indicator (caps extreme glitches while rewarding real gamakas)
    v_motion = vv.astype(np.float64) * (0.45 + 0.55 * np.clip(np.abs(v_vel) / 1400.0, 0.0, 1.0))
    a_motion = av.astype(np.float64) * (0.45 + 0.55 * np.clip(np.abs(a_vel) / 1400.0, 0.0, 1.0))
    overlap = (vv & av).astype(np.float64)

    def _window_sum(arr: np.ndarray) -> np.ndarray:
        csum = np.concatenate(([0.0], np.cumsum(arr)))
        return csum[win_frames:] - csum[:-win_frames]

    overlap_ratio = _window_sum(overlap) / float(win_frames)
    vocal_score = _window_sum(v_motion)
    violin_score = _window_sum(a_motion)
    duet_score = 1.6 * _window_sum(overlap) + 1.0 * vocal_score + 0.9 * violin_score

    # Prefer windows where both Vocal and Violin are genuinely active (>= 35% overlap)
    strong_duet = overlap_ratio >= 0.35
    if np.any(strong_duet):
        masked = np.where(strong_duet, duet_score, -1.0)
        best_idx = int(np.argmax(masked))
    elif float(np.max(vocal_score)) > 0.1 * win_frames:
        best_idx = int(np.argmax(vocal_score + 0.25 * violin_score))
    else:
        best_idx = int(np.argmax(violin_score + vocal_score))

    start_s = float(times[best_idx])
    end_s = min(duration_s, start_s + window_s)
    return round(start_s, 2), round(end_s, 2)


# In-memory memoization of phrase-level instrument routing keyed by
# (cache_dir, clip_id, parquet_mtime_ns, lead_instrument, accompaniment_instrument).
_VOICE_ATTRIBUTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
_VOICE_ATTRIBUTION_CACHE_MAX = 48

# In-memory memoization of clip-level gamaka segmentation keyed by
# (cache_dir, clip_id, parquet_mtime_ns, rounded_tonic_hz, raga_key, auto_reattribute, overrides_sig).
_SEGMENTATION_CACHE: dict[tuple[Any, ...], tuple[GamakaSegmentationResult, GamakaSegmentationResult]] = {}
_SEGMENTATION_CACHE_MAX = 48

# Lazy-computed raga profile cache keyed by
# (cache_dir, clip_id, parquet_mtime_ns, rounded_tonic_hz, raga_key, voice, auto_reattribute, overrides_sig).
_RAGA_PROFILE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_RAGA_PROFILE_CACHE_MAX = 64

# Lazy-computed dual-voice interplay cache keyed by
# (cache_dir, clip_id, parquet_mtime_ns, rounded_tonic_hz, auto_reattribute, overrides_sig).
_INTERPLAY_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_INTERPLAY_CACHE_MAX = 48

# Per-clip extracted 25-feature gamaka span cache for instant cross-corpus clustering switches
_CLIP_SPANS_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
_CLIP_SPANS_CACHE_MAX = 64

# Corpus-level clustering result cache keyed by
# (cache_dir, corpus_sig, method, instruments_sig, min_cluster_size, n_clusters, auto_reattribute)
_CLUSTER_EXPLORE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_CLUSTER_EXPLORE_CACHE_MAX = 24


def invalidate_cluster_cache(cache_dir: Path | None = None) -> None:
    """Drop corpus-level clustering cache (e.g., after bulk annotation or clip override)."""
    if cache_dir is None:
        _CLUSTER_EXPLORE_CACHE.clear()
        return
    resolved = str(cache_dir.resolve())
    stale = [k for k in _CLUSTER_EXPLORE_CACHE if len(k) >= 1 and k[0] == resolved]
    for k in stale:
        _CLUSTER_EXPLORE_CACHE.pop(k, None)


def invalidate_clip_caches(cache_dir: Path, clip_id: str) -> None:
    """Drop derived per-clip analysis caches after manual voice/instrument overrides mutate."""
    resolved = str(cache_dir.resolve())
    for cache_dict in (_SEGMENTATION_CACHE, _RAGA_PROFILE_CACHE, _INTERPLAY_CACHE, _CLIP_SPANS_CACHE):
        stale = [k for k in cache_dict if len(k) >= 2 and k[0] == resolved and k[1] == clip_id]
        for k in stale:
            cache_dict.pop(k, None)
    for disk_name in ("spans_cache.json", "attributed_cache.json"):
        disk_cache = cache_dir / clip_id / disk_name
        try:
            disk_cache.unlink(missing_ok=True)
        except OSError:
            pass
    invalidate_cluster_cache(cache_dir)


def _read_mono_audio(path: Path | None) -> tuple[np.ndarray | None, int | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        return None, None
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if arr.size == 0 or sr <= 0:
        return None, None
    return arr, int(sr)


def _compute_overrides_signature(overrides: list[dict[str, Any]]) -> tuple[tuple[str, float, float, str], ...]:
    return tuple(
        (
            str(r.get("id", "")),
            float(r.get("t_start", 0.0)),
            float(r.get("t_end", 0.0)),
            str(r.get("target_voice", "")),
        )
        for r in overrides
    )


def _empty_reattribution_report(
    vocal_voiced: np.ndarray,
    violin_voiced: np.ndarray,
    *,
    mode: str = "vocal_violin_bleed",
) -> dict[str, Any]:
    voc_pct = round(100.0 * float(np.mean(vocal_voiced)), 2) if vocal_voiced.size else 0.0
    vln_pct = round(100.0 * float(np.mean(violin_voiced)), 2) if violin_voiced.size else 0.0
    return {
        "mode": mode,
        "applied": False,
        "phrases_evaluated": 0,
        "phrases_reattributed": 0,
        "vocal_voiced_pct_before": voc_pct,
        "vocal_voiced_pct_after": voc_pct,
        "violin_voiced_pct_before": vln_pct,
        "violin_voiced_pct_after": vln_pct,
        "cluster_separation_z": None,
        "delta_high_mid_ratio_db": None,
        "delta_rolloff85_hz": None,
        "delta_centroid_hz": None,
        "delta_violin_harm_db": None,
        "delta_decay_slope_db_per_s": None,
        "delta_crest_db": None,
        "delta_upper_harm_db": None,
        "reverse_bleed_frames_suppressed": 0,
        "reverse_bleed_pct_removed": 0.0,
        "anchor_frames": 0,
        "phrases": [],
    }


def _compute_attributed_cache_signature(
    *,
    parquet_hash: str,
    tonic_hz: float,
    track_roles: TrackRoles,
) -> str:
    sig_obj = {
        "attribution_algo_version": _ATTRIBUTION_ALGO_VERSION,
        "parquet_hash": parquet_hash,
        "tonic_hz": round(float(tonic_hz), 4),
        "track_roles": [track_roles.lead_instrument, track_roles.accompaniment_instrument],
    }
    return hashlib.sha256(
        json.dumps(sig_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _read_disk_attributed_cache(
    cache_path: Path,
    expected_signature: str,
    expected_len: int,
    *,
    trust_immutable: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if not trust_immutable and raw.get("signature") != expected_signature:
            return None
        voc_list = raw.get("vocal_cents")
        vln_list = raw.get("violin_cents")
        report = raw.get("report")
        if (
            not isinstance(voc_list, list)
            or not isinstance(vln_list, list)
            or not isinstance(report, dict)
            or len(voc_list) != expected_len
            or len(vln_list) != expected_len
        ):
            return None
        voc_arr = np.asarray([np.nan if v is None else float(v) for v in voc_list], dtype=np.float64)
        vln_arr = np.asarray([np.nan if v is None else float(v) for v in vln_list], dtype=np.float64)
        return voc_arr, vln_arr, report
    except Exception:
        return None


def _write_disk_attributed_cache(
    cache_path: Path,
    signature: str,
    vocal_cents: np.ndarray,
    violin_cents: np.ndarray,
    report: dict[str, Any],
) -> None:
    payload = {
        "signature": signature,
        "attribution_algo_version": _ATTRIBUTION_ALGO_VERSION,
        "vocal_cents": _nan_to_none_list(vocal_cents, 3),
        "violin_cents": _nan_to_none_list(violin_cents, 3),
        "report": report,
    }
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _get_cached_voice_attribution(
    cache_dir: Path,
    clip_id: str,
    *,
    mtime_ns: int,
    vocal_cents_base: np.ndarray,
    violin_cents_base: np.ndarray,
    hop_ms: float,
    base_tonic_hz: float,
    track_roles: TrackRoles,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cache_key = (
        str(cache_dir.resolve()),
        clip_id,
        int(mtime_ns),
        track_roles.lead_instrument,
        track_roles.accompaniment_instrument,
    )
    cached = _VOICE_ATTRIBUTION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    parquet_path = cache_dir / clip_id / "pitch_curves.parquet"
    parquet_hash = _file_content_hash(parquet_path)
    disk_sig = _compute_attributed_cache_signature(
        parquet_hash=parquet_hash,
        tonic_hz=base_tonic_hz,
        track_roles=track_roles,
    )
    disk_path = cache_dir / clip_id / "attributed_cache.json"
    disk_hit = _read_disk_attributed_cache(
        disk_path,
        disk_sig,
        int(vocal_cents_base.size),
        trust_immutable=env_flag("SWARASCOPE_PUBLIC_DEMO", False),
    )
    if disk_hit is not None:
        if len(_VOICE_ATTRIBUTION_CACHE) >= _VOICE_ATTRIBUTION_CACHE_MAX:
            _VOICE_ATTRIBUTION_CACHE.pop(next(iter(_VOICE_ATTRIBUTION_CACHE)))
        _VOICE_ATTRIBUTION_CACHE[cache_key] = disk_hit
        return disk_hit

    voc_path = resolve_stem_file(cache_dir, clip_id, "vocal")
    vln_path = resolve_stem_file(cache_dir, clip_id, "violin")
    voc_audio, voc_sr = _read_mono_audio(voc_path)
    vln_audio, vln_sr = _read_mono_audio(vln_path)
    eff_sr = voc_sr or vln_sr
    if voc_sr is not None and vln_sr is not None and voc_sr != vln_sr:
        vln_audio = None

    if eff_sr is None and track_roles.accompaniment_instrument != "none":
        report = _empty_reattribution_report(np.isfinite(vocal_cents_base), np.isfinite(violin_cents_base))
        res_tuple = (vocal_cents_base.copy(), violin_cents_base.copy(), report)
    else:
        att = route_clip_instruments(
            vocal_cents_base,
            violin_cents_base,
            voc_audio,
            vln_audio,
            int(eff_sr or 44100),
            base_tonic_hz,
            lead_instrument=track_roles.lead_instrument,
            accompaniment_instrument=track_roles.accompaniment_instrument,
            hop_ms=hop_ms,
        )
        res_tuple = (att.vocal_cents, att.violin_cents, att.report.to_dict())

    _write_disk_attributed_cache(disk_path, disk_sig, res_tuple[0], res_tuple[1], res_tuple[2])
    if len(_VOICE_ATTRIBUTION_CACHE) >= _VOICE_ATTRIBUTION_CACHE_MAX:
        _VOICE_ATTRIBUTION_CACHE.pop(next(iter(_VOICE_ATTRIBUTION_CACHE)))
    _VOICE_ATTRIBUTION_CACHE[cache_key] = res_tuple
    return res_tuple


def load_attributed_clip_contours(
    cache_dir: Path,
    clip_id: str,
    *,
    tonic_hz: float | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
    need_kinematics: bool = False,
) -> dict[str, Any]:
    """Load clip pitch contours with non-destructive instrument routing and manual flips."""
    run_dir = cache_dir / clip_id
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    parquet_path = run_dir / "pitch_curves.parquet"
    mtime_ns = parquet_path.stat().st_mtime_ns if parquet_path.is_file() else 0
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    track_roles = resolve_clip_track_roles(meta, clip_id, instrument_overrides_path)

    base_tonic_hz = float((meta.get("tonic") or {}).get("tonic_hz") or 138.59)
    times = df["time_s"].to_numpy(dtype=np.float64)
    n_frames = times.shape[0]
    if n_frames >= 2:
        diffs = np.diff(times)
        pos_diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        dt_s = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.01
    else:
        dt_s = 0.01
    hop_ms = dt_s * 1000.0

    raw_voc = df["vocal_cents"].to_numpy(dtype=np.float64)
    raw_vln = df["violin_cents"].to_numpy(dtype=np.float64)
    raw_voc_v = df["vocal_voiced"].to_numpy(dtype=bool) & np.isfinite(raw_voc)
    raw_vln_v = df["violin_voiced"].to_numpy(dtype=bool) & np.isfinite(raw_vln)
    base_voc = np.where(raw_voc_v, raw_voc, np.nan)
    base_vln = np.where(raw_vln_v, raw_vln, np.nan)

    contours_modified = False
    if auto_reattribute:
        att_voc, att_vln, report = _get_cached_voice_attribution(
            cache_dir,
            clip_id,
            mtime_ns=mtime_ns,
            vocal_cents_base=base_voc,
            violin_cents_base=base_vln,
            hop_ms=hop_ms,
            base_tonic_hz=base_tonic_hz,
            track_roles=track_roles,
        )
        work_voc = att_voc.copy()
        work_vln = att_vln.copy()
        contours_modified = bool(report.get("applied"))
    else:
        work_voc = base_voc.copy()
        work_vln = base_vln.copy()
        report = _empty_reattribution_report(raw_voc_v, raw_vln_v)

    overrides = (
        load_voice_overrides(voice_overrides_path, clip_id)
        if voice_overrides_path is not None
        else []
    )
    for ov in overrides:
        t0 = float(ov["t_start"])
        t1 = float(ov["t_end"])
        target = str(ov["target_voice"]).strip().lower()
        span_mask = (times >= t0) & (times <= t1)
        if not np.any(span_mask):
            continue
        if target == "violin":
            move_mask = span_mask & np.isfinite(work_voc)
            if np.any(move_mask):
                work_vln[move_mask] = work_voc[move_mask]
                work_voc[move_mask] = np.nan
                contours_modified = True
        elif target == "vocal":
            move_mask = span_mask & np.isfinite(work_vln)
            if np.any(move_mask):
                work_voc[move_mask] = work_vln[move_mask]
                work_vln[move_mask] = np.nan
                contours_modified = True

    vocal_cents, eff_tonic_hz = _apply_tonic_shift(work_voc, base_tonic_hz, tonic_hz)
    violin_cents, _ = _apply_tonic_shift(work_vln, base_tonic_hz, tonic_hz)
    vocal_voiced = np.isfinite(vocal_cents)
    violin_voiced = np.isfinite(violin_cents)

    vocal_smooth: np.ndarray | None = None
    violin_smooth: np.ndarray | None = None
    vocal_vel: np.ndarray | None = None
    violin_vel: np.ndarray | None = None
    if need_kinematics:
        if contours_modified:
            voc_kin = compute_pitch_kinematics(times, vocal_cents, vocal_voiced)
            vln_kin = compute_pitch_kinematics(times, violin_cents, violin_voiced)
            vocal_smooth = voc_kin.cents_smooth
            vocal_vel = voc_kin.velocity_cents_per_s
            violin_smooth = vln_kin.cents_smooth
            violin_vel = vln_kin.velocity_cents_per_s
        else:
            vocal_smooth_raw = (
                df["vocal_cents_smooth"].to_numpy(dtype=np.float64)
                if "vocal_cents_smooth" in df.columns
                else raw_voc
            )
            violin_smooth_raw = (
                df["violin_cents_smooth"].to_numpy(dtype=np.float64)
                if "violin_cents_smooth" in df.columns
                else raw_vln
            )
            vocal_smooth, _ = _apply_tonic_shift(vocal_smooth_raw, base_tonic_hz, eff_tonic_hz)
            violin_smooth, _ = _apply_tonic_shift(violin_smooth_raw, base_tonic_hz, eff_tonic_hz)
            vocal_vel = (
                df["vocal_velocity_cps"].to_numpy(dtype=np.float64)
                if "vocal_velocity_cps" in df.columns
                else np.zeros(n_frames, dtype=np.float64)
            )
            violin_vel = (
                df["violin_velocity_cps"].to_numpy(dtype=np.float64)
                if "violin_velocity_cps" in df.columns
                else np.zeros(n_frames, dtype=np.float64)
            )

    return {
        "meta": meta,
        "df": df,
        "mtime_ns": mtime_ns,
        "times": times,
        "n_frames": n_frames,
        "dt_s": dt_s,
        "hop_ms": hop_ms,
        "base_tonic_hz": base_tonic_hz,
        "eff_tonic_hz": eff_tonic_hz,
        "vocal_cents": vocal_cents,
        "violin_cents": violin_cents,
        "vocal_voiced": vocal_voiced,
        "violin_voiced": violin_voiced,
        "vocal_smooth": vocal_smooth,
        "violin_smooth": violin_smooth,
        "vocal_vel": vocal_vel,
        "violin_vel": violin_vel,
        "auto_reattribute": bool(auto_reattribute),
        "track_roles": track_roles.to_dict(),
        "roles_sig": (track_roles.lead_instrument, track_roles.accompaniment_instrument),
        "voice_attribution": report,
        "voice_overrides": overrides,
        "overrides_sig": _compute_overrides_signature(overrides),
    }


def resolve_clip_raga(meta: dict[str, Any], clip_id: str, requested_raga: str | None = None) -> str:
    """Resolve effective raga key from explicit request, metadata, or inferred clip title."""
    if requested_raga is not None and requested_raga.strip() != "":
        raw_req = requested_raga.strip().lower()
        # Preserve v0.2.1 legacy short slugs when explicitly requested by existing callers
        if raw_req in LEGACY_RAGA_SLUGS:
            return raw_req
        return normalize_raga_key(requested_raga)
    meta_raga = (meta.get("source") or {}).get("raga") or meta.get("raga")
    if meta_raga:
        return normalize_raga_key(str(meta_raga))
    title, _ = _build_clip_title(meta, clip_id)
    return infer_raga_from_text(title)


def get_cached_clip_segmentation(
    cache_dir: Path,
    clip_id: str,
    df: pd.DataFrame,
    *,
    vocal_cents: np.ndarray,
    vocal_vel: np.ndarray,
    vocal_voiced: np.ndarray,
    vocal_rms: np.ndarray,
    violin_cents: np.ndarray,
    violin_vel: np.ndarray,
    violin_voiced: np.ndarray,
    violin_rms: np.ndarray,
    eff_tonic_hz: float,
    raga_key: str = "chromatic",
    auto_reattribute: bool = True,
    overrides_sig: tuple[Any, ...] = (),
    roles_sig: tuple[str, str] = ("vocal", "violin"),
) -> tuple[GamakaSegmentationResult, GamakaSegmentationResult]:
    """Compute or retrieve cached Vocal + Violin two-tier raga-aware gamaka segmentation."""
    parquet_path = cache_dir / clip_id / "pitch_curves.parquet"
    mtime_ns = parquet_path.stat().st_mtime_ns if parquet_path.is_file() else 0
    norm_raga = normalize_raga_key(raga_key)
    cache_key = (
        str(cache_dir.resolve()),
        clip_id,
        mtime_ns,
        round(float(eff_tonic_hz), 4),
        norm_raga,
        bool(auto_reattribute),
        overrides_sig,
        roles_sig,
    )

    cached = _SEGMENTATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    times = df["time_s"].to_numpy(dtype=np.float64)
    vocal_seg = segment_gamakas(
        times,
        vocal_cents,
        vocal_vel,
        vocal_voiced,
        rms=vocal_rms,
        voice="vocal",
        raga=norm_raga,
    )
    violin_seg = segment_gamakas(
        times,
        violin_cents,
        violin_vel,
        violin_voiced,
        rms=violin_rms,
        voice="violin",
        raga=norm_raga,
    )

    if len(_SEGMENTATION_CACHE) >= _SEGMENTATION_CACHE_MAX:
        _SEGMENTATION_CACHE.pop(next(iter(_SEGMENTATION_CACHE)))
    _SEGMENTATION_CACHE[cache_key] = (vocal_seg, violin_seg)
    return vocal_seg, violin_seg


def compute_span_features_for_clip(
    cache_dir: Path,
    clip_id: str,
    *,
    voice: str,
    start_s: float,
    end_s: float,
    tonic_hz: float | None = None,
    raga: str | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> tuple[dict[str, float], float, str]:
    """Extract standardized 25-feature tabular vector for an annotated span on a cached clip."""
    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=True,
    )
    eff_raga = resolve_clip_raga(clip["meta"], clip_id, raga)
    times = clip["times"]
    n_frames = clip["n_frames"]
    dt_s = clip["dt_s"]
    eff_tonic_hz = clip["eff_tonic_hz"]

    v_key = "violin" if voice.lower() == "violin" else "vocal"
    cents = clip[f"{v_key}_cents"]
    voiced = clip[f"{v_key}_voiced"]
    dc_dt = clip[f"{v_key}_vel"]
    rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, v_key), n_frames, hop_s=dt_s)

    feats = extract_span_features(
        times,
        cents,
        dc_dt,
        voiced,
        rms,
        start_s,
        end_s,
        raga=eff_raga,
    )
    return feats, eff_tonic_hz, eff_raga


def compute_raga_profile_payload(
    cache_dir: Path,
    clip_id: str,
    *,
    raga: str | None = None,
    voice: str = "vocal",
    tonic_hz: float | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Compute or retrieve a cached raga grammar & microtonal profile for a clip voice."""
    voice_norm = voice.strip().lower()
    if voice_norm not in {"vocal", "violin"}:
        raise ValueError(f"Unsupported voice '{voice}'. Expected 'vocal' or 'violin'.")

    run_dir = cache_dir / clip_id
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    parquet_path = run_dir / "pitch_curves.parquet"
    mtime_ns = parquet_path.stat().st_mtime_ns if parquet_path.is_file() else 0

    if raga is not None and raga.strip() != "":
        if not is_known_raga(raga):
            raise ValueError(f"Unrecognized raga '{raga}'.")
        eff_raga = normalize_raga_key(raga)
    else:
        eff_raga = resolve_clip_raga(meta, clip_id, None)

    base_tonic_hz = float((meta.get("tonic") or {}).get("tonic_hz") or 138.59)
    eff_tonic_hz = float(tonic_hz) if (tonic_hz is not None and tonic_hz > 0.0) else base_tonic_hz
    overrides = (
        load_voice_overrides(voice_overrides_path, clip_id)
        if voice_overrides_path is not None
        else []
    )
    overrides_sig = _compute_overrides_signature(overrides)
    roles = resolve_clip_track_roles(meta, clip_id, instrument_overrides_path)
    roles_sig = (roles.lead_instrument, roles.accompaniment_instrument)

    cache_key = (
        str(cache_dir.resolve()),
        clip_id,
        mtime_ns,
        round(eff_tonic_hz, 4),
        eff_raga,
        voice_norm,
        bool(auto_reattribute),
        overrides_sig,
        roles_sig,
    )
    cached = _RAGA_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=eff_tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=False,
    )
    masked_cents = clip[f"{voice_norm}_cents"]

    rail_map = get_raga_rail_map(eff_raga)
    profile = compute_raga_profile(
        masked_cents,
        rail_map,
        raga=eff_raga,
        voice=voice_norm,
        hop_ms=clip["hop_ms"],
    )
    payload = {
        "clip_id": clip_id,
        "tonic_hz": round(eff_tonic_hz, 3),
        **profile.to_dict(),
    }

    if len(_RAGA_PROFILE_CACHE) >= _RAGA_PROFILE_CACHE_MAX:
        _RAGA_PROFILE_CACHE.pop(next(iter(_RAGA_PROFILE_CACHE)))
    _RAGA_PROFILE_CACHE[cache_key] = payload
    return payload


def compute_interplay_payload(
    cache_dir: Path,
    clip_id: str,
    *,
    tonic_hz: float | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Compute or retrieve cached dual-voice interplay & shadowing analytics for a clip."""
    run_dir = cache_dir / clip_id
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    parquet_path = run_dir / "pitch_curves.parquet"
    mtime_ns = parquet_path.stat().st_mtime_ns if parquet_path.is_file() else 0

    base_tonic_hz = float((meta.get("tonic") or {}).get("tonic_hz") or 138.59)
    eff_tonic_hz = float(tonic_hz) if (tonic_hz is not None and tonic_hz > 0.0) else base_tonic_hz
    overrides = (
        load_voice_overrides(voice_overrides_path, clip_id)
        if voice_overrides_path is not None
        else []
    )
    overrides_sig = _compute_overrides_signature(overrides)
    roles = resolve_clip_track_roles(meta, clip_id, instrument_overrides_path)
    roles_sig = (roles.lead_instrument, roles.accompaniment_instrument)

    cache_key = (
        str(cache_dir.resolve()),
        clip_id,
        mtime_ns,
        round(eff_tonic_hz, 4),
        bool(auto_reattribute),
        overrides_sig,
        roles_sig,
    )
    cached = _INTERPLAY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=eff_tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=False,
    )
    result = compute_interplay(clip["vocal_cents"], clip["violin_cents"], hop_ms=clip["hop_ms"])
    payload = {
        "clip_id": clip_id,
        "tonic_hz": round(eff_tonic_hz, 3),
        **result.to_dict(),
    }

    if len(_INTERPLAY_CACHE) >= _INTERPLAY_CACHE_MAX:
        _INTERPLAY_CACHE.pop(next(iter(_INTERPLAY_CACHE)))
    _INTERPLAY_CACHE[cache_key] = payload
    return payload


def compute_motif_search_payload(
    cache_dir: Path,
    clip_id: str,
    *,
    voice: str = "vocal",
    target_voices: list[str] | None = None,
    t_start: float,
    t_end: float,
    top_k: int = 8,
    max_mae_cents: float = 160.0,
    octave_invariant: bool = True,
    tonic_hz: float | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Run Subsequence DTW motif search across cached vocal/violin contours."""
    valid_voices = {"vocal", "violin"}
    q_voice = voice.strip().lower()
    if q_voice not in valid_voices:
        raise ValueError(f"Unsupported voice '{voice}'. Expected 'vocal' or 'violin'.")

    raw_targets = ["vocal", "violin"] if target_voices is None else target_voices
    if not raw_targets:
        raise ValueError("target_voices must contain at least one voice ('vocal' or 'violin').")

    norm_targets: list[str] = []
    for tv in raw_targets:
        tv_norm = str(tv).strip().lower()
        if tv_norm not in valid_voices:
            raise ValueError(f"Unsupported target voice '{tv}'. Expected 'vocal' or 'violin'.")
        if tv_norm not in norm_targets:
            norm_targets.append(tv_norm)

    if not math.isfinite(t_start) or not math.isfinite(t_end) or t_start < 0.0 or t_end <= t_start:
        raise ValueError(f"Invalid query window [{t_start}, {t_end}]: require 0 <= t_start < t_end.")
    if top_k < 1 or top_k > 25:
        raise ValueError(f"top_k must be between 1 and 25, got {top_k}.")
    if not math.isfinite(max_mae_cents) or max_mae_cents <= 0.0:
        raise ValueError(f"max_mae_cents must be > 0, got {max_mae_cents}.")

    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=False,
    )
    eff_tonic_hz = clip["eff_tonic_hz"]
    tracks = {
        "vocal": clip["vocal_cents"],
        "violin": clip["violin_cents"],
    }
    target_map = {v_key: tracks[v_key] for v_key in norm_targets}
    res = search_motifs(
        tracks[q_voice],
        target_map,
        query_t_start=float(t_start),
        query_t_end=float(t_end),
        query_voice=q_voice,
        hop_ms=clip["hop_ms"],
        top_k=int(top_k),
        max_mae_cents=float(max_mae_cents),
        octave_invariant=bool(octave_invariant),
    )
    return {
        "clip_id": clip_id,
        "tonic_hz": round(eff_tonic_hz, 3),
        **res.to_dict(),
    }


def compute_practice_eval_payload(
    cache_dir: Path,
    clip_id: str,
    *,
    voice: str = "vocal",
    t_start: float,
    t_end: float,
    user_cents: list[float | None],
    user_hop_ms: float = 20.0,
    octave_invariant: bool = True,
    tonic_hz: float | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a live practice pitch attempt against a cached clip reference phrase."""
    v_key = voice.strip().lower()
    if v_key not in {"vocal", "violin"}:
        raise ValueError(f"Unsupported voice '{voice}'. Expected 'vocal' or 'violin'.")
    if not math.isfinite(t_start) or not math.isfinite(t_end) or t_start < 0.0 or t_end <= t_start:
        raise ValueError(f"Invalid reference window [{t_start}, {t_end}]: require 0 <= t_start < t_end.")
    if not math.isfinite(user_hop_ms) or user_hop_ms < 5.0 or user_hop_ms > 100.0:
        raise ValueError(f"user_hop_ms must be within [5.0, 100.0], got {user_hop_ms}.")
    if not user_cents:
        raise ValueError("user_cents must not be empty.")

    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=False,
    )
    ref_hop_ms = clip["hop_ms"]
    masked_c = clip[f"{v_key}_cents"]

    hop_s = ref_hop_ms / 1000.0
    s_idx = max(0, int(round(t_start / hop_s)))
    e_idx = min(masked_c.size, int(round(t_end / hop_s)))
    if e_idx <= s_idx:
        raise ValueError(f"Reference window [{t_start:.3f}s, {t_end:.3f}s] is outside clip bounds.")

    ref_seg = masked_c[s_idx:e_idx]
    user_arr = np.asarray(
        [np.nan if (v is None or not math.isfinite(float(v))) else float(v) for v in user_cents],
        dtype=np.float64,
    )

    result = evaluate_practice_attempt(
        ref_seg,
        user_arr,
        ref_hop_ms=ref_hop_ms,
        user_hop_ms=float(user_hop_ms),
        octave_invariant=bool(octave_invariant),
    )

    return {
        "clip_id": clip_id,
        "voice": v_key,
        "t_start": round(float(t_start), 3),
        "t_end": round(float(t_end), 3),
        **result.to_dict(),
    }


def _extract_span_boundary_cents(
    times: np.ndarray,
    cents: np.ndarray,
    voiced: np.ndarray,
    start_s: float,
    end_s: float,
) -> tuple[float | None, float | None]:
    """Return median first-3 / last-3 voiced cent values inside ``[start_s, end_s]``."""
    in_span = (times >= float(start_s)) & (times <= float(end_s)) & voiced & np.isfinite(cents)
    vals = cents[in_span]
    if vals.size == 0:
        return None, None
    k = min(3, int(vals.size))
    sc = float(np.median(vals[:k]))
    ec = float(np.median(vals[-k:]))
    return (round(sc, 2) if math.isfinite(sc) else None, round(ec, 2) if math.isfinite(ec) else None)


def build_clip_analysis_payload(
    cache_dir: Path,
    clip_id: str,
    *,
    tonic_hz: float | None = None,
    raga: str | None = None,
    max_points: int | None = None,
    auto_reattribute: bool = True,
    classifier: str = "rules",
    ml_model_dir: Path | None = None,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Build full clip analysis payload for the Swara-Canvas & Intonation Fingerprint."""
    cls_mode = str(classifier or "rules").strip().lower()
    if cls_mode not in VALID_CLASSIFIER_MODES:
        raise ValueError(
            f"Unsupported classifier '{classifier}'. Expected one of {sorted(VALID_CLASSIFIER_MODES)}."
        )
    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=True,
    )
    meta = clip["meta"]
    df = clip["df"]
    base_tonic_hz = clip["base_tonic_hz"]
    eff_tonic_hz = clip["eff_tonic_hz"]
    times = clip["times"]
    n_frames = clip["n_frames"]
    dt_s = clip["dt_s"]

    vocal_cents = clip["vocal_cents"]
    violin_cents = clip["violin_cents"]
    vocal_smooth = clip["vocal_smooth"]
    violin_smooth = clip["violin_smooth"]
    vocal_vel = clip["vocal_vel"]
    violin_vel = clip["violin_vel"]
    vocal_voiced = clip["vocal_voiced"]
    violin_voiced = clip["violin_voiced"]

    vocal_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "vocal"), n_frames, hop_s=dt_s)
    violin_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "violin"), n_frames, hop_s=dt_s)
    vocal_conf = compute_voicing_confidence(vocal_voiced, vocal_rms)
    violin_conf = compute_voicing_confidence(violin_voiced, violin_rms)

    # Two-tier raga-aware Viterbi + fine-grained gamaka segmentation
    eff_raga = resolve_clip_raga(meta, clip_id, raga)
    vocal_seg, violin_seg = get_cached_clip_segmentation(
        cache_dir,
        clip_id,
        df,
        vocal_cents=vocal_cents,
        vocal_vel=vocal_vel,
        vocal_voiced=vocal_voiced,
        vocal_rms=vocal_rms,
        violin_cents=violin_cents,
        violin_vel=violin_vel,
        violin_voiced=violin_voiced,
        violin_rms=violin_rms,
        eff_tonic_hz=eff_tonic_hz,
        raga_key=eff_raga,
        auto_reattribute=auto_reattribute,
        overrides_sig=clip["overrides_sig"],
        roles_sig=clip["roles_sig"],
    )
    merged_events = sorted(
        [ev.to_dict() for ev in vocal_seg.events] + [ev.to_dict() for ev in violin_seg.events],
        key=lambda e: (e["start_s"], e["voice"]),
    )

    # Optional opt-in ML Challenger soft-probability overlay (never replaces heuristic fields)
    ml_active = False
    if cls_mode == "ml" and ml_model_dir is not None:
        artifact = load_challenger_artifact(ml_model_dir)
        if artifact is not None:
            voice_arrays = {
                "vocal": (vocal_cents, vocal_vel, vocal_voiced, vocal_rms),
                "violin": (violin_cents, violin_vel, violin_voiced, violin_rms),
            }
            ml_span_recs: list[dict[str, Any]] = []
            ml_event_indices: list[int] = []
            for ev_idx, ev_dict in enumerate(merged_events):
                if int(ev_dict.get("macro_state", 0)) in (int(MacroState.UNVOICED), int(MacroState.TRANSITION)):
                    continue
                s0 = float(ev_dict.get("start_s", 0.0))
                s1 = float(ev_dict.get("end_s", 0.0))
                if (s1 - s0) < 0.08:
                    continue
                v_key = "violin" if ev_dict.get("voice") == "violin" else "vocal"
                c_arr, vel_arr, v_arr, r_arr = voice_arrays[v_key]
                feats = extract_span_features(times, c_arr, vel_arr, v_arr, r_arr, s0, s1, raga=eff_raga)
                sc, ec = _extract_span_boundary_cents(times, c_arr, v_arr, s0, s1)
                ml_span_recs.append(
                    {
                        "clip_id": clip_id,
                        "voice": v_key,
                        "t_start": s0,
                        "t_end": s1,
                        "start_cents": sc,
                        "end_cents": ec,
                        "features": feats,
                    }
                )
                ml_event_indices.append(ev_idx)

            ml_preds = predict_clip_spans(ml_span_recs, artifact)
            for rec_i, pred_obj in ml_preds.items():
                ev_target = merged_events[ml_event_indices[rec_i]]
                ev_target["ml_label"] = pred_obj["ml_label"]
                ev_target["ml_confidence"] = pred_obj["ml_confidence"]
                ev_target["ml_top2"] = pred_obj["ml_top2"]
            ml_active = True

    # Full-clip KDE curves (multi-octave + periodic 1-octave folded) at full 10 ms resolution
    vocal_kde = compute_kde_curve(vocal_cents, vocal_voiced)
    violin_kde = compute_kde_curve(violin_cents, violin_voiced)
    folded_kde = compute_folded_kde_payload(vocal_cents, vocal_voiced, violin_cents, violin_voiced)

    # Dynamic multi-octave Y-axis framing with headroom above ati-tara & below mandra
    y_lo, y_hi = compute_dynamic_y_bounds(vocal_cents, vocal_voiced, violin_cents, violin_voiced)

    default_start_s, default_end_s = find_default_phrase_window(df, window_s=5.0)

    # Optional uniform decimation when caller requests fewer points
    stride = 1
    if max_points is not None and max_points > 0 and n_frames > max_points:
        stride = max(1, int(math.ceil(n_frames / float(max_points))))

    sl = slice(None, None, stride)
    note_name, kattai, cent_offset = hz_to_note_and_kattai(eff_tonic_hz)
    title, slice_label = _build_clip_title(meta, clip_id)

    return {
        "clip_id": clip_id,
        "title": title,
        "slice_label": slice_label,
        "raga": eff_raga,
        "track_roles": clip["track_roles"],
        "duration_s": float((meta.get("source") or {}).get("duration_s") or (times[-1] if n_frames else 0.0)),
        "dt_s": round(dt_s * stride, 5),
        "frames": int(times[sl].shape[0]),
        "auto_reattribute": bool(auto_reattribute),
        "classifier": cls_mode,
        "ml_active": bool(ml_active),
        "voice_attribution": clip["voice_attribution"],
        "voice_overrides": clip["voice_overrides"],
        "tonic": {
            "detected_hz": round(base_tonic_hz, 3),
            "effective_hz": round(eff_tonic_hz, 3),
            "note_name": note_name,
            "kattai": kattai,
            "cent_offset_from_12tet": round(cent_offset, 2),
            "confidence": float((meta.get("tonic") or {}).get("confidence") or 0.0),
        },
        "view_defaults": {
            "y_min_cents": y_lo,
            "y_max_cents": y_hi,
            "default_phrase_start_s": default_start_s,
            "default_phrase_end_s": default_end_s,
        },
        "time_s": [round(float(x), 4) for x in times[sl]],
        "vocal": {
            "cents": _nan_to_none_list(vocal_cents[sl], 2),
            "cents_smooth": _nan_to_none_list(vocal_smooth[sl], 2),
            "velocity_cps": _nan_to_none_list(vocal_vel[sl], 1),
            "voiced": [bool(x) for x in vocal_voiced[sl]],
            "confidence": [round(float(x), 3) for x in vocal_conf[sl]],
            "rms": [round(float(x), 3) for x in vocal_rms[sl]],
            "voiced_pct": round(100.0 * float(np.mean(vocal_voiced)), 2) if n_frames else 0.0,
        },
        "violin": {
            "cents": _nan_to_none_list(violin_cents[sl], 2),
            "cents_smooth": _nan_to_none_list(violin_smooth[sl], 2),
            "velocity_cps": _nan_to_none_list(violin_vel[sl], 1),
            "voiced": [bool(x) for x in violin_voiced[sl]],
            "confidence": [round(float(x), 3) for x in violin_conf[sl]],
            "rms": [round(float(x), 3) for x in violin_rms[sl]],
            "voiced_pct": round(100.0 * float(np.mean(violin_voiced)), 2) if n_frames else 0.0,
        },
        "kde": {
            "grid_cents": [round(float(x), 1) for x in KDE_GRID_CENTS],
            "vocal_density": [round(float(x), 4) for x in vocal_kde],
            "violin_density": [round(float(x), 4) for x in violin_kde],
        },
        "folded_kde": folded_kde,
        "vocal_states": [int(x) for x in vocal_seg.states[sl]],
        "violin_states": [int(x) for x in violin_seg.states[sl]],
        "gamaka_summary": {
            "vocal": vocal_seg.summary,
            "violin": violin_seg.summary,
        },
        "gamaka_events": merged_events,
        "clip_gamaka": meta.get("gamaka") or {},
        "available_stems": list_available_practice_stems(cache_dir, clip_id),
        "source": meta.get("source") or {},
    }


def _summarize_voice_phrase(
    times_s: np.ndarray,
    cents: np.ndarray,
    voiced: np.ndarray,
) -> dict[str, Any]:
    """Run core/gamaka kinematics & kampita metrics on a sliced phrase window."""
    kin = compute_pitch_kinematics(times_s, cents, voiced)
    kampita = analyze_kampita(times_s, cents, voiced)
    valid_mask = voiced & np.isfinite(kin.cents_smooth) & np.isfinite(kin.velocity_cents_per_s)
    valid_cents = kin.cents_smooth[valid_mask]
    valid_vel = kin.velocity_cents_per_s[valid_mask]
    valid_t = times_s[valid_mask]

    if valid_cents.size > 0:
        kde = compute_kde_curve(valid_cents, np.ones(valid_cents.size, dtype=bool))
        anchor_cents = float(KDE_GRID_CENTS[int(np.argmax(kde))]) if float(np.max(kde)) > 0 else float(np.median(valid_cents))
        crest_cents = float(np.percentile(valid_cents, 95.0))
        trough_cents = float(np.percentile(valid_cents, 5.0))
        median_cents = float(np.median(valid_cents))
        max_speed_cps = float(np.percentile(np.abs(valid_vel), 95.0))
    else:
        kde = np.zeros_like(KDE_GRID_CENTS)
        anchor_cents = None
        crest_cents = None
        trough_cents = None
        median_cents = None
        max_speed_cps = None

    # Cap phase portrait points to keep JSON payload crisp on long windows
    step = max(1, int(math.ceil(valid_cents.size / 900.0))) if valid_cents.size > 900 else 1
    portrait = [
        {
            "t": round(float(t_val), 3),
            "c": round(float(c_val), 2),
            "dc_dt": round(float(v_val), 1),
        }
        for t_val, c_val, v_val in zip(valid_t[::step], valid_cents[::step], valid_vel[::step])
    ]

    return {
        "voiced_frames": int(valid_cents.size),
        "voiced_pct": round(100.0 * float(np.mean(voiced)), 2) if voiced.size else 0.0,
        "kampita_rate_hz": round(float(kampita.oscillation_rate_hz), 3),
        "kampita_excursion_cents": round(float(kampita.kampita_excursion_cents), 2),
        "peak_to_peak_cents": round(float(kampita.peak_to_peak_cents), 2),
        "excursion_amplitude_cents": round(float(kampita.excursion_amplitude_cents), 2),
        "phrase_span_cents": round(float(kampita.phrase_span_cents), 2),
        "is_kampita": bool(kampita.is_kampita),
        "anchor_cents": None if anchor_cents is None else round(anchor_cents, 1),
        "median_cents": None if median_cents is None else round(median_cents, 1),
        "crest_cents": None if crest_cents is None else round(crest_cents, 1),
        "trough_cents": None if trough_cents is None else round(trough_cents, 1),
        "p95_speed_cps": None if max_speed_cps is None else round(max_speed_cps, 1),
        "phase_portrait": portrait,
        "kde_density": [round(float(x), 4) for x in kde],
    }


def compute_phrase_metrics_payload(
    cache_dir: Path,
    clip_id: str,
    start_s: float,
    end_s: float,
    *,
    tonic_hz: float | None = None,
    raga: str | None = None,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact Gamaka Microscope & Shadowing diagnostics on ``[start_s, end_s]``."""
    if end_s <= start_s:
        raise ValueError(f"end_s ({end_s}) must be strictly greater than start_s ({start_s}).")

    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=tonic_hz,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=True,
    )
    meta = clip["meta"]
    df = clip["df"]
    eff_tonic_hz = clip["eff_tonic_hz"]
    eff_raga = resolve_clip_raga(meta, clip_id, raga)
    times = clip["times"]
    n_frames = clip["n_frames"]
    dt_s = clip["dt_s"]
    mask = (times >= float(start_s)) & (times <= float(end_s))
    if not np.any(mask):
        raise ValueError(f"No pitch frames inside [{start_s:.2f}s, {end_s:.2f}s].")

    full_vocal_c = clip["vocal_cents"]
    full_violin_c = clip["violin_cents"]
    full_vocal_v = clip["vocal_voiced"]
    full_violin_v = clip["violin_voiced"]
    full_vocal_vel = clip["vocal_vel"]
    full_violin_vel = clip["violin_vel"]
    vocal_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "vocal"), n_frames, hop_s=dt_s)
    violin_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "violin"), n_frames, hop_s=dt_s)

    vocal_seg, violin_seg = get_cached_clip_segmentation(
        cache_dir,
        clip_id,
        df,
        vocal_cents=full_vocal_c,
        vocal_vel=full_vocal_vel,
        vocal_voiced=full_vocal_v,
        vocal_rms=vocal_rms,
        violin_cents=full_violin_c,
        violin_vel=full_violin_vel,
        violin_voiced=full_violin_v,
        violin_rms=violin_rms,
        eff_tonic_hz=eff_tonic_hz,
        raga_key=eff_raga,
        auto_reattribute=auto_reattribute,
        overrides_sig=clip["overrides_sig"],
        roles_sig=clip["roles_sig"],
    )

    phrase_gamaka_summary = {
        "vocal": summarize_macro_states(vocal_seg.states[mask]),
        "violin": summarize_macro_states(violin_seg.states[mask]),
    }
    phrase_events = sorted(
        [
            ev.to_dict()
            for ev in (*vocal_seg.events, *violin_seg.events)
            if ev.end_s >= float(start_s)
            and ev.start_s <= float(end_s)
            and ev.macro_state != int(MacroState.TRANSITION)
        ],
        key=lambda e: (e["start_s"], e["voice"]),
    )

    t_win = times[mask]
    vocal_c = full_vocal_c[mask]
    violin_c = full_violin_c[mask]
    vocal_v = full_vocal_v[mask]
    violin_v = full_violin_v[mask]

    vocal_summary = _summarize_voice_phrase(t_win, vocal_c, vocal_v)
    violin_summary = _summarize_voice_phrase(t_win, violin_c, violin_v)
    folded_kde = compute_folded_kde_payload(vocal_c, vocal_v, violin_c, violin_v)

    # Local DTW shadowing lag on the selected phrase window
    window_dur_ms = max(200.0, (float(end_s) - float(start_s)) * 1000.0)
    max_lag_ms = min(1500.0, 0.45 * window_dur_ms)
    shadow = compute_shadowing_lag(
        t_win,
        vocal_c,
        vocal_v,
        t_win,
        violin_c,
        violin_v,
        max_lag_ms=max_lag_ms,
    )

    note_name, kattai, cent_offset = hz_to_note_and_kattai(eff_tonic_hz)

    return {
        "clip_id": clip_id,
        "raga": eff_raga,
        "start_s": round(float(start_s), 3),
        "end_s": round(float(end_s), 3),
        "duration_s": round(float(end_s - start_s), 3),
        "tonic": {
            "effective_hz": round(eff_tonic_hz, 3),
            "note_name": note_name,
            "kattai": kattai,
            "cent_offset_from_12tet": round(cent_offset, 2),
        },
        "vocal": {k: v for k, v in vocal_summary.items() if k != "kde_density"},
        "violin": {k: v for k, v in violin_summary.items() if k != "kde_density"},
        "kde": {
            "grid_cents": [round(float(x), 1) for x in KDE_GRID_CENTS],
            "vocal_density": vocal_summary["kde_density"],
            "violin_density": violin_summary["kde_density"],
        },
        "folded_kde": folded_kde,
        "phrase_gamaka_summary": phrase_gamaka_summary,
        "phrase_events": phrase_events,
        "shadowing": {
            "lag_ms": None if shadow.aligned_frames == 0 or not math.isfinite(shadow.lag_ms) else round(float(shadow.lag_ms), 1),
            "lag_std_ms": None if shadow.aligned_frames == 0 or not math.isfinite(shadow.lag_std_ms) else round(float(shadow.lag_std_ms), 1),
            "dtw_distance_cents": None if shadow.aligned_frames == 0 or not math.isfinite(shadow.dtw_distance_cents) else round(float(shadow.dtw_distance_cents), 1),
            "octave_shift_cents": float(shadow.octave_shift_cents),
            "aligned_frames": int(shadow.aligned_frames),
        },
    }


def _compute_span_cache_signature(
    *,
    parquet_hash: str,
    tonic_hz: float,
    raga: str,
    track_roles: TrackRoles,
    auto_reattribute: bool,
    overrides_sig: tuple[tuple[str, float, float, str], ...],
) -> str:
    """Compute a portable SHA-256 signature for per-clip disk-cached gamaka spans."""
    ov_hash = hashlib.sha256(
        json.dumps(overrides_sig, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    sig_obj = {
        "span_schema_version": _SPAN_SCHEMA_VERSION,
        "attribution_algo_version": _ATTRIBUTION_ALGO_VERSION,
        "parquet_hash": str(parquet_hash),
        "tonic_hz": round(float(tonic_hz), 4),
        "raga": str(raga),
        "track_roles": [track_roles.lead_instrument, track_roles.accompaniment_instrument],
        "auto_reattribute": bool(auto_reattribute),
        "voice_overrides_hash": ov_hash,
    }
    return hashlib.sha256(
        json.dumps(sig_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _read_disk_spans_cache(
    cache_path: Path,
    expected_signature: str,
    *,
    trust_immutable: bool = False,
) -> list[dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if not trust_immutable and raw.get("signature") != expected_signature:
            return None
        spans = raw.get("spans")
        if isinstance(spans, list):
            return spans
    except Exception:
        return None
    return None


def _write_disk_spans_cache(cache_path: Path, signature: str, spans: list[dict[str, Any]]) -> None:
    payload = {
        "signature": signature,
        "span_schema_version": _SPAN_SCHEMA_VERSION,
        "attribution_algo_version": _ATTRIBUTION_ALGO_VERSION,
        "spans": spans,
    }
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _collect_clip_gamaka_spans(
    cache_dir: Path,
    clip_id: str,
    *,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract (or hydrate from memory/disk cache) 25-feature gamaka span records for one cached clip."""
    run_dir = cache_dir / clip_id
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    parquet_path = run_dir / "pitch_curves.parquet"
    mtime_ns = parquet_path.stat().st_mtime_ns if parquet_path.is_file() else 0
    base_tonic_hz = float((meta.get("tonic") or {}).get("tonic_hz") or 138.59)
    track_roles_obj = resolve_clip_track_roles(meta, clip_id, instrument_overrides_path)
    eff_raga = resolve_clip_raga(meta, clip_id, None)
    overrides = (
        load_voice_overrides(voice_overrides_path, clip_id)
        if voice_overrides_path is not None
        else []
    )
    overrides_sig = _compute_overrides_signature(overrides)
    roles_sig = (track_roles_obj.lead_instrument, track_roles_obj.accompaniment_instrument)

    cache_key = (
        str(cache_dir.resolve()),
        clip_id,
        mtime_ns,
        eff_raga,
        bool(auto_reattribute),
        overrides_sig,
        roles_sig,
    )
    cached = _CLIP_SPANS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    parquet_hash = _file_content_hash(parquet_path)
    disk_sig = _compute_span_cache_signature(
        parquet_hash=parquet_hash,
        tonic_hz=base_tonic_hz,
        raga=eff_raga,
        track_roles=track_roles_obj,
        auto_reattribute=auto_reattribute,
        overrides_sig=overrides_sig,
    )
    disk_cache_path = run_dir / "spans_cache.json"
    disk_spans = _read_disk_spans_cache(
        disk_cache_path,
        disk_sig,
        trust_immutable=env_flag("SWARASCOPE_PUBLIC_DEMO", False),
    )
    if disk_spans is not None:
        if len(_CLIP_SPANS_CACHE) >= _CLIP_SPANS_CACHE_MAX:
            _CLIP_SPANS_CACHE.pop(next(iter(_CLIP_SPANS_CACHE)))
        _CLIP_SPANS_CACHE[cache_key] = disk_spans
        return disk_spans

    # Cache miss: load contours, run attribution + segmentation + 25-feature extraction, persist atomically
    clip = load_attributed_clip_contours(
        cache_dir,
        clip_id,
        tonic_hz=None,
        auto_reattribute=auto_reattribute,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        need_kinematics=True,
    )
    df = clip["df"]
    times = clip["times"]
    n_frames = clip["n_frames"]
    dt_s = clip["dt_s"]
    eff_tonic_hz = clip["eff_tonic_hz"]
    track_roles = clip["track_roles"]
    title, slice_label = _build_clip_title(meta, clip_id)
    clip_label = f"[{slice_label}] {truncate_dropdown_title(title, 42)}"
    src = meta.get("source") or {}
    video_id = str(src.get("video_id") or extract_youtube_video_id(str(src.get("url") or "")) or clip_id)

    vocal_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "vocal"), n_frames, hop_s=dt_s)
    violin_rms = compute_stem_rms_envelope(resolve_stem_file(cache_dir, clip_id, "violin"), n_frames, hop_s=dt_s)

    vocal_seg, violin_seg = get_cached_clip_segmentation(
        cache_dir,
        clip_id,
        df,
        vocal_cents=clip["vocal_cents"],
        vocal_vel=clip["vocal_vel"],
        vocal_voiced=clip["vocal_voiced"],
        vocal_rms=vocal_rms,
        violin_cents=clip["violin_cents"],
        violin_vel=clip["violin_vel"],
        violin_voiced=clip["violin_voiced"],
        violin_rms=violin_rms,
        eff_tonic_hz=eff_tonic_hz,
        raga_key=eff_raga,
        auto_reattribute=auto_reattribute,
        overrides_sig=clip["overrides_sig"],
        roles_sig=clip["roles_sig"],
    )

    lead_inst = str(track_roles.get("lead_instrument") or "vocal")
    acc_inst = str(track_roles.get("accompaniment_instrument") or "violin")
    if acc_inst == "none":
        acc_inst = "violin"

    voice_arrays = {
        "vocal": (clip["vocal_cents"], clip["vocal_vel"], clip["vocal_voiced"], vocal_rms, lead_inst),
        "violin": (clip["violin_cents"], clip["violin_vel"], clip["violin_voiced"], violin_rms, acc_inst),
    }

    records: list[dict[str, Any]] = []
    for ev in (*vocal_seg.events, *violin_seg.events):
        if ev.macro_state in (int(MacroState.UNVOICED), int(MacroState.TRANSITION)):
            continue
        if (ev.end_s - ev.start_s) < 0.08:
            continue
        v_key = "violin" if ev.voice == "violin" else "vocal"
        cents_arr, vel_arr, voiced_arr, rms_arr, inst_slug = voice_arrays[v_key]
        feats = extract_span_features(
            times,
            cents_arr,
            vel_arr,
            voiced_arr,
            rms_arr,
            ev.start_s,
            ev.end_s,
            raga=eff_raga,
        )
        sc, ec = _extract_span_boundary_cents(times, cents_arr, voiced_arr, ev.start_s, ev.end_s)
        records.append(
            {
                "clip_id": clip_id,
                "video_id": video_id,
                "clip_label": clip_label,
                "voice": v_key,
                "instrument": inst_slug,
                "raga": eff_raga,
                "t_start": round(float(ev.start_s), 3),
                "t_end": round(float(ev.end_s), 3),
                "start_cents": sc,
                "end_cents": ec,
                "heuristic_label": str(ev.primitive_id),
                "verified_label": None,
                "features": feats,
            }
        )

    _write_disk_spans_cache(disk_cache_path, disk_sig, records)
    if len(_CLIP_SPANS_CACHE) >= _CLIP_SPANS_CACHE_MAX:
        _CLIP_SPANS_CACHE.pop(next(iter(_CLIP_SPANS_CACHE)))
    _CLIP_SPANS_CACHE[cache_key] = records
    return records


def normalize_cluster_instruments(
    instruments: list[str] | None,
) -> tuple[tuple[str, ...] | None, str | None]:
    """Normalize instrument filter into ``(inst_filter_tuple_or_None, prebuilt_scope_or_None)``.

    ``None``, ``[]``, ``["all"]``, or the full 4-instrument set normalize to ``(None, "all")``.
    A single canonical instrument (``vocal``, ``violin``, ``veena``, ``flute``) normalizes to
    ``((inst,), inst)``.
    """
    if instruments is None:
        return None, "all"
    cleaned = sorted({str(x).strip().lower() for x in instruments if str(x).strip()})
    if not cleaned or "all" in cleaned or _FULL_INSTRUMENT_SET.issubset(set(cleaned)):
        return None, "all"
    if len(cleaned) == 1 and cleaned[0] in PREBUILT_INSTRUMENT_SCOPES:
        return (cleaned[0],), cleaned[0]
    return tuple(cleaned), None


def prebuilt_cluster_filename(feature_space: str, scope: str = "all") -> str:
    """Canonical filename for pre-baked default UMAP explorer payloads."""
    fs = str(feature_space).strip().lower()
    sc = str(scope).strip().lower() or "all"
    return f"umap_{fs}_{sc}.json"


def _text_normalized_hash(path: Path | None) -> str:
    """Line-ending-normalized SHA-256 for text JSONL files (immune to Windows CRLF vs Linux LF)."""
    if path is None or not path.is_file():
        return ""
    try:
        norm_bytes = path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
        return hashlib.sha256(norm_bytes).hexdigest()[:24]
    except Exception:
        return _file_content_hash(path)


def compute_prebuilt_cluster_signature(
    target_ids: list[str],
    *,
    method: str,
    feature_space: str,
    scope: str = "all",
    min_cluster_size: int,
    auto_reattribute: bool,
    annotations_path: Path | None,
    voice_overrides_path: Path | None,
    instrument_overrides_path: Path | None,
) -> str:
    sig_obj = {
        "span_schema_version": _SPAN_SCHEMA_VERSION,
        "attribution_algo_version": _ATTRIBUTION_ALGO_VERSION,
        "clip_ids": sorted(target_ids),
        "method": str(method),
        "feature_space": str(feature_space),
        "scope": str(scope),
        "min_cluster_size": int(min_cluster_size),
        "auto_reattribute": bool(auto_reattribute),
        "annotations_hash": _text_normalized_hash(annotations_path),
        "voice_overrides_hash": _text_normalized_hash(voice_overrides_path),
        "instrument_overrides_hash": _text_normalized_hash(instrument_overrides_path),
    }
    return hashlib.sha256(
        json.dumps(sig_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _load_prebuilt_cluster_payload(
    prebuilt_clusters_dir: Path,
    *,
    feature_space: str,
    scope: str,
    expected_sig: str | None,
    trust_immutable: bool,
) -> dict[str, Any] | None:
    candidates = [prebuilt_clusters_dir / prebuilt_cluster_filename(feature_space, scope)]
    if scope == "all":
        candidates.append(prebuilt_clusters_dir / f"umap_default_{feature_space}.json")

    for pre_file in candidates:
        if not pre_file.is_file():
            continue
        try:
            pre_raw = json.loads(pre_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(pre_raw, dict):
            continue
        if not trust_immutable and expected_sig is not None and pre_raw.get("signature") != expected_sig:
            continue
        payload = pre_raw.get("payload")
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("clusters"), list)
            and isinstance(payload.get("points"), list)
        ):
            return payload
    return None


def compute_cluster_explore_payload(
    cache_dir: Path,
    *,
    method: str = "umap_hdbscan",
    feature_space: str = "all",
    clip_ids: list[str] | None = None,
    instruments: list[str] | None = None,
    min_cluster_size: int = 25,
    n_clusters: int = 10,
    auto_reattribute: bool = True,
    annotations_path: Path | None = None,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
    prebuilt_clusters_dir: Path | None = None,
    public_demo: bool | None = None,
) -> dict[str, Any]:
    """Pool 25-feature gamaka spans across cached clips and cluster via UMAP+HDBSCAN or PCA+Ward."""
    method_norm = str(method).strip().lower()
    if method_norm not in VALID_CLUSTER_METHODS:
        raise ValueError(
            f"Unsupported clustering method '{method}'. Expected one of {sorted(VALID_CLUSTER_METHODS)}."
        )
    fs_norm = str(feature_space).strip().lower()
    if fs_norm not in VALID_FEATURE_SPACES:
        raise ValueError(
            f"Unsupported feature_space '{feature_space}'. Expected one of {sorted(VALID_FEATURE_SPACES)}."
        )

    eff_min_cs = max(5, min(200, int(min_cluster_size)))
    eff_k = max(2, min(24, int(n_clusters)))
    is_public = env_flag("SWARASCOPE_PUBLIC_DEMO", False) if public_demo is None else bool(public_demo)

    all_clips = list_cached_clips(cache_dir, instrument_overrides_path=instrument_overrides_path)
    available_ids = [c["clip_id"] for c in all_clips]
    has_custom_clip_ids = clip_ids is not None and len(clip_ids) > 0
    if has_custom_clip_ids:
        avail_set = set(available_ids)
        target_ids = [cid for cid in clip_ids if cid in avail_set]
        if set(target_ids) == set(available_ids):
            has_custom_clip_ids = False
    else:
        target_ids = available_ids

    if not target_ids:
        raise ValueError("No valid cached clips found for clustering.")

    inst_filter, prebuilt_scope = normalize_cluster_instruments(instruments)

    def _mtime(p: Path | None) -> int:
        return p.stat().st_mtime_ns if (p is not None and p.is_file()) else 0

    clip_sig = tuple(
        (cid, _mtime(cache_dir / cid / "pitch_curves.parquet"))
        for cid in sorted(target_ids)
    )
    cache_key = (
        str(cache_dir.resolve()),
        clip_sig,
        _mtime(voice_overrides_path),
        _mtime(instrument_overrides_path),
        _mtime(annotations_path),
        method_norm,
        fs_norm,
        inst_filter,
        eff_min_cs,
        eff_k,
        bool(auto_reattribute),
    )
    cached = _CLUSTER_EXPLORE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Fast path: hydrate pre-baked default UMAP explorer JSON (instant Cloud Run cold render).
    # In SWARASCOPE_PUBLIC_DEMO=1 (immutable showcase bundle), serve matching pre-baked files
    # unconditionally without rejecting on mtime_ns or OS-dependent signature drift.
    can_use_prebuilt = (
        prebuilt_clusters_dir is not None
        and method_norm == "umap_hdbscan"
        and not has_custom_clip_ids
        and prebuilt_scope is not None
        and eff_min_cs == 25
        and bool(auto_reattribute)
        and fs_norm in {"all", "pitch_only"}
    )
    if can_use_prebuilt:
        expected_sig = (
            None
            if is_public
            else compute_prebuilt_cluster_signature(
                target_ids,
                method=method_norm,
                feature_space=fs_norm,
                scope=prebuilt_scope,
                min_cluster_size=eff_min_cs,
                auto_reattribute=bool(auto_reattribute),
                annotations_path=annotations_path,
                voice_overrides_path=voice_overrides_path,
                instrument_overrides_path=instrument_overrides_path,
            )
        )
        pre_payload = _load_prebuilt_cluster_payload(
            prebuilt_clusters_dir,
            feature_space=fs_norm,
            scope=prebuilt_scope,
            expected_sig=expected_sig,
            trust_immutable=is_public,
        )
        if pre_payload is not None:
            if len(_CLUSTER_EXPLORE_CACHE) >= _CLUSTER_EXPLORE_CACHE_MAX:
                _CLUSTER_EXPLORE_CACHE.pop(next(iter(_CLUSTER_EXPLORE_CACHE)))
            _CLUSTER_EXPLORE_CACHE[cache_key] = pre_payload
            return pre_payload

    # Build lookup of verified annotations so clustered dots reflect human verdicts
    verified_exact: dict[tuple[str, str, float, float], str] = {}
    verified_by_clip_voice: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    if annotations_path is not None:
        for rec in load_latest_annotations(annotations_path):
            cid = str(rec.get("clip_id", ""))
            v = str(rec.get("voice", ""))
            s_t = float(rec.get("start_s", 0.0))
            e_t = float(rec.get("end_s", 0.0))
            lbl = str(rec.get("true_label", ""))
            if not lbl:
                continue
            verified_exact[(cid, v, round(s_t, 2), round(e_t, 2))] = lbl
            verified_by_clip_voice.setdefault((cid, v), []).append((s_t, e_t, lbl))

    pooled_spans: list[dict[str, Any]] = []
    for cid in target_ids:
        clip_spans = _collect_clip_gamaka_spans(
            cache_dir,
            cid,
            auto_reattribute=auto_reattribute,
            voice_overrides_path=voice_overrides_path,
            instrument_overrides_path=instrument_overrides_path,
        )
        for sp in clip_spans:
            if inst_filter is not None and sp["instrument"] not in inst_filter:
                continue
            v_lbl = verified_exact.get((cid, sp["voice"], round(sp["t_start"], 2), round(sp["t_end"], 2)))
            if v_lbl is None:
                for s_a, e_a, lbl_a in verified_by_clip_voice.get((cid, sp["voice"]), ()):
                    if abs(s_a - sp["t_start"]) <= 0.05 and abs(e_a - sp["t_end"]) <= 0.05:
                        v_lbl = lbl_a
                        break
            if v_lbl is not None:
                pooled_spans.append({**sp, "verified_label": v_lbl})
            else:
                pooled_spans.append(sp)

    res = run_gamaka_clustering(
        pooled_spans,
        method=method_norm,
        feature_space=fs_norm,
        min_cluster_size=eff_min_cs,
        n_clusters=eff_k,
    )
    payload = res.to_dict()

    if len(_CLUSTER_EXPLORE_CACHE) >= _CLUSTER_EXPLORE_CACHE_MAX:
        _CLUSTER_EXPLORE_CACHE.pop(next(iter(_CLUSTER_EXPLORE_CACHE)))
    _CLUSTER_EXPLORE_CACHE[cache_key] = payload
    return payload


def train_gamaka_challenger_payload(
    cache_dir: Path,
    *,
    annotations_path: Path,
    ml_model_dir: Path,
    auto_reattribute: bool = True,
    voice_overrides_path: Path | None = None,
    instrument_overrides_path: Path | None = None,
) -> dict[str, Any]:
    """Pool cached corpus spans + verified annotations and run Champion-vs-Challenger CV training."""
    all_clips = list_cached_clips(cache_dir, instrument_overrides_path=instrument_overrides_path)
    if not all_clips:
        raise ValueError("No cached clips found in .cache/ for ML training.")

    pooled_spans: list[dict[str, Any]] = []
    for c in all_clips:
        pooled_spans.extend(
            _collect_clip_gamaka_spans(
                cache_dir,
                c["clip_id"],
                auto_reattribute=auto_reattribute,
                voice_overrides_path=voice_overrides_path,
                instrument_overrides_path=instrument_overrides_path,
            )
        )

    annotations = load_latest_annotations(annotations_path)
    report = train_and_evaluate_challenger(
        annotations,
        pooled_spans,
        model_dir=ml_model_dir,
    )
    return report


def get_gamaka_ml_status_payload(ml_model_dir: Path) -> dict[str, Any]:
    """Return trained status, Champion-vs-Challenger evaluation report, and Top-25 uncertain queue."""
    return load_ml_status(ml_model_dir)


def verify_or_retrain_bundle_model(bundle_dir: str | Path) -> bool:
    """Verify bundled ``gamaka_challenger.pkl`` unpickles cleanly; retrain if pickle ABI differs."""
    b_root = Path(bundle_dir)
    b_cache = b_root / "cache"
    b_data = b_root / "data"
    m_dir = b_data / "models"
    art = load_challenger_artifact(m_dir)
    if art is not None and art.get("model") is not None:
        try:
            nf = len(art.get("feature_names") or ()) or 25
            art["model"].predict_proba(np.zeros((1, nf), dtype=np.float64))
            return True
        except Exception:
            pass
    ann = b_data / "annotations.jsonl"
    if ann.is_file() and b_cache.is_dir():
        train_gamaka_challenger_payload(
            b_cache,
            annotations_path=ann,
            ml_model_dir=m_dir,
            voice_overrides_path=b_data / "voice_overrides.jsonl",
            instrument_overrides_path=b_data / "instrument_overrides.jsonl",
        )
        return True
    return False


def verify_prebuilt_clusters_latency(
    bundle_dir: str | Path,
    *,
    max_seconds: float = 2.0,
) -> dict[str, float]:
    """Build-time gate: verify pre-baked UMAP explorer lookups hydrate in < max_seconds under public_demo."""
    import time

    b_root = Path(bundle_dir)
    b_cache = b_root / "cache"
    b_data = b_root / "data"
    prebuilt_dir = b_data / "prebuilt_clusters"
    timings: dict[str, float] = {}

    for fs, inst in (("all", None), ("pitch_only", ["vocal"])):
        _CLUSTER_EXPLORE_CACHE.clear()
        t0 = time.perf_counter()
        payload = compute_cluster_explore_payload(
            b_cache,
            method="umap_hdbscan",
            feature_space=fs,
            instruments=inst,
            min_cluster_size=25,
            auto_reattribute=True,
            annotations_path=b_data / "annotations.jsonl",
            voice_overrides_path=b_data / "voice_overrides.jsonl",
            instrument_overrides_path=b_data / "instrument_overrides.jsonl",
            prebuilt_clusters_dir=prebuilt_dir,
            public_demo=True,
        )
        dt = time.perf_counter() - t0
        label = f"{fs}:{inst[0] if inst else 'all'}"
        timings[label] = round(dt, 4)
        if not payload.get("points") or dt >= max_seconds:
            raise RuntimeError(
                f"Pre-baked cluster gate failed for {label}: elapsed={dt:.2f}s (limit={max_seconds:.2f}s, "
                f"points={len(payload.get('points') or [])})"
            )
    return timings

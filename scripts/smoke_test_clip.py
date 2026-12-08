"""SwaraScope v0.1 End-to-End Headless GPU Smoke Test CLI.

Downloads only the requested YouTube time slice (or loads a local WAV), runs
sequential VRAM-guarded stem separation, locks the Carnatic tonic (shruti),
extracts dual-voice continuous pitch curves via torchfcpe, computes gamaka
kinematics/kampita/DTW shadowing metrics, and persists artifacts to ``.cache/``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

# Ensure repository root is importable when invoked as `python scripts/smoke_test_clip.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import __brand__, __version__
from core.cache import CacheStore, compute_file_sha256, compute_run_key
from core.gamaka import (
    analyze_kampita,
    compute_pitch_kinematics,
    compute_shadowing_lag,
)
from core.ingest import (
    download_youtube_clip,
    format_timestamp,
    load_wav,
    parse_timestamp_to_seconds,
)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smoke_test_clip.py",
        description=f"{__brand__} v{__version__} — Headless Dual-Voice Microtonal Pitch & Gamaka Smoke Test",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", type=str, help="YouTube video URL (clip-first download)")
    source.add_argument("--wav", type=Path, help="Local WAV audio file path")

    parser.add_argument("--start", type=str, default=None, help="Clip start timestamp (e.g. 00:00:28)")
    parser.add_argument("--end", type=str, default=None, help="Clip end timestamp (e.g. 00:01:15)")
    parser.add_argument("--tonic-hz", type=float, default=None, help="Optional manual tonic override (Hz)")
    parser.add_argument("--kattai", type=str, default=None, help="Optional Carnatic kattai override (e.g. '1.5', 'C#3')")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / ".cache", help="Artifact cache directory")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models", help="Model checkpoint directory")
    parser.add_argument("--stem-format", choices=("flac", "wav"), default="flac", help="Cached stem audio format")
    parser.add_argument("--no-cache", "--force", dest="no_cache", action="store_true", help="Force re-run even if cache entry exists")
    return parser


def _fmt_vram(peak_mb: float, peak_gb: float, reserved_gb: float, budget_gb: float) -> str:
    status = "OK" if peak_gb < budget_gb else "OVER BUDGET"
    return f"{peak_mb:7.1f} MiB ({peak_gb:.2f} GiB alloc / {reserved_gb:.2f} GiB res) [{status}]"


def run_smoke_test(args: argparse.Namespace) -> int:
    total_t0 = time.perf_counter()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )

    print("=" * 76)
    print(f"  {__brand__} v{__version__} — Headless Dual-Voice Microtonal Pitch & Gamaka Engine")
    print(f"  Device: {device_name}" + (f" ({total_vram_gb:.2f} GiB VRAM)" if total_vram_gb else ""))
    print(f"  VRAM Guardrail: < {DEFAULT_VRAM_BUDGET_GB:.1f} GiB peak allocated per stage")
    print("=" * 76)

    if args.url and (args.start is None or args.end is None):
        raise SystemExit("ERROR: --url requires both --start and --end (SwaraScope never downloads full videos).")

    store = CacheStore(args.cache_dir)
    stage_timings: dict[str, float] = {}
    stage_vram_report: dict[str, dict[str, float | bool]] = {}

    with tempfile.TemporaryDirectory(prefix="swarascope_run_") as work_dir:
        work_path = Path(work_dir)

        # ------------------------------------------------------------------
        # Stage 0: Audio Ingest
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        if args.url:
            start_s = parse_timestamp_to_seconds(args.start)
            end_s = parse_timestamp_to_seconds(args.end)
            mix_wav = work_path / "mix.wav"
            download_youtube_clip(args.url, start_s, end_s, mix_wav, sample_rate=44100, channels=2)
            source_desc = f"{args.url} [{format_timestamp(start_s)} -> {format_timestamp(end_s)}]"
        else:
            mix_wav = Path(args.wav).resolve()
            if not mix_wav.is_file():
                raise FileNotFoundError(f"Input WAV not found: {mix_wav}")
            start_s = None
            end_s = None
            source_desc = str(mix_wav)

        mix_clip = load_wav(mix_wav)
        mix_sha256 = compute_file_sha256(mix_wav)
        stage_timings["ingest"] = time.perf_counter() - t0
        print(f"[Ingest]      {source_desc} ({mix_clip.duration_s:.2f}s @ {mix_clip.sample_rate} Hz, {mix_clip.channels}ch) in {stage_timings['ingest']:.2f}s")

        run_key = compute_run_key(
            {
                "mix_sha256": mix_sha256,
                "vocal_model": DEFAULT_VOCAL_MODEL,
                "percussion_model": DEFAULT_PERCUSSION_MODEL,
                "manual_tonic_hz": args.tonic_hz,
                "manual_kattai": args.kattai,
                "engine_version": __version__,
            }
        )
        cache_paths = store.get_run_paths(run_key)
        print(f"[Cache Key]   sha256:{run_key}")

        # ------------------------------------------------------------------
        # Stages 1-3: Sequential VRAM-Guarded Stem Separation + Tonic Lock
        # ------------------------------------------------------------------
        sep_cfg = SeparationConfig(
            model_dir=args.model_dir,
            vocal_model=DEFAULT_VOCAL_MODEL,
            percussion_model=DEFAULT_PERCUSSION_MODEL,
            use_autocast=True,
            batch_size=1,
            vram_budget_gb=DEFAULT_VRAM_BUDGET_GB,
        )
        stems_tmp = work_path / "stems"
        sep_res = separate_stems(
            mix_wav,
            stems_tmp,
            manual_tonic_hz=args.tonic_hz,
            manual_kattai=args.kattai,
            config=sep_cfg,
        )

        for stg, dt in sep_res.stage_timings_s.items():
            stage_timings[stg] = dt
        for stg, snap in sep_res.stage_vram.items():
            stage_vram_report[stg] = {
                "peak_allocated_mb": round(snap.peak_allocated_mb, 2),
                "peak_allocated_gb": round(snap.peak_allocated_gb, 3),
                "peak_reserved_gb": round(snap.peak_reserved_gb, 3),
                "within_budget": snap.within_budget,
            }

        # ------------------------------------------------------------------
        # Stage 4: Dual-Voice Continuous f0 Extraction (torchfcpe)
        # ------------------------------------------------------------------
        vocal_clip = load_wav(sep_res.vocal_path)
        violin_clip = load_wav(sep_res.violin_path)

        release_vram()
        reset_vram_peak()
        t_pitch = time.perf_counter()
        vocal_curve, violin_curve = extract_dual_voice_pitch(
            vocal_clip.samples,
            violin_clip.samples,
            vocal_clip.sample_rate,
            sep_res.tonic.tonic_hz,
        )
        pitch_vram = snapshot_vram("pitch_extraction", budget_gb=DEFAULT_VRAM_BUDGET_GB)
        release_vram()
        stage_timings["pitch_extraction"] = time.perf_counter() - t_pitch
        stage_vram_report["pitch_extraction"] = {
            "peak_allocated_mb": round(pitch_vram.peak_allocated_mb, 2),
            "peak_allocated_gb": round(pitch_vram.peak_allocated_gb, 3),
            "peak_reserved_gb": round(pitch_vram.peak_reserved_gb, 3),
            "within_budget": pitch_vram.within_budget,
        }

        # ------------------------------------------------------------------
        # Stage 5: Gamaka Kinematics, Kampita & DTW Shadowing Lag
        # ------------------------------------------------------------------
        t_gamaka = time.perf_counter()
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
        stage_timings["gamaka_analysis"] = time.perf_counter() - t_gamaka

        # ------------------------------------------------------------------
        # Stage 6: Persist Content-Addressed Cache Artifacts
        # ------------------------------------------------------------------
        t_cache = time.perf_counter()
        cached_stems = {
            "mix": str(store.save_stem_from_file(run_key, "mix", mix_wav, audio_format=args.stem_format)),
            "vocal": str(store.save_stem_from_file(run_key, "vocal", sep_res.vocal_path, audio_format=args.stem_format)),
            "instrumental": str(store.save_stem_from_file(run_key, "instrumental", sep_res.instrumental_path, audio_format=args.stem_format)),
            "violin": str(store.save_stem_from_file(run_key, "violin", sep_res.violin_path, audio_format=args.stem_format)),
        }
        parquet_path = store.save_pitch_curves(
            run_key,
            vocal_curve,
            violin_curve,
            vocal_kinematics=vocal_kin,
            violin_kinematics=violin_kin,
        )
        total_elapsed = time.perf_counter() - total_t0
        stage_timings["cache_persist"] = time.perf_counter() - t_cache
        stage_timings["total"] = total_elapsed

        overall_peak_gb = max(
            (float(v["peak_allocated_gb"]) for v in stage_vram_report.values()),
            default=0.0,
        )
        vram_spillover = overall_peak_gb >= DEFAULT_VRAM_BUDGET_GB

        metadata = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "url": args.url,
                "wav": str(args.wav) if args.wav else None,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": round(mix_clip.duration_s, 3),
                "sample_rate": mix_clip.sample_rate,
                "mix_sha256": mix_sha256,
            },
            "device": {
                "name": device_name,
                "total_vram_gb": round(total_vram_gb, 3),
                "overall_peak_allocated_gb": round(overall_peak_gb, 3),
                "vram_budget_gb": DEFAULT_VRAM_BUDGET_GB,
                "vram_spillover": vram_spillover,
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
            "stage_timings_s": {k: round(v, 3) for k, v in stage_timings.items()},
            "stage_vram": stage_vram_report,
            "artifacts": {
                "stems": cached_stems,
                "pitch_curves_parquet": str(parquet_path),
            },
        }
        metadata_path = store.save_metadata(run_key, metadata)

    # ------------------------------------------------------------------
    # Print Structured Summary
    # ------------------------------------------------------------------
    print("\n--- Stage Timings & Peak GPU VRAM (torch.cuda.max_memory_allocated) ---")
    for stg in (
        "ingest",
        "vocal_separation",
        "tonic_detection",
        "percussion_removal",
        "drone_attenuation",
        "pitch_extraction",
        "gamaka_analysis",
        "cache_persist",
    ):
        dt = stage_timings.get(stg, 0.0)
        if stg in stage_vram_report:
            vr = stage_vram_report[stg]
            vram_str = _fmt_vram(
                float(vr["peak_allocated_mb"]),
                float(vr["peak_allocated_gb"]),
                float(vr["peak_reserved_gb"]),
                DEFAULT_VRAM_BUDGET_GB,
            )
        else:
            vram_str = "   CPU / 0.0 MiB"
        print(f"  {stg:<20s} | {dt:6.2f}s | {vram_str}")
    print(f"  {'TOTAL':<20s} | {stage_timings['total']:6.2f}s | Overall Peak: {overall_peak_gb:.2f} GiB (Spillover: {'YES' if vram_spillover else 'NO'})")

    print("\n--- Detected Shruti (Tonic) ---")
    print(
        f"  Tonic: {sep_res.tonic.tonic_hz:.2f} Hz | Note: {sep_res.tonic.note_name} "
        f"| Kattai: {sep_res.tonic.kattai} | Offset: {sep_res.tonic.cent_offset_from_12tet:+.1f}c "
        f"| Confidence: {sep_res.tonic.confidence:.3f} ({sep_res.tonic.method})"
    )

    print("\n--- Dual-Voice Pitch & Gamaka Telemetry ---")
    print(f"  Vocal  Voiced Coverage : {vocal_curve.voiced_percent:6.2f}% ({int(vocal_curve.voiced.sum())}/{vocal_curve.voiced.size} frames)")
    print(f"  Violin Voiced Coverage : {violin_curve.voiced_percent:6.2f}% ({int(violin_curve.voiced.sum())}/{violin_curve.voiced.size} frames)")
    print(
        f"  Vocal  Kampita         : {vocal_kampita.oscillation_rate_hz:.2f} Hz, "
        f"local {vocal_kampita.kampita_excursion_cents:.1f}c (+/-{vocal_kampita.excursion_amplitude_cents:.1f}c), "
        f"span {vocal_kampita.phrase_span_cents:.1f}c"
    )
    print(
        f"  Violin Kampita         : {violin_kampita.oscillation_rate_hz:.2f} Hz, "
        f"local {violin_kampita.kampita_excursion_cents:.1f}c (+/-{violin_kampita.excursion_amplitude_cents:.1f}c), "
        f"span {violin_kampita.phrase_span_cents:.1f}c"
    )
    if shadowing.aligned_frames > 0:
        print(
            f"  DTW Shadowing Lag      : {shadowing.lag_ms:+.1f} ms (std {shadowing.lag_std_ms:.1f} ms, "
            f"octave shift {shadowing.octave_shift_cents:+.0f}c, dist {shadowing.dtw_distance_cents:.1f}c, "
            f"{shadowing.aligned_frames} aligned frames)"
        )
    else:
        print("  DTW Shadowing Lag      : N/A (insufficient mutually voiced frames)")

    print("\n--- Cached Artifact Paths ---")
    print(f"  Cache Dir     : {cache_paths.run_dir}")
    print(f"  Pitch Parquet : {parquet_path}")
    print(f"  Metadata JSON : {metadata_path}")
    for name, stem_path in cached_stems.items():
        print(f"  Stem ({name:<12s}): {stem_path}")
    print("=" * 76)

    return 1 if vram_spillover else 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(run_smoke_test(args))


if __name__ == "__main__":
    main()

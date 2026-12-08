"""Sequential VRAM-guarded stem separation pipeline for SwaraScope.

Stage 1: BS-Roformer (``model_bs_roformer_ep_317_sdr_12.9755.ckpt``) in FP16/autocast
         with ``batch_size=1`` separates Mix -> Vocal & Instrumental.
Stage 2: Sequential percussion removal (Demucs v4 ``htdemucs.yaml``) strips
         mridangam/ghatam/kanjira percussion and low-end thump from Instrumental.
Stage 3: Tonic-locked harmonic comb attenuation suppresses the stationary tanpura
         drone to isolate the monophonic Violin/Flute stem.

Between every GPU stage, separator instances are explicitly deleted and CUDA
caches are purged via ``gc.collect(); torch.cuda.empty_cache()`` so peak VRAM
stays strictly below 5.5 GB on 6 GB consumer GPUs (or runs cleanly on CPU).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.ingest.loader import load_wav, save_wav
from core.pitch.tonic import TonicEstimate, detect_tonic
from core.separation.drone import attenuate_tanpura_drone
from core.separation.vram import (
    DEFAULT_VRAM_BUDGET_GB,
    VRAMSnapshot,
    release_vram,
    reset_vram_peak,
    snapshot_vram,
)

DEFAULT_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_PERCUSSION_MODEL = "htdemucs.yaml"


@dataclass(frozen=True)
class SeparationConfig:
    """Configuration for the sequential VRAM-guarded separation pipeline."""

    model_dir: Path = Path("models")
    vocal_model: str = DEFAULT_VOCAL_MODEL
    percussion_model: str = DEFAULT_PERCUSSION_MODEL
    use_autocast: bool = True
    batch_size: int = 1
    roformer_overlap: int = 2
    demucs_shifts: int = 1
    vram_budget_gb: float = DEFAULT_VRAM_BUDGET_GB
    drone_attenuation_strength: float = 1.0
    drone_over_subtraction: float = 2.2
    sample_rate: int = 44100


@dataclass(frozen=True)
class SeparationResult:
    """Artifacts, timings, tonic info, and GPU VRAM telemetry from stem separation."""

    vocal_path: Path
    instrumental_path: Path
    no_percussion_path: Path
    violin_path: Path
    tonic: TonicEstimate
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    stage_vram: dict[str, VRAMSnapshot] = field(default_factory=dict)


def _resolve_output_paths(raw_outputs: list[str], output_dir: Path) -> list[Path]:
    resolved: list[Path] = []
    for item in raw_outputs:
        p = Path(item)
        if not p.is_absolute():
            p = output_dir / p
        resolved.append(p)
    return resolved


def _find_stem_by_tag(paths: list[Path], tags: tuple[str, ...]) -> Path:
    for p in paths:
        lower = p.name.lower()
        if any(tag in lower for tag in tags):
            return p
    names = [p.name for p in paths]
    raise FileNotFoundError(f"Expected stem matching {tags} not found in outputs: {names}")


def _import_separator():
    """Lazily import audio_separator while suppressing upstream torch autocast warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        from audio_separator.separator import Separator

    return Separator


def separate_stems(
    mix_path: str | Path,
    output_dir: str | Path,
    *,
    manual_tonic_hz: float | None = None,
    manual_kattai: str | None = None,
    config: SeparationConfig | None = None,
) -> SeparationResult:
    """Run the sequential 3-stage VRAM-guarded separation pipeline on ``mix_path``.

    Outputs canonical stems inside ``output_dir``:
      - ``vocal.wav``
      - ``instrumental.wav``
      - ``no_percussion.wav``
      - ``violin.wav`` (percussion-removed + tonic-locked drone-attenuated accompaniment)
    """
    cfg = config or SeparationConfig()
    mix_file = Path(mix_path).resolve()
    if not mix_file.is_file():
        raise FileNotFoundError(f"Mix WAV file not found: {mix_file}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(cfg.model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    Separator = _import_separator()

    stage_timings: dict[str, float] = {}
    stage_vram: dict[str, VRAMSnapshot] = {}

    vocal_out = out_dir / "vocal.wav"
    instrumental_out = out_dir / "instrumental.wav"
    no_perc_out = out_dir / "no_percussion.wav"
    violin_out = out_dir / "violin.wav"

    # ------------------------------------------------------------------
    # Stage 1: Vocal vs. Instrumental via BS-Roformer (FP16, batch_size=1)
    # ------------------------------------------------------------------
    release_vram()
    reset_vram_peak()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="swarascope_s1_") as tmp_s1:
        tmp_s1_path = Path(tmp_s1)
        vocal_sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_dir),
            output_dir=str(tmp_s1_path),
            output_format="WAV",
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            sample_rate=cfg.sample_rate,
            use_soundfile=True,
            use_autocast=cfg.use_autocast,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": int(cfg.batch_size),
                "overlap": int(cfg.roformer_overlap),
                "pitch_shift": 0,
            },
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                vocal_sep.load_model(model_filename=cfg.vocal_model)
                raw_s1 = vocal_sep.separate(str(mix_file))
        finally:
            s1_vram = snapshot_vram("vocal_separation", budget_gb=cfg.vram_budget_gb)
            del vocal_sep
            release_vram()

        s1_paths = _resolve_output_paths(raw_s1, tmp_s1_path)
        src_vocal = _find_stem_by_tag(s1_paths, ("(vocals)", "vocals"))
        src_inst = _find_stem_by_tag(s1_paths, ("(instrumental)", "instrumental"))
        shutil.copy2(src_vocal, vocal_out)
        shutil.copy2(src_inst, instrumental_out)

    stage_timings["vocal_separation"] = time.perf_counter() - t0
    stage_vram["vocal_separation"] = s1_vram

    # ------------------------------------------------------------------
    # Tonic (shruti) lock on Instrumental stem (tanpura exposed without vocal)
    # ------------------------------------------------------------------
    t_tonic = time.perf_counter()
    inst_clip = load_wav(instrumental_out)
    tonic = detect_tonic(
        inst_clip.samples,
        inst_clip.sample_rate,
        manual_tonic_hz=manual_tonic_hz,
        manual_kattai=manual_kattai,
    )
    stage_timings["tonic_detection"] = time.perf_counter() - t_tonic

    # ------------------------------------------------------------------
    # Stage 2: Sequential percussion removal on Instrumental (Demucs v4)
    # ------------------------------------------------------------------
    release_vram()
    reset_vram_peak()
    t1 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="swarascope_s2_") as tmp_s2:
        tmp_s2_path = Path(tmp_s2)
        perc_sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_dir),
            output_dir=str(tmp_s2_path),
            output_format="WAV",
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            sample_rate=cfg.sample_rate,
            use_soundfile=True,
            use_autocast=cfg.use_autocast,
            demucs_params={
                "segment_size": "Default",
                "shifts": int(cfg.demucs_shifts),
                "overlap": 0.25,
                "segments_enabled": True,
            },
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                perc_sep.load_model(model_filename=cfg.percussion_model)
                raw_s2 = perc_sep.separate(str(instrumental_out))
        finally:
            s2_vram = snapshot_vram("percussion_removal", budget_gb=cfg.vram_budget_gb)
            del perc_sep
            release_vram()

        s2_paths = _resolve_output_paths(raw_s2, tmp_s2_path)
        # On the already-vocal-removed Instrumental stem, Demucs routes:
        #   - Mridangam/ghatam transients -> Drums
        #   - Mridangam thoppi + low tanpura -> Bass
        #   - Violin/Flute -> Other (+ occasional expressive bleed into Vocals)
        # Recombining Other + Vocals preserves expressive violin while stripping percussion.
        other_clip = load_wav(_find_stem_by_tag(s2_paths, ("(other)", "other")))
        bleed_vocal_clip = load_wav(_find_stem_by_tag(s2_paths, ("(vocals)", "vocals")))

        n_min = min(other_clip.samples.shape[0], bleed_vocal_clip.samples.shape[0])
        melodic_no_perc = (
            other_clip.samples[:n_min].astype(np.float32)
            + bleed_vocal_clip.samples[:n_min].astype(np.float32)
        )
        peak = float(np.max(np.abs(melodic_no_perc))) if melodic_no_perc.size else 0.0
        if peak > 0.99:
            melodic_no_perc = melodic_no_perc * (0.99 / peak)

        save_wav(no_perc_out, melodic_no_perc, other_clip.sample_rate)

    stage_timings["percussion_removal"] = time.perf_counter() - t1
    stage_vram["percussion_removal"] = s2_vram

    # ------------------------------------------------------------------
    # Stage 3: Tonic-locked harmonic comb attenuation of tanpura drone
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    violin_samples = attenuate_tanpura_drone(
        melodic_no_perc,
        other_clip.sample_rate,
        tonic.tonic_hz,
        strength=cfg.drone_attenuation_strength,
        over_subtraction=cfg.drone_over_subtraction,
    )
    save_wav(violin_out, violin_samples, other_clip.sample_rate)
    stage_timings["drone_attenuation"] = time.perf_counter() - t2
    stage_vram["drone_attenuation"] = VRAMSnapshot(
        stage="drone_attenuation",
        peak_allocated_bytes=0,
        peak_reserved_bytes=0,
        current_allocated_bytes=0,
        budget_gb=cfg.vram_budget_gb,
    )

    return SeparationResult(
        vocal_path=vocal_out,
        instrumental_path=instrumental_out,
        no_percussion_path=no_perc_out,
        violin_path=violin_out,
        tonic=tonic,
        stage_timings_s=stage_timings,
        stage_vram=stage_vram,
    )

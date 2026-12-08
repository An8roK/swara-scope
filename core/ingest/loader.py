"""Local WAV/audio loading and saving utilities for SwaraScope."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


@dataclass(frozen=True)
class AudioClip:
    """In-memory representation of an audio clip."""

    samples: np.ndarray  # float32; shape (n_samples,) if mono else (n_samples, n_channels)
    sample_rate: int
    path: Path | None = None

    @property
    def duration_s(self) -> float:
        return float(self.samples.shape[0]) / float(self.sample_rate)

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    def to_mono(self) -> np.ndarray:
        """Return a 1-D float32 mono waveform."""
        if self.samples.ndim == 1:
            return np.asarray(self.samples, dtype=np.float32)
        return np.mean(self.samples, axis=1, dtype=np.float32)


def resample_audio(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """High-quality resampling using libsoxr."""
    if orig_sr == target_sr:
        return np.asarray(samples, dtype=np.float32)
    resampled = soxr.resample(
        np.asarray(samples, dtype=np.float32),
        orig_sr,
        target_sr,
        quality="HQ",
    )
    return np.asarray(resampled, dtype=np.float32)


def load_wav(
    path: str | Path,
    target_sr: int | None = None,
    mono: bool = False,
) -> AudioClip:
    """Load a local WAV (or soundfile-supported) audio file as float32."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if mono and samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)

    if target_sr is not None and sr != target_sr:
        samples = resample_audio(samples, sr, target_sr)
        sr = target_sr

    return AudioClip(samples=np.asarray(samples, dtype=np.float32), sample_rate=int(sr), path=audio_path)


def save_wav(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    subtype: str = "PCM_16",
) -> Path:
    """Write float32 audio samples to disk as WAV or FLAC (inferred from suffix)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    fmt = "FLAC" if out_path.suffix.lower() == ".flac" else "WAV"
    sf.write(str(out_path), clipped, int(sample_rate), subtype=subtype, format=fmt)
    return out_path

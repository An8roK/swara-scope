"""SHA-256 content-addressed artifact store for SwaraScope.

Persists separated stems (WAV/FLAC), dual-voice continuous pitch curves
(Parquet), and run telemetry/metadata (JSON) under ``.cache/<sha256>/``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.gamaka.kinematics import PitchKinematics
from core.ingest.loader import load_wav, save_wav
from core.pitch.extractor import PitchCurve

SCHEMA_VERSION = "0.1.1"


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_run_key(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 content key from canonical JSON metadata."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachePaths:
    """Canonical file paths inside a single content-addressed cache entry."""

    run_dir: Path
    stems_dir: Path
    pitch_parquet: Path
    metadata_json: Path


class CacheStore:
    """Content-addressed local artifact store under ``.cache/``."""

    def __init__(self, root_dir: str | Path = Path(".cache")) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def get_run_paths(self, run_key: str) -> CachePaths:
        run_dir = self.root_dir / run_key
        stems_dir = run_dir / "stems"
        return CachePaths(
            run_dir=run_dir,
            stems_dir=stems_dir,
            pitch_parquet=run_dir / "pitch_curves.parquet",
            metadata_json=run_dir / "metadata.json",
        )

    def has_complete_run(self, run_key: str) -> bool:
        paths = self.get_run_paths(run_key)
        return paths.pitch_parquet.is_file() and paths.metadata_json.is_file()

    def save_stem(
        self,
        run_key: str,
        stem_name: str,
        samples: np.ndarray,
        sample_rate: int,
        *,
        audio_format: str = "flac",
    ) -> Path:
        """Persist an audio stem inside the run's content-addressed ``stems/`` folder."""
        ext = audio_format.lower().lstrip(".")
        if ext not in ("wav", "flac"):
            raise ValueError(f"Unsupported stem format {audio_format!r}; expected 'wav' or 'flac'.")
        paths = self.get_run_paths(run_key)
        paths.stems_dir.mkdir(parents=True, exist_ok=True)
        out_path = paths.stems_dir / f"{stem_name}.{ext}"
        return save_wav(out_path, samples, sample_rate)

    def save_stem_from_file(
        self,
        run_key: str,
        stem_name: str,
        source_path: str | Path,
        *,
        audio_format: str = "flac",
    ) -> Path:
        """Load a WAV file and store it as a WAV/FLAC stem inside the cache."""
        clip = load_wav(source_path)
        return self.save_stem(
            run_key,
            stem_name,
            clip.samples,
            clip.sample_rate,
            audio_format=audio_format,
        )

    def save_pitch_curves(
        self,
        run_key: str,
        vocal: PitchCurve,
        violin: PitchCurve,
        *,
        vocal_kinematics: PitchKinematics | None = None,
        violin_kinematics: PitchKinematics | None = None,
    ) -> Path:
        """Persist aligned Vocal and Violin pitch contours to Parquet."""
        paths = self.get_run_paths(run_key)
        paths.run_dir.mkdir(parents=True, exist_ok=True)

        n = min(vocal.times_s.shape[0], violin.times_s.shape[0])
        data: dict[str, Any] = {
            "time_s": vocal.times_s[:n],
            "vocal_f0_hz": vocal.f0_hz[:n],
            "vocal_cents": vocal.cents[:n],
            "vocal_voiced": vocal.voiced[:n],
            "violin_f0_hz": violin.f0_hz[:n],
            "violin_cents": violin.cents[:n],
            "violin_voiced": violin.voiced[:n],
        }
        if vocal_kinematics is not None:
            data["vocal_cents_smooth"] = vocal_kinematics.cents_smooth[:n]
            data["vocal_velocity_cps"] = vocal_kinematics.velocity_cents_per_s[:n]
            data["vocal_accel_cps2"] = vocal_kinematics.acceleration_cents_per_s2[:n]
        if violin_kinematics is not None:
            data["violin_cents_smooth"] = violin_kinematics.cents_smooth[:n]
            data["violin_velocity_cps"] = violin_kinematics.velocity_cents_per_s[:n]
            data["violin_accel_cps2"] = violin_kinematics.acceleration_cents_per_s2[:n]

        df = pd.DataFrame(data)
        df.to_parquet(paths.pitch_parquet, index=False, engine="pyarrow")
        return paths.pitch_parquet

    def load_pitch_curves(self, run_key: str) -> pd.DataFrame:
        """Load cached dual-voice pitch curves from Parquet."""
        paths = self.get_run_paths(run_key)
        if not paths.pitch_parquet.is_file():
            raise FileNotFoundError(f"Cached pitch curves not found: {paths.pitch_parquet}")
        return pd.read_parquet(paths.pitch_parquet, engine="pyarrow")

    def save_metadata(self, run_key: str, metadata: dict[str, Any]) -> Path:
        """Persist JSON run metadata with schema version."""
        paths = self.get_run_paths(run_key)
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "run_key": run_key, **metadata}
        paths.metadata_json.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return paths.metadata_json

    def load_metadata(self, run_key: str) -> dict[str, Any]:
        """Load cached JSON run metadata."""
        paths = self.get_run_paths(run_key)
        if not paths.metadata_json.is_file():
            raise FileNotFoundError(f"Cached metadata not found: {paths.metadata_json}")
        return json.loads(paths.metadata_json.read_text(encoding="utf-8"))

"""Environment-driven runtime configuration for SwaraScope (local vs. Cloud Run showcase)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved workspace/container storage paths and read-only public showcase toggle."""

    cache_dir: Path
    data_dir: Path
    model_dir: Path
    ml_model_dir: Path
    annotations_path: Path
    voice_overrides_path: Path
    instrument_overrides_path: Path
    prebuilt_clusters_dir: Path
    public_demo: bool


def resolve_runtime_paths(
    repo_root: Path,
    *,
    cache_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    ml_model_dir: str | Path | None = None,
    annotations_path: str | Path | None = None,
    voice_overrides_path: str | Path | None = None,
    instrument_overrides_path: str | Path | None = None,
    prebuilt_clusters_dir: str | Path | None = None,
    public_demo: bool | None = None,
) -> RuntimePaths:
    """Resolve storage paths from explicit kwargs -> env vars -> repo defaults."""
    env_cache = os.environ.get("SWARASCOPE_CACHE_DIR", "").strip()
    env_data = os.environ.get("SWARASCOPE_DATA_DIR", "").strip()

    r_cache = Path(cache_dir) if cache_dir is not None else (Path(env_cache) if env_cache else (repo_root / ".cache"))
    r_data = Path(data_dir) if data_dir is not None else (Path(env_data) if env_data else (repo_root / "data"))
    r_models = Path(model_dir) if model_dir is not None else (repo_root / "models")
    r_ml_models = Path(ml_model_dir) if ml_model_dir is not None else (r_data / "models")
    r_ann = Path(annotations_path) if annotations_path is not None else (r_data / "annotations.jsonl")
    r_vov = Path(voice_overrides_path) if voice_overrides_path is not None else (r_data / "voice_overrides.jsonl")
    r_iov = (
        Path(instrument_overrides_path)
        if instrument_overrides_path is not None
        else (r_data / "instrument_overrides.jsonl")
    )
    r_prebuilt = (
        Path(prebuilt_clusters_dir)
        if prebuilt_clusters_dir is not None
        else (r_data / "prebuilt_clusters")
    )
    r_public = env_flag("SWARASCOPE_PUBLIC_DEMO", False) if public_demo is None else bool(public_demo)

    return RuntimePaths(
        cache_dir=r_cache,
        data_dir=r_data,
        model_dir=r_models,
        ml_model_dir=r_ml_models,
        annotations_path=r_ann,
        voice_overrides_path=r_vov,
        instrument_overrides_path=r_iov,
        prebuilt_clusters_dir=r_prebuilt,
        public_demo=r_public,
    )

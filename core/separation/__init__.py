"""SwaraScope VRAM-guarded sequential stem separation package."""

from core.separation.drone import attenuate_tanpura_drone
from core.separation.pipeline import (
    DEFAULT_PERCUSSION_MODEL,
    DEFAULT_VOCAL_MODEL,
    SeparationConfig,
    SeparationResult,
    separate_stems,
)
from core.separation.vram import (
    DEFAULT_VRAM_BUDGET_GB,
    VRAMSnapshot,
    release_vram,
    reset_vram_peak,
    snapshot_vram,
)

__all__ = [
    "DEFAULT_PERCUSSION_MODEL",
    "DEFAULT_VOCAL_MODEL",
    "DEFAULT_VRAM_BUDGET_GB",
    "SeparationConfig",
    "SeparationResult",
    "VRAMSnapshot",
    "attenuate_tanpura_drone",
    "release_vram",
    "reset_vram_peak",
    "separate_stems",
    "snapshot_vram",
]

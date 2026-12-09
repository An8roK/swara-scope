"""GPU VRAM guardrails and explicit memory reclamation helpers for SwaraScope.

Designed for 6 GB VRAM local GPUs / CPU fallback where peak
allocated VRAM must stay strictly below 5.5 GB across sequential ML stages.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any


def _lazy_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None

DEFAULT_VRAM_BUDGET_GB = 5.5
BYTES_PER_GB = 1024.0 ** 3
BYTES_PER_MB = 1024.0 ** 2


@dataclass(frozen=True)
class VRAMSnapshot:
    """Recorded CUDA memory statistics for a pipeline stage."""

    stage: str
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    current_allocated_bytes: int
    budget_gb: float = DEFAULT_VRAM_BUDGET_GB

    @property
    def peak_allocated_mb(self) -> float:
        return self.peak_allocated_bytes / BYTES_PER_MB

    @property
    def peak_allocated_gb(self) -> float:
        return self.peak_allocated_bytes / BYTES_PER_GB

    @property
    def peak_reserved_gb(self) -> float:
        return self.peak_reserved_bytes / BYTES_PER_GB

    @property
    def within_budget(self) -> bool:
        return self.peak_allocated_gb < self.budget_gb


def reset_vram_peak() -> None:
    """Reset CUDA peak memory trackers before starting a GPU stage."""
    torch = _lazy_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def release_vram() -> None:
    """Force garbage collection and empty CUDA allocator caches between stages."""
    gc.collect()
    torch = _lazy_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def snapshot_vram(stage: str, budget_gb: float = DEFAULT_VRAM_BUDGET_GB) -> VRAMSnapshot:
    """Capture current and peak CUDA allocated/reserved bytes for ``stage``."""
    torch = _lazy_torch()
    if torch is None or not torch.cuda.is_available():
        return VRAMSnapshot(
            stage=stage,
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
            current_allocated_bytes=0,
            budget_gb=budget_gb,
        )
    torch.cuda.synchronize()
    return VRAMSnapshot(
        stage=stage,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        current_allocated_bytes=int(torch.cuda.memory_allocated()),
        budget_gb=budget_gb,
    )

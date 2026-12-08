"""SwaraScope gamaka kinematics, kampita oscillation, DTW shadowing, and cross-treatise segmentation."""

from core.gamaka.kampita import KampitaMetrics, analyze_kampita, continuous_voiced_segments
from core.gamaka.kinematics import (
    PitchKinematics,
    compute_pitch_kinematics,
    voiced_segments,
)
from core.gamaka.segmentation import (
    GamakaEvent,
    GamakaSegmentationResult,
    cents_to_carnatic_swara,
    extract_gamaka_events,
    segment_gamakas,
    summarize_macro_states,
)
from core.gamaka.shadowing import ShadowingResult, compute_shadowing_lag
from core.gamaka.taxonomy import (
    GAMAKA_REGISTRY,
    MACRO_STATE_META,
    VALID_LENSES,
    GamakaPrimitive,
    MacroState,
    export_taxonomy,
    get_primitive,
    project_all_lenses,
    project_label,
)

__all__ = [
    "GAMAKA_REGISTRY",
    "GamakaEvent",
    "GamakaPrimitive",
    "GamakaSegmentationResult",
    "KampitaMetrics",
    "MACRO_STATE_META",
    "MacroState",
    "PitchKinematics",
    "ShadowingResult",
    "VALID_LENSES",
    "analyze_kampita",
    "cents_to_carnatic_swara",
    "compute_pitch_kinematics",
    "compute_shadowing_lag",
    "continuous_voiced_segments",
    "export_taxonomy",
    "extract_gamaka_events",
    "get_primitive",
    "project_all_lenses",
    "project_label",
    "segment_gamakas",
    "summarize_macro_states",
    "voiced_segments",
]

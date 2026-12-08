"""SwaraScope gamaka kinematics, kampita oscillation, DTW shadowing, and cross-treatise segmentation."""

from core.gamaka.features import SPAN_FEATURE_KEYS, extract_span_features
from core.gamaka.kampita import KampitaMetrics, analyze_kampita, continuous_voiced_segments
from core.gamaka.kinematics import (
    PitchKinematics,
    compute_pitch_kinematics,
    voiced_segments,
)
from core.gamaka.ragas import (
    RAGA_RAILS_CENTS,
    SWARA_NAMES_12TET,
    count_distinct_swaras_crossed,
    get_raga_rail_map,
    get_raga_rails,
    infer_raga_from_text,
    is_known_raga,
    nearest_raga_rail_distance,
    normalize_raga_key,
)
from core.gamaka.segmentation import (
    LABEL_SOURCE_HEURISTIC,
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
    "LABEL_SOURCE_HEURISTIC",
    "MACRO_STATE_META",
    "MacroState",
    "PitchKinematics",
    "RAGA_RAILS_CENTS",
    "SPAN_FEATURE_KEYS",
    "SWARA_NAMES_12TET",
    "ShadowingResult",
    "VALID_LENSES",
    "analyze_kampita",
    "cents_to_carnatic_swara",
    "compute_pitch_kinematics",
    "compute_shadowing_lag",
    "continuous_voiced_segments",
    "count_distinct_swaras_crossed",
    "export_taxonomy",
    "extract_gamaka_events",
    "extract_span_features",
    "get_primitive",
    "get_raga_rail_map",
    "get_raga_rails",
    "infer_raga_from_text",
    "is_known_raga",
    "nearest_raga_rail_distance",
    "normalize_raga_key",
    "project_all_lenses",
    "project_label",
    "segment_gamakas",
    "summarize_macro_states",
    "voiced_segments",
]

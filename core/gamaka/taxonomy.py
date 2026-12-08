"""Cross-treatise Carnatic gamaka acoustic ontology for SwaraScope v0.2.0.

Decouples physical acoustic primitives (pitch kinematics + RMS envelope patterns)
from historical musicological treatise labels across three primary authorities:
  - ``ratnakara``: Sangita Ratnakara (15 classic gamakas, 13th c. Sarngadeva)
  - ``dasavidha``: Classical Dasavidha Gamaka system (10-fold Carnatic taxonomy)
  - ``ssp``: Sangita Sampradaya Pradarshini (Subbarama Dikshitar, 1904)

Design Guardrails:
  - Where a treatise has no direct equivalent for an acoustic primitive, the field
    is explicitly ``None`` (never force false collapses across treatises).
  - ``tiripa`` (ultra-fast >= 7 Hz narrow micro-flutter) and ``nokku`` (single
    sharp upper-stress attack with RMS accent settling onto anchor) are strictly
    distinct primitives.
  - Timbral/vocal-tract-only ornaments (``humphita``, ``mudrita``, ``tribhinna``)
    are registered with ``observable_tier="timbral_deferred"`` and
    ``observable_in_v02=False`` because pure f0 + RMS cannot robustly disambiguate
    vocal timbre/chest-resonance/three-octave-simultaneity in v0.2.
  - **Dhatu** is intentionally excluded from this gamaka registry: in Carnatic
    musicology *Dhatu* refers to a macro melodic phrase-skipping sanchara pattern
    (e.g., S-M-G-R), not an intra-note microtonal gamaka ornament.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any


class MacroState(IntEnum):
    """Four primary visual macro families plus unvoiced and short voiced connectors."""

    UNVOICED = 0
    NYASA = 1
    OSCILLATION = 2
    GLIDE_ACCENT = 3
    STRIKE_COMPOUND = 4
    TRANSITION = 5


MACRO_STATE_META: dict[int, dict[str, str]] = {
    int(MacroState.UNVOICED): {
        "key": "unvoiced",
        "label": "Unvoiced",
        "color": "#334155",
        "description": "Silent or unvoiced frame",
    },
    int(MacroState.NYASA): {
        "key": "nyasa",
        "label": "Nyasa (Hold)",
        "color": "#34D399",
        "description": "Steady tonal anchor or sustained karvai hold",
    },
    int(MacroState.OSCILLATION): {
        "key": "oscillation",
        "label": "Oscillation",
        "color": "#F5B041",
        "description": "Periodic pitch oscillations (kampita, andolita, tiripa, plavita, lina)",
    },
    int(MacroState.GLIDE_ACCENT): {
        "key": "glide_accent",
        "label": "Glides & Accents",
        "color": "#F472B6",
        "description": "Continuous glides and transient pitch/stress accents (jaru, dhalu, nokku)",
    },
    int(MacroState.STRIKE_COMPOUND): {
        "key": "strike_compound",
        "label": "Strikes & Compounds",
        "color": "#A78BFA",
        "description": "Paired/pulsed strikes and multi-swara curves (sphurita, ahata, vali)",
    },
    int(MacroState.TRANSITION): {
        "key": "transition",
        "label": "Transition",
        "color": "#94A3B8",
        "description": "Short voiced melodic connector",
    },
}


@dataclass(frozen=True)
class GamakaPrimitive:
    """Single acoustic-primitive entry with decoupled cross-treatise projections."""

    primitive_id: str
    macro_state: MacroState
    unified_name: str
    ratnakara: str | None
    dasavidha: str | None
    ssp: str | None
    observable_tier: str  # "kinematic" | "kinematic_rms" | "compound_flag" | "timbral_deferred"
    observable_in_v02: bool
    acoustic_signature: str


# Consolidated registry of 25 acoustic primitives across the 3 Carnatic treatises.
_PRIMITIVE_LIST: tuple[GamakaPrimitive, ...] = (
    # --- 1. NYASA (1) ---
    GamakaPrimitive(
        primitive_id="nyasa",
        macro_state=MacroState.NYASA,
        unified_name="Nyasa / Hold",
        ratnakara="Sthayi / Hold",
        dasavidha=None,
        ssp="Nyasa / Karvai",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Steady tonal anchor with low |dc/dt| and minimal excursion",
    ),
    # --- 2. OSCILLATION (5) ---
    GamakaPrimitive(
        primitive_id="tiripa",
        macro_state=MacroState.OSCILLATION,
        unified_name="Tiripa",
        ratnakara="Tiripa",
        dasavidha=None,
        ssp=None,
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Ultra-fast narrow micro-flutter (>= 7.0 Hz, <= 120c p2p); strictly distinct from nokku",
    ),
    GamakaPrimitive(
        primitive_id="kampita",
        macro_state=MacroState.OSCILLATION,
        unified_name="Kampita",
        ratnakara="Kampita",
        dasavidha="Kampita",
        ssp="Kampita",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Standard periodic pitch shake (3.0-7.0 Hz) around or between swaras",
    ),
    GamakaPrimitive(
        primitive_id="andolita",
        macro_state=MacroState.OSCILLATION,
        unified_name="Andolita",
        ratnakara="Andolita",
        dasavidha="Andola",
        ssp="Andolita",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Slow wide hammock-like pitch swing (1.2-3.0 Hz)",
    ),
    GamakaPrimitive(
        primitive_id="plavita",
        macro_state=MacroState.OSCILLATION,
        unified_name="Plavita",
        ratnakara="Plavita",
        dasavidha=None,
        ssp=None,
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Long sustained slow wave (duration >= 1.4s, slow cycle < 2.2 Hz)",
    ),
    GamakaPrimitive(
        primitive_id="lina",
        macro_state=MacroState.OSCILLATION,
        unified_name="Lina",
        ratnakara="Lina",
        dasavidha=None,
        ssp=None,
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Damped oscillation whose amplitude decays smoothly into a steady anchor",
    ),
    # --- 3. GLIDES & ACCENTS (8) ---
    GamakaPrimitive(
        primitive_id="etrajaru",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Etrajāru",
        ratnakara="Ullasita",
        dasavidha="Aroha",
        ssp="Etrajāru",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Smooth monotonic ascending glide (+80c to < 350c)",
    ),
    GamakaPrimitive(
        primitive_id="irakkajaru",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Irakkajāru",
        ratnakara="Ullasita",
        dasavidha="Avaroha",
        ssp="Irakkajāru",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Smooth monotonic descending glide (-80c to > -350c)",
    ),
    GamakaPrimitive(
        primitive_id="dhalu",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Dhalu",
        ratnakara=None,
        dasavidha="Dhalu",
        ssp="Dhalu",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Wide multi-swara leap or continuous glide (|delta_c| >= 350c)",
    ),
    GamakaPrimitive(
        primitive_id="nokku",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Nokku",
        ratnakara=None,
        dasavidha=None,
        ssp="Nokku",
        observable_tier="kinematic_rms",
        observable_in_v02=True,
        acoustic_signature="Single sharp upper-stress attack with RMS accent settling onto anchor; distinct from tiripa",
    ),
    GamakaPrimitive(
        primitive_id="orikkai",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Orikkai",
        ratnakara=None,
        dasavidha=None,
        ssp="Orikkai",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Fast brief upward flick or grace-touch to upper neighbor",
    ),
    GamakaPrimitive(
        primitive_id="odukkal",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Odukkal",
        ratnakara=None,
        dasavidha=None,
        ssp="Odukkal",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Subtle downward stress/pull settling from an upper pitch",
    ),
    GamakaPrimitive(
        primitive_id="namita",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Namita",
        ratnakara="Namita",
        dasavidha=None,
        ssp=None,
        observable_tier="kinematic_rms",
        observable_in_v02=True,
        acoustic_signature="Gentle downward pitch bend paired with a falling RMS loudness envelope",
    ),
    GamakaPrimitive(
        primitive_id="ravai_khandippu",
        macro_state=MacroState.GLIDE_ACCENT,
        unified_name="Ravai / Khandippu",
        ratnakara=None,
        dasavidha=None,
        ssp="Ravai / Khandippu",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Crisp rapid ornamental turn or detached sharp pitch jump",
    ),
    # --- 4. STRIKES & COMPOUNDS (6) ---
    GamakaPrimitive(
        primitive_id="sphurita",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Sphurita",
        ratnakara="Sphurita",
        dasavidha="Sphurita",
        ssp="Sphurita",
        observable_tier="kinematic_rms",
        observable_in_v02=True,
        acoustic_signature="Repeated swara with lower-neighbor micro-dip and 2 distinct RMS pulses",
    ),
    GamakaPrimitive(
        primitive_id="tripuccha",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Tripuccha",
        ratnakara=None,
        dasavidha="Tripuccha",
        ssp="Tripuccha",
        observable_tier="kinematic_rms",
        observable_in_v02=True,
        acoustic_signature="Triple-pulsed repeated swara (3 RMS pulses on anchor)",
    ),
    GamakaPrimitive(
        primitive_id="ahata",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Ahata",
        ratnakara="Ahata",
        dasavidha="Ahata",
        ssp="Ahata",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Paired ascending neighbor strike (two-note upward impulse)",
    ),
    GamakaPrimitive(
        primitive_id="pratyahata",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Pratyahata",
        ratnakara="Pratyahata",
        dasavidha="Pratyahata",
        ssp="Pratyahata",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Paired descending neighbor strike (two-note downward impulse)",
    ),
    GamakaPrimitive(
        primitive_id="vali_kurula",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Vali / Kurula",
        ratnakara="Vali / Kurula",
        dasavidha=None,
        ssp="Vali / Kurula",
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Multi-swara curved curl or rapid compound oscillatory loop",
    ),
    GamakaPrimitive(
        primitive_id="murchana",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Murchana",
        ratnakara=None,
        dasavidha="Murchana",
        ssp=None,
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Ordered multi-swara scalar run across consecutive scale steps",
    ),
    # --- 5. TIMBRAL DEFERRED & COMPOSITE FLAGS (4) ---
    GamakaPrimitive(
        primitive_id="humphita",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Humphita",
        ratnakara="Humphita",
        dasavidha=None,
        ssp=None,
        observable_tier="timbral_deferred",
        observable_in_v02=False,
        acoustic_signature="Deep chest-resonated vocal hum accent (requires spectral/timbral classifier)",
    ),
    GamakaPrimitive(
        primitive_id="mudrita",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Mudrita",
        ratnakara="Mudrita",
        dasavidha=None,
        ssp=None,
        observable_tier="timbral_deferred",
        observable_in_v02=False,
        acoustic_signature="Closed-mouth nasalized articulation (requires formant/timbral classifier)",
    ),
    GamakaPrimitive(
        primitive_id="tribhinna",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Tribhinna",
        ratnakara="Tribhinna",
        dasavidha=None,
        ssp=None,
        observable_tier="timbral_deferred",
        observable_in_v02=False,
        acoustic_signature="Rapid simultaneous three-register span (instrumental/timbral deferred)",
    ),
    GamakaPrimitive(
        primitive_id="misrita",
        macro_state=MacroState.STRIKE_COMPOUND,
        unified_name="Misrita",
        ratnakara="Misrita",
        dasavidha=None,
        ssp="Misrita",
        observable_tier="compound_flag",
        observable_in_v02=True,
        acoustic_signature="Compound ornament chaining distinct macro families seamlessly within <= 60 ms",
    ),
    # --- 6. TRANSITION CONNECTOR (1) ---
    GamakaPrimitive(
        primitive_id="transition",
        macro_state=MacroState.TRANSITION,
        unified_name="Transition",
        ratnakara=None,
        dasavidha=None,
        ssp=None,
        observable_tier="kinematic",
        observable_in_v02=True,
        acoustic_signature="Short voiced melodic connector between adjacent gestures",
    ),
)

GAMAKA_REGISTRY: dict[str, GamakaPrimitive] = {p.primitive_id: p for p in _PRIMITIVE_LIST}

VALID_LENSES: tuple[str, ...] = ("unified", "ratnakara", "dasavidha", "ssp")


def get_primitive(primitive_id: str) -> GamakaPrimitive:
    """Return the :class:`GamakaPrimitive` for ``primitive_id``."""
    if primitive_id not in GAMAKA_REGISTRY:
        raise KeyError(f"Unknown gamaka primitive_id: {primitive_id!r}")
    return GAMAKA_REGISTRY[primitive_id]


def project_label(primitive_id: str, lens: str = "unified") -> str | None:
    """Project an acoustic primitive onto a treatise lens.

    Returns ``None`` when ``lens`` is a specific treatise (``ratnakara``,
    ``dasavidha``, ``ssp``) that has no direct equivalent for ``primitive_id``.
    """
    norm_lens = lens.strip().lower()
    if norm_lens not in VALID_LENSES:
        raise ValueError(f"Unsupported treatise lens {lens!r}; choose from {VALID_LENSES}")
    prim = get_primitive(primitive_id)
    if norm_lens == "unified":
        return prim.unified_name
    return getattr(prim, norm_lens)


def project_all_lenses(primitive_id: str) -> dict[str, str | None]:
    """Return ``{unified, ratnakara, dasavidha, ssp}`` label projections for ``primitive_id``."""
    prim = get_primitive(primitive_id)
    return {
        "unified": prim.unified_name,
        "ratnakara": prim.ratnakara,
        "dasavidha": prim.dasavidha,
        "ssp": prim.ssp,
    }


def export_taxonomy() -> dict[str, Any]:
    """Serialize the complete SwaraScope cross-treatise gamaka ontology for API clients."""
    primitives_out: list[dict[str, Any]] = []
    for prim in _PRIMITIVE_LIST:
        row = asdict(prim)
        row["macro_state"] = int(prim.macro_state)
        row["macro_key"] = MACRO_STATE_META[int(prim.macro_state)]["key"]
        row["color"] = MACRO_STATE_META[int(prim.macro_state)]["color"]
        primitives_out.append(row)

    return {
        "version": "0.2.0",
        "lenses": [
            {"id": "unified", "label": "Unified"},
            {"id": "ratnakara", "label": "Sangita Ratnakara"},
            {"id": "dasavidha", "label": "Classical Dasavidha"},
            {"id": "ssp", "label": "SSP (1904)"},
        ],
        "macro_states": [
            {"id": state_id, **meta} for state_id, meta in sorted(MACRO_STATE_META.items())
        ],
        "primitives": primitives_out,
        "count": len(primitives_out),
        "notes": {
            "dhatu_excluded": "Dhatu is a macro melodic phrase-skipping sanchara pattern rather than an intra-note gamaka ornament.",
            "timbral_deferred": "Humphita, Mudrita, and Tribhinna require spectral/timbral vocal-tract features beyond f0+RMS and are deferred past v0.2.",
            "misrita_flag": "Misrita is tagged automatically via is_misrita=true whenever distinct macro families chain seamlessly within <= 60 ms.",
        },
    }

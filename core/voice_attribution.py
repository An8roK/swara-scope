"""Phrase-Level Timbre Re-Attribution Engine for Violin Bleed (SwaraScope v0.5.2).

Pure headless DSP/statistics module (stdlib + numpy + scipy only) that detects
solo Carnatic violin phrases misrouted into the vocal stem by Western vocal
separators and re-attributes them non-destructively at the pitch-contour level:

1. Pitch-jump-aware phrase segmentation (> 450c splits, <= 120 ms gap bridging).
2. Physical STFT timbre & cross-stem harmonic extraction (spectral centroid,
   85% energy rolloff, 2.5-7.5 kHz vs. 0.2-1.5 kHz high-mid ratio, and
   narrowband k*f0 harmonic bleed ratio).
3. Deterministic 2-means bimodal clustering with strict physical separation
   gates, optional confirmed-violin anchor verification, and per-phrase
   non-duet collision guards (never overwrites a distinct simultaneous violin).
4. Clean contour transfer + finite JSON-safe telemetry report.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import stft

LEAD_INSTRUMENT_LABELS: dict[str, str] = {
    "vocal": "Vocal",
    "veena": "Veena",
    "flute": "Flute",
    "violin": "Violin",
    "nadaswaram": "Nadaswaram",
    "chitravina": "Chitravina",
    "mandolin": "Mandolin",
    "other": "Lead",
}

ACCOMPANIMENT_INSTRUMENT_LABELS: dict[str, str] = {
    "violin": "Violin",
    "flute": "Flute",
    "vocal": "Vocal",
    "veena": "Veena",
    "none": "None",
}

VALID_LEAD_INSTRUMENTS: frozenset[str] = frozenset(LEAD_INSTRUMENT_LABELS.keys())
VALID_ACCOMPANIMENT_INSTRUMENTS: frozenset[str] = frozenset(ACCOMPANIMENT_INSTRUMENT_LABELS.keys())

_RE_SOLO = re.compile(r"\bsolo\b", re.IGNORECASE)
_RE_VOCAL = re.compile(r"\bvocal(?:s|ist)?\b", re.IGNORECASE)
_RE_VIOLIN = re.compile(r"\bviolin\b", re.IGNORECASE)
_RE_VIOLIN_SOLO = re.compile(r"\b(?:violin\s+solo|solo\s+violin)\b", re.IGNORECASE)
_RE_CHITRAVINA = re.compile(r"\b(?:chitravina|chitraveena|gottuvadyam)\b", re.IGNORECASE)
_RE_VEENA = re.compile(r"\b(?:veena|vina)\b", re.IGNORECASE)
_RE_FLUTE = re.compile(r"\b(?:flute|venu|bansuri)\b", re.IGNORECASE)
_RE_NADASWARAM = re.compile(r"\b(?:nadaswaram|nagaswaram)\b", re.IGNORECASE)
_RE_MANDOLIN = re.compile(r"\bmandolin\b", re.IGNORECASE)


@dataclass(frozen=True)
class TrackRoles:
    """Instrument identity metadata mapped onto SwaraScope's Lead (slot 1) & Accompaniment (slot 2)."""

    lead_instrument: str
    accompaniment_instrument: str
    lead_label: str
    accompaniment_label: str
    inferred_from: str = "default"  # "title" | "override" | "default"

    def to_dict(self) -> dict[str, str]:
        return {
            "lead_instrument": self.lead_instrument,
            "accompaniment_instrument": self.accompaniment_instrument,
            "lead_label": self.lead_label,
            "accompaniment_label": self.accompaniment_label,
            "inferred_from": self.inferred_from,
        }


def build_track_roles(
    lead_instrument: str,
    accompaniment_instrument: str,
    *,
    inferred_from: str = "default",
) -> TrackRoles:
    """Validate canonical instrument identifiers and build ``TrackRoles``."""
    lead = str(lead_instrument).strip().lower()
    accomp = str(accompaniment_instrument).strip().lower()
    if lead not in VALID_LEAD_INSTRUMENTS:
        raise ValueError(
            f"Unsupported lead_instrument '{lead_instrument}'. Expected one of {sorted(VALID_LEAD_INSTRUMENTS)}."
        )
    if accomp not in VALID_ACCOMPANIMENT_INSTRUMENTS:
        raise ValueError(
            f"Unsupported accompaniment_instrument '{accompaniment_instrument}'. "
            f"Expected one of {sorted(VALID_ACCOMPANIMENT_INSTRUMENTS)}."
        )
    return TrackRoles(
        lead_instrument=lead,
        accompaniment_instrument=accomp,
        lead_label=LEAD_INSTRUMENT_LABELS[lead],
        accompaniment_label=ACCOMPANIMENT_INSTRUMENT_LABELS[accomp],
        inferred_from=inferred_from,
    )


def infer_track_roles_from_title(title: str | None) -> TrackRoles:
    """Infer Lead & Accompaniment instrument roles from a concert title via word-boundary matching."""
    text = str(title or "").strip()
    if not text:
        return build_track_roles("vocal", "violin", inferred_from="default")

    has_vocal = bool(_RE_VOCAL.search(text))
    has_flute = bool(_RE_FLUTE.search(text))
    has_veena = bool(_RE_VEENA.search(text))

    # Explicit jugalbandi / paired vocal + instrument combinations take precedence
    if has_vocal and has_flute:
        return build_track_roles("vocal", "flute", inferred_from="title")
    if has_vocal and has_veena:
        return build_track_roles("vocal", "veena", inferred_from="title")

    has_solo = bool(_RE_SOLO.search(text))
    has_violin = bool(_RE_VIOLIN.search(text))
    default_accomp = "none" if (has_solo and not has_violin) else "violin"

    if _RE_CHITRAVINA.search(text):
        return build_track_roles("chitravina", default_accomp, inferred_from="title")
    if has_veena:
        return build_track_roles("veena", default_accomp, inferred_from="title")
    if has_flute:
        return build_track_roles("flute", default_accomp, inferred_from="title")
    if _RE_NADASWARAM.search(text):
        return build_track_roles("nadaswaram", default_accomp, inferred_from="title")
    if _RE_MANDOLIN.search(text):
        return build_track_roles("mandolin", default_accomp, inferred_from="title")
    if _RE_VIOLIN_SOLO.search(text):
        return build_track_roles("violin", "none", inferred_from="title")

    return build_track_roles("vocal", "violin", inferred_from="default")


def _safe_float(val: float | None, decimals: int | None = None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


@dataclass(frozen=True)
class PhraseTimbreFeature:
    """Aggregated physical timbre & envelope telemetry for one candidate phrase."""

    phrase_idx: int
    i_start: int
    i_end: int
    t_start: float
    t_end: float
    duration_sec: float
    n_voiced: int
    median_cents: float
    spectral_centroid_hz: float
    spectral_rolloff85_hz: float
    high_mid_ratio_db: float
    violin_harm_ratio_db: float | None
    cluster: str
    reattributed: bool
    skip_reason: str | None = None
    rms_decay_slope_db_per_s: float | None = None
    attack_crest_db: float | None = None
    upper_harm_to_f0_db: float | None = None
    source_stem: str = "vocal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase_idx": int(self.phrase_idx),
            "i_start": int(self.i_start),
            "i_end": int(self.i_end),
            "t_start": _safe_float(self.t_start, 3),
            "t_end": _safe_float(self.t_end, 3),
            "duration_sec": _safe_float(self.duration_sec, 3),
            "n_voiced": int(self.n_voiced),
            "median_cents": _safe_float(self.median_cents, 2),
            "spectral_centroid_hz": _safe_float(self.spectral_centroid_hz, 1),
            "spectral_rolloff85_hz": _safe_float(self.spectral_rolloff85_hz, 1),
            "high_mid_ratio_db": _safe_float(self.high_mid_ratio_db, 2),
            "violin_harm_ratio_db": _safe_float(self.violin_harm_ratio_db, 2),
            "rms_decay_slope_db_per_s": _safe_float(self.rms_decay_slope_db_per_s, 2),
            "attack_crest_db": _safe_float(self.attack_crest_db, 2),
            "upper_harm_to_f0_db": _safe_float(self.upper_harm_to_f0_db, 2),
            "source_stem": self.source_stem,
            "cluster": self.cluster,
            "reattributed": bool(self.reattributed),
            "skip_reason": self.skip_reason,
        }


@dataclass(frozen=True)
class ReattributionReport:
    """Clip-level audit trail for voice/instrument phrase routing."""

    applied: bool
    phrases_evaluated: int
    phrases_reattributed: int
    vocal_voiced_pct_before: float
    vocal_voiced_pct_after: float
    violin_voiced_pct_before: float
    violin_voiced_pct_after: float
    cluster_separation_z: float | None
    delta_high_mid_ratio_db: float | None
    delta_rolloff85_hz: float | None
    delta_centroid_hz: float | None
    delta_violin_harm_db: float | None
    anchor_frames: int
    phrases: tuple[PhraseTimbreFeature, ...]
    mode: str = "vocal_violin_bleed"
    delta_decay_slope_db_per_s: float | None = None
    delta_crest_db: float | None = None
    delta_upper_harm_db: float | None = None
    reverse_bleed_frames_suppressed: int = 0
    reverse_bleed_pct_removed: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "applied": bool(self.applied),
            "phrases_evaluated": int(self.phrases_evaluated),
            "phrases_reattributed": int(self.phrases_reattributed),
            "vocal_voiced_pct_before": _safe_float(self.vocal_voiced_pct_before, 2) or 0.0,
            "vocal_voiced_pct_after": _safe_float(self.vocal_voiced_pct_after, 2) or 0.0,
            "violin_voiced_pct_before": _safe_float(self.violin_voiced_pct_before, 2) or 0.0,
            "violin_voiced_pct_after": _safe_float(self.violin_voiced_pct_after, 2) or 0.0,
            "cluster_separation_z": _safe_float(self.cluster_separation_z, 3),
            "delta_high_mid_ratio_db": _safe_float(self.delta_high_mid_ratio_db, 2),
            "delta_rolloff85_hz": _safe_float(self.delta_rolloff85_hz, 1),
            "delta_centroid_hz": _safe_float(self.delta_centroid_hz, 1),
            "delta_violin_harm_db": _safe_float(self.delta_violin_harm_db, 2),
            "delta_decay_slope_db_per_s": _safe_float(self.delta_decay_slope_db_per_s, 2),
            "delta_crest_db": _safe_float(self.delta_crest_db, 2),
            "delta_upper_harm_db": _safe_float(self.delta_upper_harm_db, 2),
            "reverse_bleed_frames_suppressed": int(self.reverse_bleed_frames_suppressed),
            "reverse_bleed_pct_removed": _safe_float(self.reverse_bleed_pct_removed, 2) or 0.0,
            "anchor_frames": int(self.anchor_frames),
            "phrases": [p.to_dict() for p in self.phrases],
        }


@dataclass(frozen=True)
class VoiceAttributionResult:
    """Re-attributed pitch contours plus full diagnostic report."""

    vocal_cents: np.ndarray
    violin_cents: np.ndarray
    report: ReattributionReport

    def to_dict(self) -> dict[str, Any]:
        return self.report.to_dict()


def _to_mono(audio: np.ndarray | None) -> np.ndarray | None:
    if audio is None:
        return None
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.ndim > 1:
        # Handle either (samples, channels) or (channels, samples)
        if arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    return arr.reshape(-1)


def _segment_pitch_jump_phrases(
    cents: np.ndarray,
    *,
    hop_ms: float,
    max_bridge_ms: float = 120.0,
    max_jump_cents: float = 450.0,
) -> list[tuple[int, int]]:
    """Segment voiced frames into phrases, bridging <= 120 ms gaps unless pitch jumps > 450c."""
    voiced_idxs = np.flatnonzero(np.isfinite(cents))
    if voiced_idxs.size == 0:
        return []

    max_bridge_frames = max(0, int(round(max_bridge_ms / hop_ms)))
    phrases: list[tuple[int, int]] = []

    p_start = int(voiced_idxs[0])
    prev_i = p_start
    prev_c = float(cents[p_start])

    for idx_val in voiced_idxs[1:]:
        cur_i = int(idx_val)
        cur_c = float(cents[cur_i])
        gap_frames = cur_i - prev_i - 1
        jump_c = abs(cur_c - prev_c)

        if gap_frames <= max_bridge_frames and jump_c <= max_jump_cents:
            prev_i = cur_i
            prev_c = cur_c
        else:
            phrases.append((p_start, prev_i + 1))
            p_start = cur_i
            prev_i = cur_i
            prev_c = cur_c

    phrases.append((p_start, prev_i + 1))
    return phrases


def _compute_stft_mag(
    mono: np.ndarray,
    *,
    sr: int,
    hop_ms: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute magnitude STFT aligned with ``hop_ms`` returning ``(freqs, mag, hop_samples)``."""
    hop_samples = max(1, int(round(float(sr) * hop_ms / 1000.0)))
    target_nperseg = 2048 if sr >= 32000 else (1024 if sr >= 14000 else 512)
    nperseg = max(hop_samples * 2, min(target_nperseg, max(256, int(2 ** math.floor(math.log2(max(256, mono.size)))))))
    nperseg = max(nperseg, hop_samples + 1)
    noverlap = max(0, nperseg - hop_samples)

    freqs, _, zxx = stft(
        mono,
        fs=float(sr),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    return np.asarray(freqs, dtype=np.float64), np.abs(zxx).astype(np.float64), hop_samples


def _frame_timbre_metrics(
    freqs: np.ndarray,
    mag: np.ndarray,
    frame_idxs: np.ndarray,
    *,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame (centroid_hz, rolloff85_hz, high_mid_ratio_db) on STFT magnitude."""
    eps = 1e-12
    n_t = mag.shape[1]
    cols = np.clip(frame_idxs, 0, max(0, n_t - 1))

    f_hi = min(8000.0, 0.45 * float(sr))
    f_hm_hi = min(7500.0, 0.45 * float(sr))
    full_mask = (freqs >= 200.0) & (freqs <= f_hi)
    low_mask = (freqs >= 200.0) & (freqs <= 1500.0)
    high_mask = (freqs >= 2500.0) & (freqs <= f_hm_hi)

    f_full = freqs[full_mask]
    m_full = mag[full_mask][:, cols]  # (F_full, K)
    p_full = m_full * m_full

    # Spectral centroid (magnitude-weighted mean frequency)
    mag_sum = np.sum(m_full, axis=0)
    centroid = np.where(
        mag_sum > eps,
        np.sum(f_full[:, None] * m_full, axis=0) / np.maximum(mag_sum, eps),
        0.0,
    )

    # Spectral rolloff 85% (frequency below which 85% of band energy sits)
    cum_pwr = np.cumsum(p_full, axis=0)
    tot_pwr = cum_pwr[-1] if cum_pwr.shape[0] > 0 else np.zeros(cols.size, dtype=np.float64)
    thresh = 0.85 * tot_pwr
    rolloff = np.zeros(cols.size, dtype=np.float64)
    if f_full.size > 0:
        # First bin index where cumulative energy >= 85% of total energy
        exceeded = cum_pwr >= thresh[None, :]
        first_bin = np.argmax(exceeded, axis=0)
        rolloff = np.where(tot_pwr > eps, f_full[first_bin], 0.0)

    # High-mid vs. low-mid energy ratio in dB
    p_low = np.sum(mag[low_mask][:, cols] ** 2, axis=0) if np.any(low_mask) else np.zeros(cols.size)
    p_high = np.sum(mag[high_mask][:, cols] ** 2, axis=0) if np.any(high_mask) else np.zeros(cols.size)
    hm_ratio_db = 10.0 * np.log10((p_high + eps) / (p_low + eps))

    return centroid, rolloff, hm_ratio_db


def _frame_harmonic_bleed_ratio_db(
    freqs: np.ndarray,
    mag_voc: np.ndarray,
    mag_vln: np.ndarray,
    frame_idxs: np.ndarray,
    cents_vals: np.ndarray,
    *,
    tonic_hz: float,
) -> np.ndarray:
    """Compute narrowband k*f0 (k=1..5, +/-1 bin) harmonic energy ratio: violin vs. vocal (dB)."""
    eps = 1e-12
    n_f = freqs.size
    df = float(freqs[1] - freqs[0]) if n_f >= 2 else 1.0
    t_voc_max = mag_voc.shape[1] - 1
    t_vln_max = mag_vln.shape[1] - 1

    f0_vals = tonic_hz * np.power(2.0, cents_vals / 1200.0)
    out = np.empty(frame_idxs.size, dtype=np.float64)

    for idx in range(frame_idxs.size):
        col_voc = int(min(max(0, frame_idxs[idx]), t_voc_max))
        col_vln = int(min(max(0, frame_idxs[idx]), t_vln_max))
        f0 = float(f0_vals[idx])
        e_voc = 0.0
        e_vln = 0.0
        for k in range(1, 6):
            center_bin = int(round((k * f0) / df))
            lo_b = max(0, center_bin - 1)
            hi_b = min(n_f, center_bin + 2)
            if lo_b >= hi_b:
                continue
            v_slice = mag_voc[lo_b:hi_b, col_voc]
            a_slice = mag_vln[lo_b:hi_b, col_vln]
            e_voc += float(np.dot(v_slice, v_slice))
            e_vln += float(np.dot(a_slice, a_slice))
        out[idx] = 10.0 * math.log10((e_vln + eps) / (e_voc + eps))
    return out


def _deterministic_2means(
    z_mat: np.ndarray,
    hm_vals: np.ndarray,
    ro_vals: np.ndarray,
    *,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 2-means seeded at lowest/highest high-mid ratio; cluster 1 is brighter."""
    seed_dark = int(np.argmin(hm_vals))
    seed_bright = int(np.argmax(hm_vals))
    if seed_dark == seed_bright:
        return np.zeros(z_mat.shape[0], dtype=np.int8), z_mat[0].copy(), z_mat[0].copy()

    c0 = z_mat[seed_dark].copy()
    c1 = z_mat[seed_bright].copy()
    labels = np.zeros(z_mat.shape[0], dtype=np.int8)

    for _ in range(max_iter):
        d0 = np.sum((z_mat - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((z_mat - c1[None, :]) ** 2, axis=1)
        next_labels = (d1 < d0).astype(np.int8)
        if np.array_equal(next_labels, labels) and _ > 0:
            break
        labels = next_labels
        if not np.any(labels == 0) or not np.any(labels == 1):
            break
        c0 = np.mean(z_mat[labels == 0], axis=0)
        c1 = np.mean(z_mat[labels == 1], axis=0)

    # Guarantee label 0 = darker (vocal), label 1 = brighter (violin candidate)
    if np.any(labels == 0) and np.any(labels == 1):
        hm0 = float(np.median(hm_vals[labels == 0]))
        hm1 = float(np.median(hm_vals[labels == 1]))
        ro0 = float(np.median(ro_vals[labels == 0]))
        ro1 = float(np.median(ro_vals[labels == 1]))
        if (hm0 > hm1) or (abs(hm0 - hm1) < 1e-6 and ro0 > ro1):
            labels = (1 - labels).astype(np.int8)
            c0, c1 = c1, c0

    return labels, c0, c1


def _passes_non_duet_guard(
    voc_slice: np.ndarray,
    vln_slice: np.ndarray,
    *,
    min_unvoiced_frac: float = 0.75,
    max_dup_median_cents: float = 40.0,
) -> bool:
    """Allow transfer only when violin stem is >= 75% unvoiced or matches vocal within 40c."""
    if vln_slice.size == 0:
        return False
    vln_ok = np.isfinite(vln_slice)
    unvoiced_frac = float(np.mean(~vln_ok))
    if unvoiced_frac >= min_unvoiced_frac:
        return True

    co_ok = vln_ok & np.isfinite(voc_slice)
    if not np.any(co_ok):
        return True
    med_diff = float(np.median(np.abs(vln_slice[co_ok] - voc_slice[co_ok])))
    return med_diff <= max_dup_median_cents


def reattribute_violin_bleed(
    vocal_cents: np.ndarray,
    violin_cents: np.ndarray,
    vocal_audio: np.ndarray | None,
    violin_audio: np.ndarray | None,
    sr: int,
    tonic_hz: float,
    *,
    hop_ms: float = 10.0,
    min_phrase_ms: float = 150.0,
    max_bridge_ms: float = 120.0,
    max_jump_cents: float = 450.0,
    min_candidate_phrases: int = 4,
    min_cluster_sep_z: float = 1.3,
    min_delta_hm_db: float = 4.0,
    min_delta_rolloff_hz: float = 750.0,
    min_delta_vharm_db: float = 5.0,
    min_anchor_frames: int = 15,
) -> VoiceAttributionResult:
    """Detect and re-attribute solo violin phrases misrouted into the vocal stem."""
    voc_in = np.asarray(vocal_cents, dtype=np.float64).reshape(-1)
    vln_in = np.asarray(violin_cents, dtype=np.float64).reshape(-1)
    n = int(min(voc_in.size, vln_in.size))
    voc_out = voc_in[:n].copy()
    vln_out = vln_in[:n].copy()

    voc_pct_before = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_before = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    def _unchanged(
        phrases: list[PhraseTimbreFeature] | None = None,
        *,
        phrases_eval: int = 0,
        sep_z: float | None = None,
        d_hm: float | None = None,
        d_ro: float | None = None,
        d_ce: float | None = None,
        d_vh: float | None = None,
        anchor_n: int = 0,
    ) -> VoiceAttributionResult:
        rep = ReattributionReport(
            applied=False,
            phrases_evaluated=phrases_eval,
            phrases_reattributed=0,
            vocal_voiced_pct_before=voc_pct_before,
            vocal_voiced_pct_after=voc_pct_before,
            violin_voiced_pct_before=vln_pct_before,
            violin_voiced_pct_after=vln_pct_before,
            cluster_separation_z=sep_z,
            delta_high_mid_ratio_db=d_hm,
            delta_rolloff85_hz=d_ro,
            delta_centroid_hz=d_ce,
            delta_violin_harm_db=d_vh,
            anchor_frames=anchor_n,
            phrases=tuple(phrases or ()),
        )
        return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=rep)

    voc_mono = _to_mono(vocal_audio)
    vln_mono = _to_mono(violin_audio)
    if n == 0 or voc_mono is None or sr <= 0 or tonic_hz <= 0.0:
        return _unchanged()

    # Stage 1: Pitch-jump-aware phrase segmentation
    raw_phrases = _segment_pitch_jump_phrases(
        voc_out,
        hop_ms=hop_ms,
        max_bridge_ms=max_bridge_ms,
        max_jump_cents=max_jump_cents,
    )
    if not raw_phrases:
        return _unchanged()

    hop_s = hop_ms / 1000.0
    min_phrase_frames = max(2, int(round(min_phrase_ms / hop_ms)))

    candidate_spans: list[tuple[int, int]] = []
    short_blips: list[tuple[int, int]] = []
    for p_s, p_e in raw_phrases:
        n_v = int(np.count_nonzero(np.isfinite(voc_out[p_s:p_e])))
        if (p_e - p_s) >= min_phrase_frames and n_v >= 5:
            candidate_spans.append((p_s, p_e))
        else:
            short_blips.append((p_s, p_e))

    if len(candidate_spans) < min_candidate_phrases:
        return _unchanged(phrases_eval=len(candidate_spans))

    # Stage 2: STFT physical timbre & cross-stem harmonic bleed features
    freqs, mag_voc, _ = _compute_stft_mag(voc_mono, sr=sr, hop_ms=hop_ms)
    has_vln_audio = vln_mono is not None and float(np.max(np.abs(vln_mono))) > 1e-7
    mag_vln = _compute_stft_mag(vln_mono, sr=sr, hop_ms=hop_ms)[1] if has_vln_audio else None

    raw_feats: list[dict[str, Any]] = []
    for idx, (p_s, p_e) in enumerate(candidate_spans):
        seg = voc_out[p_s:p_e]
        rel_v = np.flatnonzero(np.isfinite(seg))
        abs_v = rel_v + p_s
        c_vals = seg[rel_v]

        cent_f, roll_f, hm_f = _frame_timbre_metrics(freqs, mag_voc, abs_v, sr=sr)
        vh_med: float | None = None
        if mag_vln is not None:
            vh_f = _frame_harmonic_bleed_ratio_db(
                freqs,
                mag_voc,
                mag_vln,
                abs_v,
                c_vals,
                tonic_hz=tonic_hz,
            )
            vh_med = float(np.median(vh_f))

        raw_feats.append(
            {
                "phrase_idx": idx,
                "i_start": p_s,
                "i_end": p_e,
                "t_start": p_s * hop_s,
                "t_end": p_e * hop_s,
                "duration_sec": (p_e - p_s) * hop_s,
                "n_voiced": int(abs_v.size),
                "median_cents": float(np.median(c_vals)),
                "centroid": float(np.median(cent_f)),
                "rolloff": float(np.median(roll_f)),
                "hm": float(np.median(hm_f)),
                "vharm": vh_med,
            }
        )

    # Optional confirmed-violin anchor timbre from existing violin_cents (>= 15 voiced frames)
    anchor_idxs = np.flatnonzero(np.isfinite(vln_out))
    anchor_n = int(anchor_idxs.size)
    anchor_vec_3d: np.ndarray | None = None
    if anchor_n >= min_anchor_frames:
        anchor_mag = mag_vln if mag_vln is not None else mag_voc
        a_cent, a_roll, a_hm = _frame_timbre_metrics(freqs, anchor_mag, anchor_idxs, sr=sr)
        anchor_vec_3d = np.array(
            [float(np.median(a_hm)), float(np.median(a_roll)), float(np.median(a_cent))],
            dtype=np.float64,
        )

    # Stage 3: Standardized deterministic 2-means clustering + strict separation gate
    hm_arr = np.asarray([f["hm"] for f in raw_feats], dtype=np.float64)
    ro_arr = np.asarray([f["rolloff"] for f in raw_feats], dtype=np.float64)
    ce_arr = np.asarray([f["centroid"] for f in raw_feats], dtype=np.float64)

    cols = [hm_arr, ro_arr, ce_arr]
    use_vharm = False
    vh_arr: np.ndarray | None = None
    if all(f["vharm"] is not None for f in raw_feats):
        vh_cand = np.asarray([float(f["vharm"]) for f in raw_feats], dtype=np.float64)
        if float(np.std(vh_cand)) > 0.5:
            cols.append(vh_cand)
            use_vharm = True
            vh_arr = vh_cand

    x_mat = np.column_stack(cols)
    col_mean = np.mean(x_mat, axis=0)
    col_std = np.std(x_mat, axis=0)
    if not np.any(col_std > 1e-6):
        return _unchanged(phrases_eval=len(raw_feats), anchor_n=anchor_n)

    safe_std = np.where(col_std > 1e-6, col_std, 1.0)
    z_mat = (x_mat - col_mean[None, :]) / safe_std[None, :]

    labels, c0, c1 = _deterministic_2means(z_mat, hm_arr, ro_arr)
    if not np.any(labels == 0) or not np.any(labels == 1):
        return _unchanged(phrases_eval=len(raw_feats), anchor_n=anchor_n)

    sep_z = float(np.linalg.norm(c1 - c0))
    cand_hm_med = float(np.median(hm_arr[labels == 1]))
    cand_ro_med = float(np.median(ro_arr[labels == 1]))
    d_hm = cand_hm_med - float(np.median(hm_arr[labels == 0]))
    d_ro = cand_ro_med - float(np.median(ro_arr[labels == 0]))
    d_ce = float(np.median(ce_arr[labels == 1]) - np.median(ce_arr[labels == 0]))
    d_vh = (
        float(np.median(vh_arr[labels == 1]) - np.median(vh_arr[labels == 0]))
        if (use_vharm and vh_arr is not None)
        else None
    )

    # Guard against STFT sidelobe noise-floor ratios (-100 dB) and dark/warm vocal formants:
    # a genuine bowed-violin cluster must carry spectral rolloff >= 1100 Hz (preventing
    # high-kattai female vocals with ~600-800 Hz rolloff from falsely triggering).
    cand_is_bright_enough = cand_ro_med >= 1100.0
    hm_gap_ok = (d_hm >= min_delta_hm_db) and (cand_hm_med > -45.0) and (d_ro > 0.0) and cand_is_bright_enough
    ro_gap_ok = (d_ro >= min_delta_rolloff_hz) and cand_is_bright_enough
    vh_gap_ok = (d_vh is not None) and (d_vh >= min_delta_vharm_db) and cand_is_bright_enough
    physical_gap_ok = hm_gap_ok or ro_gap_ok or vh_gap_ok
    anchor_ok = True
    if anchor_vec_3d is not None:
        z_anchor_3d = (anchor_vec_3d - col_mean[:3]) / safe_std[:3]
        dist_cand = float(np.linalg.norm(c1[:3] - z_anchor_3d))
        dist_voc = float(np.linalg.norm(c0[:3] - z_anchor_3d))
        anchor_ok = dist_cand < dist_voc

    # Cross-stem consistency guard: if real violin audio is present and the brighter
    # cluster is actually *much more* vocal-isolated than the darker cluster (e.g., loud
    # open-vowel singer's formant with d_vh < -2.5 dB), do not misclassify it as violin bleed.
    vharm_consistent = (d_vh is None) or (d_vh >= -2.5)

    gate_passed = (sep_z >= min_cluster_sep_z) and physical_gap_ok and anchor_ok and vharm_consistent

    # Stage 4: Contour transfer with per-phrase non-duet collision guard
    phrase_reports: list[PhraseTimbreFeature] = []
    reattributed_spans: list[tuple[int, int]] = []

    for idx, feat in enumerate(raw_feats):
        is_cand = int(labels[idx]) == 1
        cluster_name = "violin_candidate" if is_cand else "vocal"
        moved = False
        skip_reason: str | None = None

        if is_cand:
            if not gate_passed:
                skip_reason = "gate_not_met"
            else:
                p_s, p_e = int(feat["i_start"]), int(feat["i_end"])
                voc_sl = voc_out[p_s:p_e]
                vln_sl = vln_out[p_s:p_e]
                if _passes_non_duet_guard(voc_sl, vln_sl):
                    # Copy vocal_cents into violin_cents where violin was unvoiced or bleed duplicate
                    vln_empty = ~np.isfinite(vln_sl)
                    dup_mask = np.isfinite(vln_sl) & np.isfinite(voc_sl) & (np.abs(vln_sl - voc_sl) <= 40.0)
                    vln_out[p_s:p_e] = np.where(vln_empty | dup_mask, voc_sl, vln_sl)
                    voc_out[p_s:p_e] = np.nan
                    moved = True
                    reattributed_spans.append((p_s, p_e))
                else:
                    skip_reason = "duet_collision"

        phrase_reports.append(
            PhraseTimbreFeature(
                phrase_idx=int(feat["phrase_idx"]),
                i_start=int(feat["i_start"]),
                i_end=int(feat["i_end"]),
                t_start=round(float(feat["t_start"]), 3),
                t_end=round(float(feat["t_end"]), 3),
                duration_sec=round(float(feat["duration_sec"]), 3),
                n_voiced=int(feat["n_voiced"]),
                median_cents=round(float(feat["median_cents"]), 2),
                spectral_centroid_hz=round(float(feat["centroid"]), 1),
                spectral_rolloff85_hz=round(float(feat["rolloff"]), 1),
                high_mid_ratio_db=round(float(feat["hm"]), 2),
                violin_harm_ratio_db=None if feat["vharm"] is None else round(float(feat["vharm"]), 2),
                cluster=cluster_name,
                reattributed=moved,
                skip_reason=skip_reason,
            )
        )

    # Also move ultra-short blips (< 150 ms) directly enclosed within 120 ms on BOTH sides by reattributed phrases
    if reattributed_spans and short_blips:
        max_enc_frames = max(1, int(round(max_bridge_ms / hop_ms)))
        reattributed_spans.sort()
        for b_s, b_e in short_blips:
            has_left = any(0 <= (b_s - r_e) <= max_enc_frames for _, r_e in reattributed_spans)
            has_right = any(0 <= (r_s - b_e) <= max_enc_frames for r_s, _ in reattributed_spans)
            if has_left and has_right:
                voc_sl = voc_out[b_s:b_e]
                vln_sl = vln_out[b_s:b_e]
                if _passes_non_duet_guard(voc_sl, vln_sl):
                    vln_empty = ~np.isfinite(vln_sl)
                    dup_mask = np.isfinite(vln_sl) & np.isfinite(voc_sl) & (np.abs(vln_sl - voc_sl) <= 40.0)
                    vln_out[b_s:b_e] = np.where(vln_empty | dup_mask, voc_sl, vln_sl)
                    voc_out[b_s:b_e] = np.nan

    voc_pct_after = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_after = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    report = ReattributionReport(
        applied=len(reattributed_spans) > 0,
        phrases_evaluated=len(phrase_reports),
        phrases_reattributed=len(reattributed_spans),
        vocal_voiced_pct_before=voc_pct_before,
        vocal_voiced_pct_after=voc_pct_after,
        violin_voiced_pct_before=vln_pct_before,
        violin_voiced_pct_after=vln_pct_after,
        cluster_separation_z=round(sep_z, 3),
        delta_high_mid_ratio_db=round(d_hm, 2),
        delta_rolloff85_hz=round(d_ro, 1),
        delta_centroid_hz=round(d_ce, 1),
        delta_violin_harm_db=None if d_vh is None else round(d_vh, 2),
        anchor_frames=anchor_n,
        phrases=tuple(phrase_reports),
    )

    return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=report)


def _frame_rms_db(
    mono: np.ndarray,
    n_frames: int,
    *,
    sr: int,
    hop_ms: float,
    win_ms: float = 20.0,
) -> np.ndarray:
    """Compute per-frame RMS amplitude in dB aligned to ``hop_ms``."""
    if mono.size == 0 or n_frames <= 0:
        return np.full(max(0, n_frames), -100.0, dtype=np.float64)
    hop_samples = max(1, int(round(float(sr) * hop_ms / 1000.0)))
    win_samples = max(hop_samples, int(round(float(sr) * win_ms / 1000.0)))
    sq = mono * mono
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    centers = np.arange(n_frames, dtype=np.int64) * hop_samples
    starts = np.clip(centers - win_samples // 2, 0, mono.size)
    ends = np.clip(starts + win_samples, starts + 1, mono.size)
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / np.maximum(1, ends - starts)))
    return 20.0 * np.log10(np.maximum(rms, 1e-6))


def _split_phrases_on_pluck_onsets(
    spans: list[tuple[int, int]],
    rms_db: np.ndarray,
    *,
    hop_ms: float,
    min_phrase_ms: float = 150.0,
    onset_jump_db: float = 8.0,
    onset_lookback_ms: float = 40.0,
) -> list[tuple[int, int]]:
    """Split continuous spans at strong pluck onsets (>= +8 dB jump over 40 ms after a decaying tail)."""
    lb = max(1, int(round(onset_lookback_ms / hop_ms)))
    min_len = max(2, int(round(min_phrase_ms / hop_ms)))
    tail_lb = max(lb + 2, int(round(140.0 / hop_ms)))
    out: list[tuple[int, int]] = []

    for s_idx, e_idx in spans:
        if e_idx - s_idx < 2 * min_len:
            out.append((s_idx, e_idx))
            continue

        cur_start = s_idx
        i = s_idx + max(min_len, lb + 1)
        while i <= e_idx - min_len:
            prev_min = float(np.min(rms_db[max(cur_start, i - lb) : i]))
            jump = float(rms_db[i] - prev_min)
            if jump >= onset_jump_db:
                # Confirm preceding region had a decaying tail (prior peak >= prev_min + 2 dB)
                tail_start = max(cur_start, i - tail_lb)
                prior_peak = float(np.max(rms_db[tail_start : max(tail_start + 1, i - lb + 1)]))
                if (prior_peak - prev_min) >= 2.0 and (i - cur_start) >= min_len:
                    out.append((cur_start, i))
                    cur_start = i
                    i += min_len
                    continue
            i += 1
        out.append((cur_start, e_idx))
    return out


def _phrase_envelope_metrics(
    rms_db_slice: np.ndarray,
    *,
    hop_ms: float,
) -> tuple[float, float]:
    """Return ``(rms_decay_slope_db_per_s, attack_crest_db)`` for one phrase RMS(dB) slice."""
    if rms_db_slice.size < 4:
        return 0.0, 0.0
    crest_db = float(np.percentile(rms_db_slice, 95.0) - np.median(rms_db_slice))

    # Locate attack peak within the first 40% of the phrase, then measure post-attack body slope
    n = rms_db_slice.size
    head_end = max(2, min(n - 2, int(round(0.40 * n))))
    peak_i = int(np.argmax(rms_db_slice[:head_end]))
    peak_db = float(rms_db_slice[peak_i])

    body = rms_db_slice[peak_i:]
    # Trim terminal 2-frame release drop into silence so bowed sustain isn't skewed by phrase endings
    if body.size >= 8:
        trim_end = max(1, int(round(0.12 * body.size)))
        body = body[:-trim_end]
    if body.size < 4:
        body = rms_db_slice
    active = body >= (peak_db - 28.0)
    t_body = np.arange(body.size, dtype=np.float64) * (hop_ms / 1000.0)
    if int(np.sum(active)) >= 4:
        t_fit = t_body[active]
        y_fit = body[active]
    else:
        t_fit = t_body
        y_fit = body

    t_centered = t_fit - float(np.mean(t_fit))
    denom = float(np.dot(t_centered, t_centered))
    if denom <= 1e-9:
        return 0.0, crest_db
    slope = float(np.dot(t_centered, y_fit - float(np.mean(y_fit))) / denom)
    slope = max(-80.0, min(80.0, slope))
    return slope, crest_db


def _frame_upper_harm_to_f0_db(
    freqs: np.ndarray,
    mag: np.ndarray,
    frame_idxs: np.ndarray,
    cents_vals: np.ndarray,
    *,
    tonic_hz: float,
) -> np.ndarray:
    """Compute narrowband upper harmonics (k=2..6) minus fundamental (1*f0) energy in dB."""
    eps = 1e-12
    n_f = freqs.size
    df = float(freqs[1] - freqs[0]) if n_f >= 2 else 1.0
    t_max = mag.shape[1] - 1

    f0_vals = tonic_hz * np.power(2.0, cents_vals / 1200.0)
    out = np.empty(frame_idxs.size, dtype=np.float64)

    for idx in range(frame_idxs.size):
        col = int(min(max(0, frame_idxs[idx]), t_max))
        f0 = float(f0_vals[idx])
        c1 = int(round(f0 / df))
        lo1 = max(0, c1 - 1)
        hi1 = min(n_f, c1 + 2)
        s1 = mag[lo1:hi1, col] if lo1 < hi1 else np.zeros(1)
        e_f0 = float(np.dot(s1, s1))

        e_upper = 0.0
        for k in range(2, 7):
            ck = int(round((k * f0) / df))
            lok = max(0, ck - 1)
            hik = min(n_f, ck + 2)
            if lok >= hik:
                continue
            sk = mag[lok:hik, col]
            e_upper += float(np.dot(sk, sk))

        out[idx] = 10.0 * math.log10((e_upper + eps) / (e_f0 + eps))
    return out


def _deterministic_2means_seeded(
    z_mat: np.ndarray,
    axis_score: np.ndarray,
    *,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 2-means seeded at min/max of ``axis_score``; label 1 has higher ``axis_score``."""
    seed_lo = int(np.argmin(axis_score))
    seed_hi = int(np.argmax(axis_score))
    if seed_lo == seed_hi:
        return np.zeros(z_mat.shape[0], dtype=np.int8), z_mat[0].copy(), z_mat[0].copy()

    c0 = z_mat[seed_lo].copy()
    c1 = z_mat[seed_hi].copy()
    labels = np.zeros(z_mat.shape[0], dtype=np.int8)

    for it in range(max_iter):
        d0 = np.sum((z_mat - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((z_mat - c1[None, :]) ** 2, axis=1)
        next_labels = (d1 < d0).astype(np.int8)
        if np.array_equal(next_labels, labels) and it > 0:
            break
        labels = next_labels
        if not np.any(labels == 0) or not np.any(labels == 1):
            break
        c0 = np.mean(z_mat[labels == 0], axis=0)
        c1 = np.mean(z_mat[labels == 1], axis=0)

    if np.any(labels == 0) and np.any(labels == 1):
        if float(np.median(axis_score[labels == 0])) > float(np.median(axis_score[labels == 1])):
            labels = (1 - labels).astype(np.int8)
            c0, c1 = c1, c0

    return labels, c0, c1


def _route_solo_lead_promote(
    voc_out: np.ndarray,
    vln_out: np.ndarray,
    *,
    hop_ms: float,
) -> VoiceAttributionResult:
    """Promote instrumental melody from slot 2 into Lead (slot 1) when accompaniment is 'none'."""
    n = voc_out.size
    voc_pct_before = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_before = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    lead_frac = float(np.mean(np.isfinite(voc_out))) if n > 0 else 0.0
    acc_frac = float(np.mean(np.isfinite(vln_out))) if n > 0 else 0.0

    applied = False
    n_phrases = 0
    if n > 0 and lead_frac < 0.10 and acc_frac > 0.05:
        spans = _segment_pitch_jump_phrases(vln_out, hop_ms=hop_ms)
        n_phrases = len(spans)
        move_mask = np.isfinite(vln_out) & ~np.isfinite(voc_out)
        voc_out[move_mask] = vln_out[move_mask]
        vln_out[:] = np.nan
        applied = bool(np.any(move_mask))

    voc_pct_after = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_after = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    report = ReattributionReport(
        mode="solo_lead_promote",
        applied=applied,
        phrases_evaluated=n_phrases,
        phrases_reattributed=n_phrases if applied else 0,
        vocal_voiced_pct_before=voc_pct_before,
        vocal_voiced_pct_after=voc_pct_after,
        violin_voiced_pct_before=vln_pct_before,
        violin_voiced_pct_after=vln_pct_after,
        cluster_separation_z=None,
        delta_high_mid_ratio_db=None,
        delta_rolloff85_hz=None,
        delta_centroid_hz=None,
        delta_violin_harm_db=None,
        anchor_frames=0,
        phrases=(),
    )
    return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=report)


def _route_veena_violin_duet(
    voc_out: np.ndarray,
    vln_out: np.ndarray,
    violin_audio: np.ndarray | None,
    *,
    sr: int,
    hop_ms: float,
    min_phrase_ms: float = 150.0,
    min_candidate_phrases: int = 4,
) -> VoiceAttributionResult:
    """Split plucked Veena vs. bowed Violin phrases out of the shared instrumental stem."""
    n = voc_out.size
    voc_pct_before = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_before = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    def _unchanged(
        phrases: list[PhraseTimbreFeature] | None = None,
        *,
        phrases_eval: int = 0,
        sep_z: float | None = None,
        d_decay: float | None = None,
        d_crest: float | None = None,
        d_ro: float | None = None,
        d_hm: float | None = None,
        d_ce: float | None = None,
    ) -> VoiceAttributionResult:
        rep = ReattributionReport(
            mode="veena_violin_duet",
            applied=False,
            phrases_evaluated=phrases_eval,
            phrases_reattributed=0,
            vocal_voiced_pct_before=voc_pct_before,
            vocal_voiced_pct_after=voc_pct_before,
            violin_voiced_pct_before=vln_pct_before,
            violin_voiced_pct_after=vln_pct_before,
            cluster_separation_z=sep_z,
            delta_high_mid_ratio_db=d_hm,
            delta_rolloff85_hz=d_ro,
            delta_centroid_hz=d_ce,
            delta_violin_harm_db=None,
            delta_decay_slope_db_per_s=d_decay,
            delta_crest_db=d_crest,
            anchor_frames=0,
            phrases=tuple(phrases or ()),
        )
        return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=rep)

    vln_mono = _to_mono(violin_audio)
    if n == 0 or vln_mono is None or sr <= 0:
        return _unchanged()

    rms_db = _frame_rms_db(vln_mono, n, sr=sr, hop_ms=hop_ms)
    base_spans = _segment_pitch_jump_phrases(vln_out, hop_ms=hop_ms)
    spans = _split_phrases_on_pluck_onsets(base_spans, rms_db, hop_ms=hop_ms, min_phrase_ms=min_phrase_ms)
    if not spans:
        return _unchanged()

    freqs, mag_vln, _ = _compute_stft_mag(vln_mono, sr=sr, hop_ms=hop_ms)
    min_frames = max(3, int(round(min_phrase_ms / hop_ms)))

    raw_feats: list[dict[str, Any]] = []
    for p_s, p_e in spans:
        sl = vln_out[p_s:p_e]
        voiced_rel = np.flatnonzero(np.isfinite(sl))
        dur_frames = p_e - p_s
        if dur_frames < min_frames or voiced_rel.size < max(3, int(round(0.5 * min_frames))):
            continue
        f_idxs = voiced_rel + p_s
        ce, ro, hm = _frame_timbre_metrics(freqs, mag_vln, f_idxs, sr=sr)
        decay_slope, crest_db = _phrase_envelope_metrics(rms_db[p_s:p_e], hop_ms=hop_ms)
        raw_feats.append(
            {
                "phrase_idx": len(raw_feats),
                "i_start": p_s,
                "i_end": p_e,
                "t_start": p_s * hop_ms / 1000.0,
                "t_end": p_e * hop_ms / 1000.0,
                "duration_sec": dur_frames * hop_ms / 1000.0,
                "n_voiced": int(voiced_rel.size),
                "median_cents": float(np.median(sl[voiced_rel])),
                "centroid": float(np.median(ce)),
                "rolloff": float(np.median(ro)),
                "hm": float(np.median(hm)),
                "decay_slope": float(decay_slope),
                "crest": float(crest_db),
            }
        )

    if len(raw_feats) < min_candidate_phrases:
        return _unchanged(phrases_eval=len(raw_feats))

    decay_arr = np.asarray([f["decay_slope"] for f in raw_feats], dtype=np.float64)
    crest_arr = np.asarray([f["crest"] for f in raw_feats], dtype=np.float64)
    hm_arr = np.asarray([f["hm"] for f in raw_feats], dtype=np.float64)
    ro_arr = np.asarray([f["rolloff"] for f in raw_feats], dtype=np.float64)
    ce_arr = np.asarray([f["centroid"] for f in raw_feats], dtype=np.float64)

    x_mat = np.column_stack([decay_arr, crest_arr, hm_arr, ro_arr])
    col_mean = np.mean(x_mat, axis=0)
    col_std = np.std(x_mat, axis=0)
    if not np.any(col_std > 1e-6):
        return _unchanged(phrases_eval=len(raw_feats))

    safe_std = np.where(col_std > 1e-6, col_std, 1.0)
    z_mat = (x_mat - col_mean[None, :]) / safe_std[None, :]

    # Composite pluck-vs-bow axis: higher = plucked Veena (-decay + crest - hm - ro)
    pluck_axis = -z_mat[:, 0] + z_mat[:, 1] - 0.5 * z_mat[:, 2] - 0.5 * z_mat[:, 3]
    labels, c0, c1 = _deterministic_2means_seeded(z_mat, pluck_axis)
    if not np.any(labels == 0) or not np.any(labels == 1):
        return _unchanged(phrases_eval=len(raw_feats))

    # Label 1 = plucked Veena candidate (move to Lead), Label 0 = bowed Violin (keep in Accomp)
    sep_z = float(np.linalg.norm(c1 - c0))
    d_decay = float(np.median(decay_arr[labels == 0]) - np.median(decay_arr[labels == 1]))
    d_crest = float(np.median(crest_arr[labels == 1]) - np.median(crest_arr[labels == 0]))
    d_ro = float(np.median(ro_arr[labels == 0]) - np.median(ro_arr[labels == 1]))
    d_hm = float(np.median(hm_arr[labels == 0]) - np.median(hm_arr[labels == 1]))
    d_ce = float(np.median(ce_arr[labels == 0]) - np.median(ce_arr[labels == 1]))

    physical_gap_ok = (d_decay >= 3.0) or (d_crest >= 2.5) or (d_ro >= 600.0)
    gate_passed = (sep_z >= 1.1) and physical_gap_ok

    phrase_reports: list[PhraseTimbreFeature] = []
    moved_count = 0
    for idx, feat in enumerate(raw_feats):
        is_veena = int(labels[idx]) == 1
        cluster_name = "veena_candidate" if is_veena else "violin"
        moved = False
        skip_reason: str | None = None

        if is_veena:
            if not gate_passed:
                skip_reason = "gate_not_met"
            else:
                p_s, p_e = int(feat["i_start"]), int(feat["i_end"])
                voc_sl = voc_out[p_s:p_e]
                vln_sl = vln_out[p_s:p_e]
                # Never overwrite an already-populated distinct lead contour
                if _passes_non_duet_guard(vln_sl, voc_sl):
                    voc_empty = ~np.isfinite(voc_sl)
                    dup_mask = np.isfinite(voc_sl) & np.isfinite(vln_sl) & (np.abs(voc_sl - vln_sl) <= 40.0)
                    voc_out[p_s:p_e] = np.where(voc_empty | dup_mask, vln_sl, voc_sl)
                    vln_out[p_s:p_e] = np.nan
                    moved = True
                    moved_count += 1
                else:
                    skip_reason = "duet_collision"

        phrase_reports.append(
            PhraseTimbreFeature(
                phrase_idx=int(feat["phrase_idx"]),
                i_start=int(feat["i_start"]),
                i_end=int(feat["i_end"]),
                t_start=round(float(feat["t_start"]), 3),
                t_end=round(float(feat["t_end"]), 3),
                duration_sec=round(float(feat["duration_sec"]), 3),
                n_voiced=int(feat["n_voiced"]),
                median_cents=round(float(feat["median_cents"]), 2),
                spectral_centroid_hz=round(float(feat["centroid"]), 1),
                spectral_rolloff85_hz=round(float(feat["rolloff"]), 1),
                high_mid_ratio_db=round(float(feat["hm"]), 2),
                violin_harm_ratio_db=None,
                rms_decay_slope_db_per_s=round(float(feat["decay_slope"]), 2),
                attack_crest_db=round(float(feat["crest"]), 2),
                source_stem="violin",
                cluster=cluster_name,
                reattributed=moved,
                skip_reason=skip_reason,
            )
        )

    voc_pct_after = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_after = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    report = ReattributionReport(
        mode="veena_violin_duet",
        applied=moved_count > 0,
        phrases_evaluated=len(phrase_reports),
        phrases_reattributed=moved_count,
        vocal_voiced_pct_before=voc_pct_before,
        vocal_voiced_pct_after=voc_pct_after,
        violin_voiced_pct_before=vln_pct_before,
        violin_voiced_pct_after=vln_pct_after,
        cluster_separation_z=round(sep_z, 3),
        delta_high_mid_ratio_db=round(d_hm, 2),
        delta_rolloff85_hz=round(d_ro, 1),
        delta_centroid_hz=round(d_ce, 1),
        delta_violin_harm_db=None,
        delta_decay_slope_db_per_s=round(d_decay, 2),
        delta_crest_db=round(d_crest, 2),
        anchor_frames=0,
        phrases=tuple(phrase_reports),
    )
    return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=report)


def _route_flute_violin_duet(
    voc_out: np.ndarray,
    vln_out: np.ndarray,
    vocal_audio: np.ndarray | None,
    violin_audio: np.ndarray | None,
    *,
    sr: int,
    tonic_hz: float,
    hop_ms: float,
    min_phrase_ms: float = 150.0,
    min_candidate_phrases: int = 4,
) -> VoiceAttributionResult:
    """Route fundamental-heavy Flute phrases to Lead and harmonic-rich Violin phrases to Accomp."""
    n = voc_out.size
    voc_pct_before = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_before = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    def _unchanged(
        phrases: list[PhraseTimbreFeature] | None = None,
        *,
        phrases_eval: int = 0,
        sep_z: float | None = None,
        d_uh: float | None = None,
        d_ro: float | None = None,
        d_hm: float | None = None,
        d_ce: float | None = None,
    ) -> VoiceAttributionResult:
        rep = ReattributionReport(
            mode="flute_violin_duet",
            applied=False,
            phrases_evaluated=phrases_eval,
            phrases_reattributed=0,
            vocal_voiced_pct_before=voc_pct_before,
            vocal_voiced_pct_after=voc_pct_before,
            violin_voiced_pct_before=vln_pct_before,
            violin_voiced_pct_after=vln_pct_before,
            cluster_separation_z=sep_z,
            delta_high_mid_ratio_db=d_hm,
            delta_rolloff85_hz=d_ro,
            delta_centroid_hz=d_ce,
            delta_violin_harm_db=None,
            delta_upper_harm_db=d_uh,
            anchor_frames=0,
            phrases=tuple(phrases or ()),
        )
        return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=rep)

    voc_mono = _to_mono(vocal_audio)
    vln_mono = _to_mono(violin_audio)
    if n == 0 or sr <= 0 or tonic_hz <= 0.0 or (voc_mono is None and vln_mono is None):
        return _unchanged()

    freqs_voc, mag_voc = (None, None)
    if voc_mono is not None:
        freqs_voc, mag_voc, _ = _compute_stft_mag(voc_mono, sr=sr, hop_ms=hop_ms)
    freqs_vln, mag_vln = (None, None)
    if vln_mono is not None:
        freqs_vln, mag_vln, _ = _compute_stft_mag(vln_mono, sr=sr, hop_ms=hop_ms)

    # Identify non-overlapping single-voice regions (never touch true simultaneous distinct duets)
    voc_ok = np.isfinite(voc_out)
    vln_ok = np.isfinite(vln_out)
    both_distinct = voc_ok & vln_ok & (np.abs(voc_out - vln_out) > 40.0)
    both_dup = voc_ok & vln_ok & ~both_distinct

    voc_solo = np.where((voc_ok & ~vln_ok) | both_dup, voc_out, np.nan)
    vln_solo = np.where(vln_ok & ~voc_ok, vln_out, np.nan)

    min_frames = max(3, int(round(min_phrase_ms / hop_ms)))
    raw_feats: list[dict[str, Any]] = []

    stem_specs: list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]] = [
        ("vocal", voc_solo, freqs_voc, mag_voc),
        ("violin", vln_solo, freqs_vln, mag_vln),
    ]
    for stem_name, contour, freqs, mag in stem_specs:
        if freqs is None or mag is None:
            continue
        for p_s, p_e in _segment_pitch_jump_phrases(contour, hop_ms=hop_ms):
            sl = contour[p_s:p_e]
            voiced_rel = np.flatnonzero(np.isfinite(sl))
            dur_frames = p_e - p_s
            if dur_frames < min_frames or voiced_rel.size < max(3, int(round(0.5 * min_frames))):
                continue
            f_idxs = voiced_rel + p_s
            c_vals = sl[voiced_rel]
            ce, ro, hm = _frame_timbre_metrics(freqs, mag, f_idxs, sr=sr)
            uh = _frame_upper_harm_to_f0_db(freqs, mag, f_idxs, c_vals, tonic_hz=tonic_hz)
            raw_feats.append(
                {
                    "phrase_idx": len(raw_feats),
                    "i_start": p_s,
                    "i_end": p_e,
                    "t_start": p_s * hop_ms / 1000.0,
                    "t_end": p_e * hop_ms / 1000.0,
                    "duration_sec": dur_frames * hop_ms / 1000.0,
                    "n_voiced": int(voiced_rel.size),
                    "median_cents": float(np.median(c_vals)),
                    "centroid": float(np.median(ce)),
                    "rolloff": float(np.median(ro)),
                    "hm": float(np.median(hm)),
                    "upper_harm": float(np.median(uh)),
                    "source_stem": stem_name,
                }
            )

    raw_feats.sort(key=lambda f: (f["i_start"], f["source_stem"]))
    for idx, f in enumerate(raw_feats):
        f["phrase_idx"] = idx

    if len(raw_feats) < min_candidate_phrases:
        return _unchanged(phrases_eval=len(raw_feats))

    uh_arr = np.asarray([f["upper_harm"] for f in raw_feats], dtype=np.float64)
    ro_arr = np.asarray([f["rolloff"] for f in raw_feats], dtype=np.float64)
    hm_arr = np.asarray([f["hm"] for f in raw_feats], dtype=np.float64)
    ce_arr = np.asarray([f["centroid"] for f in raw_feats], dtype=np.float64)

    x_mat = np.column_stack([uh_arr, ro_arr, hm_arr])
    col_mean = np.mean(x_mat, axis=0)
    col_std = np.std(x_mat, axis=0)
    if not np.any(col_std > 1e-6):
        return _unchanged(phrases_eval=len(raw_feats))

    safe_std = np.where(col_std > 1e-6, col_std, 1.0)
    z_mat = (x_mat - col_mean[None, :]) / safe_std[None, :]

    # Seed on upper_harm_to_f0_db: label 0 = lower upper_harm (Flute -> Lead), label 1 = higher (Violin -> Accomp)
    labels, c0, c1 = _deterministic_2means_seeded(z_mat, uh_arr)
    if not np.any(labels == 0) or not np.any(labels == 1):
        return _unchanged(phrases_eval=len(raw_feats))

    sep_z = float(np.linalg.norm(c1 - c0))
    d_uh = float(np.median(uh_arr[labels == 1]) - np.median(uh_arr[labels == 0]))
    d_ro = float(np.median(ro_arr[labels == 1]) - np.median(ro_arr[labels == 0]))
    d_hm = float(np.median(hm_arr[labels == 1]) - np.median(hm_arr[labels == 0]))
    d_ce = float(np.median(ce_arr[labels == 1]) - np.median(ce_arr[labels == 0]))

    physical_gap_ok = (d_uh >= 4.0) or (d_ro >= 700.0)
    gate_passed = (sep_z >= 1.1) and physical_gap_ok

    phrase_reports: list[PhraseTimbreFeature] = []
    moved_count = 0
    for idx, feat in enumerate(raw_feats):
        is_flute = int(labels[idx]) == 0
        cluster_name = "flute_candidate" if is_flute else "violin_candidate"
        src = str(feat["source_stem"])
        target_stem = "vocal" if is_flute else "violin"
        moved = False
        skip_reason: str | None = None

        if src != target_stem:
            if not gate_passed:
                skip_reason = "gate_not_met"
            else:
                p_s, p_e = int(feat["i_start"]), int(feat["i_end"])
                if target_stem == "vocal":
                    # Move violin -> vocal (Flute) on non-duet frames
                    if _passes_non_duet_guard(vln_out[p_s:p_e], voc_out[p_s:p_e]):
                        voc_out[p_s:p_e] = np.where(~np.isfinite(voc_out[p_s:p_e]), vln_out[p_s:p_e], voc_out[p_s:p_e])
                        vln_out[p_s:p_e] = np.nan
                        moved = True
                        moved_count += 1
                    else:
                        skip_reason = "duet_collision"
                else:
                    # Move vocal -> violin (Violin) on non-duet frames
                    if _passes_non_duet_guard(voc_out[p_s:p_e], vln_out[p_s:p_e]):
                        vln_out[p_s:p_e] = np.where(~np.isfinite(vln_out[p_s:p_e]), voc_out[p_s:p_e], vln_out[p_s:p_e])
                        voc_out[p_s:p_e] = np.nan
                        moved = True
                        moved_count += 1
                    else:
                        skip_reason = "duet_collision"

        phrase_reports.append(
            PhraseTimbreFeature(
                phrase_idx=int(feat["phrase_idx"]),
                i_start=int(feat["i_start"]),
                i_end=int(feat["i_end"]),
                t_start=round(float(feat["t_start"]), 3),
                t_end=round(float(feat["t_end"]), 3),
                duration_sec=round(float(feat["duration_sec"]), 3),
                n_voiced=int(feat["n_voiced"]),
                median_cents=round(float(feat["median_cents"]), 2),
                spectral_centroid_hz=round(float(feat["centroid"]), 1),
                spectral_rolloff85_hz=round(float(feat["rolloff"]), 1),
                high_mid_ratio_db=round(float(feat["hm"]), 2),
                violin_harm_ratio_db=None,
                upper_harm_to_f0_db=round(float(feat["upper_harm"]), 2),
                source_stem=src,
                cluster=cluster_name,
                reattributed=moved,
                skip_reason=skip_reason,
            )
        )

    voc_pct_after = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct_after = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0

    report = ReattributionReport(
        mode="flute_violin_duet",
        applied=moved_count > 0,
        phrases_evaluated=len(phrase_reports),
        phrases_reattributed=moved_count,
        vocal_voiced_pct_before=voc_pct_before,
        vocal_voiced_pct_after=voc_pct_after,
        violin_voiced_pct_before=vln_pct_before,
        violin_voiced_pct_after=vln_pct_after,
        cluster_separation_z=round(sep_z, 3),
        delta_high_mid_ratio_db=round(d_hm, 2),
        delta_rolloff85_hz=round(d_ro, 1),
        delta_centroid_hz=round(d_ce, 1),
        delta_violin_harm_db=None,
        delta_upper_harm_db=round(d_uh, 2),
        anchor_frames=0,
        phrases=tuple(phrase_reports),
    )
    return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=report)


def suppress_reverse_vocal_bleed(
    vocal_cents: np.ndarray,
    violin_cents: np.ndarray,
    vocal_audio: np.ndarray | None,
    violin_audio: np.ndarray | None,
    sr: int,
    tonic_hz: float,
    *,
    hop_ms: float = 10.0,
    max_pitch_diff_cents: float = 55.0,
    min_segment_ms: float = 60.0,
    max_bridge_ms: float = 30.0,
    max_harm_diff_db: float = -10.0,
    edge_margin_ms: float = 80.0,
    edge_rms_diff_db: float = -12.0,
) -> tuple[np.ndarray, int, float]:
    """Suppress faint vocal-bleed ghosts tracked in the accompaniment contour (``violin_cents``).

    Masks contiguous co-voiced segments (``>= 60 ms``, bridging ``<= 30 ms`` dips) where
    ``|violin_cents - vocal_cents| <= 55c`` AND narrowband harmonic energy (``k = 1..4`` at ``f0``)
    in ``violin_audio`` is ``>= 10 dB`` weaker than in ``vocal_audio``. Genuine unison accompaniment
    carries strong harmonic energy (typically ``> -6 dB``) and is preserved untouched.
    """
    voc_in = np.asarray(vocal_cents, dtype=np.float64).reshape(-1)
    vln_in = np.asarray(violin_cents, dtype=np.float64).reshape(-1)
    n = int(min(voc_in.size, vln_in.size))
    vln_out = vln_in[:n].copy()

    if n == 0 or sr <= 0 or tonic_hz <= 0.0:
        return vln_out, 0, 0.0

    vln_voiced_before = int(np.count_nonzero(np.isfinite(vln_out)))
    if vln_voiced_before == 0:
        return vln_out, 0, 0.0

    voc_mono = _to_mono(vocal_audio)
    vln_mono = _to_mono(violin_audio)
    if voc_mono is None or vln_mono is None:
        return vln_out, 0, 0.0
    if float(np.max(np.abs(voc_mono))) <= 1e-7:
        return vln_out, 0, 0.0

    voc = voc_in[:n]
    co_close = np.isfinite(voc) & np.isfinite(vln_out) & (np.abs(vln_out - voc) <= max_pitch_diff_cents)
    close_idxs = np.flatnonzero(co_close)
    if close_idxs.size == 0:
        return vln_out, 0, 0.0

    min_seg_frames = max(2, int(round(min_segment_ms / hop_ms)))
    max_bridge_frames = max(0, int(round(max_bridge_ms / hop_ms)))

    # Group co-voiced pitch-matched frames into contiguous segments bridging <= 30 ms dips
    segments: list[tuple[int, int]] = []
    seg_s = int(close_idxs[0])
    prev_i = seg_s
    for idx_val in close_idxs[1:]:
        cur_i = int(idx_val)
        if (cur_i - prev_i - 1) <= max_bridge_frames:
            prev_i = cur_i
        else:
            if (prev_i + 1 - seg_s) >= min_seg_frames:
                segments.append((seg_s, prev_i + 1))
            seg_s = cur_i
            prev_i = cur_i
    if (prev_i + 1 - seg_s) >= min_seg_frames:
        segments.append((seg_s, prev_i + 1))

    if not segments:
        return vln_out, 0, 0.0

    freqs, mag_voc, _ = _compute_stft_mag(voc_mono, sr=sr, hop_ms=hop_ms)
    _, mag_vln, _ = _compute_stft_mag(vln_mono, sr=sr, hop_ms=hop_ms)

    n_f = freqs.size
    df = float(freqs[1] - freqs[0]) if n_f >= 2 else 1.0
    t_voc_max = mag_voc.shape[1] - 1
    t_vln_max = mag_vln.shape[1] - 1
    eps = 1e-12

    masked_segments: list[tuple[int, int]] = []
    suppress_mask = np.zeros(n, dtype=bool)

    for s_i, e_i in segments:
        rel_idx = np.flatnonzero(co_close[s_i:e_i])
        if rel_idx.size < min_seg_frames:
            continue
        abs_idx = rel_idx + s_i
        f0_vals = tonic_hz * np.power(2.0, voc[abs_idx] / 1200.0)
        harm_diffs = np.empty(abs_idx.size, dtype=np.float64)

        for m_i in range(abs_idx.size):
            col_voc = int(min(max(0, abs_idx[m_i]), t_voc_max))
            col_vln = int(min(max(0, abs_idx[m_i]), t_vln_max))
            f0 = float(f0_vals[m_i])
            e_voc = 0.0
            e_vln = 0.0
            for k in range(1, 5):
                cb = int(round((k * f0) / df))
                lo = max(0, cb - 1)
                hi = min(n_f, cb + 2)
                if lo >= hi:
                    continue
                vs = mag_voc[lo:hi, col_voc]
                as_ = mag_vln[lo:hi, col_vln]
                e_voc += float(np.dot(vs, vs))
                e_vln += float(np.dot(as_, as_))
            harm_diffs[m_i] = 10.0 * math.log10((e_vln + eps) / (e_voc + eps))

        if float(np.median(harm_diffs)) <= max_harm_diff_db:
            suppress_mask[abs_idx] = True
            # Also clear any tiny bridged residual frames inside [s_i, e_i) matching pitch
            inner_vln = np.isfinite(vln_out[s_i:e_i]) & ~suppress_mask[s_i:e_i]
            if np.any(inner_vln):
                med_p = float(np.median(voc[abs_idx]))
                inner_abs = np.flatnonzero(inner_vln) + s_i
                close_inner = np.abs(vln_out[inner_abs] - med_p) <= max_pitch_diff_cents
                suppress_mask[inner_abs[close_inner]] = True
            masked_segments.append((s_i, e_i))

    if not masked_segments:
        return vln_out, 0, 0.0

    # Catch isolated residual-bleed edges immediately adjacent (<= 80 ms) to masked ghost segments
    # when violin_audio RMS stays >= 12 dB below vocal_audio RMS at matching pitch.
    edge_frames = max(1, int(round(edge_margin_ms / hop_ms)))
    voc_rms_db = _frame_rms_db(voc_mono, n, sr=sr, hop_ms=hop_ms)
    vln_rms_db = _frame_rms_db(vln_mono, n, sr=sr, hop_ms=hop_ms)
    rms_weak = (vln_rms_db - voc_rms_db) <= edge_rms_diff_db

    for s_i, e_i in masked_segments:
        lo_edge = max(0, s_i - edge_frames)
        hi_edge = min(n, e_i + edge_frames)
        for j in range(lo_edge, s_i):
            if co_close[j] and rms_weak[j]:
                suppress_mask[j] = True
        for j in range(e_i, hi_edge):
            if co_close[j] and rms_weak[j]:
                suppress_mask[j] = True

    frames_suppressed = int(np.count_nonzero(suppress_mask & np.isfinite(vln_out)))
    vln_out[suppress_mask] = np.nan
    pct_removed = round(100.0 * frames_suppressed / float(vln_voiced_before), 2) if vln_voiced_before > 0 else 0.0
    return vln_out, frames_suppressed, pct_removed


def route_clip_instruments(
    vocal_cents: np.ndarray,
    violin_cents: np.ndarray,
    vocal_audio: np.ndarray | None,
    violin_audio: np.ndarray | None,
    sr: int,
    tonic_hz: float,
    *,
    lead_instrument: str = "vocal",
    accompaniment_instrument: str = "violin",
    hop_ms: float = 10.0,
) -> VoiceAttributionResult:
    """Dispatch clip phrase routing cleanly by ``(lead_instrument, accompaniment_instrument)``."""
    roles = build_track_roles(lead_instrument, accompaniment_instrument, inferred_from="override")

    voc_in = np.asarray(vocal_cents, dtype=np.float64).reshape(-1)
    vln_in = np.asarray(violin_cents, dtype=np.float64).reshape(-1)
    n = int(min(voc_in.size, vln_in.size))
    voc_out = voc_in[:n].copy()
    vln_out = vln_in[:n].copy()

    if roles.accompaniment_instrument == "none":
        return _route_solo_lead_promote(voc_out, vln_out, hop_ms=hop_ms)

    if roles.lead_instrument == "vocal":
        vln_pct_orig = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0
        voc_pct_orig = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0

        # Stage A: Suppress reverse Vocal -> Accompaniment ghost bleed in the accompaniment contour
        vln_cleaned, rev_frames, rev_pct = suppress_reverse_vocal_bleed(
            voc_out,
            vln_out,
            vocal_audio,
            violin_audio,
            sr,
            tonic_hz,
            hop_ms=hop_ms,
        )

        # For Vocal + Flute / Vocal + Veena jugalbandis, do NOT run bright-violin re-attribution
        if roles.accompaniment_instrument in {"flute", "veena"}:
            mode_name = "vocal_flute_duet" if roles.accompaniment_instrument == "flute" else "vocal_veena_duet"
            vln_pct_after = round(100.0 * float(np.mean(np.isfinite(vln_cleaned))), 2) if n > 0 else 0.0
            rep = ReattributionReport(
                mode=mode_name,
                applied=rev_frames > 0,
                phrases_evaluated=0,
                phrases_reattributed=0,
                vocal_voiced_pct_before=voc_pct_orig,
                vocal_voiced_pct_after=voc_pct_orig,
                violin_voiced_pct_before=vln_pct_orig,
                violin_voiced_pct_after=vln_pct_after,
                cluster_separation_z=None,
                delta_high_mid_ratio_db=None,
                delta_rolloff85_hz=None,
                delta_centroid_hz=None,
                delta_violin_harm_db=None,
                reverse_bleed_frames_suppressed=rev_frames,
                reverse_bleed_pct_removed=rev_pct,
                anchor_frames=0,
                phrases=(),
            )
            return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_cleaned, report=rep)

        # Stage B (Vocal + Violin): Forward solo-violin bleed re-attribution on cleaned contours
        fwd = reattribute_violin_bleed(
            voc_out,
            vln_cleaned,
            vocal_audio,
            violin_audio,
            sr,
            tonic_hz,
            hop_ms=hop_ms,
        )
        r = fwd.report
        merged_rep = ReattributionReport(
            mode="vocal_violin_bleed",
            applied=bool(r.applied or rev_frames > 0),
            phrases_evaluated=r.phrases_evaluated,
            phrases_reattributed=r.phrases_reattributed,
            vocal_voiced_pct_before=r.vocal_voiced_pct_before,
            vocal_voiced_pct_after=r.vocal_voiced_pct_after,
            violin_voiced_pct_before=vln_pct_orig,
            violin_voiced_pct_after=r.violin_voiced_pct_after,
            cluster_separation_z=r.cluster_separation_z,
            delta_high_mid_ratio_db=r.delta_high_mid_ratio_db,
            delta_rolloff85_hz=r.delta_rolloff85_hz,
            delta_centroid_hz=r.delta_centroid_hz,
            delta_violin_harm_db=r.delta_violin_harm_db,
            reverse_bleed_frames_suppressed=rev_frames,
            reverse_bleed_pct_removed=rev_pct,
            anchor_frames=r.anchor_frames,
            phrases=r.phrases,
        )
        return VoiceAttributionResult(
            vocal_cents=fwd.vocal_cents,
            violin_cents=fwd.violin_cents,
            report=merged_rep,
        )

    if roles.lead_instrument in {"veena", "chitravina", "mandolin"}:
        return _route_veena_violin_duet(
            voc_out,
            vln_out,
            violin_audio,
            sr=sr,
            hop_ms=hop_ms,
        )

    if roles.lead_instrument == "flute":
        return _route_flute_violin_duet(
            voc_out,
            vln_out,
            vocal_audio,
            violin_audio,
            sr=sr,
            tonic_hz=tonic_hz,
            hop_ms=hop_ms,
        )

    # Passthrough for other combinations (e.g., nadaswaram + violin, other + violin)
    voc_pct = round(100.0 * float(np.mean(np.isfinite(voc_out))), 2) if n > 0 else 0.0
    vln_pct = round(100.0 * float(np.mean(np.isfinite(vln_out))), 2) if n > 0 else 0.0
    rep = ReattributionReport(
        mode="passthrough",
        applied=False,
        phrases_evaluated=0,
        phrases_reattributed=0,
        vocal_voiced_pct_before=voc_pct,
        vocal_voiced_pct_after=voc_pct,
        violin_voiced_pct_before=vln_pct,
        violin_voiced_pct_after=vln_pct,
        cluster_separation_z=None,
        delta_high_mid_ratio_db=None,
        delta_rolloff85_hz=None,
        delta_centroid_hz=None,
        delta_violin_harm_db=None,
        anchor_frames=0,
        phrases=(),
    )
    return VoiceAttributionResult(vocal_cents=voc_out, violin_cents=vln_out, report=rep)

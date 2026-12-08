"""Standardized tonic- and tempo-invariant tabular span feature extractor for SwaraScope.

Extracts a 25-feature finite-float dictionary from any ``[start_s, end_s]``
microtonal pitch + RMS span, ready for v0.3 LightGBM/GBDT training from
human-verified annotations.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, find_peaks

from core.gamaka.kampita import analyze_kampita
from core.gamaka.ragas import (
    count_distinct_swaras_crossed,
    nearest_raga_rail_distance,
    normalize_raga_key,
)

SPAN_FEATURE_KEYS: tuple[str, ...] = (
    "duration_s",
    "voiced_fraction",
    "local_excursion_cents",
    "total_span_cents",
    "net_delta_cents",
    "abs_delta_cents",
    "monotonic_path_ratio",
    "oscillation_rate_hz",
    "vel_zcr_hz",
    "oscillation_cycles",
    "swing_asymmetry_cents",
    "envelope_damping_ratio",
    "vel_abs_mean_cps",
    "vel_abs_p90_cps",
    "vel_abs_max_cps",
    "vel_skewness",
    "onset_slope_80ms_cps",
    "swaras_crossed",
    "start_rail_dist_cents",
    "end_rail_dist_cents",
    "anchor_rail_dist_cents",
    "rms_pulse_count",
    "rms_valley_depth_db",
    "rms_attack_sustain_ratio",
    "rms_pitch_corr",
)


def _safe_float(value: float, default: float = 0.0) -> float:
    f = float(value)
    return f if math.isfinite(f) else float(default)


def extract_span_features(
    times_s: np.ndarray,
    cents: np.ndarray,
    dc_dt: np.ndarray,
    voiced: np.ndarray,
    rms: np.ndarray | None,
    start_s: float,
    end_s: float,
    *,
    raga: str | None = "chromatic",
) -> dict[str, float]:
    """Compute a standardized 25-feature tabular vector for the ``[start_s, end_s]`` span.

    All values are guaranteed finite Python ``float``s (zero NaNs or Infs).
    """
    t = np.asarray(times_s, dtype=np.float64)
    c = np.asarray(cents, dtype=np.float64)
    v = np.nan_to_num(np.asarray(dc_dt, dtype=np.float64), nan=0.0)
    m_voiced = np.asarray(voiced, dtype=bool) & np.isfinite(c)
    rms_arr = np.asarray(rms, dtype=np.float64) if rms is not None else None

    raga_key = normalize_raga_key(raga)
    in_span = (t >= float(start_s)) & (t <= float(end_s))
    n_span = int(np.count_nonzero(in_span))

    if n_span < 2:
        return {k: 0.0 for k in SPAN_FEATURE_KEYS}

    t_win = t[in_span]
    c_win = c[in_span]
    v_win = v[in_span]
    mv_win = m_voiced[in_span]
    r_win = rms_arr[in_span] if rms_arr is not None and rms_arr.size == t.size else None

    dt_s = float(np.median(np.diff(t_win))) if t_win.size >= 2 else 0.01
    duration_s = max(dt_s, float(t_win[-1] - t_win[0] + dt_s))
    voiced_fraction = float(np.mean(mv_win))

    valid_c = c_win[mv_win]
    valid_v = v_win[mv_win]
    if valid_c.size < 2:
        out = {k: 0.0 for k in SPAN_FEATURE_KEYS}
        out["duration_s"] = _safe_float(duration_s)
        out["voiced_fraction"] = _safe_float(voiced_fraction)
        return out

    # --- 1. Pitch geometry & monotonicity ---
    total_span_cents = float(np.percentile(valid_c, 95.0) - np.percentile(valid_c, 5.0))
    start_c = float(np.median(valid_c[: min(3, valid_c.size)]))
    end_c = float(np.median(valid_c[-min(3, valid_c.size) :]))
    anchor_c = float(np.median(valid_c))
    crest_c = float(np.percentile(valid_c, 95.0))
    trough_c = float(np.percentile(valid_c, 5.0))
    net_delta_cents = end_c - start_c
    abs_delta_cents = abs(net_delta_cents)

    diffs = np.diff(valid_c)
    # Exclude discontinuous octave glitches when computing path length
    cont_diffs = diffs[np.abs(diffs) <= 420.0]
    total_path = float(np.sum(np.abs(cont_diffs))) if cont_diffs.size else 0.0
    monotonic_path_ratio = abs_delta_cents / (total_path + 1e-6) if total_path > 1e-6 else 0.0
    monotonic_path_ratio = min(1.0, max(0.0, monotonic_path_ratio))

    swing_asymmetry_cents = (crest_c - anchor_c) - (anchor_c - trough_c)

    # --- 2. Oscillation, damping & zero-crossings ---
    kampita = analyze_kampita(t_win, c_win, mv_win, rate_min_hz=1.2, rate_max_hz=11.0, min_segment_s=0.25)
    local_excursion_cents = float(kampita.kampita_excursion_cents)
    osc_rate_hz = float(kampita.oscillation_rate_hz)
    osc_cycles = float(kampita.oscillation_cycles) if osc_rate_hz > 0 else 0.0

    v_s = gaussian_filter1d(valid_v, sigma=1.2, mode="nearest") if valid_v.size >= 5 else valid_v
    v_sign = np.sign(np.where(np.abs(v_s) > 80.0, v_s, 0.0))
    last_s = 0.0
    for i in range(v_sign.size):
        if v_sign[i] != 0.0:
            last_s = float(v_sign[i])
        else:
            v_sign[i] = last_s
    zcr_count = float(np.count_nonzero(v_sign[1:] * v_sign[:-1] < 0)) if v_sign.size > 1 else 0.0
    voiced_dur_s = max(dt_s, float(valid_c.size) * dt_s)
    vel_zcr_hz = zcr_count / voiced_dur_s

    osc_detrended = detrend(valid_c, type="linear") if valid_c.size >= 4 else (valid_c - anchor_c)
    half = max(2, osc_detrended.size // 2)
    early_std = float(np.std(osc_detrended[:half]))
    late_std = float(np.std(osc_detrended[half:]))
    envelope_damping_ratio = late_std / (early_std + 1e-3) if early_std > 1e-3 else 1.0
    envelope_damping_ratio = min(5.0, envelope_damping_ratio)

    # --- 3. Velocity distribution & initial 80 ms onset slope (Nokku) ---
    abs_v = np.abs(valid_v)
    vel_abs_mean = float(np.mean(abs_v))
    vel_abs_p90 = float(np.percentile(abs_v, 90.0))
    vel_abs_max = float(np.max(abs_v))

    v_std = float(np.std(valid_v))
    if v_std > 1e-6:
        v_centered = (valid_v - float(np.mean(valid_v))) / v_std
        vel_skewness = float(np.mean(v_centered ** 3))
    else:
        vel_skewness = 0.0

    onset_frames = max(2, min(valid_c.size, int(round(0.08 / dt_s))))
    onset_c = valid_c[:onset_frames]
    onset_slope_80ms = float((onset_c[-1] - onset_c[0]) / max(dt_s, (onset_frames - 1) * dt_s))

    # --- 4. Raga-rail context ---
    swaras_crossed = float(count_distinct_swaras_crossed(valid_c, raga=raga_key))
    start_rail_dist = nearest_raga_rail_distance(start_c, raga=raga_key)
    end_rail_dist = nearest_raga_rail_distance(end_c, raga=raga_key)
    anchor_rail_dist = nearest_raga_rail_distance(anchor_c, raga=raga_key)

    # --- 5. Dynamics (RMS pulse count, valley depth, attack/sustain, RMS-pitch corr) ---
    rms_pulse_count = 0.0
    rms_valley_depth_db = 0.0
    rms_attack_sustain_ratio = 1.0
    rms_pitch_corr = 0.0

    if r_win is not None and r_win.size == n_span:
        r_valid = r_win[mv_win]
        if r_valid.size >= 4:
            r_s = gaussian_filter1d(r_valid, sigma=1.5, mode="nearest")
            pks, _ = find_peaks(r_s, prominence=0.07, distance=max(5, int(round(0.10 / dt_s))))
            rms_pulse_count = float(pks.size)

            if pks.size >= 2:
                depths: list[float] = []
                for idx_p in range(pks.size - 1):
                    a_i, b_i = int(pks[idx_p]), int(pks[idx_p + 1])
                    if b_i > a_i + 1:
                        pk_lvl = min(float(r_s[a_i]), float(r_s[b_i]))
                        val_lvl = float(np.min(r_s[a_i : b_i + 1]))
                        depths.append(20.0 * math.log10(max(pk_lvl, 1e-4) / max(val_lvl, 1e-4)))
                rms_valley_depth_db = max(depths) if depths else 0.0

            att_n = max(2, min(r_valid.size - 1, int(round(0.10 / dt_s))))
            att_lvl = float(np.max(r_s[:att_n]))
            sus_lvl = float(np.mean(r_s[att_n:]))
            rms_attack_sustain_ratio = min(10.0, att_lvl / max(sus_lvl, 1e-4))

            if float(np.std(r_valid)) > 1e-6 and float(np.std(valid_c)) > 1e-6:
                corr = float(np.corrcoef(r_valid, valid_c)[0, 1])
                rms_pitch_corr = corr if math.isfinite(corr) else 0.0

    raw = {
        "duration_s": duration_s,
        "voiced_fraction": voiced_fraction,
        "local_excursion_cents": local_excursion_cents,
        "total_span_cents": total_span_cents,
        "net_delta_cents": net_delta_cents,
        "abs_delta_cents": abs_delta_cents,
        "monotonic_path_ratio": monotonic_path_ratio,
        "oscillation_rate_hz": osc_rate_hz,
        "vel_zcr_hz": vel_zcr_hz,
        "oscillation_cycles": osc_cycles,
        "swing_asymmetry_cents": swing_asymmetry_cents,
        "envelope_damping_ratio": envelope_damping_ratio,
        "vel_abs_mean_cps": vel_abs_mean,
        "vel_abs_p90_cps": vel_abs_p90,
        "vel_abs_max_cps": vel_abs_max,
        "vel_skewness": vel_skewness,
        "onset_slope_80ms_cps": onset_slope_80ms,
        "swaras_crossed": swaras_crossed,
        "start_rail_dist_cents": start_rail_dist,
        "end_rail_dist_cents": end_rail_dist,
        "anchor_rail_dist_cents": anchor_rail_dist,
        "rms_pulse_count": rms_pulse_count,
        "rms_valley_depth_db": rms_valley_depth_db,
        "rms_attack_sustain_ratio": rms_attack_sustain_ratio,
        "rms_pitch_corr": rms_pitch_corr,
    }
    return {k: round(_safe_float(raw[k]), 4) for k in SPAN_FEATURE_KEYS}

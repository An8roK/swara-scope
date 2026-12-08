"""Deterministic synthetic unit tests for SwaraScope v0.5.0 core/practice_eval.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.practice_eval import ALIGNED_GRID_POINTS, evaluate_practice_attempt


def _assert_finite_json(payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def _make_master_phrase(n_frames: int) -> np.ndarray:
    """2.0 s Shanmukhapriya-like gamaka contour spanning ~400c."""
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    return (
        500.0
        + 180.0 * np.sin(np.pi * u)
        + 90.0 * np.sin(3.0 * np.pi * u)
        + 45.0 * np.cos(6.0 * np.pi * u)
    )


def test_evaluate_recovers_octave_shift_and_time_stretch() -> None:
    """1.2x stretched, -1200c octave-shifted attempt yields octave=-1, MAE < 12c, |bias| < 5c, ratio ~1.2."""
    # Reference: 2.0 s @ 10 ms hop = 200 frames
    ref = _make_master_phrase(200)
    # User: 2.4 s (1.2x) @ 20 ms hop = 120 frames, one octave lower (-1200c)
    user = _make_master_phrase(120) - 1200.0

    res = evaluate_practice_attempt(ref, user, ref_hop_ms=10.0, user_hop_ms=20.0, octave_invariant=True)
    assert res.octave_offset == -1
    assert res.dtw_mae_cents < 12.0
    assert res.median_bias_cents is not None and abs(res.median_bias_cents) < 5.0
    assert abs(res.duration_ratio - 1.2) <= 0.1
    assert res.voiced_coverage_pct == pytest.approx(100.0, abs=0.5)
    assert len(res.aligned_ref_cents) == ALIGNED_GRID_POINTS
    assert len(res.aligned_user_cents) == ALIGNED_GRID_POINTS
    assert len(res.aligned_abs_err_cents) == ALIGNED_GRID_POINTS
    _assert_finite_json(res.to_dict())


def test_evaluate_detects_sharp_bias_and_narrow_excursion() -> None:
    """+35c sharp attempt with 50% reduced gamaka amplitude yields bias ~+35c and narrower user span."""
    # Reference: steady center 600c + +/-120c kampita over 2.0 s
    u_ref = np.linspace(0.0, 1.0, 200, dtype=np.float64)
    u_usr = np.linspace(0.0, 1.0, 100, dtype=np.float64)
    ref = 600.0 + 120.0 * np.sin(2.0 * np.pi * 4.0 * u_ref)
    user = 635.0 + 60.0 * np.sin(2.0 * np.pi * 4.0 * u_usr)  # +35c sharp, 50% amplitude

    res = evaluate_practice_attempt(ref, user, ref_hop_ms=10.0, user_hop_ms=20.0, octave_invariant=True)
    assert res.octave_offset == 0
    assert res.median_bias_cents is not None
    assert abs(res.median_bias_cents - 35.0) <= 5.0
    assert res.ref_span_cents is not None and res.user_span_cents is not None
    assert res.user_span_cents < res.ref_span_cents
    _assert_finite_json(res.to_dict())


def test_leading_and_trailing_mic_silence_trimmed() -> None:
    """1.5 s leading NaN + 1.0 s trailing NaN does not degrade MAE or duration_ratio."""
    ref = _make_master_phrase(200)    # 2.0 s @ 10 ms
    user_clean = _make_master_phrase(100)  # 2.0 s @ 20 ms
    lead = np.full(75, np.nan, dtype=np.float64)   # 1.5 s @ 20 ms
    trail = np.full(50, np.nan, dtype=np.float64)  # 1.0 s @ 20 ms
    user_padded = np.concatenate([lead, user_clean, trail])

    res_clean = evaluate_practice_attempt(ref, user_clean, ref_hop_ms=10.0, user_hop_ms=20.0)
    res_pad = evaluate_practice_attempt(ref, user_padded, ref_hop_ms=10.0, user_hop_ms=20.0)

    assert res_pad.dtw_mae_cents == pytest.approx(res_clean.dtw_mae_cents, abs=0.1)
    assert res_pad.duration_ratio == pytest.approx(res_clean.duration_ratio, abs=0.01)
    assert res_pad.duration_ratio == pytest.approx(1.0, abs=0.02)
    assert res_pad.dtw_mae_cents < 5.0
    _assert_finite_json(res_pad.to_dict())


def test_worst_window_localizes_localized_pitch_error() -> None:
    """Injecting a +150c error strictly in the final quarter places worst_window_pct in [65, 100]."""
    ref = _make_master_phrase(200)       # 2.0 s @ 10 ms
    user = _make_master_phrase(100)      # 2.0 s @ 20 ms
    user[75:] += 150.0                   # localized +150c mistake in final 25%

    res = evaluate_practice_attempt(ref, user, ref_hop_ms=10.0, user_hop_ms=20.0, octave_invariant=True)
    assert res.worst_window_pct is not None
    w_start, w_end = res.worst_window_pct
    assert 65 <= w_start and w_end <= 100, f"Expected worst_window_pct in [65, 100], got {res.worst_window_pct}"
    _assert_finite_json(res.to_dict())


def test_short_or_unvoiced_attempt_raises_value_error() -> None:
    """All-NaN or < 0.35 s user attempts raise ValueError."""
    ref = _make_master_phrase(200)

    with pytest.raises(ValueError, match="voiced"):
        evaluate_practice_attempt(ref, np.full(100, np.nan), ref_hop_ms=10.0, user_hop_ms=20.0)

    # Only 0.20 s voiced (10 frames @ 20 ms < 0.35 s)
    with pytest.raises(ValueError, match="shorter"):
        evaluate_practice_attempt(ref, _make_master_phrase(10), ref_hop_ms=10.0, user_hop_ms=20.0)

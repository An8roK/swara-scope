"""Dual-voice continuous f0 extraction via torchfcpe and tonic-normalized cents.

Includes energy-aware 95th-percentile RMS voicing gating, micro-blip suppression
(<= 30 ms isolated islands), and 1–2 frame octave-spike rejection so residual
tanpura/shruti-box beds stay unvoiced without losing quiet solo violin passages.
"""

from __future__ import annotations

import gc
import io
from contextlib import redirect_stdout
from dataclasses import dataclass

import numpy as np

FCPE_SAMPLE_RATE = 16000
FCPE_HOP_SIZE = 160  # 10 ms frame step at 16 kHz
FCPE_DECODER_MODE = "local_argmax"
DEFAULT_F0_MIN = 70.0
DEFAULT_F0_MAX = 1200.0
DEFAULT_RMS_GATE_REL_DB = -32.0
DEFAULT_RMS_GATE_ABS_DB = -48.0
DEFAULT_MIN_VOICED_FRAMES = 4  # Reject <= 3 consecutive voiced frames (<= 30 ms micro-blips)
DEFAULT_OCTAVE_SPIKE_CENTS = 500.0


@dataclass(frozen=True)
class PitchCurve:
    """Continuous 10 ms pitch contour normalized to a Carnatic tonic."""

    times_s: np.ndarray  # float64, shape (T,)
    f0_hz: np.ndarray  # float64, shape (T,), NaN when unvoiced
    cents: np.ndarray  # float64, shape (T,), NaN when unvoiced
    voiced: np.ndarray  # bool, shape (T,)
    tonic_hz: float
    sample_rate: int = FCPE_SAMPLE_RATE
    hop_size: int = FCPE_HOP_SIZE

    @property
    def dt_s(self) -> float:
        return float(self.hop_size) / float(self.sample_rate)

    @property
    def voiced_ratio(self) -> float:
        if self.voiced.size == 0:
            return 0.0
        return float(np.mean(self.voiced))

    @property
    def voiced_percent(self) -> float:
        return 100.0 * self.voiced_ratio


def hz_to_cents(f0_hz: np.ndarray | float, tonic_hz: float) -> np.ndarray:
    """Convert frequency in Hz to tonic-normalized cents: ``1200 * log2(f0 / tonic)``."""
    if tonic_hz <= 0:
        raise ValueError(f"tonic_hz must be positive, got {tonic_hz}")
    arr = np.asarray(f0_hz, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = 1200.0 * np.log2(arr[valid] / float(tonic_hz))
    return out


def cents_to_hz(cents: np.ndarray | float, tonic_hz: float) -> np.ndarray:
    """Convert tonic-normalized cents back to frequency in Hz."""
    if tonic_hz <= 0:
        raise ValueError(f"tonic_hz must be positive, got {tonic_hz}")
    arr = np.asarray(cents, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    out[valid] = float(tonic_hz) * np.power(2.0, arr[valid] / 1200.0)
    return out


def _compute_frame_rms_db(
    mono_16k: np.ndarray,
    n_frames: int,
    hop_size: int = FCPE_HOP_SIZE,
    win_size: int = 640,  # 40 ms RMS window at 16 kHz for crisp note boundaries
) -> np.ndarray:
    """Compute per-frame RMS level in dBFS aligned with the 10 ms FCPE hop grid."""
    if mono_16k.size == 0 or n_frames <= 0:
        return np.full(max(0, n_frames), -120.0, dtype=np.float64)
    pad = win_size // 2
    padded = np.pad(mono_16k.astype(np.float64), (pad, pad), mode="reflect")
    sq = padded * padded
    csum = np.concatenate(([0.0], np.cumsum(sq)))

    starts = np.clip(np.arange(n_frames, dtype=np.int64) * hop_size, 0, padded.shape[0] - 1)
    ends = np.clip(starts + win_size, starts + 1, padded.shape[0])
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / np.maximum(1, ends - starts)))
    return 20.0 * np.log10(rms + 1e-12)


def _prune_micro_blips(voiced: np.ndarray, min_run_frames: int = DEFAULT_MIN_VOICED_FRAMES) -> np.ndarray:
    """Remove isolated voiced islands shorter than ``min_run_frames`` (default <= 30 ms)."""
    out = np.asarray(voiced, dtype=bool).copy()
    if out.size == 0 or min_run_frames <= 1:
        return out
    padded = np.concatenate(([False], out, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    for s, e in zip(starts, ends):
        if (e - s) < min_run_frames:
            out[s:e] = False
    return out


def _reject_octave_spikes(
    cents: np.ndarray,
    voiced: np.ndarray,
    *,
    jump_cents: float = DEFAULT_OCTAVE_SPIKE_CENTS,
    return_tol_cents: float = 260.0,
) -> np.ndarray:
    """Reject 1–2 frame octave spikes (>500c jump returning within 1–2 frames) and 1-frame edge glitches."""
    out = np.asarray(voiced, dtype=bool).copy()
    n = out.size
    if n < 3:
        return out

    # Reject 1-frame spikes: voiced[i-1], voiced[i], voiced[i+1] where i jumps > 500c and returns
    for i in range(1, n - 1):
        if not (out[i - 1] and out[i] and out[i + 1]):
            continue
        c_prev, c_cur, c_next = cents[i - 1], cents[i], cents[i + 1]
        if (
            abs(c_cur - c_prev) > jump_cents
            and abs(c_cur - c_next) > jump_cents
            and abs(c_next - c_prev) <= return_tol_cents
        ):
            out[i] = False

    # Reject 2-frame spikes: voiced[i-1], voiced[i], voiced[i+1], voiced[i+2]
    for i in range(1, n - 2):
        if not (out[i - 1] and out[i] and out[i + 1] and out[i + 2]):
            continue
        c_prev, c_a, c_b, c_next = cents[i - 1], cents[i], cents[i + 1], cents[i + 2]
        if (
            abs(c_a - c_prev) > jump_cents
            and abs(c_b - c_next) > jump_cents
            and abs(c_next - c_prev) <= return_tol_cents
        ):
            out[i] = False
            out[i + 1] = False

    # Reject 1-frame onset/offset octave artifacts at segment boundaries
    for i in range(n):
        if not out[i]:
            continue
        left_v = (i > 0) and out[i - 1]
        right_v = (i + 1 < n) and out[i + 1]
        if (not left_v) and right_v and abs(cents[i] - cents[i + 1]) > jump_cents:
            out[i] = False
        elif left_v and (not right_v) and abs(cents[i] - cents[i - 1]) > jump_cents:
            out[i] = False

    return out


def _spawn_fcpe_model(device: str):
    """Instantiate the bundled torchfcpe model quietly."""
    import torchfcpe

    buf = io.StringIO()
    with redirect_stdout(buf):
        model = torchfcpe.spawn_bundled_infer_model(device=device)
    return model


def _prepare_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if sample_rate != FCPE_SAMPLE_RATE:
        from core.ingest.loader import resample_audio

        arr = resample_audio(arr, sample_rate, FCPE_SAMPLE_RATE)
    return np.ascontiguousarray(arr, dtype=np.float32)


def extract_f0(
    audio: np.ndarray,
    sample_rate: int,
    tonic_hz: float,
    *,
    device: str | None = None,
    f0_min: float = DEFAULT_F0_MIN,
    f0_max: float = DEFAULT_F0_MAX,
    threshold: float = 0.006,
    decoder_mode: str = FCPE_DECODER_MODE,
    rms_gate_rel_db: float = DEFAULT_RMS_GATE_REL_DB,
    rms_gate_abs_db: float = DEFAULT_RMS_GATE_ABS_DB,
    min_voiced_frames: int = DEFAULT_MIN_VOICED_FRAMES,
    model=None,
) -> PitchCurve:
    """Extract a continuous 10 ms pitch contour using ``torchfcpe`` with voicing hygiene.

    Configures ``sr=16000``, ``hop_size=160`` (10 ms), ``decoder_mode='local_argmax'``,
    ``f0_min=70``, ``f0_max=1200`` by default, then applies:
      1. 95th-percentile relative RMS gate (default -32 dB) + absolute floor (-48 dBFS)
      2. Single/double-frame octave-spike rejection (> 500c jump returning in 1–2 frames)
      3. Isolated micro-blip removal (<= 3 consecutive voiced frames / <= 30 ms)
    """
    if tonic_hz <= 0:
        raise ValueError(f"tonic_hz must be positive, got {tonic_hz}")

    import torch

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mono_16k = _prepare_mono_16k(audio, sample_rate)
    if mono_16k.size == 0:
        empty_f = np.array([], dtype=np.float64)
        return PitchCurve(
            times_s=empty_f,
            f0_hz=empty_f,
            cents=empty_f,
            voiced=np.array([], dtype=bool),
            tonic_hz=float(tonic_hz),
        )

    owns_model = model is None
    if owns_model:
        model = _spawn_fcpe_model(resolved_device)

    try:
        peak = float(np.max(np.abs(mono_16k)))
        if peak < 1e-7:
            n_frames = max(1, len(mono_16k) // FCPE_HOP_SIZE)
            times_s = np.arange(n_frames, dtype=np.float64) * (FCPE_HOP_SIZE / FCPE_SAMPLE_RATE)
            nans = np.full(n_frames, np.nan, dtype=np.float64)
            return PitchCurve(
                times_s=times_s,
                f0_hz=nans,
                cents=nans.copy(),
                voiced=np.zeros(n_frames, dtype=bool),
                tonic_hz=float(tonic_hz),
            )

        norm_wav = mono_16k / max(peak, 1e-6)
        wav_tensor = torch.from_numpy(norm_wav).to(resolved_device).unsqueeze(0).unsqueeze(-1)

        with torch.no_grad():
            raw_f0_t = model.infer(
                wav_tensor,
                sr=FCPE_SAMPLE_RATE,
                decoder_mode=decoder_mode,
                threshold=threshold,
                f0_min=f0_min,
                f0_max=None,
                interp_uv=False,
                output_interp_target_length=None,
                retur_uv=False,
            )
            raw_f0 = raw_f0_t.squeeze(0).squeeze(-1).detach().cpu().numpy().astype(np.float64)

        del wav_tensor, raw_f0_t
    finally:
        if owns_model:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    n_frames = raw_f0.shape[0]
    times_s = np.arange(n_frames, dtype=np.float64) * (FCPE_HOP_SIZE / FCPE_SAMPLE_RATE)

    # Energy-aware RMS voicing gate relative to stem's 95th-percentile active level
    rms_db = _compute_frame_rms_db(mono_16k, n_frames, hop_size=FCPE_HOP_SIZE)
    ref_rms_db = float(np.percentile(rms_db, 95.0)) if rms_db.size else -120.0
    gate_threshold_db = max(float(rms_gate_abs_db), ref_rms_db + float(rms_gate_rel_db))
    energy_gate = rms_db >= gate_threshold_db

    voiced = (raw_f0 >= float(f0_min)) & (raw_f0 <= float(f0_max)) & energy_gate
    raw_cents = hz_to_cents(np.where(voiced, raw_f0, np.nan), tonic_hz)

    # Reject single/double-frame octave glitches and <= 30 ms micro-blips
    voiced = _reject_octave_spikes(raw_cents, voiced)
    voiced = _prune_micro_blips(voiced, min_run_frames=min_voiced_frames)

    f0_hz = np.where(voiced, raw_f0, np.nan)
    cents = hz_to_cents(f0_hz, tonic_hz)

    return PitchCurve(
        times_s=times_s,
        f0_hz=f0_hz,
        cents=cents,
        voiced=voiced.astype(bool),
        tonic_hz=float(tonic_hz),
        sample_rate=FCPE_SAMPLE_RATE,
        hop_size=FCPE_HOP_SIZE,
    )


def extract_dual_voice_pitch(
    vocal_audio: np.ndarray,
    violin_audio: np.ndarray,
    sample_rate: int,
    tonic_hz: float,
    *,
    device: str | None = None,
    f0_min: float = DEFAULT_F0_MIN,
    f0_max: float = DEFAULT_F0_MAX,
    threshold: float = 0.006,
    decoder_mode: str = FCPE_DECODER_MODE,
    rms_gate_rel_db: float = DEFAULT_RMS_GATE_REL_DB,
    rms_gate_abs_db: float = DEFAULT_RMS_GATE_ABS_DB,
    min_voiced_frames: int = DEFAULT_MIN_VOICED_FRAMES,
) -> tuple[PitchCurve, PitchCurve]:
    """Extract aligned Vocal and Violin/Flute continuous pitch curves sharing one FCPE load."""
    import torch

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = _spawn_fcpe_model(resolved_device)
    try:
        vocal_curve = extract_f0(
            vocal_audio,
            sample_rate,
            tonic_hz,
            device=resolved_device,
            f0_min=f0_min,
            f0_max=f0_max,
            threshold=threshold,
            decoder_mode=decoder_mode,
            rms_gate_rel_db=rms_gate_rel_db,
            rms_gate_abs_db=rms_gate_abs_db,
            min_voiced_frames=min_voiced_frames,
            model=model,
        )
        violin_curve = extract_f0(
            violin_audio,
            sample_rate,
            tonic_hz,
            device=resolved_device,
            f0_min=f0_min,
            f0_max=f0_max,
            threshold=threshold,
            decoder_mode=decoder_mode,
            rms_gate_rel_db=rms_gate_rel_db,
            rms_gate_abs_db=rms_gate_abs_db,
            min_voiced_frames=min_voiced_frames,
            model=model,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Align lengths to the shorter curve if stem lengths differed by 1-2 samples
    n = min(vocal_curve.times_s.shape[0], violin_curve.times_s.shape[0])
    if vocal_curve.times_s.shape[0] != n:
        vocal_curve = PitchCurve(
            times_s=vocal_curve.times_s[:n],
            f0_hz=vocal_curve.f0_hz[:n],
            cents=vocal_curve.cents[:n],
            voiced=vocal_curve.voiced[:n],
            tonic_hz=vocal_curve.tonic_hz,
            sample_rate=vocal_curve.sample_rate,
            hop_size=vocal_curve.hop_size,
        )
    if violin_curve.times_s.shape[0] != n:
        violin_curve = PitchCurve(
            times_s=violin_curve.times_s[:n],
            f0_hz=violin_curve.f0_hz[:n],
            cents=violin_curve.cents[:n],
            voiced=violin_curve.voiced[:n],
            tonic_hz=violin_curve.tonic_hz,
            sample_rate=violin_curve.sample_rate,
            hop_size=violin_curve.hop_size,
        )

    return vocal_curve, violin_curve

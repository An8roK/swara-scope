"""Dual-voice continuous f0 extraction via torchfcpe and tonic-normalized cents."""

from __future__ import annotations

import gc
import io
from contextlib import redirect_stdout
from dataclasses import dataclass

import numpy as np
import torch

from core.ingest.loader import resample_audio

FCPE_SAMPLE_RATE = 16000
FCPE_HOP_SIZE = 160  # 10 ms frame step at 16 kHz
FCPE_DECODER_MODE = "local_argmax"
DEFAULT_F0_MIN = 70.0
DEFAULT_F0_MAX = 1200.0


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
    win_size: int = 1024,
) -> np.ndarray:
    """Compute per-frame RMS level in dBFS aligned with FCPE frames."""
    pad = win_size // 2
    padded = np.pad(mono_16k, (pad, pad), mode="reflect")
    rms = np.empty(n_frames, dtype=np.float64)
    n_pad = padded.shape[0]
    for idx in range(n_frames):
        start = idx * hop_size
        end = min(start + win_size, n_pad)
        frame = padded[start:end]
        rms[idx] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
    return 20.0 * np.log10(rms + 1e-12)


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
    rms_gate_rel_db: float = -42.0,
    rms_gate_abs_db: float = -55.0,
    model=None,
) -> PitchCurve:
    """Extract a continuous 10 ms pitch contour using ``torchfcpe``.

    Configures ``sr=16000``, ``hop_size=160`` (10 ms), ``decoder_mode='local_argmax'``,
    ``f0_min=70``, ``f0_max=1200`` by default so both male vocal and upper-register
    Carnatic violin are tracked accurately.
    """
    if tonic_hz <= 0:
        raise ValueError(f"tonic_hz must be positive, got {tonic_hz}")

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
        # Normalize peak amplitude to keep FCPE mel confidence threshold stable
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
            # Call underlying model directly via infer without clamping f0_max before masking
            # so out-of-range frames (> f0_max) are cleanly marked unvoiced rather than pinned.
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

    # Energy gating prevents FCPE from hallucinating pitch on near-silent separation residuals
    rms_db = _compute_frame_rms_db(mono_16k, n_frames, hop_size=FCPE_HOP_SIZE)
    peak_rms_db = float(np.max(rms_db)) if rms_db.size else -120.0
    energy_gate = (rms_db >= max(rms_gate_abs_db, peak_rms_db + rms_gate_rel_db))

    voiced = (raw_f0 >= float(f0_min)) & (raw_f0 <= float(f0_max)) & energy_gate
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
    rms_gate_rel_db: float = -42.0,
) -> tuple[PitchCurve, PitchCurve]:
    """Extract aligned Vocal and Violin/Flute continuous pitch curves sharing one FCPE load."""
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

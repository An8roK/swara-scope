# SwaraScope

**SwaraScope** (`v0.1`) is a headless, dual-voice microtonal pitch and *gamaka* analysis engine for Carnatic music, tuned for local consumer GPUs (NVIDIA RTX 3060 Laptop GPU — 6 GB VRAM / 16 GB RAM).

- **Repository:** [github.com/An8roK/swara-scope](https://github.com/An8roK/swara-scope)
- **Scope (`v0.1`):** UI-agnostic DSP/ML core (`core/`), FastAPI + Dark Oscilloscope Interactive Workbench (`app/`), synthetic ground-truth verification, and end-to-end GPU smoke benchmarking.

## Architecture

```text
swara-scope/
├── app/              # FastAPI backend + Dark Oscilloscope Workbench (Swara-Canvas, KDE, Phase Portrait, Stem Mixer)
│   ├── main.py
│   ├── api.py
│   ├── analysis.py
│   └── static/       # index.html, styles.css, canvas.js, audio.js, microscope.js
├── core/
│   ├── ingest/       # Clip-first YouTube downloader (yt-dlp --download-sections + ffmpeg) & WAV loader
│   ├── separation/   # Sequential VRAM-guarded BS-Roformer -> Demucs percussion removal -> tanpura comb attenuation
│   ├── pitch/        # Automatic shruti (tonic) lock + dual-voice torchfcpe (16 kHz, 10 ms hop, 70-1200 Hz)
│   ├── gamaka/       # Savitzky-Golay pitch kinematics, kampita oscillation metrics, & banded DTW shadowing lag
│   └── cache/        # SHA-256 content-addressed artifact store (FLAC/WAV stems, Parquet curves, JSON metadata)
├── scripts/
│   └── smoke_test_clip.py
└── tests/
    ├── test_architecture_purity.py
    ├── test_synthetic_gamaka.py
    └── test_app_api.py
```

### RTX 3060 VRAM Guardrails (< 5.5 GB Peak)

1. **Stage 1 (Vocal vs. Instrumental):** `model_bs_roformer_ep_317_sdr_12.9755.ckpt` via `audio-separator` in FP16 autocast with `batch_size=1`, followed by explicit `del` + `gc.collect()` + `torch.cuda.empty_cache()`.
2. **Stage 2 (Percussion Removal):** Sequential Demucs v4 (`htdemucs.yaml`) on the Instrumental stem to strip mridangam/ghatam percussion, followed by explicit model release and cache purge.
3. **Stage 3 (Tanpura Drone Attenuation):** Tonic-locked, stationarity-aware harmonic comb spectral suppression (CPU DSP, 0 VRAM) to isolate the monophonic Violin/Flute stem.
4. **Stage 4 (Dual-Voice Pitch):** `torchfcpe` (`sr=16000`, `hop_size=160` [10 ms], `decoder_mode='local_argmax'`, `f0_min=70`, `f0_max=1200`) converted to tonic-normalized cents $c(t) = 1200 \log_2(f_0(t) / f_{\text{tonic}})$.

## Quickstart

Run unit & synthetic ground-truth tests:

```powershell
.venv\Scripts\pytest.exe -v
```

Run an end-to-end GPU smoke test on a YouTube slice:

```powershell
.venv\Scripts\python.exe scripts/smoke_test_clip.py `
  --url "https://www.youtube.com/watch?v=-MJ06Vu688k" `
  --start 00:00:28 `
  --end 00:01:15
```

Optional overrides: `--tonic-hz 138.59` or `--kattai "1.5"`.

Launch the **SwaraScope Interactive Visual Workbench** locally:

```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

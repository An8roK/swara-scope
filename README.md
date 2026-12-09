# SwaraScope (`v0.7.1`)

**SwaraScope** is a headless, dual-voice microtonal pitch, *gamaka*, and raga-analytics workbench for Carnatic music—built around a strictly pure NumPy/SciPy DSP core (`core/`) and a FastAPI + Dark Oscilloscope visual workbench (`app/`), tuned for local consumer GPUs (`< 5.5 GiB` peak VRAM) with seamless CPU fallback and a lean read-only Cloud Run showcase mode.

- **Repository:** [github.com/An8roK/swara-scope](https://github.com/An8roK/swara-scope)
- **Milestone:** `v0.7.1` — Complete end-to-end DSP, Raga Intelligence, Structural Discovery, Active Practice Lab, Unsupervised Archetype Explorer, Champion-vs-Challenger ML Pipeline, and Read-Only Cloud Run Showcase Deployment.

---

## Core Capabilities

1. **Dual-Stage Source Separation & Pure-DSP Voice/Instrument Attribution:**
   - Clip-first YouTube ingestion (`yt-dlp --download-sections` + automatic `yt-dlp` / oEmbed title resolution; never downloads full concerts).
   - Sequential VRAM-guarded **BS-Roformer** vocal isolation → **Demucs v4** (`htdemucs`) percussion stripping → tonic-locked **tanpura comb drone attenuation** → dual-voice **torchfcpe** (`10 ms` hop, `70–1200 Hz`) pitch extraction.
   - Pure-DSP non-destructive phrase routing (`core/voice_attribution.py`): forward `Vocal ↔ Violin` solo-bleed recovery, reverse `Vocal → Accompaniment` ghost-bleed suppression (narrowband `k=1..4` harmonic energy gating), `Vocal / Flute` & `Vocal / Veena` jugalbandi roles, `Veena / Violin` plucked-envelope routing, and `Flute / Violin` fundamental-ratio routing, plus manual span-flip overrides.

2. **Dual-Ribbon Swara-Canvas, Synced KDE & Cross-Treatise Gamaka Microscope:**
   - Dynamic multi-octave headroom (`-1400¢` to `+3800¢`) covering *mandra*, *madhya*, *tara*, and *ati-tara sthayi* with priority-ordered Y-axis tick de-crowding (`S` → `P` → active raga swaras).
   - Live shruti calibration (`±1¢` / `±10¢` nudges without re-running separation), synced multi-octave & periodic 1-octave folded KDE, phase-portrait velocity orbits, and cross-treatise nomenclature lenses (`Unified`, `Sangita Ratnakara`, `Dasavidha`, `Sangita Sampradaya Pradarsini`).

3. **Raga Intelligence Engine & Dual-Voice Interplay:**
   - Comprehensive **137-raga catalog** (all 72 canonical Melakartas + 64 concert Janyas including *Nalinakanthi* + Chromatic) with searchable UI picker.
   - *Kampita*-suppressed macro-velocity directional KDE (`Ascent vs. Descent`), circular-Voronoi swara micro-profiles (`Center Δ`, `Asc–Desc Δ`, `IQR`, `Residence %`), `K × K` *sanchara* transition heatmaps with clickable top trigrams, 10-second tonic drift monitor, and sliding velocity cross-correlation + Sakoe-Chiba DTW shadowing-lag interplay ribbons.

4. **Structural Discovery (Motif Finder, Sangati Stack & Phase-Portrait Ghosting):**
   - Query-normalized, slope-constrained (`{(1,1), (2,1), (1,2)}`) octave-invariant Subsequence DTW motif search (`core/motif_search.py`) preventing stall dilution on held swaras.
   - Collapsible **Sangati Evolution Stack** (similarity vs. chronological sort, aligned `0–100%` contour overlay, span-expansion telemetry) and **Phase-Portrait Ghosting** (`Pin Ghost` / `Clear Ghost` differential overlay).

5. **Active Practice Lab:**
   - Pitch-preserving slow-down (`0.5×`–`1.0×`), A–B loop & Call-and-Response silent gaps, Web Audio synchronized stem mixer (`Mix / Vocal / Violin / Drone` with 35 ms drift guard), and real-time tonic-aware YIN mic shadowing (`app/static/mic_tracker.js`) scored by banded full-sequence DTW (`core/practice_eval.py`).

6. **Unsupervised Gamaka Archetype Explorer & Champion-vs-Challenger ML Pipeline (`v0.7.0`):**
   - Two-stage **UMAP + HDBSCAN** manifold discovery with pure NumPy/SciPy **PCA + Ward** toggle, **All 25** vs. **Pitch-Only (19)** instrument-invariant feature spaces, atomic disk-cached per-clip spans (`.cache/<clip_id>/spans_cache.json`), 3-medoid click-to-audition cards, and a non-duplicate **Bulk-Verify (`prob >= 0.70`)** bridge to `data/annotations.jsonl`.
   - **Champion-vs-Challenger ML (`v0.7.0`):** Combines 19 pitch kinematics + 6 chronological neighbor-context features (`core/gamaka_ml_features.py`) in leak-free `StratifiedGroupKFold` (`video_id`-grouped) cross-validation (`app/ml/gamaka_classifier.py`). Rules (`v0.2.1`) stay the default Champion; ML runs strictly as an opt-in soft-probability Challenger lens (`?classifier=ml`) with a prioritized **Top-25 Highest-Entropy Audit Queue**.

---

## Architecture

`core/` is strictly UI- and ML-framework-free (stdlib, `numpy`, `scipy`, and `core/` only), enforced automatically by `tests/test_architecture_purity.py`.

```text
swara-scope/
├── core/                      # Pure headless DSP & mathematical analytics (zero FastAPI/sklearn/UI)
│   ├── ingest/                # Clip-first YouTube section downloader & WAV loader
│   ├── separation/            # VRAM-guarded BS-Roformer -> Demucs v4 -> tanpura comb filter
│   ├── pitch/                 # Automatic shruti lock + dual-voice torchfcpe
│   ├── gamaka/                # 137-raga registry, Savitzky-Golay kinematics, Viterbi segmentation, 25 span features
│   ├── cache/                 # SHA-256 content-addressed artifact store
│   ├── raga_analytics.py      # Directional periodic KDE, swara micro-profiles, sanchara matrix, tonic drift
│   ├── interplay.py           # Sliding velocity cross-correlation & Sakoe-Chiba DTW shadowing tracker
│   ├── motif_search.py        # Slope-constrained query-normalized Subsequence DTW motif finder
│   ├── practice_eval.py       # Banded full-sequence DTW practice attempt evaluator
│   ├── voice_attribution.py   # Forward/reverse bleed suppression & Veena/Flute/Jugalbandi routing
│   ├── gamaka_clusters.py     # Pure NumPy/SciPy matrix prep, PCA+Ward, cluster signatures & medoids
│   └── gamaka_ml_features.py  # Pure 25-feature contextual pitch-kinematic builder (19 pitch + 6 context)
├── app/                       # FastAPI backend + Dark Oscilloscope Workbench
│   ├── main.py                # Application factory & static asset serving
│   ├── api.py                 # REST endpoints (/clips, /analysis, /raga_profile, /interplay, /motif_search, /practice_eval, /clusters, /ml)
│   ├── analysis.py            # Caching, disk span hydration, attribution orchestration, ML overlay
│   ├── annotations.py         # Append-only JSONL active-learning annotation store
│   ├── ml/                    # ML engines isolated from core/ (cluster_engine.py, gamaka_classifier.py)
│   └── static/                # index.html, styles.css, canvas.js, audio.js, mic_tracker.js, clusters.js, microscope.js
├── scripts/                   # CLI diagnostics & smoke benchmarks
└── tests/                     # Unit, synthetic ground-truth, API round-trip & architecture purity tests
```

---

## Quickstart (Windows Local)

Run the full test suite (including `test_architecture_purity.py`):

```powershell
.venv\Scripts\pytest.exe -v
```

Launch the **SwaraScope Interactive Visual Workbench** locally:

```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

Optional CLI smoke test on a YouTube slice:

```powershell
.venv\Scripts\python.exe scripts/smoke_test_clip.py `
  --url "https://www.youtube.com/watch?v=-MJ06Vu688k" `
  --start 00:00:28 `
  --end 00:01:15
```

---

## Resuming ML Work Later

When you return to expand the verified gamaka dataset and push the ML Challenger past the v0.2.1 Rules Champion:

1. **Open the Active-Learning Resume Queue:** Open **Archetype Explorer → ML Benchmark & Audit Queue** in the Workbench (or inspect `GET /api/ml/status` / `data/models/gamaka_eval_report.json`). Click any of the **Top 25 Highest-Entropy Uncertain Spans** to jump straight to that clip, audition it, and verify/relabel it into `data/annotations.jsonl`.
2. **Broaden Instrument & Ornament Coverage:** Prioritize labeling underrepresented ornament classes (`etrajaru`, `irakkajaru`, `sphurita`, `andolita`, `nokku`) and non-vocal instruments (`violin`, `veena`, `flute`) so `StratifiedGroupKFold` evaluates true cross-artist, cross-instrument generalization.
3. **Re-Benchmark & Promotion Gate:** Click **Train / Refresh Challenger** (`POST /api/ml/train`). Promotion from opt-in Challenger (`?classifier=ml`) to default Champion requires:
   - Out-of-fold `Δ Macro-F1 >= +0.03` over `heuristic_v021` on leak-free `video_id`-grouped CV,
   - Across `>= 3` independent video groups and `>= 3` eligible classes (`>= 5` verified spans per class).
4. **Local Data Hygiene:** `.cache/`, `models/`, `data/models/`, `deploy_bundle/`, `data/annotations.jsonl`, `data/voice_overrides.jsonl`, and `data/instrument_overrides.jsonl` are gitignored so personal labeling sessions and binary checkpoints stay local.

---

## Cloud Run Public Showcase Deployment

Build a non-destructive, compacted 34-clip bundle in `deploy_bundle/` (96 kbps MP3 playback stems, portable attributed/span disk caches, trained ML challenger, and pre-baked UMAP clusters) without modifying `.cache/` or `data/`:

```powershell
.venv\Scripts\python.exe scripts/build_showcase_bundle.py
```

Deploy directly to Google Cloud Run (CPU-only lean container, `SWARASCOPE_PUBLIC_DEMO=1`, read-only showcase guardrail):

```powershell
gcloud run deploy swarascope-showcase `
  --source . `
  --region us-central1 `
  --memory 2Gi `
  --cpu 2 `
  --allow-unauthenticated
```

Or preview the public read-only showcase locally against `deploy_bundle/`:

```powershell
$env:SWARASCOPE_PUBLIC_DEMO="1"
$env:SWARASCOPE_CACHE_DIR="deploy_bundle/cache"
$env:SWARASCOPE_DATA_DIR="deploy_bundle/data"
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8080
```

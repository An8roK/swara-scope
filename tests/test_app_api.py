"""FastAPI TestClient tests for the SwaraScope v0.1 Interactive Visual Workbench."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.analysis import FOLDED_KDE_GRID_CENTS, compute_folded_kde, compute_folded_kde_payload
from app.main import REPO_ROOT, create_app
from core.cache import CacheStore, compute_run_key
from core.gamaka import compute_pitch_kinematics
from core.pitch import PitchCurve

SR = 44100
FIXTURE_TONIC_HZ = 138.59


@pytest.fixture(scope="module")
def fixture_cache_and_client(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, TestClient]:
    """Build a self-contained cached clip fixture with FLAC stems, Parquet curves & JSON metadata."""
    cache_root = tmp_path_factory.mktemp("swarascope_api_cache")
    store = CacheStore(cache_root)
    run_key = compute_run_key({"fixture": "api_workbench_test", "tonic_hz": FIXTURE_TONIC_HZ})

    duration_s = 4.0
    n_samples = int(duration_s * SR)
    t_audio = np.arange(n_samples, dtype=np.float64) / float(SR)

    vocal_wav = (0.45 * np.sin(2.0 * np.pi * FIXTURE_TONIC_HZ * t_audio)).astype(np.float32)
    violin_wav = (0.35 * np.sin(2.0 * np.pi * (FIXTURE_TONIC_HZ * 1.25) * t_audio)).astype(np.float32)
    mix_wav = (0.5 * vocal_wav + 0.5 * violin_wav).astype(np.float32)

    store.save_stem(run_key, "mix", mix_wav, SR, audio_format="flac")
    store.save_stem(run_key, "vocal", vocal_wav, SR, audio_format="flac")
    store.save_stem(run_key, "violin", violin_wav, SR, audio_format="flac")

    # Build deterministic 10 ms pitch curves with a 5.5 Hz +/-85c kampita and 250 ms shadowing lag
    times = np.arange(0.0, duration_s + 1e-9, 0.01, dtype=np.float64)
    v_voiced = (times >= 0.2) & (times <= 3.5)
    a_voiced = (times >= 0.45) & (times <= 3.75)

    v_cents = np.where(v_voiced, 300.0 + 85.0 * np.sin(2.0 * np.pi * 5.5 * (times - 0.2)), np.nan)
    a_cents = np.where(a_voiced, 300.0 + 85.0 * np.sin(2.0 * np.pi * 5.5 * (times - 0.45)), np.nan)

    v_f0 = np.where(v_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(v_cents) / 1200.0), np.nan)
    a_f0 = np.where(a_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(a_cents) / 1200.0), np.nan)

    vocal_curve = PitchCurve(times_s=times, f0_hz=v_f0, cents=v_cents, voiced=v_voiced, tonic_hz=FIXTURE_TONIC_HZ)
    violin_curve = PitchCurve(times_s=times, f0_hz=a_f0, cents=a_cents, voiced=a_voiced, tonic_hz=FIXTURE_TONIC_HZ)

    v_kin = compute_pitch_kinematics(times, v_cents, v_voiced)
    a_kin = compute_pitch_kinematics(times, a_cents, a_voiced)
    store.save_pitch_curves(run_key, vocal_curve, violin_curve, vocal_kinematics=v_kin, violin_kinematics=a_kin)

    store.save_metadata(
        run_key,
        {
            "created_utc": "2026-12-08T00:00:00+00:00",
            "source": {
                "url": "https://www.youtube.com/watch?v=-MJ06Vu688k",
                "wav": None,
                "start_s": 28.0,
                "end_s": 32.0,
                "duration_s": duration_s,
                "sample_rate": SR,
            },
            "tonic": {
                "tonic_hz": FIXTURE_TONIC_HZ,
                "note_name": "C#3",
                "kattai": "1.5 kattai (C#)",
                "cent_offset_from_12tet": 0.0,
                "confidence": 0.95,
                "method": "fixture",
            },
            "pitch_coverage": {
                "frames": int(times.shape[0]),
                "vocal_voiced_pct": round(vocal_curve.voiced_percent, 2),
                "violin_voiced_pct": round(violin_curve.voiced_percent, 2),
            },
            "gamaka": {
                "shadowing_lag_ms": 250.0,
                "shadowing_dtw_distance_cents": 10.0,
            },
        },
    )

    app = create_app(
        cache_dir=cache_root,
        model_dir=cache_root / "models",
        ml_model_dir=cache_root / "ml_models",
        annotations_path=cache_root / "annotations.jsonl",
        voice_overrides_path=cache_root / "voice_overrides.jsonl",
        instrument_overrides_path=cache_root / "instrument_overrides.jsonl",
    )
    client = TestClient(app)
    return cache_root, run_key, client


def test_root_and_static_assets(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, _, client = fixture_cache_and_client

    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "SwaraScope" in res.text
    assert "v0.7.1" in res.text
    assert "3060" not in res.text
    assert "publicDemoBadge" in res.text
    assert "classifierMlBtn" in res.text
    assert "mlTrainBtn" in res.text
    assert "mlUncertainQueueWrap" in res.text
    assert "ragaSearchInput" in res.text
    assert "ragaPickerMenu" in res.text
    assert "leadInstrumentSelect" in res.text
    assert "accompInstrumentSelect" in res.text
    assert 'value="flute"' in res.text
    assert "clusterExplorerDrawer" in res.text
    assert "data-cluster-features" in res.text
    assert "clusterScatterCanvas" in res.text
    assert "autoReattributeBtn" in res.text
    assert "flipVoiceBtn" in res.text
    assert "swaraCanvas" in res.text
    assert "kdeCanvas" in res.text
    assert "interplayCanvas" in res.text
    assert "interplayStrip" in res.text
    assert "findSimilarBtn" in res.text
    assert "sangatiStackDrawer" in res.text
    assert "practiceLabDrawer" in res.text
    assert "loopToggleBtn" in res.text
    assert "recordShadowBtn" in res.text
    assert "pinGhostBtn" in res.text
    assert "phaseCanvas" in res.text
    assert "Folded 1-Oct" in res.text
    assert "Ascent vs. Descent" in res.text
    assert "ragaIntelDrawer" in res.text
    assert "Fold Oct" in res.text
    assert "Ratnakara" in res.text
    assert "Dasavidha" in res.text
    assert "ornamentPillsRow" in res.text
    assert "annotationBar" in res.text

    tax_res = client.get("/api/taxonomy")
    assert tax_res.status_code == 200
    tax = tax_res.json()
    assert tax["count"] == 25
    assert len(tax["lenses"]) == 4
    assert len(tax["macro_states"]) == 6
    assert all(p["primitive_id"] != "dhatu" for p in tax["primitives"])

    for asset in ("styles.css", "canvas.js", "audio.js", "mic_tracker.js", "microscope.js", "favicon.svg"):
        asset_res = client.get(f"/static/{asset}")
        assert asset_res.status_code == 200, f"Static asset {asset} failed with {asset_res.status_code}"
        assert len(asset_res.content) > 100

    fav_res = client.get("/favicon.ico")
    assert fav_res.status_code == 200
    assert "svg" in fav_res.headers["content-type"]
    assert b"<svg" in fav_res.content


def test_folded_kde_periodic_boundary_wrap() -> None:
    """Periodic folded KDE wraps cleanly across 0c/1200c without edge density drop-off."""
    # Place equal-weight clusters at 0c (straddling -6c..+6c & 1194c..1206c) and at 600c
    rng = np.random.default_rng(42)
    sa_cluster = np.concatenate(
        [
            rng.normal(0.0, 5.0, size=200),
            rng.normal(1200.0, 5.0, size=200),
            rng.normal(2400.0, 5.0, size=200),
        ]
    )
    ma_cluster = rng.normal(600.0, 5.0, size=600)
    cents = np.concatenate([sa_cluster, ma_cluster])
    voiced = np.ones_like(cents, dtype=bool)

    density = compute_folded_kde(cents, voiced, sigma_cents=12.0)
    assert density.shape == FOLDED_KDE_GRID_CENTS.shape
    assert density.shape[0] == 241
    assert density[0] == pytest.approx(density[-1], abs=1e-9)

    mid_idx = int(np.argmin(np.abs(FOLDED_KDE_GRID_CENTS - 600.0)))
    # Periodic boundary at 0c/1200c must retain full peak height comparable to interior 600c peak
    assert density[0] >= 0.92 * density[mid_idx], (
        f"Periodic edge drop-off detected: density[0]={density[0]:.4f} vs density[600]={density[mid_idx]:.4f}"
    )
    assert density[-1] >= 0.92 * density[mid_idx]

    # Verify circular swara_peaks delta_cents around tonic S (0c/1200c wrap)
    v_cents = np.full(120, -3.0)  # wraps to 1197c
    a_cents = np.full(120, 1204.0)  # wraps to +4c
    folded = compute_folded_kde_payload(v_cents, np.ones(120, dtype=bool), a_cents, np.ones(120, dtype=bool))
    sa_peaks = [p for p in folded["swara_peaks"] if p["swara"] == "S"]
    assert len(sa_peaks) == 1
    assert sa_peaks[0]["vocal_offset_cents"] == pytest.approx(-3.0, abs=1.0)
    assert sa_peaks[0]["violin_offset_cents"] == pytest.approx(4.0, abs=1.0)
    assert sa_peaks[0]["delta_cents"] == pytest.approx(7.0, abs=1.5)


def test_list_clips_and_analysis_with_live_tonic_nudge(
    fixture_cache_and_client: tuple[Path, str, TestClient],
) -> None:
    _, clip_id, client = fixture_cache_and_client

    res_list = client.get("/api/clips")
    assert res_list.status_code == 200
    payload = res_list.json()
    assert payload["count"] == 1
    clip = payload["clips"][0]
    assert clip["clip_id"] == clip_id
    assert clip["display_label"].startswith("[00:28–00:32]")
    assert clip["kattai"] == "1.5 kattai (C#)"
    assert clip["duration_s"] == pytest.approx(4.0)

    # Full analysis
    res_base = client.get(f"/api/clips/{clip_id}/analysis")
    assert res_base.status_code == 200
    base = res_base.json()
    assert len(base["time_s"]) == 401
    assert len(base["vocal"]["cents"]) == 401
    assert len(base["vocal"]["rms"]) == 401
    assert len(base["vocal"]["confidence"]) == 401
    assert len(base["kde"]["grid_cents"]) == len(base["kde"]["vocal_density"])
    assert max(base["kde"]["vocal_density"]) == pytest.approx(1.0, abs=1e-3)
    assert "folded_kde" in base
    fk = base["folded_kde"]
    assert len(fk["grid_cents"]) == 241
    assert fk["grid_cents"][0] == 0.0 and fk["grid_cents"][-1] == 1200.0
    assert len(fk["vocal_density"]) == 241 and len(fk["violin_density"]) == 241
    assert len(fk["swara_peaks"]) >= 1
    assert {"swara", "nominal_cents", "vocal_peak_cents", "violin_peak_cents", "delta_cents"}.issubset(
        fk["swara_peaks"][0].keys()
    )
    assert len(base["vocal_states"]) == 401
    assert len(base["violin_states"]) == 401
    assert "vocal" in base["gamaka_summary"] and "violin" in base["gamaka_summary"]
    assert len(base["gamaka_events"]) >= 2
    assert {"primitive_id", "macro_state", "treatise_labels", "is_misrita", "swaras_crossed", "total_span_cents", "label_source"}.issubset(
        base["gamaka_events"][0].keys()
    )
    assert base["gamaka_events"][0]["confidence"] is None
    assert base["raga"] == "shanmukhapriya"
    assert base["available_stems"] == ["mix", "vocal", "violin"]

    # Explicit ?raga=thodi query parameter
    res_thodi = client.get(f"/api/clips/{clip_id}/analysis", params={"raga": "thodi"})
    assert res_thodi.status_code == 200
    assert res_thodi.json()["raga"] == "thodi"

    # Live shruti nudge (+100 cents higher tonic => cents should shift by -100 cents)
    nudged_tonic_hz = FIXTURE_TONIC_HZ * (2.0 ** (100.0 / 1200.0))
    res_nudge = client.get(f"/api/clips/{clip_id}/analysis", params={"tonic_hz": nudged_tonic_hz})
    assert res_nudge.status_code == 200
    nudged = res_nudge.json()
    assert nudged["tonic"]["effective_hz"] == pytest.approx(nudged_tonic_hz, rel=1e-3)

    # Compare a voiced interior frame (index 100 = 1.00s)
    c_base = base["vocal"]["cents"][100]
    c_nudged = nudged["vocal"]["cents"][100]
    assert c_base is not None and c_nudged is not None
    assert (c_nudged - c_base) == pytest.approx(-100.0, abs=0.2)

    # Downsampled query
    res_ds = client.get(f"/api/clips/{clip_id}/analysis", params={"max_points": 150})
    assert res_ds.status_code == 200
    assert len(res_ds.json()["time_s"]) <= 150


def test_phrase_metrics_endpoint(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, clip_id, client = fixture_cache_and_client

    res = client.post(
        f"/api/clips/{clip_id}/phrase_metrics",
        json={"start_s": 0.5, "end_s": 3.4, "tonic_hz": FIXTURE_TONIC_HZ},
    )
    assert res.status_code == 200
    m = res.json()

    assert abs(m["vocal"]["kampita_rate_hz"] - 5.5) <= 0.2
    assert m["vocal"]["kampita_excursion_cents"] > 140.0
    assert m["vocal"]["peak_to_peak_cents"] == pytest.approx(m["vocal"]["kampita_excursion_cents"])
    assert m["vocal"]["phrase_span_cents"] > 100.0
    assert m["vocal"]["anchor_cents"] is not None
    assert m["vocal"]["crest_cents"] > m["vocal"]["trough_cents"]
    assert len(m["vocal"]["phase_portrait"]) > 50
    assert {"t", "c", "dc_dt"}.issubset(m["vocal"]["phase_portrait"][0].keys())
    assert len(m["kde"]["vocal_density"]) == len(m["kde"]["grid_cents"])
    assert "folded_kde" in m
    assert len(m["folded_kde"]["grid_cents"]) == 241
    assert len(m["folded_kde"]["swara_peaks"]) >= 1
    assert "phrase_gamaka_summary" in m and "phrase_events" in m
    assert len(m["phrase_events"]) >= 1
    assert m["shadowing"]["lag_ms"] == pytest.approx(250.0, abs=25.0)

    # Invalid window returns 422
    bad = client.post(
        f"/api/clips/{clip_id}/phrase_metrics",
        json={"start_s": 3.0, "end_s": 2.0},
    )
    assert bad.status_code == 422


def test_audio_streaming_and_http_range_206(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    cache_root, clip_id, client = fixture_cache_and_client
    mix_disk = (cache_root / clip_id / "stems" / "mix.flac").read_bytes()

    # Full 200 stream for original, vocal, violin
    for stem in ("original", "vocal", "violin"):
        res_full = client.get(f"/api/clips/{clip_id}/audio/{stem}")
        assert res_full.status_code == 200
        assert res_full.headers["accept-ranges"] == "bytes"
        assert "audio/flac" in res_full.headers["content-type"]
        assert len(res_full.content) > 0

    # Partial 206 Range request
    res_part = client.get(
        f"/api/clips/{clip_id}/audio/original",
        headers={"Range": "bytes=0-1023"},
    )
    assert res_part.status_code == 206
    assert res_part.headers["content-range"] == f"bytes 0-1023/{len(mix_disk)}"
    assert int(res_part.headers["content-length"]) == 1024
    assert res_part.content == mix_disk[:1024]

    # Suffix 206 Range request
    res_tail = client.get(
        f"/api/clips/{clip_id}/audio/original",
        headers={"Range": "bytes=-256"},
    )
    assert res_tail.status_code == 206
    assert len(res_tail.content) == 256
    assert res_tail.content == mix_disk[-256:]

    # Out-of-bounds Range -> 416
    res_oob = client.get(
        f"/api/clips/{clip_id}/audio/original",
        headers={"Range": f"bytes={len(mix_disk) + 100}-"},
    )
    assert res_oob.status_code == 416

    # Invalid stem -> 404
    assert client.get(f"/api/clips/{clip_id}/audio/mridangam").status_code == 404

    # v0.5.0 query-param FileResponse audio endpoint: GET /api/clips/{clip_id}/audio?stem=mix
    q_full = client.get(f"/api/clips/{clip_id}/audio", params={"stem": "mix"})
    assert q_full.status_code == 200
    assert len(q_full.content) == len(mix_disk)

    q_part = client.get(
        f"/api/clips/{clip_id}/audio",
        params={"stem": "mix"},
        headers={"Range": "bytes=0-511"},
    )
    assert q_part.status_code == 206
    assert len(q_part.content) == 512
    assert q_part.content == mix_disk[:512]

    # Invalid stem name -> 400
    assert client.get(f"/api/clips/{clip_id}/audio", params={"stem": "mridangam"}).status_code == 400
    # Valid stem name absent on disk -> 404
    assert client.get(f"/api/clips/{clip_id}/audio", params={"stem": "drone"}).status_code == 404
    # Unknown clip -> 404
    assert client.get("/api/clips/unknown_clip_9999/audio", params={"stem": "mix"}).status_code == 404


def test_annotations_store_endpoints_and_deduplication(
    fixture_cache_and_client: tuple[Path, str, TestClient],
) -> None:
    cache_root, clip_id, client = fixture_cache_and_client

    # Initial empty state
    r_empty = client.get("/api/annotations/summary")
    assert r_empty.status_code == 200
    assert r_empty.json()["total"] == 0

    # Save first confirmed annotation
    r1 = client.post(
        "/api/annotations",
        json={
            "clip_id": clip_id,
            "voice": "vocal",
            "start_s": 0.5,
            "end_s": 2.0,
            "tonic_hz": FIXTURE_TONIC_HZ,
            "raga": "shanmukhapriya",
            "predicted_primitive": "kampita",
            "true_label": "kampita",
            "status": "confirmed",
            "notes": "clean kampita",
        },
    )
    assert r1.status_code == 201
    p1 = r1.json()
    assert p1["annotation"]["status"] == "confirmed"
    assert len(p1["annotation"]["features"]) == 25
    assert all(math.isfinite(v) for v in p1["annotation"]["features"].values())
    assert p1["summary"]["total"] == 1
    assert p1["summary"]["agreement_rate"] == 1.0

    # Relabel the exact same span -> latest verdict wins on deduplication
    r2 = client.post(
        "/api/annotations",
        json={
            "clip_id": clip_id,
            "voice": "vocal",
            "start_s": 0.5,
            "end_s": 2.0,
            "tonic_hz": FIXTURE_TONIC_HZ,
            "raga": "shanmukhapriya",
            "predicted_primitive": "kampita",
            "true_label": "vali_kurula",
            "status": "relabeled",
        },
    )
    assert r2.status_code == 201

    # Add a second distinct span (confirmed)
    r3 = client.post(
        "/api/annotations",
        json={
            "clip_id": clip_id,
            "voice": "violin",
            "start_s": 0.6,
            "end_s": 2.1,
            "tonic_hz": FIXTURE_TONIC_HZ,
            "raga": "shanmukhapriya",
            "predicted_primitive": "kampita",
            "true_label": "kampita",
            "status": "confirmed",
        },
    )
    assert r3.status_code == 201

    r_list = client.get("/api/annotations", params={"clip_id": clip_id})
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["total"] == 2
    assert data["confirmed"] == 1
    assert data["relabeled"] == 1

    r_sum = client.get("/api/annotations/summary")
    assert r_sum.status_code == 200
    summ = r_sum.json()
    assert summ["total"] == 2
    assert summ["agreement_rate"] == pytest.approx(0.5)
    assert summ["confusion_matrix"]["kampita"]["kampita"] == 1
    assert summ["confusion_matrix"]["kampita"]["vali_kurula"] == 1
    assert (cache_root / "annotations.jsonl").is_file()


def test_raga_profile_endpoint(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, clip_id, client = fixture_cache_and_client

    for voice in ("vocal", "violin"):
        res = client.get(
            f"/api/clips/{clip_id}/raga_profile",
            params={"raga": "shanmukhapriya", "voice": voice},
        )
        assert res.status_code == 200
        payload = res.json()
        # Strict JSON finiteness check (zero NaN/Inf)
        json.dumps(payload, allow_nan=False)

        assert payload["clip_id"] == clip_id
        assert payload["raga"] == "shanmukhapriya"
        assert payload["voice"] == voice
        assert len(payload["kde_grid_cents"]) == 600
        assert len(payload["kde_all"]) == 600
        assert len(payload["kde_ascent"]) == 600
        assert len(payload["kde_descent"]) == 600
        assert sum(payload["kde_all"]) * 2.0 == pytest.approx(1.0, abs=1e-4)
        assert len(payload["swara_profiles"]) == 7
        assert {"swara", "rail_cents", "n_frames", "residence_pct", "mode_offset_cents", "dir_shift_cents", "footprint_iqr_cents"}.issubset(
            payload["swara_profiles"][0].keys()
        )
        assert {"swaras", "counts", "probs", "top_trigrams"}.issubset(payload["sanchara"].keys())
        assert isinstance(payload["tonic_drift"], list)

    # Chromatic fallback is valid
    res_chrom = client.get(f"/api/clips/{clip_id}/raga_profile", params={"raga": "chromatic", "voice": "vocal"})
    assert res_chrom.status_code == 200
    assert len(res_chrom.json()["swara_profiles"]) == 12

    # Invalid voice -> 400
    bad_voice = client.get(f"/api/clips/{clip_id}/raga_profile", params={"raga": "shanmukhapriya", "voice": "flute"})
    assert bad_voice.status_code == 400

    # Unrecognized raga -> 400
    bad_raga = client.get(f"/api/clips/{clip_id}/raga_profile", params={"raga": "not_a_real_raga", "voice": "vocal"})
    assert bad_raga.status_code == 400

    # Unknown clip -> 404
    missing = client.get("/api/clips/unknown_clip_9999/raga_profile", params={"raga": "shanmukhapriya", "voice": "vocal"})
    assert missing.status_code == 404


def test_interplay_endpoint(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, clip_id, client = fixture_cache_and_client

    res = client.get(f"/api/clips/{clip_id}/interplay")
    assert res.status_code == 200
    payload = res.json()
    json.dumps(payload, allow_nan=False)

    assert payload["clip_id"] == clip_id
    assert {"summary", "windows", "role_spans"}.issubset(payload.keys())
    summary = payload["summary"]
    assert {"median_shadow_lag_ms", "median_aligned_mae_cents", "role_shares_pct"}.issubset(summary.keys())
    assert sum(summary["role_shares_pct"].values()) == pytest.approx(100.0, abs=0.05)
    assert len(payload["windows"]) >= 1
    assert len(payload["role_spans"]) >= 1
    assert {"t_start", "t_end", "role", "mean_lag_ms", "mean_mae_cents"}.issubset(payload["role_spans"][0].keys())

    # Unknown clip -> 404
    missing = client.get("/api/clips/unknown_clip_9999/interplay")
    assert missing.status_code == 404


def test_motif_search_endpoint(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, clip_id, client = fixture_cache_and_client

    res = client.post(
        f"/api/clips/{clip_id}/motif_search",
        json={
            "voice": "vocal",
            "target_voices": ["vocal", "violin"],
            "t_start": 0.4,
            "t_end": 1.6,
            "top_k": 5,
            "max_mae_cents": 160.0,
            "octave_invariant": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    json.dumps(payload, allow_nan=False)

    assert payload["clip_id"] == clip_id
    assert {"query", "matches"}.issubset(payload.keys())
    assert len(payload["query"]["aligned_contour_cents"]) == 100
    assert isinstance(payload["matches"], list)
    assert len(payload["matches"]) >= 1
    top = payload["matches"][0]
    assert {"rank", "voice", "t_start", "t_end", "duration_ratio", "octave_offset", "dtw_mae_cents", "aligned_contour_cents"}.issubset(
        top.keys()
    )
    assert len(top["aligned_contour_cents"]) == 100

    # Invalid duration (too short < 0.35s) -> 400
    short_req = client.post(
        f"/api/clips/{clip_id}/motif_search",
        json={"voice": "vocal", "t_start": 0.5, "t_end": 0.7},
    )
    assert short_req.status_code == 400

    # Invalid voice -> 400
    bad_voice = client.post(
        f"/api/clips/{clip_id}/motif_search",
        json={"voice": "flute", "t_start": 0.5, "t_end": 1.5},
    )
    assert bad_voice.status_code == 400

    # Empty target_voices -> 400
    empty_targets = client.post(
        f"/api/clips/{clip_id}/motif_search",
        json={"voice": "vocal", "target_voices": [], "t_start": 0.5, "t_end": 1.5},
    )
    assert empty_targets.status_code == 400

    # Unknown clip -> 404
    missing = client.post(
        "/api/clips/unknown_clip_9999/motif_search",
        json={"voice": "vocal", "t_start": 0.5, "t_end": 1.5},
    )
    assert missing.status_code == 404


def test_practice_eval_endpoint(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, clip_id, client = fixture_cache_and_client

    # Build a synthetic user attempt matching fixture vocal (300 + 85*sin(2*pi*5.5*(t-0.2))) shifted -1200c
    t_user = np.arange(0.5, 2.5, 0.02, dtype=np.float64)
    user_cents = [round(float(300.0 + 85.0 * np.sin(2.0 * np.pi * 5.5 * (t - 0.2)) - 1200.0), 2) for t in t_user]

    res = client.post(
        f"/api/clips/{clip_id}/practice_eval",
        json={
            "voice": "vocal",
            "t_start": 0.5,
            "t_end": 2.5,
            "user_cents": user_cents,
            "user_hop_ms": 20.0,
            "octave_invariant": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    json.dumps(payload, allow_nan=False)

    assert payload["clip_id"] == clip_id
    assert payload["voice"] == "vocal"
    assert payload["octave_offset"] == -1
    assert payload["dtw_mae_cents"] < 15.0
    assert len(payload["aligned_ref_cents"]) == 100
    assert len(payload["aligned_user_cents"]) == 100
    assert len(payload["aligned_abs_err_cents"]) == 100

    # Invalid voice -> 400
    bad_voice = client.post(
        f"/api/clips/{clip_id}/practice_eval",
        json={"voice": "flute", "t_start": 0.5, "t_end": 2.0, "user_cents": user_cents},
    )
    assert bad_voice.status_code == 400

    # Invalid range (t_end <= t_start) -> 400
    bad_range = client.post(
        f"/api/clips/{clip_id}/practice_eval",
        json={"voice": "vocal", "t_start": 2.0, "t_end": 1.0, "user_cents": user_cents},
    )
    assert bad_range.status_code == 400

    # All-null unvoiced attempt -> 400
    unvoiced = client.post(
        f"/api/clips/{clip_id}/practice_eval",
        json={"voice": "vocal", "t_start": 0.5, "t_end": 2.0, "user_cents": [None] * 60},
    )
    assert unvoiced.status_code == 400

    # Unknown clip -> 404
    missing = client.post(
        "/api/clips/unknown_clip_9999/practice_eval",
        json={"voice": "vocal", "t_start": 0.5, "t_end": 2.0, "user_cents": user_cents},
    )
    assert missing.status_code == 404


def test_analyze_validation_and_missing_job(fixture_cache_and_client: tuple[Path, str, TestClient]) -> None:
    _, _, client = fixture_cache_and_client

    bad_req = client.post(
        "/api/analyze",
        json={"url": "https://www.youtube.com/watch?v=-MJ06Vu688k", "start": "00:01:00", "end": "00:00:30"},
    )
    assert bad_req.status_code == 422

    assert client.get("/api/jobs/nonexistent123").status_code == 404


def test_voice_override_and_auto_reattribute_endpoints(
    fixture_cache_and_client: tuple[Path, str, TestClient],
) -> None:
    cache_root, clip_id, client = fixture_cache_and_client

    # Baseline analysis with auto_reattribute=true and false
    res_on = client.get(f"/api/clips/{clip_id}/analysis", params={"auto_reattribute": "true"})
    assert res_on.status_code == 200
    an_on = res_on.json()
    json.dumps(an_on, allow_nan=False)
    assert an_on["auto_reattribute"] is True
    assert "voice_attribution" in an_on
    assert an_on["voice_overrides"] == []
    base_voc_pct = an_on["vocal"]["voiced_pct"]

    res_off = client.get(f"/api/clips/{clip_id}/analysis", params={"auto_reattribute": "false"})
    assert res_off.status_code == 200
    an_off = res_off.json()
    json.dumps(an_off, allow_nan=False)
    assert an_off["auto_reattribute"] is False
    assert an_off["voice_attribution"]["applied"] is False

    # POST manual voice override: flip vocal [0.2, 1.2] -> violin
    ov_res = client.post(
        f"/api/clips/{clip_id}/voice_override",
        json={"t_start": 0.2, "t_end": 1.2, "target_voice": "violin"},
    )
    assert ov_res.status_code == 200
    ov_data = ov_res.json()
    json.dumps(ov_data, allow_nan=False)
    assert ov_data["clip_id"] == clip_id
    assert ov_data["override"]["target_voice"] == "violin"
    assert len(ov_data["overrides"]) == 1
    assert ov_data["vocal_voiced_pct"] < base_voc_pct
    assert (cache_root / "voice_overrides.jsonl").is_file()

    # Subsequent /analysis, /raga_profile, and /interplay reflect the override immediately
    an_after = client.get(f"/api/clips/{clip_id}/analysis").json()
    assert an_after["vocal"]["voiced_pct"] == pytest.approx(ov_data["vocal_voiced_pct"], abs=0.05)
    assert len(an_after["voice_overrides"]) == 1

    raga_after = client.get(
        f"/api/clips/{clip_id}/raga_profile",
        params={"raga": "shanmukhapriya", "voice": "vocal"},
    )
    assert raga_after.status_code == 200
    json.dumps(raga_after.json(), allow_nan=False)

    ip_after = client.get(f"/api/clips/{clip_id}/interplay")
    assert ip_after.status_code == 200
    json.dumps(ip_after.json(), allow_nan=False)

    # Invalid range or voice -> 400
    bad_range = client.post(
        f"/api/clips/{clip_id}/voice_override",
        json={"t_start": 2.0, "t_end": 1.0, "target_voice": "violin"},
    )
    assert bad_range.status_code == 400

    bad_voice = client.post(
        f"/api/clips/{clip_id}/voice_override",
        json={"t_start": 0.5, "t_end": 1.0, "target_voice": "mridangam"},
    )
    assert bad_voice.status_code == 400

    # Unknown clip -> 404
    missing_post = client.post(
        "/api/clips/unknown_clip_9999/voice_override",
        json={"t_start": 0.5, "t_end": 1.0, "target_voice": "violin"},
    )
    assert missing_post.status_code == 404

    missing_del = client.delete("/api/clips/unknown_clip_9999/voice_override")
    assert missing_del.status_code == 404

    # DELETE clears overrides and restores baseline vocal_voiced_pct
    del_res = client.delete(f"/api/clips/{clip_id}/voice_override")
    assert del_res.status_code == 200
    del_data = del_res.json()
    assert del_data["cleared"] == 1
    assert del_data["overrides"] == []
    assert del_data["vocal_voiced_pct"] == pytest.approx(base_voc_pct, abs=0.05)


def test_instruments_override_endpoint_and_dynamic_headroom(
    fixture_cache_and_client: tuple[Path, str, TestClient],
) -> None:
    cache_root, clip_id, client = fixture_cache_and_client

    # Default analysis includes track_roles & dynamic multi-octave headroom bounds
    base = client.get(f"/api/clips/{clip_id}/analysis").json()
    assert base["track_roles"]["lead_instrument"] == "vocal"
    assert base["track_roles"]["accompaniment_instrument"] == "violin"
    assert base["view_defaults"]["y_min_cents"] <= -250.0
    assert base["view_defaults"]["y_max_cents"] >= 2650.0
    assert base["kde"]["grid_cents"][0] == pytest.approx(-1400.0)
    assert base["kde"]["grid_cents"][-1] == pytest.approx(3800.0)

    # POST valid instrument override -> 200 & persisted
    res_set = client.post(
        f"/api/clips/{clip_id}/instruments",
        json={"lead_instrument": "veena", "accompaniment_instrument": "violin"},
    )
    assert res_set.status_code == 200
    data = res_set.json()
    json.dumps(data, allow_nan=False)
    assert data["track_roles"]["lead_instrument"] == "veena"
    assert data["track_roles"]["lead_label"] == "Veena"
    assert data["track_roles"]["inferred_from"] == "override"
    assert (cache_root / "instrument_overrides.jsonl").is_file()

    # Subsequent /analysis and /clips immediately reflect the override
    after = client.get(f"/api/clips/{clip_id}/analysis").json()
    assert after["track_roles"]["lead_instrument"] == "veena"
    assert after["track_roles"]["lead_label"] == "Veena"
    clips_list = client.get("/api/clips").json()["clips"]
    assert any(c["clip_id"] == clip_id and c["track_roles"]["lead_instrument"] == "veena" for c in clips_list)

    # Invalid lead or accompaniment -> 400
    assert (
        client.post(
            f"/api/clips/{clip_id}/instruments",
            json={"lead_instrument": "banjo", "accompaniment_instrument": "violin"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/clips/{clip_id}/instruments",
            json={"lead_instrument": "veena", "accompaniment_instrument": "tabla"},
        ).status_code
        == 400
    )

    # Unknown clip -> 404
    assert (
        client.post(
            "/api/clips/unknown_clip_9999/instruments",
            json={"lead_instrument": "veena", "accompaniment_instrument": "violin"},
        ).status_code
        == 404
    )

    # Restore default vocal/violin on the shared fixture clip
    restore = client.post(
        f"/api/clips/{clip_id}/instruments",
        json={"lead_instrument": "vocal", "accompaniment_instrument": "violin"},
    )
    assert restore.status_code == 200


def test_bulk_label_endpoint_and_explore_api(tmp_path: Path) -> None:
    """Verify POST /api/clusters/explore (both methods + 400) and POST /api/clusters/bulk_label."""
    cache_root = tmp_path / "cluster_api_cache"
    store = CacheStore(cache_root)
    run_key = compute_run_key({"fixture": "cluster_api_multi_span", "tonic_hz": FIXTURE_TONIC_HZ})

    duration_s = 12.0
    n_samples = int(duration_s * SR)
    t_audio = np.arange(n_samples, dtype=np.float64) / float(SR)
    vocal_wav = (0.4 * np.sin(2.0 * np.pi * FIXTURE_TONIC_HZ * t_audio)).astype(np.float32)
    violin_wav = (0.35 * np.sin(2.0 * np.pi * (FIXTURE_TONIC_HZ * 1.5) * t_audio)).astype(np.float32)
    mix_wav = (0.5 * vocal_wav + 0.5 * violin_wav).astype(np.float32)
    store.save_stem(run_key, "mix", mix_wav, SR, audio_format="flac")
    store.save_stem(run_key, "vocal", vocal_wav, SR, audio_format="flac")
    store.save_stem(run_key, "violin", violin_wav, SR, audio_format="flac")

    # Alternating holds, kampitas, and glides yielding >= 20 segmented gamaka events
    times = np.arange(0.0, duration_s + 1e-9, 0.01, dtype=np.float64)
    v_cents = np.full_like(times, np.nan)
    a_cents = np.full_like(times, np.nan)
    for k in range(10):
        t0 = 0.2 + k * 1.15
        m_hold = (times >= t0) & (times <= t0 + 0.42)
        m_osc = (times >= t0 + 0.50) & (times <= t0 + 1.02)
        v_cents[m_hold] = 700.0
        v_cents[m_osc] = 300.0 + 95.0 * np.sin(2.0 * np.pi * 5.2 * (times[m_osc] - (t0 + 0.50)))
        a_cents[m_hold] = 700.0 + 450.0 * ((times[m_hold] - t0) / 0.42)
        a_cents[m_osc] = 1200.0

    v_voiced = np.isfinite(v_cents)
    a_voiced = np.isfinite(a_cents)
    v_f0 = np.where(v_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(v_cents) / 1200.0), np.nan)
    a_f0 = np.where(a_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(a_cents) / 1200.0), np.nan)

    vc = PitchCurve(times_s=times, f0_hz=v_f0, cents=v_cents, voiced=v_voiced, tonic_hz=FIXTURE_TONIC_HZ)
    ac = PitchCurve(times_s=times, f0_hz=a_f0, cents=a_cents, voiced=a_voiced, tonic_hz=FIXTURE_TONIC_HZ)
    store.save_pitch_curves(
        run_key,
        vc,
        ac,
        vocal_kinematics=compute_pitch_kinematics(times, v_cents, v_voiced),
        violin_kinematics=compute_pitch_kinematics(times, a_cents, a_voiced),
    )
    store.save_metadata(
        run_key,
        {
            "created_utc": "2026-12-08T00:00:00+00:00",
            "source": {
                "url": "https://www.youtube.com/watch?v=-MJ06Vu688k",
                "start_s": 0.0,
                "end_s": duration_s,
                "duration_s": duration_s,
                "sample_rate": SR,
            },
            "tonic": {"tonic_hz": FIXTURE_TONIC_HZ, "note_name": "C#3", "kattai": "1.5 kattai (C#)", "confidence": 0.95},
            "pitch_coverage": {"frames": int(times.size), "vocal_voiced_pct": 80.0, "violin_voiced_pct": 80.0},
        },
    )

    ann_path = tmp_path / "annotations_bulk_test.jsonl"
    app = create_app(
        cache_dir=cache_root,
        model_dir=cache_root / "models",
        ml_model_dir=tmp_path / "ml_models",
        annotations_path=ann_path,
        voice_overrides_path=tmp_path / "voice_ov.jsonl",
        instrument_overrides_path=tmp_path / "inst_ov.jsonl",
    )
    client = TestClient(app)

    # 1. Explore via PCA + Ward
    res_pca = client.post(
        "/api/clusters/explore",
        json={"method": "pca_ward", "n_clusters": 4},
    )
    assert res_pca.status_code == 200
    pca_data = res_pca.json()
    json.dumps(pca_data, allow_nan=False)
    assert pca_data["effective_method"] == "pca_ward"
    assert pca_data["n_spans"] >= 20
    assert pca_data["n_clusters"] == 4
    assert len(pca_data["points"]) == pca_data["n_spans"]
    assert "pc1_loadings" in pca_data["axis_info"]

    # 2. Explore via UMAP + HDBSCAN
    res_umap = client.post(
        "/api/clusters/explore",
        json={"method": "umap_hdbscan", "min_cluster_size": 5},
    )
    assert res_umap.status_code == 200
    umap_data = res_umap.json()
    json.dumps(umap_data, allow_nan=False)
    assert umap_data["n_spans"] >= 20
    assert len(umap_data["clusters"]) >= 1

    # 2b. Explore via PCA + Ward with feature_space="pitch_only"
    res_po = client.post(
        "/api/clusters/explore",
        json={"method": "pca_ward", "feature_space": "pitch_only", "n_clusters": 4},
    )
    assert res_po.status_code == 200
    po_data = res_po.json()
    json.dumps(po_data, allow_nan=False)
    assert po_data["axis_info"]["feature_space"] == "pitch_only"
    assert po_data["axis_info"]["n_features_used"] <= 19
    for cl in po_data["clusters"]:
        for dev in cl["top_deviations"]:
            assert not dev["feature"].startswith("rms_")
            assert not dev["feature"].startswith("envelope_damping")
            assert dev["feature"] != "voiced_fraction"

    # 3. Invalid method or feature_space -> 400
    bad_method = client.post("/api/clusters/explore", json={"method": "kmeans_invalid"})
    assert bad_method.status_code == 400
    bad_fs = client.post("/api/clusters/explore", json={"method": "pca_ward", "feature_space": "bogus"})
    assert bad_fs.status_code == 400

    # 3b. Disk span cache created on first run, hydrated after clearing memory cache,
    #     and invalidated cleanly when instruments override switches accompaniment to flute
    from app import analysis as app_analysis

    span_cache_file = cache_root / run_key / "spans_cache.json"
    assert span_cache_file.is_file()
    raw_cache_before = json.loads(span_cache_file.read_text(encoding="utf-8"))
    sig_before = raw_cache_before["signature"]
    assert len(raw_cache_before["spans"]) == pca_data["n_spans"]

    # Clear in-memory caches and verify disk hydration returns identical spans without re-segmentation
    app_analysis._CLIP_SPANS_CACHE.clear()
    app_analysis._CLUSTER_EXPLORE_CACHE.clear()
    hydrated = app_analysis._collect_clip_gamaka_spans(
        cache_root,
        run_key,
        auto_reattribute=True,
        voice_overrides_path=tmp_path / "voice_ov.jsonl",
        instrument_overrides_path=tmp_path / "inst_ov.jsonl",
    )
    assert len(hydrated) == len(raw_cache_before["spans"])

    # Update accompaniment instrument to "flute" (jugalbandi) -> 200 and disk cache invalidated
    inst_res = client.post(
        f"/api/clips/{run_key}/instruments",
        json={"lead_instrument": "vocal", "accompaniment_instrument": "flute"},
    )
    assert inst_res.status_code == 200
    assert inst_res.json()["track_roles"]["accompaniment_instrument"] == "flute"
    assert inst_res.json()["track_roles"]["accompaniment_label"] == "Flute"
    assert not span_cache_file.is_file()

    # Re-running explore recreates spans_cache.json with a new signature reflecting flute
    res_after_inst = client.post(
        "/api/clusters/explore",
        json={"method": "pca_ward", "feature_space": "pitch_only", "n_clusters": 4},
    )
    assert res_after_inst.status_code == 200
    assert span_cache_file.is_file()
    raw_cache_after = json.loads(span_cache_file.read_text(encoding="utf-8"))
    assert raw_cache_after["signature"] != sig_before
    assert any(sp["instrument"] == "flute" for sp in raw_cache_after["spans"])

    # 4. Bulk label bridge (non-duplicate append into isolated temp annotations file)
    sample_pts = pca_data["points"][:3]
    bulk_body = {
        "items": [
            {
                "clip_id": p["clip_id"],
                "voice": p["voice"],
                "t_start": p["t_start"],
                "t_end": p["t_end"],
                "predicted_primitive": p["heuristic_label"],
            }
            for p in sample_pts
        ],
        "label": "kampita",
        "cluster_id": sample_pts[0]["cluster_id"],
        "source": "cluster_bulk_v0.6",
    }
    res_bulk = client.post("/api/clusters/bulk_label", json=bulk_body)
    assert res_bulk.status_code == 200
    b_out = res_bulk.json()
    assert b_out["added"] == 3
    assert b_out["total_verified"] == 3
    assert ann_path.is_file()

    # Re-submitting identical spans with same label skips duplicates cleanly
    res_dup = client.post("/api/clusters/bulk_label", json=bulk_body)
    assert res_dup.status_code == 200
    assert res_dup.json()["added"] == 0
    assert res_dup.json()["total_verified"] == 3

    # Invalid taxonomy label -> 400
    bad_lbl = client.post(
        "/api/clusters/bulk_label",
        json={**bulk_body, "label": "not_a_real_gamaka"},
    )
    assert bad_lbl.status_code == 400

    # 5. ML Challenger endpoints (untrained status -> insufficient train 400 -> bulk verify 24 spans -> train 200 -> ?classifier=ml)
    st0 = client.get("/api/ml/status")
    assert st0.status_code == 200
    assert st0.json()["trained"] is False

    bad_cls = client.get(f"/api/clips/{run_key}/analysis", params={"classifier": "invalid_lens"})
    assert bad_cls.status_code == 400

    # Only 3 annotations exist right now -> /api/ml/train returns actionable 400
    tr_fail = client.post("/api/ml/train")
    assert tr_fail.status_code == 400

    # Bulk-verify 24 spans split cleanly across 2 classes (12 nyasa, 12 kampita) in isolated temp ann_path
    all_pts = pca_data["points"]
    assert len(all_pts) >= 24
    half_n = 12
    for lbl, slice_pts in (("nyasa", all_pts[:half_n]), ("kampita", all_pts[half_n : 2 * half_n])):
        r_b = client.post(
            "/api/clusters/bulk_label",
            json={
                "items": [
                    {
                        "clip_id": p["clip_id"],
                        "voice": p["voice"],
                        "t_start": p["t_start"],
                        "t_end": p["t_end"],
                        "predicted_primitive": p["heuristic_label"],
                    }
                    for p in slice_pts
                ],
                "label": lbl,
                "source": "test_v070_ml",
            },
        )
        assert r_b.status_code == 200

    tr_ok = client.post("/api/ml/train")
    assert tr_ok.status_code == 200
    tr_data = tr_ok.json()
    json.dumps(tr_data, allow_nan=False)
    assert tr_data["n_train_spans"] >= 20
    assert tr_data["n_classes"] >= 2
    assert tr_data["verdict"] in {"challenger_wins", "tie_or_insufficient_diversity", "keep_rules_champion"}

    st1 = client.get("/api/ml/status")
    assert st1.status_code == 200
    assert st1.json()["trained"] is True

    # Opt-in ?classifier=ml attaches ml_label/ml_confidence/ml_top2 while preserving primitive_id
    an_ml = client.get(f"/api/clips/{run_key}/analysis", params={"classifier": "ml"})
    assert an_ml.status_code == 200
    ml_payload = an_ml.json()
    json.dumps(ml_payload, allow_nan=False)
    assert ml_payload["classifier"] == "ml"
    assert ml_payload["ml_active"] is True
    ml_tagged = [ev for ev in ml_payload["gamaka_events"] if "ml_label" in ev]
    assert len(ml_tagged) > 0
    assert "primitive_id" in ml_tagged[0]
    assert len(ml_tagged[0]["ml_top2"]) == 2

    # Default (rules) does NOT attach ml_label
    an_rules = client.get(f"/api/clips/{run_key}/analysis")
    assert an_rules.status_code == 200
    assert an_rules.json()["classifier"] == "rules"
    assert an_rules.json()["ml_active"] is False
    assert all("ml_label" not in ev for ev in an_rules.json()["gamaka_events"])


def test_ragas_catalog_endpoint_and_nalinakanthi_profile(
    fixture_cache_and_client: tuple[Path, str, TestClient],
) -> None:
    _, clip_id, client = fixture_cache_and_client

    res = client.get("/api/ragas")
    assert res.status_code == 200
    catalog = res.json()
    json.dumps(catalog, allow_nan=False)
    assert catalog["count"] >= 120
    assert catalog["melakarta_count"] == 72
    assert catalog["janya_count"] >= 55

    slugs = {r["slug"]: r for r in catalog["ragas"]}
    assert "nalinakanthi" in slugs
    assert "shanmukhapriya" in slugs
    assert slugs["nalinakanthi"]["rails"] == {
        "S": 0.0,
        "R2": 200.0,
        "G3": 400.0,
        "M1": 500.0,
        "P": 700.0,
        "N3": 1100.0,
    }

    # Verify /raga_profile works end-to-end with nalinakanthi (6 swaras)
    rp = client.get(
        f"/api/clips/{clip_id}/raga_profile",
        params={"raga": "nalinakanthi", "voice": "vocal"},
    )
    assert rp.status_code == 200
    rp_data = rp.json()
    assert rp_data["raga"] == "nalinakanthi"
    assert len(rp_data["swara_profiles"]) == 6


def test_youtube_title_resolution_mocked_oembed_and_failure_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import urllib.error
    import urllib.request

    from app import youtube_meta
    from app.analysis import list_cached_clips

    class _FakeOEmbedResp:
        def __init__(self, payload: dict[str, str]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeOEmbedResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    # 1. Mocked oEmbed success (yt-dlp returns None -> falls back to oEmbed)
    monkeypatch.setattr(youtube_meta, "fetch_youtube_title_ytdlp", lambda *a, **kw: (None, None))
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=4.0: _FakeOEmbedResp(
            {"title": "Manavyalakinchara - Nalinakanthi | Live Concert", "author_name": "Carnatic Archive"}
        ),
    )

    resolved = youtube_meta.resolve_youtube_metadata("https://www.youtube.com/watch?v=zGrDSEDeCI0")
    assert resolved["video_id"] == "zGrDSEDeCI0"
    assert resolved["youtube_title"] == "Manavyalakinchara - Nalinakanthi | Live Concert"
    assert resolved["channel"] == "Carnatic Archive"
    assert resolved["title_source"] == "oembed"

    # 2. Backfill updates metadata.json in place cleanly
    run_dir = tmp_path / "abc123456789"
    run_dir.mkdir(parents=True)
    (run_dir / "pitch_curves.parquet").write_bytes(b"placeholder")
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "source": {
                    "url": "https://www.youtube.com/watch?v=zGrDSEDeCI0",
                    "start_s": 27.0,
                    "end_s": 64.0,
                    "duration_s": 37.0,
                }
            }
        ),
        encoding="utf-8",
    )
    bf = youtube_meta.backfill_cached_clip_titles(tmp_path)
    assert len(bf) == 1
    assert bf[0]["updated"] is True
    assert bf[0]["before_title"] == "YouTube (zGrDSEDeCI0)"
    assert bf[0]["after_title"] == "Manavyalakinchara - Nalinakanthi | Live Concert"

    listed = list_cached_clips(tmp_path)
    assert listed[0]["title"] == "Manavyalakinchara - Nalinakanthi | Live Concert"
    assert listed[0]["channel"] == "Carnatic Archive"
    assert listed[0]["display_label"].startswith("[00:27–01:04] Manavyalakinchara")

    # 3. Mocked network timeout / failure degrades gracefully without raising
    def _raise_timeout(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)
    failed = youtube_meta.resolve_youtube_metadata("https://www.youtube.com/watch?v=5yZEsJDJ9yc")
    assert failed["video_id"] == "5yZEsJDJ9yc"
    assert failed["youtube_title"] is None
    assert failed["channel"] is None
    assert failed["title_source"] is None


def test_public_demo_read_only_mode_and_mp3_stem_streaming(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify SWARASCOPE_PUBLIC_DEMO=1 blocks all write/GPU endpoints (403), serves read endpoints & MP3 stems."""
    cache_root = tmp_path / "pub_cache"
    data_root = tmp_path / "pub_data"
    cache_root.mkdir(parents=True)
    data_root.mkdir(parents=True)

    store = CacheStore(cache_root)
    run_key = compute_run_key({"fixture": "public_demo_mp3_test"})
    duration_s = 12.0
    times = np.arange(0.0, duration_s, 0.01, dtype=np.float64)
    v_cents = np.full(times.size, np.nan, dtype=np.float64)
    a_cents = np.full(times.size, np.nan, dtype=np.float64)
    for k in range(10):
        s_i = int((0.2 + k * 1.1) * 100)
        e_i = s_i + 70
        seg_t = times[s_i:e_i] - times[s_i]
        v_cents[s_i:e_i] = 300.0 + (120.0 * np.sin(2.0 * np.pi * 5.0 * seg_t) if k % 2 == 0 else 0.0)
        a_cents[s_i:e_i] = 700.0 + (300.0 * seg_t / 0.7 if k % 2 == 1 else 0.0)
    v_voiced = np.isfinite(v_cents)
    a_voiced = np.isfinite(a_cents)
    vc = PitchCurve(
        times_s=times,
        f0_hz=np.where(v_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(v_cents) / 1200.0), np.nan),
        cents=v_cents,
        voiced=v_voiced,
        tonic_hz=FIXTURE_TONIC_HZ,
    )
    ac = PitchCurve(
        times_s=times,
        f0_hz=np.where(a_voiced, FIXTURE_TONIC_HZ * np.power(2.0, np.nan_to_num(a_cents) / 1200.0), np.nan),
        cents=a_cents,
        voiced=a_voiced,
        tonic_hz=FIXTURE_TONIC_HZ,
    )
    store.save_pitch_curves(
        run_key,
        vc,
        ac,
        vocal_kinematics=compute_pitch_kinematics(times, v_cents, v_voiced),
        violin_kinematics=compute_pitch_kinematics(times, a_cents, a_voiced),
    )
    store.save_metadata(
        run_key,
        {
            "created_utc": "2026-12-08T00:00:00+00:00",
            "source": {
                "url": "https://www.youtube.com/watch?v=-MJ06Vu688k",
                "start_s": 0.0,
                "end_s": duration_s,
                "duration_s": duration_s,
                "sample_rate": 44100,
            },
            "tonic": {"tonic_hz": FIXTURE_TONIC_HZ, "note_name": "C#3", "kattai": "1.5 kattai (C#)", "confidence": 0.95},
            "pitch_coverage": {"frames": int(times.size), "vocal_voiced_pct": 55.0, "violin_voiced_pct": 55.0},
        },
    )

    # Write compact MP3 placeholder stems (MPEG-1 Layer III sync bytes) to verify .mp3 resolution & MIME headers
    stems_dir = cache_root / run_key / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    mp3_bytes = b"\xff\xfb\x90\x64" + (b"\x00" * 512)
    for stem_name in ("mix", "vocal", "violin"):
        (stems_dir / f"{stem_name}.mp3").write_bytes(mp3_bytes)

    monkeypatch.setenv("SWARASCOPE_PUBLIC_DEMO", "1")
    monkeypatch.setenv("SWARASCOPE_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("SWARASCOPE_DATA_DIR", str(data_root))

    app = create_app()
    client = TestClient(app)

    # 1. GET /api/config reports public_demo=True and clip_count=1
    cfg_res = client.get("/api/config")
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["public_demo"] is True
    assert cfg["clip_count"] == 1
    assert cfg["version"] == "0.7.1"

    # 2. Every mutating / GPU / ingest endpoint returns 403
    expected_msg = "Disabled in public read-only showcase"
    mutating_calls = [
        client.post("/api/analyze", json={"url": "https://www.youtube.com/watch?v=-MJ06Vu688k", "start": "00:00:00", "end": "00:00:10"}),
        client.post(f"/api/clips/{run_key}/voice_override", json={"t_start": 0.2, "t_end": 0.8, "target_voice": "violin"}),
        client.delete(f"/api/clips/{run_key}/voice_override"),
        client.post(f"/api/clips/{run_key}/instruments", json={"lead_instrument": "vocal", "accompaniment_instrument": "flute"}),
        client.post("/api/clips/refresh_titles"),
        client.post(
            "/api/annotations",
            json={
                "clip_id": run_key,
                "voice": "vocal",
                "start_s": 0.2,
                "end_s": 0.8,
                "tonic_hz": FIXTURE_TONIC_HZ,
                "raga": "shanmukhapriya",
                "predicted_primitive": "kampita",
                "true_label": "kampita",
                "status": "confirmed",
            },
        ),
        client.post(
            "/api/clusters/bulk_label",
            json={"items": [{"clip_id": run_key, "voice": "vocal", "t_start": 0.2, "t_end": 0.8}], "label": "kampita"},
        ),
        client.post("/api/ml/train"),
    ]
    for resp in mutating_calls:
        assert resp.status_code == 403, f"Expected 403 on {resp.request.method} {resp.request.url}, got {resp.status_code}"
        assert resp.json()["detail"] == expected_msg

    # 3. Read & interactive workbench endpoints remain 100% enabled
    assert client.get("/api/clips").status_code == 200
    an_res = client.get(f"/api/clips/{run_key}/analysis", params={"classifier": "ml"})
    assert an_res.status_code == 200
    assert an_res.json()["available_stems"] == ["mix", "vocal", "violin"]
    assert client.get("/api/ml/status").status_code == 200
    assert client.post("/api/clusters/explore", json={"method": "pca_ward", "n_clusters": 3}).status_code == 200

    # 4. MP3 stem resolution serves audio/mpeg + Accept-Ranges: bytes (200 & 206)
    mp3_res = client.get(f"/api/clips/{run_key}/audio", params={"stem": "mix"})
    assert mp3_res.status_code == 200
    assert mp3_res.headers["content-type"].startswith("audio/mpeg")
    assert mp3_res.headers.get("accept-ranges") == "bytes"

    mp3_range = client.get(f"/api/clips/{run_key}/audio/original", headers={"Range": "bytes=0-63"})
    assert mp3_range.status_code == 206
    assert mp3_range.headers["content-type"].startswith("audio/mpeg")
    assert len(mp3_range.content) == 64

    # 5. Pre-baked UMAP lookup in SWARASCOPE_PUBLIC_DEMO=1 succeeds unconditionally even after
    #    mutating file mtimes, using a stale cross-OS signature, or passing [] / full instrument list
    import os
    from app import analysis as app_analysis

    prebuilt_dir = data_root / "prebuilt_clusters"
    prebuilt_dir.mkdir(parents=True, exist_ok=True)
    stub_payload_all = {
        "method": "umap_hdbscan",
        "effective_method": "umap_hdbscan",
        "n_clips": 1,
        "n_spans": 2,
        "n_clusters": 1,
        "noise_pct": 0.0,
        "silhouette_score": 0.72,
        "axis_info": {"type": "umap", "feature_space": "all", "n_features_used": 25},
        "clusters": [{"cluster_id": 0, "is_noise": False, "size": 2}],
        "points": [{"id": 0, "clip_id": run_key, "instrument": "vocal", "x": 0.1, "y": 0.2, "cluster_id": 0}],
    }
    stub_payload_po_voc = {
        **stub_payload_all,
        "axis_info": {"type": "umap", "feature_space": "pitch_only", "n_features_used": 19},
    }
    (prebuilt_dir / "umap_all_all.json").write_text(
        json.dumps({"signature": "stale_windows_sig_all", "payload": stub_payload_all}),
        encoding="utf-8",
    )
    (prebuilt_dir / "umap_pitch_only_vocal.json").write_text(
        json.dumps({"signature": "stale_windows_sig_voc", "payload": stub_payload_po_voc}),
        encoding="utf-8",
    )

    # Touch parquet mtime to simulate Docker COPY timestamp shift
    pq_file = cache_root / run_key / "pitch_curves.parquet"
    future_ts = pq_file.stat().st_mtime + 3600.0
    os.utime(pq_file, (future_ts, future_ts))
    app_analysis._CLUSTER_EXPLORE_CACHE.clear()

    # Guard: fail immediately if live UMAP clustering gets invoked instead of pre-baked cache
    def _fail_if_live_cluster(*args: object, **kwargs: object) -> None:
        raise AssertionError("Pre-baked cluster lookup missed and fell back to live UMAP!")

    monkeypatch.setattr(app_analysis, "run_gamaka_clustering", _fail_if_live_cluster)

    for body in (
        {"method": "umap_hdbscan", "feature_space": "all", "instruments": None, "min_cluster_size": 25},
        {"method": "umap_hdbscan", "feature_space": "all", "instruments": [], "clip_ids": [], "min_cluster_size": 25},
        {"method": "umap_hdbscan", "feature_space": "all", "instruments": ["vocal", "violin", "veena", "flute"], "min_cluster_size": 25},
    ):
        app_analysis._CLUSTER_EXPLORE_CACHE.clear()
        r_pre = client.post("/api/clusters/explore", json=body)
        assert r_pre.status_code == 200
        assert r_pre.json()["axis_info"]["feature_space"] == "all"
        assert r_pre.json()["silhouette_score"] == 0.72

    app_analysis._CLUSTER_EXPLORE_CACHE.clear()
    r_po_voc = client.post(
        "/api/clusters/explore",
        json={"method": "umap_hdbscan", "feature_space": "pitch_only", "instruments": ["vocal"], "min_cluster_size": 25},
    )
    assert r_po_voc.status_code == 200
    assert r_po_voc.json()["axis_info"]["feature_space"] == "pitch_only"


def test_real_cached_slices_if_present() -> None:
    """When local .cache/ contains the benchmarked Shanmukhapriya slices, verify live endpoints against them."""
    local_cache = REPO_ROOT / ".cache"
    if not local_cache.is_dir():
        pytest.skip("No local .cache/ directory present.")

    app = create_app(cache_dir=local_cache)
    client = TestClient(app)
    clips_res = client.get("/api/clips")
    assert clips_res.status_code == 200
    clips = clips_res.json()["clips"]
    if not clips:
        pytest.skip("Local .cache/ has no completed clips.")

    first_id = clips[0]["clip_id"]
    an_res = client.get(f"/api/clips/{first_id}/analysis")
    assert an_res.status_code == 200
    an = an_res.json()
    assert an["frames"] > 100
    assert math.isfinite(an["tonic"]["detected_hz"])
    assert len(an["vocal_states"]) == an["frames"]
    assert len(an["violin_states"]) == an["frames"]
    assert len(an["gamaka_events"]) >= 5

    d0 = an["view_defaults"]["default_phrase_start_s"]
    d1 = an["view_defaults"]["default_phrase_end_s"]
    pm_res = client.post(f"/api/clips/{first_id}/phrase_metrics", json={"start_s": d0, "end_s": d1})
    assert pm_res.status_code == 200
    pm = pm_res.json()
    assert len(pm["kde"]["grid_cents"]) > 100
    assert "phrase_gamaka_summary" in pm
    assert len(pm["phrase_events"]) >= 1

    rng_res = client.get(
        f"/api/clips/{first_id}/audio/vocal",
        headers={"Range": "bytes=0-2047"},
    )
    assert rng_res.status_code == 206
    assert len(rng_res.content) == 2048

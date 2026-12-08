/**
 * SwaraScope Gamaka Microscope (Phase Portrait & Diagnostics) + Workbench Controller
 */

class PhasePortraitView {
  constructor(canvasEl) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.metrics = null;
    this.showVocal = true;
    this.showViolin = true;
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cssWidth = Math.max(160, rect.width);
    this.cssHeight = Math.max(100, rect.height);
    this.canvas.width = Math.round(this.cssWidth * dpr);
    this.canvas.height = Math.round(this.cssHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setMetrics(phraseMetrics) {
    this.metrics = phraseMetrics;
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#090C12";
    ctx.fillRect(0, 0, w, h);

    const padL = 44;
    const padR = 14;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    const vPts = (this.showVocal && this.metrics?.vocal?.phase_portrait) || [];
    const aPts = (this.showViolin && this.metrics?.violin?.phase_portrait) || [];
    const allPts = [...vPts, ...aPts];

    if (allPts.length < 2) {
      ctx.fillStyle = "#64748B";
      ctx.font = '11px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Select a voiced phrase on the Swara-Canvas", w / 2, h / 2);
      return;
    }

    let cMin = Infinity;
    let cMax = -Infinity;
    let maxSpeed = 800;
    for (const p of allPts) {
      if (p.c < cMin) cMin = p.c;
      if (p.c > cMax) cMax = p.c;
      const absV = Math.abs(p.dc_dt);
      if (absV > maxSpeed) maxSpeed = absV;
    }
    const cPad = Math.max(40, (cMax - cMin) * 0.12);
    cMin -= cPad;
    cMax += cPad;
    maxSpeed = Math.min(8000, Math.ceil(maxSpeed / 500) * 500);

    const toX = (c) => padL + ((c - cMin) / Math.max(1e-6, cMax - cMin)) * plotW;
    const toY = (v) => padT + (1 - (v + maxSpeed) / (2 * maxSpeed)) * plotH;

    // Subtle 100-cent vertical swara guides
    const firstSemi = Math.ceil(cMin / 100) * 100;
    ctx.font = '9.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let sc = firstSemi; sc <= cMax; sc += 100) {
      const x = Math.round(toX(sc)) + 0.5;
      ctx.strokeStyle = sc % 1200 === 0 ? "rgba(245, 176, 65, 0.28)" : "rgba(30, 41, 59, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      if ((cMax - cMin) < 1100 || sc % 200 === 0) {
        ctx.fillStyle = "#64748B";
        const pc = (((Math.round(sc / 100) % 12) + 12) % 12);
        const names = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"];
        ctx.fillText(names[pc], x, padT + plotH + 4);
      }
    }

    // Zero-velocity horizontal equilibrium line (dc/dt = 0)
    const yZero = Math.round(toY(0)) + 0.5;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yZero);
    ctx.lineTo(padL + plotW, yZero);
    ctx.stroke();
    ctx.setLineDash([]);

    // Y-axis velocity ticks (+max, 0, -max)
    ctx.fillStyle = "#64748B";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`+${(maxSpeed / 1000).toFixed(1)}k`, padL - 5, padT + 4);
    ctx.fillText("0 ¢/s", padL - 5, yZero);
    ctx.fillText(`-${(maxSpeed / 1000).toFixed(1)}k`, padL - 5, padT + plotH - 4);

    // Draw geometric phase orbits
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    if (aPts.length >= 2) {
      this._drawOrbit(ctx, aPts, toX, toY, "56, 189, 248");
    }
    if (vPts.length >= 2) {
      this._drawOrbit(ctx, vPts, toX, toY, "245, 176, 65");
    }
    ctx.restore();
  }

  _drawOrbit(ctx, pts, toX, toY, rgb) {
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const n = pts.length;
    for (let i = 1; i < n; i++) {
      const p0 = pts[i - 1];
      const p1 = pts[i];
      // Lift stroke cleanly across unvoiced gaps (> 20 ms) or discontinuous pitch jumps (> 220c)
      // to eliminate artificial hourglass slashes across the phase portrait.
      if ((p1.t - p0.t) > 0.022 || Math.abs(p1.c - p0.c) > 220) continue;
      const alpha = 0.25 + 0.65 * (i / n);
      ctx.strokeStyle = `rgba(${rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      ctx.moveTo(toX(p0.c), toY(p0.dc_dt));
      ctx.lineTo(toX(p1.c), toY(p1.dc_dt));
      ctx.stroke();
    }
  }
}

function fmtClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

function extractYoutubeVideoId(url) {
  if (!url) return null;
  const patterns = [
    /[?&]v=([a-zA-Z0-9_-]{6,15})/,
    /youtu\.be\/([a-zA-Z0-9_-]{6,15})/,
    /\/embed\/([a-zA-Z0-9_-]{6,15})/,
    /\/shorts\/([a-zA-Z0-9_-]{6,15})/,
  ];
  for (const re of patterns) {
    const m = url.match(re);
    if (m) return m[1];
  }
  return null;
}

class SwaraScopeWorkbench {
  constructor() {
    this.clips = [];
    this.activeClipId = null;
    this.analysisData = null;
    this.detectedTonicHz = 138.77;
    this.effectiveTonicHz = 138.77;
    this.activeLoop = null; // { start, end }
    this._phraseFetchTimer = null;
    this._jobPollTimer = null;

    this.audio = new StemAudioEngine();
    this.swaraView = new SwaraCanvasView(
      document.getElementById("swaraCanvas"),
      document.getElementById("hoverHud")
    );
    this.kdeView = new KdeFingerprintView(
      document.getElementById("kdeCanvas"),
      this.swaraView
    );
    this.phaseView = new PhasePortraitView(document.getElementById("phaseCanvas"));

    this._cacheDom();
    this._wireCallbacks();
    this._wireControls();
    this._wireModal();
    this._wireKeyboard();

    window.addEventListener("resize", () => {
      this.swaraView.resize();
      this.kdeView.resize();
      this.phaseView.resize();
    });

    this.bootstrap();
  }

  _cacheDom() {
    this.el = {
      clipSelect: document.getElementById("clipSelect"),
      shrutiHzInput: document.getElementById("shrutiHzInput"),
      shrutiKattaiBadge: document.getElementById("shrutiKattaiBadge"),
      statusOverlay: document.getElementById("statusOverlay"),
      vocalCovLabel: document.getElementById("vocalCovLabel"),
      violinCovLabel: document.getElementById("violinCovLabel"),
      kdeModeBadge: document.getElementById("kdeModeBadge"),
      playPauseBtn: document.getElementById("playPauseBtn"),
      playPauseIcon: document.getElementById("playPauseIcon"),
      currentTimeLabel: document.getElementById("currentTimeLabel"),
      durationLabel: document.getElementById("durationLabel"),
      loopRangeBadge: document.getElementById("loopRangeBadge"),
      volVocal: document.getElementById("volVocal"),
      volViolin: document.getElementById("volViolin"),
      volOriginal: document.getElementById("volOriginal"),
      phraseWindowLabel: document.getElementById("phraseWindowLabel"),
      mVocalRate: document.getElementById("mVocalRate"),
      mViolinRate: document.getElementById("mViolinRate"),
      mVocalP2P: document.getElementById("mVocalP2P"),
      mViolinP2P: document.getElementById("mViolinP2P"),
      mExcursionSub: document.getElementById("mExcursionSub"),
      mVocalAnchor: document.getElementById("mVocalAnchor"),
      mViolinAnchor: document.getElementById("mViolinAnchor"),
      mShadowLag: document.getElementById("mShadowLag"),
      mShadowOctave: document.getElementById("mShadowOctave"),
      mShadowSub: document.getElementById("mShadowSub"),
      ragaSelect: document.getElementById("ragaSelect"),
      analyzeModal: document.getElementById("analyzeModal"),
      ytUrlInput: document.getElementById("ytUrlInput"),
      ytPreviewFrame: document.getElementById("ytPreviewFrame"),
      ytStartInput: document.getElementById("ytStartInput"),
      ytEndInput: document.getElementById("ytEndInput"),
      ytTonicInput: document.getElementById("ytTonicInput"),
      jobProgressBox: document.getElementById("jobProgressBox"),
      jobStageText: document.getElementById("jobStageText"),
      jobElapsedText: document.getElementById("jobElapsedText"),
      jobProgressFill: document.getElementById("jobProgressFill"),
      jobMessageText: document.getElementById("jobMessageText"),
      startAnalyzeBtn: document.getElementById("startAnalyzeBtn"),
    };
  }

  _wireCallbacks() {
    this.audio.onTimeUpdate = (t) => {
      this.swaraView.setPlayhead(t);
      this.el.currentTimeLabel.textContent = fmtClock(t);
    };
    this.audio.onPlayStateChange = (playing) => {
      this.el.playPauseBtn.classList.toggle("playing", playing);
      this.el.playPauseIcon.textContent = playing ? "⏸" : "▶";
    };

    this.swaraView.onViewportChange = () => {
      this.kdeView.render();
    };
    this.swaraView.onSeek = (t) => {
      this.audio.seek(t);
    };
    this.swaraView.onLoopChange = (start, end) => {
      this._updateLoopBadge(start, end);
    };
    this.swaraView.onLoopCommit = (start, end) => {
      this.setActiveLoop(start, end, true);
    };
  }

  _wireControls() {
    this.el.clipSelect.addEventListener("change", (e) => {
      const clipId = e.target.value;
      if (clipId) this.loadClip(clipId);
    });

    // Live shruti nudging
    const nudgeCents = (deltaCents) => {
      const nextHz = this.effectiveTonicHz * Math.pow(2, deltaCents / 1200);
      this.applyLiveTonic(nextHz);
    };
    document.getElementById("shrutiMinus10").addEventListener("click", () => nudgeCents(-10));
    document.getElementById("shrutiMinus1").addEventListener("click", () => nudgeCents(-1));
    document.getElementById("shrutiPlus1").addEventListener("click", () => nudgeCents(1));
    document.getElementById("shrutiPlus10").addEventListener("click", () => nudgeCents(10));
    document.getElementById("shrutiResetBtn").addEventListener("click", () => {
      this.applyLiveTonic(this.detectedTonicHz);
    });
    this.el.shrutiHzInput.addEventListener("change", (e) => {
      const val = parseFloat(e.target.value);
      if (Number.isFinite(val) && val >= 60 && val <= 450) {
        this.applyLiveTonic(val);
      }
    });

    // Rail mode toggle
    document.querySelectorAll("[data-rail-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-rail-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.swaraView.railMode = btn.dataset.railMode;
        this.swaraView.render();
        this.kdeView.render();
      });
    });

    // Raga highlight selector
    this.el.ragaSelect.addEventListener("change", (e) => {
      this.swaraView.ragaKey = e.target.value;
      this.swaraView.render();
      this.kdeView.render();
    });

    // Vocal / Violin visibility toggles
    const toggleVocalBtn = document.getElementById("toggleVocalBtn");
    toggleVocalBtn.addEventListener("click", () => {
      this.swaraView.showVocal = !this.swaraView.showVocal;
      this.phaseView.showVocal = this.swaraView.showVocal;
      toggleVocalBtn.classList.toggle("active", this.swaraView.showVocal);
      this.swaraView.render();
      this.kdeView.render();
      this.phaseView.render();
    });

    const toggleViolinBtn = document.getElementById("toggleViolinBtn");
    toggleViolinBtn.addEventListener("click", () => {
      this.swaraView.showViolin = !this.swaraView.showViolin;
      this.phaseView.showViolin = this.swaraView.showViolin;
      toggleViolinBtn.classList.toggle("active", this.swaraView.showViolin);
      this.swaraView.render();
      this.kdeView.render();
      this.phaseView.render();
    });

    // Velocity Glow toggle
    const velGlowBtn = document.getElementById("velocityGlowBtn");
    velGlowBtn.addEventListener("click", () => {
      this.swaraView.velocityGlow = !this.swaraView.velocityGlow;
      velGlowBtn.classList.toggle("active", this.swaraView.velocityGlow);
      this.swaraView.render();
    });

    // Reset zoom
    document.getElementById("resetZoomBtn").addEventListener("click", () => {
      this.swaraView.resetZoom();
    });

    // Transport buttons
    this.el.playPauseBtn.addEventListener("click", () => this.audio.togglePlay());
    document.getElementById("clearLoopBtn").addEventListener("click", () => this.clearActiveLoop());

    // Speed buttons (0.5x, 0.75x, 1.0x)
    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.audio.setPlaybackRate(parseFloat(btn.dataset.speed));
      });
    });

    // 1-click mix mode buttons
    document.querySelectorAll(".mix-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mix-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const vols = this.audio.setMixMode(btn.dataset.mix);
        this.el.volVocal.value = vols.vocal;
        this.el.volViolin.value = vols.violin;
        this.el.volOriginal.value = vols.original;
      });
    });

    // Manual stem volume sliders
    const bindSlider = (sliderEl, stem) => {
      sliderEl.addEventListener("input", (e) => {
        this.audio.setStemVolume(stem, parseFloat(e.target.value));
        document.querySelectorAll(".mix-btn").forEach((b) => b.classList.remove("active"));
      });
    };
    bindSlider(this.el.volVocal, "vocal");
    bindSlider(this.el.volViolin, "violin");
    bindSlider(this.el.volOriginal, "original");
  }

  _wireKeyboard() {
    window.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!this.el.analyzeModal.classList.contains("hidden")) {
        if (e.code === "Escape") this._closeModal();
        return;
      }

      if (e.code === "Space") {
        e.preventDefault();
        this.audio.togglePlay();
      } else if (e.code === "Escape") {
        e.preventDefault();
        this.clearActiveLoop();
      }
    });
  }

  _wireModal() {
    document.getElementById("openAnalyzeModalBtn").addEventListener("click", () => {
      this.el.analyzeModal.classList.remove("hidden");
    });
    document.getElementById("closeAnalyzeModalBtn").addEventListener("click", () => this._closeModal());
    document.getElementById("cancelAnalyzeBtn").addEventListener("click", () => this._closeModal());

    this.el.ytUrlInput.addEventListener("input", () => {
      const vid = extractYoutubeVideoId(this.el.ytUrlInput.value.trim());
      if (vid) {
        this.el.ytPreviewFrame.src = `https://www.youtube.com/embed/${vid}`;
      }
    });

    this.el.startAnalyzeBtn.addEventListener("click", () => this._submitAnalyzeJob());
  }

  _closeModal() {
    this.el.analyzeModal.classList.add("hidden");
  }

  async _submitAnalyzeJob() {
    const url = this.el.ytUrlInput.value.trim();
    const start = this.el.ytStartInput.value.trim();
    const end = this.el.ytEndInput.value.trim();
    const tonicVal = this.el.ytTonicInput.value.trim();
    const payload = { url, start, end };
    if (tonicVal) payload.tonic_hz = parseFloat(tonicVal);

    this.el.startAnalyzeBtn.disabled = true;
    this.el.jobProgressBox.classList.remove("hidden");
    this.el.jobStageText.textContent = "Submitting…";
    this.el.jobProgressFill.style.width = "4%";
    this.el.jobMessageText.textContent = "Acquiring local RTX 3060 GPU lock…";

    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      this._pollJob(data.job_id);
    } catch (err) {
      this.el.jobStageText.textContent = "Error";
      this.el.jobMessageText.textContent = String(err.message || err);
      this.el.startAnalyzeBtn.disabled = false;
    }
  }

  _pollJob(jobId) {
    if (this._jobPollTimer) clearInterval(this._jobPollTimer);
    this._jobPollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = await res.json();
        this.el.jobStageText.textContent = `${job.stage || job.status} (${job.progress_pct || 0}%)`;
        this.el.jobElapsedText.textContent = `${(job.elapsed_s || 0).toFixed(1)}s`;
        this.el.jobProgressFill.style.width = `${job.progress_pct || 0}%`;
        this.el.jobMessageText.textContent = job.message || "";

        if (job.status === "completed") {
          clearInterval(this._jobPollTimer);
          this._jobPollTimer = null;
          this.el.startAnalyzeBtn.disabled = false;
          await this.refreshClips(job.clip_id);
          this._closeModal();
        } else if (job.status === "failed") {
          clearInterval(this._jobPollTimer);
          this._jobPollTimer = null;
          this.el.startAnalyzeBtn.disabled = false;
        }
      } catch (err) {
        clearInterval(this._jobPollTimer);
        this._jobPollTimer = null;
        this.el.startAnalyzeBtn.disabled = false;
        this.el.jobMessageText.textContent = `Polling error: ${err}`;
      }
    }, 1000);
  }

  async bootstrap() {
    await this.refreshClips();
  }

  async refreshClips(selectClipId = null) {
    try {
      const res = await fetch("/api/clips");
      const data = await res.json();
      this.clips = data.clips || [];

      this.el.clipSelect.innerHTML = "";
      if (this.clips.length === 0) {
        this.el.clipSelect.innerHTML = `<option value="">No cached clips — click + Analyze YouTube Clip</option>`;
        return;
      }

      for (const clip of this.clips) {
        const opt = document.createElement("option");
        opt.value = clip.clip_id;
        opt.textContent = `${clip.display_label} · ${clip.kattai}`;
        this.el.clipSelect.appendChild(opt);
      }

      const targetId = selectClipId || this.activeClipId || this.clips[0].clip_id;
      this.el.clipSelect.value = targetId;
      await this.loadClip(targetId);
    } catch (err) {
      this.el.statusOverlay.textContent = `Failed to load cached clips: ${err}`;
      this.el.statusOverlay.classList.remove("hidden");
    }
  }

  async loadClip(clipId, tonicOverrideHz = null, preserveViewport = false) {
    this.activeClipId = clipId;
    if (!preserveViewport) {
      this.el.statusOverlay.textContent = "Loading dual-voice contour & KDE…";
      this.el.statusOverlay.classList.remove("hidden");
    }

    try {
      const qs = tonicOverrideHz ? `?tonic_hz=${encodeURIComponent(tonicOverrideHz.toFixed(4))}` : "";
      const res = await fetch(`/api/clips/${encodeURIComponent(clipId)}/analysis${qs}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const analysis = await res.json();
      this.analysisData = analysis;

      this.detectedTonicHz = analysis.tonic.detected_hz;
      this.effectiveTonicHz = analysis.tonic.effective_hz;
      this.el.shrutiHzInput.value = this.effectiveTonicHz.toFixed(2);
      const off = analysis.tonic.cent_offset_from_12tet;
      this.el.shrutiKattaiBadge.textContent =
        `${analysis.tonic.kattai} (${off >= 0 ? "+" : ""}${off.toFixed(1)}¢)`;

      this.el.vocalCovLabel.textContent = `${analysis.vocal.voiced_pct.toFixed(0)}%`;
      this.el.violinCovLabel.textContent = `${analysis.violin.voiced_pct.toFixed(0)}%`;
      this.el.durationLabel.textContent = fmtClock(analysis.duration_s);

      // Auto-highlight Shanmukhapriya when opening the reference Shanmukhapriya concert
      if (!preserveViewport && analysis.title.toLowerCase().includes("shanmukhapriya")) {
        this.el.ragaSelect.value = "shanmukhapriya";
        this.swaraView.ragaKey = "shanmukhapriya";
      }

      this.swaraView.setData(analysis, preserveViewport);

      if (!preserveViewport) {
        this.audio.loadClip(clipId, analysis.duration_s);
        this.activeLoop = null;
        this.audio.clearLoop();
        this.swaraView.setLoop(null, null);
        this.el.loopRangeBadge.classList.add("hidden");
        this._setKdeMode(false, analysis.kde);

        // Populate Gamaka Microscope immediately with the prominent default 5s phrase
        const dStart = analysis.view_defaults.default_phrase_start_s;
        const dEnd = analysis.view_defaults.default_phrase_end_s;
        await this.fetchPhraseMetrics(dStart, dEnd, false);
      } else if (this.activeLoop) {
        await this.fetchPhraseMetrics(this.activeLoop.start, this.activeLoop.end, true);
      } else {
        this._setKdeMode(false, analysis.kde);
        const dStart = analysis.view_defaults.default_phrase_start_s;
        const dEnd = analysis.view_defaults.default_phrase_end_s;
        await this.fetchPhraseMetrics(dStart, dEnd, false);
      }
    } catch (err) {
      this.el.statusOverlay.textContent = `Error loading clip: ${err}`;
      this.el.statusOverlay.classList.remove("hidden");
      return;
    }

    this.el.statusOverlay.classList.add("hidden");
  }

  async applyLiveTonic(targetHz) {
    if (!this.activeClipId) return;
    await this.loadClip(this.activeClipId, targetHz, true);
  }

  _updateLoopBadge(startS, endS) {
    if (startS === null || endS === null || endS <= startS) {
      this.el.loopRangeBadge.classList.add("hidden");
      return;
    }
    this.el.loopRangeBadge.textContent = `Loop: ${startS.toFixed(2)}s–${endS.toFixed(2)}s (${(endS - startS).toFixed(2)}s)`;
    this.el.loopRangeBadge.classList.remove("hidden");
  }

  setActiveLoop(startS, endS, seekToStart = false) {
    this.activeLoop = { start: startS, end: endS };
    this.audio.setLoop(startS, endS);
    this.swaraView.setLoop(startS, endS);
    this._updateLoopBadge(startS, endS);
    if (seekToStart) this.audio.seek(startS);

    if (this._phraseFetchTimer) clearTimeout(this._phraseFetchTimer);
    this._phraseFetchTimer = setTimeout(() => {
      this.fetchPhraseMetrics(startS, endS, true);
    }, 60);
  }

  clearActiveLoop() {
    this.activeLoop = null;
    this.audio.clearLoop();
    this.swaraView.setLoop(null, null);
    this._updateLoopBadge(null, null);
    if (this.analysisData) {
      this._setKdeMode(false, this.analysisData.kde);
      const dStart = this.analysisData.view_defaults.default_phrase_start_s;
      const dEnd = this.analysisData.view_defaults.default_phrase_end_s;
      this.fetchPhraseMetrics(dStart, dEnd, false);
    }
  }

  _setKdeMode(isLoop, kdePayload) {
    this.el.kdeModeBadge.textContent = isLoop ? "Loop KDE" : "Full Clip KDE";
    this.el.kdeModeBadge.classList.toggle("loop-active", isLoop);
    this.kdeView.setKde(kdePayload);
  }

  async fetchPhraseMetrics(startS, endS, useLoopKde = true) {
    if (!this.activeClipId || endS <= startS) return;
    try {
      const res = await fetch(
        `/api/clips/${encodeURIComponent(this.activeClipId)}/phrase_metrics`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            start_s: startS,
            end_s: endS,
            tonic_hz: this.effectiveTonicHz,
          }),
        }
      );
      if (!res.ok) return;
      const m = await res.json();

      this.el.phraseWindowLabel.textContent =
        `${useLoopKde ? "Loop" : "Auto Phrase"}: ${m.start_s.toFixed(2)}s–${m.end_s.toFixed(2)}s (${m.duration_s.toFixed(2)}s)`;

      if (useLoopKde) {
        this._setKdeMode(true, m.kde);
      }

      this.phaseView.setMetrics(m);
      this._renderMetricCards(m);
    } catch (_) {
      // Ignore transient aborts during rapid loop dragging
    }
  }

  _renderMetricCards(m) {
    const fmtNum = (val, digits = 1, suffix = "") =>
      val === null || val === undefined || !Number.isFinite(val) ? "--" : `${val.toFixed(digits)}${suffix}`;

    this.el.mVocalRate.textContent = fmtNum(m.vocal.kampita_rate_hz, 2, " Hz");
    this.el.mViolinRate.textContent = fmtNum(m.violin.kampita_rate_hz, 2, " Hz");

    const vLocal = m.vocal.kampita_excursion_cents ?? m.vocal.peak_to_peak_cents;
    const aLocal = m.violin.kampita_excursion_cents ?? m.violin.peak_to_peak_cents;
    this.el.mVocalP2P.textContent = fmtNum(vLocal, 1, "¢");
    this.el.mViolinP2P.textContent = fmtNum(aLocal, 1, "¢");
    this.el.mExcursionSub.textContent =
      `Half-swing: Vocal ±${fmtNum(m.vocal.excursion_amplitude_cents, 1, "¢")} · Violin ±${fmtNum(m.violin.excursion_amplitude_cents, 1, "¢")}`;

    const fmtAnchor = (v) => {
      if (v.anchor_cents === null || v.anchor_cents === undefined) return "Unvoiced in window";
      const span = v.phrase_span_cents !== undefined ? ` · Span ${v.phrase_span_cents.toFixed(0)}¢` : "";
      return `${centsToSwaraLabel(v.anchor_cents)} [${v.trough_cents.toFixed(0)}..${v.crest_cents.toFixed(0)}¢]${span}`;
    };
    this.el.mVocalAnchor.textContent = fmtAnchor(m.vocal);
    this.el.mViolinAnchor.textContent = fmtAnchor(m.violin);

    const sh = m.shadowing || {};
    if (sh.lag_ms !== null && sh.lag_ms !== undefined) {
      const sign = sh.lag_ms >= 0 ? "+" : "";
      this.el.mShadowLag.textContent = `${sign}${sh.lag_ms.toFixed(0)} ms`;
      this.el.mShadowOctave.textContent = `${sh.octave_shift_cents >= 0 ? "+" : ""}${sh.octave_shift_cents}¢ oct`;
      this.el.mShadowSub.textContent =
        `Violin ${sh.lag_ms >= 0 ? "trails" : "leads"} Vocal · DTW dist ${fmtNum(sh.dtw_distance_cents, 1, "¢")} (${sh.aligned_frames} frames)`;
    } else {
      this.el.mShadowLag.textContent = "N/A";
      this.el.mShadowOctave.textContent = "--";
      this.el.mShadowSub.textContent = "Insufficient mutually voiced frames in window";
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.swaraScopeApp = new SwaraScopeWorkbench();
});

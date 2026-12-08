/**
 * SwaraScope Gamaka Microscope (Phase Portrait, Live Orbit Cursor & Diagnostics) + Workbench Controller
 */

function quantileSorted(sortedArr, q) {
  const n = sortedArr.length;
  if (n === 0) return 0;
  if (n === 1) return sortedArr[0];
  const pos = Math.max(0, Math.min(n - 1, q * (n - 1)));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sortedArr[lo] * (1 - frac) + sortedArr[hi] * frac;
}

class PhasePortraitView {
  constructor(canvasEl) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.metrics = null;

    // Top-bar global visibility & local microscope focus controls
    this.showVocal = true;
    this.showViolin = true;
    this.voiceFilter = "both"; // "both" | "vocal" | "violin"
    this.registerMode = "abs"; // "abs" | "fold"

    // Live 60 FPS playhead cursor state
    this.playheadS = null;
    this._cursorWasActive = false;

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

  setVoiceFilter(mode) {
    this.voiceFilter = mode;
    this.render();
  }

  setRegisterMode(mode) {
    this.registerMode = mode === "fold" ? "fold" : "abs";
    this.render();
  }

  setPlayhead(timeS) {
    this.playheadS = timeS;
    if (!this.metrics) return;
    const inWindow =
      timeS !== null &&
      Number.isFinite(timeS) &&
      timeS >= this.metrics.start_s - 0.02 &&
      timeS <= this.metrics.end_s + 0.02;

    if (inWindow || this._cursorWasActive) {
      this._cursorWasActive = inWindow;
      this.render();
    }
  }

  _transformPoints(rawPts) {
    if (!rawPts || rawPts.length === 0) return [];
    if (this.registerMode !== "fold") return rawPts;
    return rawPts.map((p) => ({
      t: p.t,
      c: ((p.c % 1200) + 1200) % 1200,
      dc_dt: p.dc_dt,
    }));
  }

  _isVocalVisible() {
    if (this.voiceFilter === "violin") return false;
    if (this.voiceFilter === "vocal") return true;
    return this.showVocal;
  }

  _isViolinVisible() {
    if (this.voiceFilter === "vocal") return false;
    if (this.voiceFilter === "violin") return true;
    return this.showViolin;
  }

  render() {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#090C12";
    ctx.fillRect(0, 0, w, h);

    const padL = 46;
    const padR = 14;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    const vPts = this._isVocalVisible()
      ? this._transformPoints(this.metrics?.vocal?.phase_portrait)
      : [];
    const aPts = this._isViolinVisible()
      ? this._transformPoints(this.metrics?.violin?.phase_portrait)
      : [];
    const allPts = [...vPts, ...aPts];

    if (allPts.length < 2) {
      ctx.fillStyle = "#64748B";
      ctx.font = '11px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Select a voiced phrase on the Swara-Canvas", w / 2, h / 2);
      return;
    }

    // Tight Auto-Framing: 2nd–98th percentile cents + 45c padding (min span 180c)
    const cVals = allPts.map((p) => p.c).sort((a, b) => a - b);
    const vAbsVals = allPts.map((p) => Math.abs(p.dc_dt)).sort((a, b) => a - b);

    let cMin = quantileSorted(cVals, 0.02) - 45;
    let cMax = quantileSorted(cVals, 0.98) + 45;
    if (cMax - cMin < 180) {
      const mid = 0.5 * (cMin + cMax);
      cMin = mid - 90;
      cMax = mid + 90;
    }
    if (this.registerMode === "fold") {
      cMin = Math.max(-20, cMin);
      cMax = Math.min(1220, cMax);
      if (cMax - cMin < 180) {
        const mid = Math.max(90, Math.min(1110, 0.5 * (cMin + cMax)));
        cMin = mid - 90;
        cMax = mid + 90;
      }
    }

    // Symmetric velocity framing via 98th percentile of |dc/dt| with +/-1500 c/s floor
    const p98Speed = quantileSorted(vAbsVals, 0.98);
    const maxSpeed = Math.max(1500, Math.min(7500, Math.ceil((p98Speed * 1.15) / 250) * 250));

    const toX = (c) => padL + ((c - cMin) / Math.max(1e-6, cMax - cMin)) * plotW;
    const toY = (v) => padT + (1 - (v + maxSpeed) / (2 * maxSpeed)) * plotH;

    // Subtle 100-cent vertical swara guides with Carnatic register labels
    const firstSemi = Math.ceil(cMin / 100) * 100;
    ctx.font = '9.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const swaraNames = ["S", "R₁", "R₂", "G₂", "G₃", "M₁", "M₂", "P", "D₁", "D₂", "N₂", "N₃"];
    for (let sc = firstSemi; sc <= cMax; sc += 100) {
      const x = Math.round(toX(sc)) + 0.5;
      if (x < padL || x > padL + plotW) continue;
      const isSa = sc % 1200 === 0;
      ctx.strokeStyle = isSa ? "rgba(245, 176, 65, 0.36)" : "rgba(30, 41, 59, 0.55)";
      ctx.lineWidth = isSa ? 1.25 : 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      if ((cMax - cMin) < 1100 || sc % 200 === 0) {
        const semiIdx = Math.round(sc / 100);
        const pc = ((semiIdx % 12) + 12) % 12;
        const oct = this.registerMode === "fold" ? 0 : Math.floor(semiIdx / 12);
        let lbl = swaraNames[pc];
        if (oct > 0) lbl = `${lbl}̇`;
        else if (oct < 0) lbl = `${lbl}̣`;
        if (this.registerMode === "fold" && sc === 1200) lbl = "Ṡ";
        ctx.fillStyle = isSa ? "#F5B041" : "#64748B";
        ctx.fillText(lbl, x, padT + plotH + 4);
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

    // Draw geometric phase orbits + Live 60 FPS Orbit Cursors
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    const liveActive =
      this.playheadS !== null &&
      this.metrics &&
      this.playheadS >= this.metrics.start_s &&
      this.playheadS <= this.metrics.end_s;
    const baseOpacityScale = liveActive ? 0.52 : 1.0;

    if (aPts.length >= 2) {
      this._drawOrbit(ctx, aPts, toX, toY, "56, 189, 248", baseOpacityScale);
    }
    if (vPts.length >= 2) {
      this._drawOrbit(ctx, vPts, toX, toY, "245, 176, 65", baseOpacityScale);
    }

    if (liveActive) {
      if (aPts.length >= 2) {
        this._drawLiveCursor(ctx, aPts, this.playheadS, toX, toY, "56, 189, 248", "#BAE6FD");
      }
      if (vPts.length >= 2) {
        this._drawLiveCursor(ctx, vPts, this.playheadS, toX, toY, "245, 176, 65", "#FEF08A");
      }
    }

    ctx.restore();
  }

  _drawOrbit(ctx, pts, toX, toY, rgb, opacityScale = 1.0) {
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const n = pts.length;
    for (let i = 1; i < n; i++) {
      const p0 = pts[i - 1];
      const p1 = pts[i];
      // Strict stroke lift across unvoiced gaps (> 20 ms) or discontinuous jumps (> 220c, incl. 0/1200 wrap)
      if ((p1.t - p0.t) > 0.022 || Math.abs(p1.c - p0.c) > 220) continue;
      const alpha = (0.24 + 0.64 * (i / n)) * opacityScale;
      ctx.strokeStyle = `rgba(${rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      ctx.moveTo(toX(p0.c), toY(p0.dc_dt));
      ctx.lineTo(toX(p1.c), toY(p1.dc_dt));
      ctx.stroke();
    }
  }

  _drawLiveCursor(ctx, pts, playheadS, toX, toY, rgb, coreHex) {
    const trailWindowS = 0.15;
    const tMin = playheadS - trailWindowS;

    // Collect trail points inside [playheadS - 150ms, playheadS]
    const trail = [];
    let headPt = null;

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.t < tMin) continue;
      if (p.t <= playheadS) {
        trail.push(p);
      } else {
        // Interpolate smoothly between pts[i-1] and pts[i] when contiguous
        if (i > 0) {
          const prev = pts[i - 1];
          const dt = p.t - prev.t;
          if (dt > 0 && dt <= 0.022 && Math.abs(p.c - prev.c) <= 220 && playheadS >= prev.t) {
            const u = (playheadS - prev.t) / dt;
            headPt = {
              t: playheadS,
              c: prev.c + u * (p.c - prev.c),
              dc_dt: prev.dc_dt + u * (p.dc_dt - prev.dc_dt),
            };
          }
        }
        break;
      }
    }

    if (!headPt && trail.length > 0) {
      const last = trail[trail.length - 1];
      if (playheadS - last.t <= 0.025) {
        headPt = last;
      }
    }
    if (headPt) {
      trail.push(headPt);
    }

    // Draw fading ~150 ms motion trail
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let i = 1; i < trail.length; i++) {
      const p0 = trail[i - 1];
      const p1 = trail[i];
      if ((p1.t - p0.t) > 0.025 || Math.abs(p1.c - p0.c) > 220) continue;
      const age = Math.max(0, Math.min(1, (playheadS - p1.t) / trailWindowS));
      const fade = 1 - age;
      ctx.strokeStyle = `rgba(${rgb}, ${(0.20 + 0.78 * fade).toFixed(3)})`;
      ctx.lineWidth = 1.6 + 1.8 * fade;
      ctx.beginPath();
      ctx.moveTo(toX(p0.c), toY(p0.dc_dt));
      ctx.lineTo(toX(p1.c), toY(p1.dc_dt));
      ctx.stroke();
    }

    // Draw glowing instantaneous head dot
    if (headPt) {
      const hx = toX(headPt.c);
      const hy = toY(headPt.dc_dt);

      const glow = ctx.createRadialGradient(hx, hy, 1, hx, hy, 11);
      glow.addColorStop(0, `rgba(${rgb}, 0.85)`);
      glow.addColorStop(0.45, `rgba(${rgb}, 0.30)`);
      glow.addColorStop(1, `rgba(${rgb}, 0.0)`);
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(hx, hy, 11, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = coreHex;
      ctx.beginPath();
      ctx.arc(hx, hy, 3.6, 0, Math.PI * 2);
      ctx.fill();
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
    this.activeRaga = "shanmukhapriya";
    this.activeLoop = null; // { start, end }
    this.treatiseLens = "unified"; // "unified" | "ratnakara" | "dasavidha" | "ssp"
    this.currentPhraseEvents = [];
    this.selectedEventKey = null;
    this.selectedEvent = null;
    this.clipAnnotations = new Map(); // spanKey -> latest annotation record
    this._phraseFetchTimer = null;
    this._jobPollTimer = null;

    this.audio = new StemAudioEngine();
    this.swaraView = new SwaraCanvasView(
      document.getElementById("swaraCanvas"),
      document.getElementById("hoverHud")
    );
    this.kdeView = new KdeFingerprintView(
      document.getElementById("kdeCanvas"),
      this.swaraView,
      document.getElementById("kdeHoverHud")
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
      gamakaLegend: document.getElementById("gamakaLegend"),
      mixBarVocal: document.getElementById("mixBarVocal"),
      mixBarViolin: document.getElementById("mixBarViolin"),
      mixPctVocal: document.getElementById("mixPctVocal"),
      mixPctViolin: document.getElementById("mixPctViolin"),
      ornamentPillsRow: document.getElementById("ornamentPillsRow"),
      treatiseInspector: document.getElementById("treatiseInspector"),
      annoVoiceSelect: document.getElementById("annoVoiceSelect"),
      annoConfirmBtn: document.getElementById("annoConfirmBtn"),
      annoRelabelSelect: document.getElementById("annoRelabelSelect"),
      annoSaveBtn: document.getElementById("annoSaveBtn"),
      annoRejectBtn: document.getElementById("annoRejectBtn"),
      annoFeedbackText: document.getElementById("annoFeedbackText"),
      annoCounterPill: document.getElementById("annoCounterPill"),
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
      this.phaseView.setPlayhead(t);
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

    // KDE view mode toggle (Synced vs Folded 1-Oct)
    document.querySelectorAll("[data-kde-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-kde-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.kdeView.setViewMode(btn.dataset.kdeView);
      });
    });

    // Phase portrait voice filter (Both | Vocal | Violin)
    document.querySelectorAll("[data-phase-voice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-phase-voice]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.phaseView.setVoiceFilter(btn.dataset.phaseVoice);
      });
    });

    // Phase portrait register mode (Abs | Fold Oct)
    document.querySelectorAll("[data-phase-register]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-phase-register]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.phaseView.setRegisterMode(btn.dataset.phaseRegister);
      });
    });

    // Raga highlight selector — triggers live raga-aware re-segmentation (< 60 ms warm)
    this.el.ragaSelect.addEventListener("change", (e) => {
      const ragaVal = e.target.value;
      this.activeRaga = ragaVal === "none" ? "chromatic" : ragaVal;
      this.swaraView.ragaKey = ragaVal;
      this.swaraView.render();
      this.kdeView.render();
      if (this.activeClipId) {
        this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
      }
    });

    // Inline Active-Learning Annotation Bar actions
    this.el.annoConfirmBtn.addEventListener("click", () => this._submitAnnotation("confirmed"));
    this.el.annoSaveBtn.addEventListener("click", () => {
      const chosen = this.el.annoRelabelSelect.value;
      if (!chosen) {
        this._flashAnnotationFeedback("Choose a label first", true);
        return;
      }
      const status = chosen === "multi_swara" ? "multi_swara" : (chosen === "not_an_ornament" ? "rejected" : "relabeled");
      this._submitAnnotation(status, chosen);
    });
    this.el.annoRejectBtn.addEventListener("click", () => this._submitAnnotation("rejected", "not_an_ornament"));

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

    // 3-way Ribbon Color Mode (Voice | Velocity | Gamaka)
    document.querySelectorAll(".ribbon-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".ribbon-mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.dataset.ribbonMode;
        this.swaraView.ribbonMode = mode;
        if (this.el.gamakaLegend) {
          this.el.gamakaLegend.classList.toggle("hidden", mode !== "gamaka");
        }
        this.swaraView.render();
      });
    });

    // Cross-Treatise Nomenclature Lens (Unified | Ratnakara | Dasavidha | SSP) — instant client-side re-label
    document.querySelectorAll(".lens-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".lens-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.treatiseLens = btn.dataset.lens;
        this.swaraView.treatiseLens = this.treatiseLens;
        this._renderOrnamentPills(this.currentPhraseEvents);
        this._renderTreatiseInspector(this.selectedEvent);
      });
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
    await this.refreshAnnotationSummary();
    await this.refreshClips();
  }

  _spanKey(clipId, voice, startS, endS) {
    return `${clipId}|${voice}|${Number(startS).toFixed(2)}|${Number(endS).toFixed(2)}`;
  }

  _findAnnotationForEvent(ev) {
    if (!ev || !this.activeClipId) return null;
    const direct = this.clipAnnotations.get(this._spanKey(this.activeClipId, ev.voice, ev.start_s, ev.end_s));
    if (direct) return direct;
    // Also match close spans (+/- 0.05s) in case user looped slightly wider
    for (const rec of this.clipAnnotations.values()) {
      if (
        rec.voice === ev.voice &&
        Math.abs(rec.start_s - ev.start_s) <= 0.05 &&
        Math.abs(rec.end_s - ev.end_s) <= 0.05
      ) {
        return rec;
      }
    }
    return null;
  }

  async refreshAnnotationSummary() {
    try {
      const res = await fetch("/api/annotations/summary");
      if (!res.ok) return;
      const s = await res.json();
      if (this.el.annoCounterPill) {
        this.el.annoCounterPill.textContent = `Dataset: ${s.total || 0} verified`;
      }
    } catch (_) {}
  }

  async refreshClipAnnotations(clipId) {
    this.clipAnnotations.clear();
    if (!clipId) return;
    try {
      const res = await fetch(`/api/annotations?clip_id=${encodeURIComponent(clipId)}`);
      if (!res.ok) return;
      const data = await res.json();
      for (const rec of data.annotations || []) {
        this.clipAnnotations.set(this._spanKey(rec.clip_id, rec.voice, rec.start_s, rec.end_s), rec);
      }
    } catch (_) {}
  }

  _flashAnnotationFeedback(msg, isError = false) {
    if (!this.el.annoFeedbackText) return;
    this.el.annoFeedbackText.textContent = msg;
    this.el.annoFeedbackText.style.color = isError ? "#FDA4AF" : "#6EE7B7";
    clearTimeout(this._annoFeedbackTimer);
    this._annoFeedbackTimer = setTimeout(() => {
      if (this.el.annoFeedbackText) this.el.annoFeedbackText.textContent = "";
    }, 2400);
  }

  async _submitAnnotation(status, explicitTrueLabel = null) {
    if (!this.activeClipId) return;
    const ev = this.selectedEvent;
    let voice = this.el.annoVoiceSelect.value || "vocal";
    let startS, endS, predicted;

    if (ev && (!this.activeLoop || Math.abs(this.activeLoop.start - Math.max(0, ev.start_s - 0.15)) < 0.05)) {
      voice = ev.voice;
      startS = ev.start_s;
      endS = ev.end_s;
      predicted = ev.primitive_id;
    } else if (this.activeLoop && this.activeLoop.end > this.activeLoop.start) {
      startS = this.activeLoop.start;
      endS = this.activeLoop.end;
      predicted = ev ? ev.primitive_id : "manual_span";
    } else if (ev) {
      voice = ev.voice;
      startS = ev.start_s;
      endS = ev.end_s;
      predicted = ev.primitive_id;
    } else {
      this._flashAnnotationFeedback("Select a pill or drag a loop first", true);
      return;
    }

    const trueLabel = explicitTrueLabel || (status === "confirmed" ? predicted : "not_an_ornament");

    try {
      const res = await fetch("/api/annotations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_id: this.activeClipId,
          voice,
          start_s: startS,
          end_s: endS,
          tonic_hz: this.effectiveTonicHz,
          raga: this.activeRaga || "chromatic",
          predicted_primitive: predicted,
          true_label: trueLabel,
          status,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      const rec = data.annotation;
      this.clipAnnotations.set(this._spanKey(rec.clip_id, rec.voice, rec.start_s, rec.end_s), rec);
      if (data.summary && this.el.annoCounterPill) {
        this.el.annoCounterPill.textContent = `Dataset: ${data.summary.total} verified`;
      }
      this.el.annoRelabelSelect.value = "";
      this._renderOrnamentPills(this.currentPhraseEvents);
      this._renderTreatiseInspector(this.selectedEvent);
      this._flashAnnotationFeedback(`Saved (${status}: ${trueLabel})`);
    } catch (err) {
      this._flashAnnotationFeedback(`Error: ${err.message || err}`, true);
    }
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
        opt.textContent = clip.display_label;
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

  async loadClip(clipId, tonicOverrideHz = null, preserveViewport = false, ragaOverride = null) {
    this.activeClipId = clipId;
    if (!preserveViewport) {
      this.el.statusOverlay.textContent = "Loading dual-voice contour & KDE…";
      this.el.statusOverlay.classList.remove("hidden");
    }

    try {
      const params = new URLSearchParams();
      if (tonicOverrideHz) params.set("tonic_hz", tonicOverrideHz.toFixed(4));
      if (ragaOverride) params.set("raga", ragaOverride);
      const qs = params.toString() ? `?${params.toString()}` : "";
      const res = await fetch(`/api/clips/${encodeURIComponent(clipId)}/analysis${qs}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const analysis = await res.json();
      this.analysisData = analysis;

      this.detectedTonicHz = analysis.tonic.detected_hz;
      this.effectiveTonicHz = analysis.tonic.effective_hz;
      this.activeRaga = analysis.raga || "chromatic";
      this.el.shrutiHzInput.value = this.effectiveTonicHz.toFixed(2);
      const off = analysis.tonic.cent_offset_from_12tet;
      this.el.shrutiKattaiBadge.textContent =
        `${analysis.tonic.kattai} (${off >= 0 ? "+" : ""}${off.toFixed(1)}¢)`;

      this.el.vocalCovLabel.textContent = `${analysis.vocal.voiced_pct.toFixed(0)}%`;
      this.el.violinCovLabel.textContent = `${analysis.violin.voiced_pct.toFixed(0)}%`;
      this.el.durationLabel.textContent = fmtClock(analysis.duration_s);

      // Sync Raga Highlight dropdown with clip's active raga on initial load
      if (!preserveViewport) {
        const uiRaga = this.activeRaga === "chromatic" ? "none" : this.activeRaga;
        this.el.ragaSelect.value = uiRaga;
        this.swaraView.ragaKey = uiRaga;
        await this.refreshClipAnnotations(clipId);
      }

      this.swaraView.setData(analysis, preserveViewport);

      if (!preserveViewport) {
        this.audio.loadClip(clipId, analysis.duration_s);
        this.activeLoop = null;
        this.audio.clearLoop();
        this.swaraView.setLoop(null, null);
        this.el.loopRangeBadge.classList.add("hidden");
        this._setKdeMode(false, analysis.kde, analysis.folded_kde);

        // Populate Gamaka Microscope immediately with the prominent default 5s phrase
        const dStart = analysis.view_defaults.default_phrase_start_s;
        const dEnd = analysis.view_defaults.default_phrase_end_s;
        await this.fetchPhraseMetrics(dStart, dEnd, false);
      } else if (this.activeLoop) {
        await this.fetchPhraseMetrics(this.activeLoop.start, this.activeLoop.end, true);
      } else {
        this._setKdeMode(false, analysis.kde, analysis.folded_kde);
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
    await this.loadClip(this.activeClipId, targetHz, true, this.activeRaga);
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
      this._setKdeMode(false, this.analysisData.kde, this.analysisData.folded_kde);
      const dStart = this.analysisData.view_defaults.default_phrase_start_s;
      const dEnd = this.analysisData.view_defaults.default_phrase_end_s;
      this.fetchPhraseMetrics(dStart, dEnd, false);
    }
  }

  _setKdeMode(isLoop, kdePayload, foldedKdePayload) {
    this.el.kdeModeBadge.textContent = isLoop ? "Loop" : "Full Clip";
    this.el.kdeModeBadge.classList.toggle("loop-active", isLoop);
    this.kdeView.setKde(kdePayload, foldedKdePayload);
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
            raga: this.activeRaga || "chromatic",
          }),
        }
      );
      if (!res.ok) return;
      const m = await res.json();

      this.el.phraseWindowLabel.textContent =
        `${useLoopKde ? "Loop" : "Auto"}: ${m.start_s.toFixed(2)}s–${m.end_s.toFixed(2)}s (${m.duration_s.toFixed(2)}s)`;

      if (useLoopKde) {
        this._setKdeMode(true, m.kde, m.folded_kde);
      }

      this.phaseView.setMetrics(m);
      this._renderMetricCards(m);

      const mixSummary = useLoopKde ? m.phrase_gamaka_summary : (this.analysisData?.gamaka_summary || m.phrase_gamaka_summary);
      if (mixSummary) {
        this._renderGamakaMix(mixSummary);
      }

      const events = m.phrase_events || [];
      this.currentPhraseEvents = events;
      // Preserve currently selected ornament if still present; otherwise auto-highlight first non-nyasa ornament
      if (this.selectedEventKey) {
        const stillThere = events.find((e) => this._eventKey(e) === this.selectedEventKey);
        if (!stillThere) {
          this.selectedEvent = events.find((e) => e.macro_state !== 1) || events[0] || null;
          this.selectedEventKey = this.selectedEvent ? this._eventKey(this.selectedEvent) : null;
        } else {
          this.selectedEvent = stillThere;
        }
      } else {
        this.selectedEvent = events.find((e) => e.macro_state !== 1) || events[0] || null;
        this.selectedEventKey = this.selectedEvent ? this._eventKey(this.selectedEvent) : null;
      }
      this._renderOrnamentPills(events);
      this._renderTreatiseInspector(this.selectedEvent);
    } catch (_) {
      // Ignore transient aborts during rapid loop dragging
    }
  }

  _eventKey(ev) {
    return `${ev.voice}:${ev.primitive_id}:${ev.start_s.toFixed(3)}:${ev.end_s.toFixed(3)}`;
  }

  _renderGamakaMix(summary) {
    const fillBar = (barEl, pctEl, stats) => {
      if (!barEl || !stats) return;
      const segs = [
        { pct: stats.nyasa_pct || 0, color: "#34D399", name: "Nyasa" },
        { pct: stats.oscillation_pct || 0, color: "#F5B041", name: "Oscillation" },
        { pct: stats.glide_accent_pct || 0, color: "#F472B6", name: "Glide/Accent" },
        { pct: stats.strike_compound_pct || 0, color: "#A78BFA", name: "Strike" },
        { pct: stats.transition_pct || 0, color: "#64748B", name: "Transition" },
      ];
      barEl.innerHTML = segs
        .filter((s) => s.pct > 0.2)
        .map((s) => `<span class="sb-seg" style="width:${s.pct.toFixed(1)}%;background:${s.color}" title="${s.name}: ${s.pct.toFixed(1)}%"></span>`)
        .join("");
      if (pctEl) {
        pctEl.textContent = `N ${Math.round(stats.nyasa_pct || 0)}% · O ${Math.round(stats.oscillation_pct || 0)}% · G ${Math.round(stats.glide_accent_pct || 0)}% · S ${Math.round(stats.strike_compound_pct || 0)}%`;
      }
    };
    fillBar(this.el.mixBarVocal, this.el.mixPctVocal, summary.vocal);
    fillBar(this.el.mixBarViolin, this.el.mixPctViolin, summary.violin);
  }

  _formatPillMeta(ev) {
    if (ev.macro_state === 2 && ev.rate_hz > 0) {
      return `${ev.anchor_swara} · ${ev.rate_hz.toFixed(1)} Hz`;
    }
    if (ev.macro_state === 3 && Math.abs(ev.delta_cents) >= 60) {
      const arrow = ev.delta_cents >= 0 ? "↑" : "↓";
      return `${arrow} ${ev.delta_cents >= 0 ? "+" : ""}${Math.round(ev.delta_cents)}¢`;
    }
    return `${ev.anchor_swara} · ${(ev.duration_s * 1000).toFixed(0)}ms`;
  }

  _renderOrnamentPills(events) {
    const row = this.el.ornamentPillsRow;
    if (!row) return;
    if (!events || events.length === 0) {
      row.innerHTML = `<span class="pill-empty">No ornaments detected in active window</span>`;
      return;
    }

    row.innerHTML = "";
    for (const ev of events) {
      const key = this._eventKey(ev);
      const mInfo = GAMAKA_MACRO_COLORS[ev.macro_state] || GAMAKA_MACRO_COLORS[5];
      const proj = formatTreatiseLabel(ev, this.treatiseLens);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ornament-pill" + (key === this.selectedEventKey ? " selected" : "");
      btn.style.borderColor = `${mInfo.hex}66`;

      const vTag = ev.voice === "vocal" ? "VCL" : "VLN";
      const labelHtml = proj.isDimmed
        ? `<span class="pill-dim">${proj.text}</span>`
        : `<span>${proj.text}</span>`;
      const misritaHtml = ev.is_misrita ? `<span class="pill-misrita">M</span>` : "";
      const verifiedRec = this._findAnnotationForEvent(ev);
      const verifiedHtml = verifiedRec ? `<span class="pill-verified" title="Verified: ${verifiedRec.true_label}">✓</span>` : "";

      btn.innerHTML =
        `<i class="pill-dot" style="background:${mInfo.hex}"></i>` +
        `<span class="pill-voice ${ev.voice}">${vTag}</span>` +
        `${labelHtml}` +
        `<span style="color:#94A3B8">· ${this._formatPillMeta(ev)}</span>` +
        misritaHtml +
        verifiedHtml;

      btn.addEventListener("click", () => this._selectOrnamentEvent(ev));
      row.appendChild(btn);
    }
  }

  _selectOrnamentEvent(ev) {
    this.selectedEvent = ev;
    this.selectedEventKey = this._eventKey(ev);
    if (this.el.annoVoiceSelect) {
      this.el.annoVoiceSelect.value = ev.voice;
    }
    this._renderOrnamentPills(this.currentPhraseEvents);
    this._renderTreatiseInspector(ev);

    // Snap Swara-Canvas loop to [start - 0.15s, end + 0.15s] clamped and zoom/center view
    const dur = this.analysisData ? this.analysisData.duration_s : ev.end_s + 0.15;
    const loopStart = Math.max(0, ev.start_s - 0.15);
    const loopEnd = Math.min(dur, ev.end_s + 0.15);

    this.swaraView.focusTimeWindow(loopStart, loopEnd);
    this.setActiveLoop(loopStart, loopEnd, true);
  }

  _renderTreatiseInspector(ev) {
    const box = this.el.treatiseInspector;
    if (!box) return;
    if (!ev) {
      box.innerHTML = `<span class="insp-placeholder">Click any ornament pill or drag a loop to inspect &amp; verify</span>`;
      return;
    }

    const mInfo = GAMAKA_MACRO_COLORS[ev.macro_state] || GAMAKA_MACRO_COLORS[5];
    const lbls = ev.treatise_labels || {};
    const voiceLabel = ev.voice === "vocal" ? "Vocal" : "Violin";
    const voiceColor = ev.voice === "vocal" ? "#F5B041" : "#38BDF8";
    const verifiedRec = this._findAnnotationForEvent(ev);

    const physBits = [];
    if (ev.swaras_crossed !== undefined && ev.swaras_crossed > 0) {
      physBits.push(`${ev.swaras_crossed} swara${ev.swaras_crossed === 1 ? "" : "s"}`);
    }
    const spanC = ev.total_span_cents !== undefined ? ev.total_span_cents : ev.excursion_cents;
    if (spanC > 0) physBits.push(`${Math.round(spanC)}¢`);
    if (ev.rate_hz > 0) physBits.push(`${ev.rate_hz.toFixed(1)} Hz`);
    if (Math.abs(ev.delta_cents) >= 45) {
      physBits.push(`Δ ${ev.delta_cents >= 0 ? "+" : ""}${Math.round(ev.delta_cents)}¢`);
    }
    physBits.push(`${ev.duration_s.toFixed(2)}s`);

    const sourceBadge = verifiedRec
      ? `<span class="insp-source-badge verified">Verified ✓ (${verifiedRec.true_label})</span>`
      : `<span class="insp-source-badge">Heuristic v0.2.1</span>`;

    const chip = (name, val) => {
      if (val) {
        return `<span class="insp-chip"><span class="chip-k">${name}</span><span class="chip-v">${val}</span></span>`;
      }
      return `<span class="insp-chip"><span class="chip-k">${name}</span><span class="chip-v dim">—</span></span>`;
    };

    const misritaBadge = ev.is_misrita ? `<span class="insp-misrita-badge">Misrita</span>` : "";

    box.innerHTML =
      `<div class="insp-telemetry">` +
        `<span style="color:${voiceColor};font-weight:700">${voiceLabel}</span>` +
        `<span style="color:${mInfo.hex};font-weight:700">${lbls.unified || ev.primitive_id}</span>` +
        `<span style="color:#94A3B8">${physBits.join(" · ")}</span>` +
        sourceBadge +
        misritaBadge +
      `</div>` +
      `<div class="insp-treatises">` +
        chip("Ratnakara", lbls.ratnakara) +
        chip("Dasavidha", lbls.dasavidha) +
        chip("SSP", lbls.ssp) +
      `</div>`;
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

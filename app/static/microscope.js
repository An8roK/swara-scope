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

    // Pinned comparison ghost trace (v0.4.0) & live mic shadow orbit (v0.5.0)
    this.ghost = null;
    this.liveUserOrbit = [];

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

  setGhost(ghostObj) {
    this.ghost = ghostObj || null;
    this.render();
  }

  clearGhost() {
    this.ghost = null;
    this.render();
  }

  setLiveUserOrbit(pts) {
    this.liveUserOrbit = Array.isArray(pts) ? pts : [];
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
    const gPts = this.ghost ? this._transformPoints(this.ghost.pts) : [];
    const uPts = this.liveUserOrbit.length > 0 ? this._transformPoints(this.liveUserOrbit) : [];
    const allPts = [...vPts, ...aPts, ...gPts, ...uPts];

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

    if (gPts.length >= 2) {
      this._drawGhostOrbit(ctx, gPts, toX, toY);
    }
    if (aPts.length >= 2) {
      this._drawOrbit(ctx, aPts, toX, toY, "56, 189, 248", baseOpacityScale);
    }
    if (vPts.length >= 2) {
      this._drawOrbit(ctx, vPts, toX, toY, "245, 176, 65", baseOpacityScale);
    }
    if (uPts.length >= 2) {
      this._drawOrbit(ctx, uPts, toX, toY, "34, 211, 238", 0.96);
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

  _drawGhostOrbit(ctx, pts, toX, toY) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.44)";
    ctx.lineWidth = 1.5;
    const n = pts.length;
    ctx.beginPath();
    let penDown = false;
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      if (i > 0) {
        const prev = pts[i - 1];
        if ((p.t - prev.t) > 0.025 || Math.abs(p.c - prev.c) > 220) {
          penDown = false;
        }
      }
      const x = toX(p.c);
      const y = toY(p.dc_dt);
      if (!penDown) {
        ctx.moveTo(x, y);
        penDown = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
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
    this.trackRoles = {
      lead_instrument: "vocal",
      accompaniment_instrument: "violin",
      lead_label: "Vocal",
      accompaniment_label: "Violin",
      inferred_from: "default",
    };
    this.ragaCatalog = null;
    this.ragaIndex = new Map(); // slug -> raga object
    this._ragaPickerOpen = false;
    this._ragaPickerFiltered = [];
    this._ragaPickerHighlightIdx = 0;
    this.autoReattribute = true;
    this.activeLoop = null; // { start, end }
    this.treatiseLens = "unified"; // "unified" | "ratnakara" | "dasavidha" | "ssp"
    this.currentPhraseEvents = [];
    this.selectedEventKey = null;
    this.selectedEvent = null;
    this.clipAnnotations = new Map(); // spanKey -> latest annotation record
    this.ragaVoice = "vocal"; // "vocal" | "violin"
    this.ragaProfile = null;
    this.ragaDrawerOpen = false;
    this._trigramCycleState = new Map(); // phraseKey -> last occurrence index
    this._activeTrigramKey = null;
    this._ragaFetchSeq = 0;
    this._interplayFetchSeq = 0;
    this.interplayData = null;
    this.motifResult = null;
    this.motifOctaveInvariant = true;
    this.sangatiDrawerOpen = false;
    this.sangatiSortMode = "similarity"; // "similarity" | "chronological"
    this.sangatiViewMode = "cards"; // "cards" | "overlay"
    this.selectedMotifRank = null;
    this.overlayVisibleRanks = new Set();
    this.currentPhraseMetrics = null;
    this.pinnedGhost = null;
    this.practiceDrawerOpen = false;
    this.clusterDrawerOpen = false;
    this.clusterMethod = "umap_hdbscan";
    this.clusterFeatureSpace = "all";
    this.clusterInstrumentFilter = "all";
    this.clusterMinSize = 25;
    this.clusterK = 10;
    this.clusterLoadedOnce = false;
    this.classifierMode = "rules"; // "rules" (default champion) | "ml" (opt-in challenger)
    this.mlStatus = null;
    this.publicDemo = false;
    this.practiceRecordMode = null; // "shadow" | "callresp" | null
    this._practiceAutoStopTimer = null;
    this._practiceTrace = [];
    this._practiceOrbit = [];
    this._practiceRefWindow = null;
    this._phraseFetchTimer = null;
    this._jobPollTimer = null;

    this.audio = new StemAudioEngine();
    this.mic = new LiveMicTracker();
    this.swaraView = new SwaraCanvasView(
      document.getElementById("swaraCanvas"),
      document.getElementById("hoverHud")
    );
    this.kdeView = new KdeFingerprintView(
      document.getElementById("kdeCanvas"),
      this.swaraView,
      document.getElementById("kdeHoverHud")
    );
    this.interplayView = new InterplayRibbonView(
      document.getElementById("interplayCanvas"),
      this.swaraView,
      document.getElementById("interplayHoverHud")
    );
    this.phaseView = new PhasePortraitView(document.getElementById("phaseCanvas"));
    this.clusterExplorer =
      typeof GamakaClusterExplorer === "function"
        ? new GamakaClusterExplorer({
            canvas: document.getElementById("clusterScatterCanvas"),
            hoverHud: document.getElementById("clusterHoverHud"),
            cardsWrap: document.getElementById("clusterCardsWrap"),
            axisInfoEl: document.getElementById("clusterAxisInfo"),
            statsEl: document.getElementById("clusterStatsText"),
            detailBox: document.getElementById("clusterBulkBar"),
            bulkLabelSelect: document.getElementById("clBulkLabelSelect"),
            bulkVerifyBtn: document.getElementById("clBulkVerifyBtn"),
            bulkFeedbackEl: document.getElementById("clBulkFeedback"),
            onSelectSpan: (pt, autoPlay) => this._auditionClusterPoint(pt, autoPlay),
            onBulkVerified: (out) => {
              if (out && this.el.annoCounterPill) {
                this.el.annoCounterPill.textContent = `Dataset: ${out.total_verified || 0} verified`;
              }
              if (this.activeClipId) this.refreshClipAnnotations(this.activeClipId);
            },
          })
        : null;

    this._cacheDom();
    this._wireCallbacks();
    this._wireControls();
    this._wireModal();
    this._wireKeyboard();

    window.addEventListener("resize", () => {
      this.swaraView.resize();
      this.kdeView.resize();
      this.interplayView.resize();
      this.phaseView.resize();
      if (this.clusterExplorer) this.clusterExplorer.resize();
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
      leadInstrumentSelect: document.getElementById("leadInstrumentSelect"),
      accompInstrumentSelect: document.getElementById("accompInstrumentSelect"),
      autoReattributeBtn: document.getElementById("autoReattributeBtn"),
      autoReattributeLabel: document.getElementById("autoReattributeLabel"),
      bleedFixCountBadge: document.getElementById("bleedFixCountBadge"),
      flipVoiceBtn: document.getElementById("flipVoiceBtn"),
      resetFlipsBtn: document.getElementById("resetFlipsBtn"),
      kdeModeBadge: document.getElementById("kdeModeBadge"),
      playPauseBtn: document.getElementById("playPauseBtn"),
      playPauseIcon: document.getElementById("playPauseIcon"),
      currentTimeLabel: document.getElementById("currentTimeLabel"),
      durationLabel: document.getElementById("durationLabel"),
      loopRangeBadge: document.getElementById("loopRangeBadge"),
      volVocal: document.getElementById("volVocal"),
      volViolin: document.getElementById("volViolin"),
      volOriginal: document.getElementById("volOriginal"),
      volDrone: document.getElementById("volDrone"),
      loopToggleBtn: document.getElementById("loopToggleBtn"),
      setLoopABtn: document.getElementById("setLoopABtn"),
      setLoopBBtn: document.getElementById("setLoopBBtn"),
      loopSelectionBtn: document.getElementById("loopSelectionBtn"),
      callRespGapSelect: document.getElementById("callRespGapSelect"),
      practiceDrawerToggleBtn: document.getElementById("practiceDrawerToggleBtn"),
      practiceDrawerChevron: document.getElementById("practiceDrawerChevron"),
      practiceDrawerCloseBtn: document.getElementById("practiceDrawerCloseBtn"),
      practiceLabDrawer: document.getElementById("practiceLabDrawer"),
      clusterDrawerToggleBtn: document.getElementById("clusterDrawerToggleBtn"),
      clusterDrawerChevron: document.getElementById("clusterDrawerChevron"),
      clusterDrawerCloseBtn: document.getElementById("clusterDrawerCloseBtn"),
      clTabArchetypesBtn: document.getElementById("clTabArchetypesBtn"),
      clTabMlBtn: document.getElementById("clTabMlBtn"),
      clusterArchetypesPane: document.getElementById("clusterArchetypesPane"),
      mlBenchmarkPane: document.getElementById("mlBenchmarkPane"),
      mlTrainBtn: document.getElementById("mlTrainBtn"),
      mlTrainStatus: document.getElementById("mlTrainStatus"),
      mlScorecardWrap: document.getElementById("mlScorecardWrap"),
      mlQueueCount: document.getElementById("mlQueueCount"),
      mlUncertainQueueWrap: document.getElementById("mlUncertainQueueWrap"),
      classifierRulesBtn: document.getElementById("classifierRulesBtn"),
      classifierMlBtn: document.getElementById("classifierMlBtn"),
      clusterExplorerDrawer: document.getElementById("clusterExplorerDrawer"),
      clusterColorSelect: document.getElementById("clusterColorSelect"),
      clusterMinCsWrap: document.getElementById("clusterMinCsWrap"),
      clusterMinCsSlider: document.getElementById("clusterMinCsSlider"),
      clusterMinCsVal: document.getElementById("clusterMinCsVal"),
      clusterKWrap: document.getElementById("clusterKWrap"),
      clusterKSlider: document.getElementById("clusterKSlider"),
      clusterKVal: document.getElementById("clusterKVal"),
      clusterHideNoiseBtn: document.getElementById("clusterHideNoiseBtn"),
      clusterAutoAuditionChk: document.getElementById("clusterAutoAuditionChk"),
      clusterRunBtn: document.getElementById("clusterRunBtn"),
      clusterResetZoomBtn: document.getElementById("clusterResetZoomBtn"),
      clBulkVerifyBtn: document.getElementById("clBulkVerifyBtn"),
      clBulkLabelSelect: document.getElementById("clBulkLabelSelect"),
      openAnalyzeModalBtn: document.getElementById("openAnalyzeModalBtn"),
      publicDemoBadge: document.getElementById("publicDemoBadge"),
      clusterStatsText: document.getElementById("clusterStatsText"),
      practiceLoopLabel: document.getElementById("practiceLoopLabel"),
      practiceMicStatus: document.getElementById("practiceMicStatus"),
      liveMicReadout: document.getElementById("liveMicReadout"),
      userShrutiSelect: document.getElementById("userShrutiSelect"),
      practiceRefVoiceSelect: document.getElementById("practiceRefVoiceSelect"),
      recordShadowBtn: document.getElementById("recordShadowBtn"),
      callRespRecordBtn: document.getElementById("callRespRecordBtn"),
      stopRecordBtn: document.getElementById("stopRecordBtn"),
      clearAttemptBtn: document.getElementById("clearAttemptBtn"),
      practiceWorstBadge: document.getElementById("practiceWorstBadge"),
      scDtwMae: document.getElementById("scDtwMae"),
      scBias: document.getElementById("scBias"),
      scSpan: document.getElementById("scSpan"),
      scTiming: document.getElementById("scTiming"),
      scOctave: document.getElementById("scOctave"),
      practiceOverlaySvgWrap: document.getElementById("practiceOverlaySvgWrap"),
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
      ragaSearchInput: document.getElementById("ragaSearchInput"),
      ragaPickerMenu: document.getElementById("ragaPickerMenu"),
      kdeDirBar: document.getElementById("kdeDirBar"),
      ragaDrawerToggleBtn: document.getElementById("ragaDrawerToggleBtn"),
      ragaDrawerChevron: document.getElementById("ragaDrawerChevron"),
      ragaDrawerCloseBtn: document.getElementById("ragaDrawerCloseBtn"),
      ragaIntelDrawer: document.getElementById("ragaIntelDrawer"),
      ragaIntelRagaBadge: document.getElementById("ragaIntelRagaBadge"),
      ragaIntelMeta: document.getElementById("ragaIntelMeta"),
      swaraMicroTableBody: document.getElementById("swaraMicroTableBody"),
      sancharaHeatmapWrap: document.getElementById("sancharaHeatmapWrap"),
      sancharaHoverInfo: document.getElementById("sancharaHoverInfo"),
      sancharaTrigramsWrap: document.getElementById("sancharaTrigramsWrap"),
      trigramCycleHint: document.getElementById("trigramCycleHint"),
      tonicDriftSparkWrap: document.getElementById("tonicDriftSparkWrap"),
      tonicDriftRange: document.getElementById("tonicDriftRange"),
      ipMedianLag: document.getElementById("ipMedianLag"),
      ipAlignedMae: document.getElementById("ipAlignedMae"),
      ipRoleShares: document.getElementById("ipRoleShares"),
      ipSparkRange: document.getElementById("ipSparkRange"),
      interplayLagSparkWrap: document.getElementById("interplayLagSparkWrap"),
      findSimilarBtn: document.getElementById("findSimilarBtn"),
      motifTargetSelect: document.getElementById("motifTargetSelect"),
      motifOctInvBtn: document.getElementById("motifOctInvBtn"),
      sangatiDrawerToggleBtn: document.getElementById("sangatiDrawerToggleBtn"),
      sangatiCountBadge: document.getElementById("sangatiCountBadge"),
      sangatiDrawerChevron: document.getElementById("sangatiDrawerChevron"),
      sangatiDrawerCloseBtn: document.getElementById("sangatiDrawerCloseBtn"),
      clearMotifMatchesBtn: document.getElementById("clearMotifMatchesBtn"),
      sangatiStackDrawer: document.getElementById("sangatiStackDrawer"),
      sangatiQueryBadge: document.getElementById("sangatiQueryBadge"),
      sangatiStatusText: document.getElementById("sangatiStatusText"),
      sangatiBodyCards: document.getElementById("sangatiBodyCards"),
      sangatiBodyOverlay: document.getElementById("sangatiBodyOverlay"),
      sangatiOverlayChips: document.getElementById("sangatiOverlayChips"),
      sangatiOverlaySvgWrap: document.getElementById("sangatiOverlaySvgWrap"),
      pinGhostBtn: document.getElementById("pinGhostBtn"),
      clearGhostBtn: document.getElementById("clearGhostBtn"),
      phaseGhostBar: document.getElementById("phaseGhostBar"),
      ghostLegendLabel: document.getElementById("ghostLegendLabel"),
      ghostDeltaReadout: document.getElementById("ghostDeltaReadout"),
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
      this.interplayView.setPlayhead(t);
      this.phaseView.setPlayhead(t);
      this.el.currentTimeLabel.textContent = fmtClock(t);
    };
    this.audio.onPlayStateChange = (playing) => {
      this.el.playPauseBtn.classList.toggle("playing", playing);
      this.el.playPauseIcon.textContent = playing ? "⏸" : "▶";
    };
    this.audio.onGapStateChange = (inGap, gapSec) => {
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent = inGap
          ? `Sing back now… (${gapSec.toFixed(1)}s Call & Response gap)`
          : "Ready · Synced Stem Mixer & Live Mic Shadow (YIN 20 ms)";
      }
    };

    this.swaraView.onViewportChange = () => {
      this.kdeView.render();
      this.interplayView.render();
    };
    this.swaraView.onSeek = (t) => {
      this.audio.seek(t);
    };
    this.interplayView.onSeek = (t) => {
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
      const meta = this.clips.find((c) => c.clip_id === clipId);
      if (meta) {
        this.el.clipSelect.title = meta.channel ? `${meta.title} — ${meta.channel}` : meta.title;
      }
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
        const mode = btn.dataset.kdeView;
        this.kdeView.setViewMode(mode);
        if (this.el.kdeDirBar) {
          this.el.kdeDirBar.classList.toggle("hidden", mode !== "folded");
        }
      });
    });

    // Folded KDE directional toggle (All | Ascent vs. Descent)
    document.querySelectorAll("[data-kde-dir]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-kde-dir]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.kdeView.setDirectionalMode(btn.dataset.kdeDir);
        if (btn.dataset.kdeDir === "directional" && !this.ragaProfile && this.activeClipId) {
          this.refreshRagaProfile();
        }
      });
    });

    // Collapsible drawers (Raga Intelligence, Sangati Stack, Active Practice Lab, Archetype Explorer — mutually exclusive)
    const setDrawerOpen = (open) => {
      this.ragaDrawerOpen = Boolean(open);
      if (this.ragaDrawerOpen) {
        if (this.sangatiDrawerOpen) setSangatiDrawerOpen(false);
        if (this.practiceDrawerOpen) setPracticeDrawerOpen(false);
        if (this.clusterDrawerOpen) setClusterDrawerOpen(false);
      }
      if (this.el.ragaIntelDrawer) {
        this.el.ragaIntelDrawer.classList.toggle("collapsed", !this.ragaDrawerOpen);
      }
      if (this.el.ragaDrawerToggleBtn) {
        this.el.ragaDrawerToggleBtn.classList.toggle("active", this.ragaDrawerOpen);
        this.el.ragaDrawerToggleBtn.setAttribute("aria-expanded", String(this.ragaDrawerOpen));
      }
      if (this.el.ragaDrawerChevron) {
        this.el.ragaDrawerChevron.textContent = this.ragaDrawerOpen ? "▾" : "▴";
      }
    };
    const setSangatiDrawerOpen = (open) => {
      this.sangatiDrawerOpen = Boolean(open);
      if (this.sangatiDrawerOpen) {
        if (this.ragaDrawerOpen) setDrawerOpen(false);
        if (this.practiceDrawerOpen) setPracticeDrawerOpen(false);
        if (this.clusterDrawerOpen) setClusterDrawerOpen(false);
      }
      if (this.el.sangatiStackDrawer) {
        this.el.sangatiStackDrawer.classList.toggle("collapsed", !this.sangatiDrawerOpen);
      }
      if (this.el.sangatiDrawerToggleBtn) {
        this.el.sangatiDrawerToggleBtn.classList.toggle("active", this.sangatiDrawerOpen);
        this.el.sangatiDrawerToggleBtn.setAttribute("aria-expanded", String(this.sangatiDrawerOpen));
      }
      if (this.el.sangatiDrawerChevron) {
        this.el.sangatiDrawerChevron.textContent = this.sangatiDrawerOpen ? "▾" : "▴";
      }
    };
    const setPracticeDrawerOpen = (open) => {
      this.practiceDrawerOpen = Boolean(open);
      if (this.practiceDrawerOpen) {
        if (this.ragaDrawerOpen) setDrawerOpen(false);
        if (this.sangatiDrawerOpen) setSangatiDrawerOpen(false);
        if (this.clusterDrawerOpen) setClusterDrawerOpen(false);
      }
      if (this.el.practiceLabDrawer) {
        this.el.practiceLabDrawer.classList.toggle("collapsed", !this.practiceDrawerOpen);
      }
      if (this.el.practiceDrawerToggleBtn) {
        this.el.practiceDrawerToggleBtn.classList.toggle("active", this.practiceDrawerOpen);
        this.el.practiceDrawerToggleBtn.setAttribute("aria-expanded", String(this.practiceDrawerOpen));
      }
      if (this.el.practiceDrawerChevron) {
        this.el.practiceDrawerChevron.textContent = this.practiceDrawerOpen ? "▾" : "▴";
      }
    };
    const setClusterDrawerOpen = (open) => {
      this.clusterDrawerOpen = Boolean(open);
      if (this.clusterDrawerOpen) {
        if (this.ragaDrawerOpen) setDrawerOpen(false);
        if (this.sangatiDrawerOpen) setSangatiDrawerOpen(false);
        if (this.practiceDrawerOpen) setPracticeDrawerOpen(false);
      }
      if (this.el.clusterExplorerDrawer) {
        this.el.clusterExplorerDrawer.classList.toggle("collapsed", !this.clusterDrawerOpen);
      }
      if (this.el.clusterDrawerToggleBtn) {
        this.el.clusterDrawerToggleBtn.classList.toggle("active", this.clusterDrawerOpen);
        this.el.clusterDrawerToggleBtn.setAttribute("aria-expanded", String(this.clusterDrawerOpen));
      }
      if (this.el.clusterDrawerChevron) {
        this.el.clusterDrawerChevron.textContent = this.clusterDrawerOpen ? "▾" : "▴";
      }
      if (this.clusterDrawerOpen) {
        setTimeout(() => {
          if (this.clusterExplorer) this.clusterExplorer.resize();
        }, 40);
        if (!this.clusterLoadedOnce) {
          this.runClusterExplore();
        }
      }
    };
    this._setSangatiDrawerOpen = setSangatiDrawerOpen;
    this._setPracticeDrawerOpen = setPracticeDrawerOpen;
    this._setClusterDrawerOpen = setClusterDrawerOpen;

    if (this.el.clusterDrawerToggleBtn) {
      this.el.clusterDrawerToggleBtn.addEventListener("click", () => setClusterDrawerOpen(!this.clusterDrawerOpen));
    }
    if (this.el.clusterDrawerCloseBtn) {
      this.el.clusterDrawerCloseBtn.addEventListener("click", () => setClusterDrawerOpen(false));
    }
    document.querySelectorAll("[data-cluster-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cluster-method]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.clusterMethod = btn.dataset.clusterMethod;
        if (this.el.clusterMinCsWrap) {
          this.el.clusterMinCsWrap.classList.toggle("hidden", this.clusterMethod !== "umap_hdbscan");
        }
        if (this.el.clusterKWrap) {
          this.el.clusterKWrap.classList.toggle("hidden", this.clusterMethod !== "pca_ward");
        }
        this.runClusterExplore();
      });
    });
    document.querySelectorAll("[data-cluster-features]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cluster-features]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.clusterFeatureSpace = btn.dataset.clusterFeatures || "all";
        this.runClusterExplore();
      });
    });
    document.querySelectorAll("[data-cluster-inst]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cluster-inst]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.clusterInstrumentFilter = btn.dataset.clusterInst;
        this.runClusterExplore();
      });
    });
    if (this.el.clusterColorSelect) {
      this.el.clusterColorSelect.addEventListener("change", (e) => {
        if (this.clusterExplorer) this.clusterExplorer.setColorBy(e.target.value);
      });
    }
    if (this.el.clusterMinCsSlider) {
      this.el.clusterMinCsSlider.addEventListener("input", (e) => {
        this.clusterMinSize = Number(e.target.value) || 25;
        if (this.el.clusterMinCsVal) this.el.clusterMinCsVal.textContent = String(this.clusterMinSize);
      });
    }
    if (this.el.clusterKSlider) {
      this.el.clusterKSlider.addEventListener("input", (e) => {
        this.clusterK = Number(e.target.value) || 10;
        if (this.el.clusterKVal) this.el.clusterKVal.textContent = String(this.clusterK);
      });
    }
    if (this.el.clusterHideNoiseBtn) {
      this.el.clusterHideNoiseBtn.addEventListener("click", () => {
        const next = !this.el.clusterHideNoiseBtn.classList.contains("active");
        this.el.clusterHideNoiseBtn.classList.toggle("active", next);
        this.el.clusterHideNoiseBtn.setAttribute("aria-pressed", String(next));
        if (this.clusterExplorer) this.clusterExplorer.setHideNoise(next);
      });
    }
    if (this.el.clusterAutoAuditionChk) {
      this.el.clusterAutoAuditionChk.addEventListener("change", (e) => {
        if (this.clusterExplorer) this.clusterExplorer.setAutoAudition(e.target.checked);
      });
    }
    if (this.el.clusterRunBtn) {
      this.el.clusterRunBtn.addEventListener("click", () => this.runClusterExplore());
    }
    if (this.el.clusterResetZoomBtn) {
      this.el.clusterResetZoomBtn.addEventListener("click", () => {
        if (this.clusterExplorer) this.clusterExplorer.resetViewport(true);
      });
    }
    if (this.el.clBulkVerifyBtn) {
      this.el.clBulkVerifyBtn.addEventListener("click", () => {
        if (this.clusterExplorer) this.clusterExplorer.submitBulkVerify();
      });
    }

    // Classifier Mode Toggle: Rules (Default Champion) vs ML Challenger (v0.7.0)
    document.querySelectorAll("[data-classifier-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        const mode = btn.dataset.classifierMode || "rules";
        if (mode === this.classifierMode) return;
        this.classifierMode = mode;
        document.querySelectorAll("[data-classifier-mode]").forEach((b) => {
          b.classList.toggle("active", b.dataset.classifierMode === mode);
        });
        if (this.activeClipId) {
          this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
        }
      });
    });

    // Archetype Explorer Sidebar Tabs (Archetypes | ML Benchmark & Audit Queue)
    document.querySelectorAll("[data-cl-sidebar-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.clSidebarTab || "archetypes";
        document.querySelectorAll("[data-cl-sidebar-tab]").forEach((b) => {
          const isAct = b.dataset.clSidebarTab === tab;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-selected", String(isAct));
        });
        if (this.el.clusterArchetypesPane) {
          this.el.clusterArchetypesPane.classList.toggle("hidden", tab !== "archetypes");
        }
        if (this.el.mlBenchmarkPane) {
          this.el.mlBenchmarkPane.classList.toggle("hidden", tab !== "ml");
        }
        if (tab === "ml") {
          this.refreshMlStatus();
        }
      });
    });

    if (this.el.mlTrainBtn) {
      this.el.mlTrainBtn.addEventListener("click", () => this.runMlChallengerTrain());
    }

    if (this.el.practiceDrawerToggleBtn) {
      this.el.practiceDrawerToggleBtn.addEventListener("click", () => setPracticeDrawerOpen(!this.practiceDrawerOpen));
    }
    if (this.el.practiceDrawerCloseBtn) {
      this.el.practiceDrawerCloseBtn.addEventListener("click", () => setPracticeDrawerOpen(false));
    }

    if (this.el.ragaDrawerToggleBtn) {
      this.el.ragaDrawerToggleBtn.addEventListener("click", () => setDrawerOpen(!this.ragaDrawerOpen));
    }
    if (this.el.ragaDrawerCloseBtn) {
      this.el.ragaDrawerCloseBtn.addEventListener("click", () => setDrawerOpen(false));
    }
    if (this.el.sangatiDrawerToggleBtn) {
      this.el.sangatiDrawerToggleBtn.addEventListener("click", () => setSangatiDrawerOpen(!this.sangatiDrawerOpen));
    }
    if (this.el.sangatiDrawerCloseBtn) {
      this.el.sangatiDrawerCloseBtn.addEventListener("click", () => setSangatiDrawerOpen(false));
    }
    if (this.el.clearMotifMatchesBtn) {
      this.el.clearMotifMatchesBtn.addEventListener("click", () => this._clearMotifMatches());
    }
    if (this.el.findSimilarBtn) {
      this.el.findSimilarBtn.addEventListener("click", () => this.runMotifSearch());
    }
    if (this.el.autoReattributeBtn) {
      this.el.autoReattributeBtn.addEventListener("click", () => {
        this.autoReattribute = !this.autoReattribute;
        this.el.autoReattributeBtn.classList.toggle("active", this.autoReattribute);
        this.el.autoReattributeBtn.setAttribute("aria-pressed", String(this.autoReattribute));
        if (this.activeClipId) {
          this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
        }
      });
    }
    if (this.el.flipVoiceBtn) {
      this.el.flipVoiceBtn.addEventListener("click", () => this.flipActiveSelectionVoice());
    }
    if (this.el.resetFlipsBtn) {
      this.el.resetFlipsBtn.addEventListener("click", () => this.resetManualVoiceFlips());
    }
    const onInstrumentChange = () => this.updateClipInstruments();
    if (this.el.leadInstrumentSelect) {
      this.el.leadInstrumentSelect.addEventListener("change", onInstrumentChange);
    }
    if (this.el.accompInstrumentSelect) {
      this.el.accompInstrumentSelect.addEventListener("change", onInstrumentChange);
    }
    if (this.el.motifOctInvBtn) {
      this.el.motifOctInvBtn.addEventListener("click", () => {
        this.motifOctaveInvariant = !this.motifOctaveInvariant;
        this.el.motifOctInvBtn.classList.toggle("active", this.motifOctaveInvariant);
        this.el.motifOctInvBtn.setAttribute("aria-pressed", String(this.motifOctaveInvariant));
      });
    }
    document.querySelectorAll("[data-sangati-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-sangati-sort]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.sangatiSortMode = btn.dataset.sangatiSort;
        this._renderSangatiStack();
      });
    });
    document.querySelectorAll("[data-sangati-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-sangati-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.sangatiViewMode = btn.dataset.sangatiView;
        this._renderSangatiStack();
      });
    });

    // Phase-Portrait Ghosting buttons
    if (this.el.pinGhostBtn) {
      this.el.pinGhostBtn.addEventListener("click", () => this._pinCurrentPhaseGhost());
    }
    if (this.el.clearGhostBtn) {
      this.el.clearGhostBtn.addEventListener("click", () => this._clearPhaseGhost());
    }
    document.querySelectorAll("[data-raga-voice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._setRagaVoice(btn.dataset.ragaVoice, true);
      });
    });
    if (this.el.annoVoiceSelect) {
      this.el.annoVoiceSelect.addEventListener("change", (e) => {
        if (e.target.value === "vocal" || e.target.value === "violin") {
          this._setRagaVoice(e.target.value, true);
        }
      });
    }

    // Phase portrait voice filter (Both | Vocal | Violin)
    document.querySelectorAll("[data-phase-voice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-phase-voice]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.dataset.phaseVoice;
        this.phaseView.setVoiceFilter(mode);
        if (mode === "vocal" || mode === "violin") {
          this._setRagaVoice(mode, true);
        }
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

    // Raga highlight selector — searchable picker + hidden select sync (< 60 ms warm)
    this.el.ragaSelect.addEventListener("change", (e) => {
      this._selectRagaSlug(e.target.value, true);
    });
    if (this.el.ragaSearchInput && this.el.ragaPickerMenu) {
      this.el.ragaSearchInput.addEventListener("focus", () => {
        this.el.ragaSearchInput.select();
        this._openRagaPicker("");
      });
      this.el.ragaSearchInput.addEventListener("click", () => {
        if (!this._ragaPickerOpen) this._openRagaPicker("");
      });
      this.el.ragaSearchInput.addEventListener("input", (e) => {
        this._openRagaPicker(e.target.value);
      });
      this.el.ragaSearchInput.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          if (!this._ragaPickerOpen) this._openRagaPicker(this.el.ragaSearchInput.value);
          else if (this._ragaPickerFiltered.length > 0) {
            this._ragaPickerHighlightIdx = (this._ragaPickerHighlightIdx + 1) % this._ragaPickerFiltered.length;
            this._updateRagaPickerHighlight();
          }
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          if (this._ragaPickerOpen && this._ragaPickerFiltered.length > 0) {
            this._ragaPickerHighlightIdx =
              (this._ragaPickerHighlightIdx - 1 + this._ragaPickerFiltered.length) % this._ragaPickerFiltered.length;
            this._updateRagaPickerHighlight();
          }
        } else if (e.key === "Enter") {
          if (this._ragaPickerOpen && this._ragaPickerFiltered.length > 0) {
            e.preventDefault();
            const chosen = this._ragaPickerFiltered[this._ragaPickerHighlightIdx] || this._ragaPickerFiltered[0];
            if (chosen) this._selectRagaSlug(chosen.slug, true);
            this._closeRagaPicker();
            this.el.ragaSearchInput.blur();
          }
        } else if (e.key === "Escape") {
          this._closeRagaPicker();
          this._syncRagaPickerDisplay();
          this.el.ragaSearchInput.blur();
        }
      });
      document.addEventListener("mousedown", (e) => {
        if (!this._ragaPickerOpen) return;
        const inInput = this.el.ragaSearchInput.contains(e.target);
        const inMenu = this.el.ragaPickerMenu.contains(e.target);
        if (!inInput && !inMenu) {
          this._closeRagaPicker();
          this._syncRagaPickerDisplay();
        }
      });
      window.addEventListener("resize", () => {
        if (this._ragaPickerOpen) this._positionRagaPickerMenu();
      });
    }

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

    // Transport & A-B loop buttons
    this.el.playPauseBtn.addEventListener("click", () => this.audio.togglePlay());
    document.getElementById("clearLoopBtn").addEventListener("click", () => this.clearActiveLoop());

    if (this.el.loopToggleBtn) {
      this.el.loopToggleBtn.addEventListener("click", () => {
        const next = !this.audio.loopEnabled;
        this.audio.setLoopEnabled(next);
        this.swaraView.setLoopEnabled(next);
        this.el.loopToggleBtn.classList.toggle("active", next);
        this.el.loopToggleBtn.setAttribute("aria-pressed", String(next));
        this.el.loopToggleBtn.textContent = next ? "Loop On" : "Loop Off";
      });
    }
    if (this.el.setLoopABtn) {
      this.el.setLoopABtn.addEventListener("click", () => {
        const dur = this.analysisData ? this.analysisData.duration_s : 0;
        const a = Math.max(0, this.audio.currentTime || 0);
        const curB = this.activeLoop ? this.activeLoop.end : null;
        const b = curB !== null && curB > a + 0.2 ? curB : Math.min(dur, a + 3.0);
        if (b > a + 0.15) this.setActiveLoop(a, b, false);
      });
    }
    if (this.el.setLoopBBtn) {
      this.el.setLoopBBtn.addEventListener("click", () => {
        const b = Math.max(0.2, this.audio.currentTime || 0);
        const curA = this.activeLoop ? this.activeLoop.start : null;
        const a = curA !== null && curA < b - 0.2 ? curA : Math.max(0, b - 3.0);
        if (b > a + 0.15) this.setActiveLoop(a, b, false);
      });
    }
    if (this.el.loopSelectionBtn) {
      this.el.loopSelectionBtn.addEventListener("click", () => {
        const win = this._getActiveSearchWindow();
        if (win && win.end > win.start + 0.15) {
          this.audio.setLoopEnabled(true);
          this.swaraView.setLoopEnabled(true);
          if (this.el.loopToggleBtn) {
            this.el.loopToggleBtn.classList.add("active");
            this.el.loopToggleBtn.textContent = "Loop On";
          }
          this.setActiveLoop(win.start, win.end, true);
        }
      });
    }
    if (this.el.callRespGapSelect) {
      this.el.callRespGapSelect.addEventListener("change", (e) => {
        this.audio.setCallResponseGapMode(e.target.value);
      });
    }

    // Speed buttons (0.5x, 0.65x, 0.75x, 0.85x, 1.0x)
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
        this.audio.setMixMode(btn.dataset.mix);
        this._syncMixerUi();
      });
    });

    // Synced Stem Mixer controls (Solo, Mute, Volume)
    document.querySelectorAll("[data-stem-solo]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.audio.toggleSolo(btn.dataset.stemSolo);
        document.querySelectorAll(".mix-btn").forEach((b) => b.classList.remove("active"));
        this._syncMixerUi();
      });
    });
    document.querySelectorAll("[data-stem-mute]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.audio.toggleMute(btn.dataset.stemMute);
        document.querySelectorAll(".mix-btn").forEach((b) => b.classList.remove("active"));
        this._syncMixerUi();
      });
    });
    document.querySelectorAll("[data-stem-vol]").forEach((sliderEl) => {
      sliderEl.addEventListener("input", (e) => {
        this.audio.setStemVolume(sliderEl.dataset.stemVol, parseFloat(e.target.value));
        document.querySelectorAll(".mix-btn").forEach((b) => b.classList.remove("active"));
        this._syncMixerUi();
      });
    });

    // Live Mic Shadow & Call & Response recording controls
    if (this.el.recordShadowBtn) {
      this.el.recordShadowBtn.addEventListener("click", () => this._startPracticeRecording("shadow"));
    }
    if (this.el.callRespRecordBtn) {
      this.el.callRespRecordBtn.addEventListener("click", () => this._startPracticeRecording("callresp"));
    }
    if (this.el.stopRecordBtn) {
      this.el.stopRecordBtn.addEventListener("click", () => this._stopAndScorePractice());
    }
    if (this.el.clearAttemptBtn) {
      this.el.clearAttemptBtn.addEventListener("click", () => this._clearPracticeAttempt());
    }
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
    this.el.jobMessageText.textContent = "Acquiring local GPU / CPU lock…";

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

  async runClusterExplore() {
    if (!this.clusterExplorer) return;
    this.clusterLoadedOnce = true;
    if (this.el.clusterRunBtn) {
      this.el.clusterRunBtn.disabled = true;
      this.el.clusterRunBtn.textContent = "Clustering…";
    }
    if (this.el.clusterStatsText) {
      const fsDesc = this.clusterFeatureSpace === "pitch_only" ? "19-feature pitch-only" : "25-feature";
      this.el.clusterStatsText.textContent = `Computing ${fsDesc} corpus manifold…`;
    }

    try {
      const body = {
        method: this.clusterMethod,
        feature_space: this.clusterFeatureSpace,
        instruments: this.clusterInstrumentFilter === "all" ? null : [this.clusterInstrumentFilter],
        min_cluster_size: this.clusterMinSize,
        n_clusters: this.clusterK,
        auto_reattribute: this.autoReattribute,
      };
      const res = await fetch("/api/clusters/explore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      this.clusterExplorer.setData(data);
    } catch (err) {
      if (this.el.clusterStatsText) {
        this.el.clusterStatsText.textContent = `Cluster error: ${err.message || err}`;
      }
    } finally {
      if (this.el.clusterRunBtn) {
        this.el.clusterRunBtn.disabled = false;
        this.el.clusterRunBtn.textContent = "Run / Refresh";
      }
    }
  }

  async _auditionClusterPoint(pt, autoPlay = true) {
    if (!pt || !pt.clip_id) return;
    if (pt.clip_id !== this.activeClipId) {
      if (this.el.clipSelect) this.el.clipSelect.value = pt.clip_id;
      await this.loadClip(pt.clip_id);
    }
    const dur = this.analysisData ? this.analysisData.duration_s : pt.t_end + 0.2;
    const padS = 0.12;
    const loopStart = Math.max(0, pt.t_start - padS);
    const loopEnd = Math.min(dur, Math.max(pt.t_end + padS, loopStart + 0.2));
    this.swaraView.focusTimeWindow(loopStart, loopEnd);
    this.setActiveLoop(loopStart, loopEnd, true);
    if (autoPlay && this.audio) {
      this.audio.seek(loopStart);
      if (!this.audio.isPlaying) {
        this.audio.play();
      }
    }
  }

  async bootstrap() {
    await Promise.all([
      this.loadRuntimeConfig(),
      this.loadRagaCatalog(),
      this.refreshAnnotationSummary(),
      this.refreshMlStatus(),
    ]);
    await this.refreshClips();
  }

  async loadRuntimeConfig() {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) return;
      const cfg = await res.json();
      this.publicDemo = Boolean(cfg && cfg.public_demo);
      this._applyPublicDemoUi();
    } catch (_) {
      // Non-fatal fallback to local writable mode
    }
  }

  _applyPublicDemoUi() {
    const ro = Boolean(this.publicDemo);
    document.body.classList.toggle("public-demo", ro);
    if (this.el.publicDemoBadge) {
      this.el.publicDemoBadge.classList.toggle("hidden", !ro);
    }
    if (this.clusterExplorer && typeof this.clusterExplorer.setPublicDemo === "function") {
      this.clusterExplorer.setPublicDemo(ro);
    }
    if (!ro) return;

    const tip = "Read-only public showcase";
    if (this.el.openAnalyzeModalBtn) {
      this.el.openAnalyzeModalBtn.classList.add("hidden");
    }
    const disableEls = [
      this.el.leadInstrumentSelect,
      this.el.accompInstrumentSelect,
      this.el.flipVoiceBtn,
      this.el.resetFlipsBtn,
      this.el.annoConfirmBtn,
      this.el.annoRelabelSelect,
      this.el.annoSaveBtn,
      this.el.annoRejectBtn,
      this.el.mlTrainBtn,
      this.el.clBulkVerifyBtn,
      this.el.clBulkLabelSelect,
    ];
    for (const el of disableEls) {
      if (el) {
        el.disabled = true;
        el.title = tip;
      }
    }
  }

  async refreshMlStatus() {
    try {
      const res = await fetch("/api/ml/status");
      if (!res.ok) return;
      const status = await res.json();
      this.mlStatus = status;
      this._renderMlStatusUi(status);
    } catch (_) {
      // Non-fatal on startup
    }
  }

  async runMlChallengerTrain() {
    if (this.publicDemo) return;
    if (this.el.mlTrainBtn) {
      this.el.mlTrainBtn.disabled = true;
      this.el.mlTrainBtn.textContent = "Training CV…";
    }
    if (this.el.mlTrainStatus) {
      this.el.mlTrainStatus.textContent = "Running anti-leakage group CV…";
    }
    try {
      const res = await fetch(`/api/ml/train?auto_reattribute=${encodeURIComponent(String(this.autoReattribute))}`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const status = {
        trained: true,
        report: data,
        uncertain_queue: data.uncertain_queue || [],
      };
      this.mlStatus = status;
      this._renderMlStatusUi(status);
      if (this.classifierMode === "ml" && this.activeClipId) {
        await this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
      }
    } catch (err) {
      if (this.el.mlTrainStatus) {
        this.el.mlTrainStatus.textContent = `Train error: ${err.message || err}`;
      }
    } finally {
      if (this.el.mlTrainBtn) {
        this.el.mlTrainBtn.disabled = false;
        this.el.mlTrainBtn.textContent = "Train / Refresh Challenger";
      }
    }
  }

  _renderMlStatusUi(status) {
    const trained = Boolean(status && status.trained && status.report);
    if (this.el.classifierMlBtn) {
      this.el.classifierMlBtn.disabled = !trained;
      this.el.classifierMlBtn.title = trained
        ? "Overlay ML Challenger soft top-2 probabilities alongside Rules"
        : "Train model first";
      if (!trained && this.classifierMode === "ml") {
        this.classifierMode = "rules";
        if (this.el.classifierRulesBtn) this.el.classifierRulesBtn.classList.add("active");
        this.el.classifierMlBtn.classList.remove("active");
      }
    }

    if (!trained) {
      if (this.el.mlTrainStatus) {
        this.el.mlTrainStatus.textContent = "Untrained · Rules Champion active";
      }
      return;
    }

    const rep = status.report;
    const champ = rep.champion || {};
    const chall = rep.challenger || {};
    const delta = Number(rep.delta_macro_f1 || 0);
    const deltaSign = delta >= 0 ? "+" : "";

    if (this.el.mlTrainStatus) {
      this.el.mlTrainStatus.textContent = `${rep.backend} · ${rep.n_train_spans} spans · ${rep.n_video_groups} videos`;
    }

    if (this.el.mlScorecardWrap) {
      const classes = rep.classes || [];
      const rowsHtml = classes
        .map((cls) => {
          const rF1 = ((champ.per_class && champ.per_class[cls] && champ.per_class[cls].f1) || 0).toFixed(2);
          const mF1 = ((chall.per_class && chall.per_class[cls] && chall.per_class[cls].f1) || 0).toFixed(2);
          const sup = (chall.per_class && chall.per_class[cls] && chall.per_class[cls].support) || 0;
          return `<tr><td>${cls}</td><td>${sup}</td><td>${rF1}</td><td>${mF1}</td></tr>`;
        })
        .join("");

      const topFeats = (rep.feature_importances || [])
        .slice(0, 5)
        .map((f) => `${f.label} (${f.importance_mean.toFixed(3)})`)
        .join(" · ");

      const vLabels = {
        challenger_wins: "Challenger Wins",
        tie_or_insufficient_diversity: "Tie / Needs More Diversity",
        keep_rules_champion: "Keep Rules Champion",
      };
      const vTxt = vLabels[rep.verdict] || rep.verdict;

      this.el.mlScorecardWrap.innerHTML =
        `<span class="ml-verdict-pill ${rep.verdict || ""}">${vTxt}</span>` +
        `<div class="ml-score-row">` +
          `<div class="ml-kpi"><span class="ml-kpi-k">Rules F1</span><span class="ml-kpi-v">${Number(champ.oof_macro_f1 || 0).toFixed(3)}</span></div>` +
          `<div class="ml-kpi"><span class="ml-kpi-k">ML OOF F1</span><span class="ml-kpi-v">${Number(chall.oof_macro_f1 || 0).toFixed(3)}</span></div>` +
          `<div class="ml-kpi"><span class="ml-kpi-k">Δ Macro-F1</span><span class="ml-kpi-v">${deltaSign}${delta.toFixed(3)}</span></div>` +
        `</div>` +
        `<div class="cl-meta-line">${rep.cv_strategy || ""} · Acc ${Number(champ.oof_accuracy || 0).toFixed(2)} → ${Number(chall.oof_accuracy || 0).toFixed(2)}</div>` +
        `<table class="ml-mini-table"><thead><tr><th>Class</th><th>N</th><th>Rules</th><th>ML</th></tr></thead><tbody>${rowsHtml}</tbody></table>` +
        (topFeats ? `<div class="cl-meta-line"><strong>Top Features:</strong> ${topFeats}</div>` : "");
    }

    const queue = status.uncertain_queue || [];
    if (this.el.mlQueueCount) {
      this.el.mlQueueCount.textContent = `${queue.length} spans`;
    }
    if (this.el.mlUncertainQueueWrap) {
      if (!queue.length) {
        this.el.mlUncertainQueueWrap.innerHTML = `<span class="pill-empty">No unverified spans remaining.</span>`;
      } else {
        this.el.mlUncertainQueueWrap.innerHTML = "";
        for (const item of queue) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ml-queue-item";
          const top2Txt = (item.top2_probs || [])
            .map((t) => `${t.label} ${Math.round((t.prob || 0) * 100)}%`)
            .join(" / ");
          btn.innerHTML =
            `<div class="ml-queue-top">` +
              `<span>#${item.rank} · ${item.clip_label} (${item.t_start.toFixed(1)}–${item.t_end.toFixed(1)}s)</span>` +
              `<span>H=${Number(item.entropy || 0).toFixed(2)}</span>` +
            `</div>` +
            `<div class="ml-queue-sub">${item.instrument} · Rules: ${item.heuristic_label} · ML: ${top2Txt}</div>`;
          btn.addEventListener("click", () => {
            this._auditionClusterPoint(item, true);
          });
          this.el.mlUncertainQueueWrap.appendChild(btn);
        }
      }
    }
  }

  async loadRagaCatalog() {
    try {
      const res = await fetch("/api/ragas");
      if (!res.ok) return;
      const catalog = await res.json();
      this.ragaCatalog = catalog;
      this.ragaIndex.clear();
      if (typeof registerRagaCatalogPresets === "function") {
        registerRagaCatalogPresets(catalog);
      }

      const sel = this.el.ragaSelect;
      if (sel) sel.innerHTML = "";
      for (const r of catalog.ragas || []) {
        this.ragaIndex.set(r.slug, r);
        for (const al of r.aliases || []) {
          if (al && !this.ragaIndex.has(al)) this.ragaIndex.set(al, r);
        }
        if (sel) {
          const opt = document.createElement("option");
          opt.value = r.slug;
          opt.textContent = `${r.display_name} (${r.swara_summary})`;
          sel.appendChild(opt);
        }
      }
      this._syncRagaPickerDisplay();
    } catch (_) {
      // Fall back gracefully to built-in presets if /api/ragas is temporarily unavailable
    }
  }

  _syncRagaPickerDisplay() {
    const key = this.activeRaga || "chromatic";
    const info = this.ragaIndex.get(key) || null;
    if (this.el.ragaSelect) {
      const val = info ? info.slug : key;
      this.el.ragaSelect.value = val;
    }
    if (this.el.ragaSearchInput) {
      if (info) {
        this.el.ragaSearchInput.value = info.display_name;
        this.el.ragaSearchInput.title = `${info.display_name} — ${info.swara_summary}\nAro: ${info.arohanam}\nAva: ${info.avarohanam}`;
      } else {
        this.el.ragaSearchInput.value = key === "chromatic" || key === "none" ? "None (Chromatic)" : key;
        this.el.ragaSearchInput.title = "";
      }
    }
  }

  _selectRagaSlug(slug, triggerReload = true) {
    const norm = (!slug || slug === "none") ? "chromatic" : slug;
    const info = this.ragaIndex.get(norm);
    const canonical = info ? info.slug : norm;
    this.activeRaga = canonical;
    this.swaraView.ragaKey = canonical === "chromatic" ? "none" : canonical;
    this._syncRagaPickerDisplay();
    this.swaraView.render();
    this.kdeView.render();
    if (triggerReload && this.activeClipId) {
      this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
    }
  }

  _positionRagaPickerMenu() {
    if (!this.el.ragaSearchInput || !this.el.ragaPickerMenu) return;
    const rect = this.el.ragaSearchInput.getBoundingClientRect();
    const menuW = 340;
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - menuW - 8));
    const top = Math.min(rect.bottom + 4, window.innerHeight - 160);
    this.el.ragaPickerMenu.style.left = `${left}px`;
    this.el.ragaPickerMenu.style.top = `${top}px`;
  }

  _openRagaPicker(queryStr = "") {
    if (!this.el.ragaPickerMenu) return;
    const q = String(queryStr || "").trim().toLowerCase();
    const qClean = q.replace(/[^a-z0-9]+/g, "");
    const menu = this.el.ragaPickerMenu;
    menu.innerHTML = "";
    this._ragaPickerFiltered = [];
    this._ragaPickerHighlightIdx = 0;

    const groups = (this.ragaCatalog && Array.isArray(this.ragaCatalog.groups))
      ? this.ragaCatalog.groups
      : [];

    const matchesQuery = (r) => {
      if (!q) return true;
      const nameLow = (r.display_name || "").toLowerCase();
      const slugLow = (r.slug || "").toLowerCase();
      const swarasLow = (r.swara_summary || "").toLowerCase();
      const numStr = r.melakarta_num ? `m${r.melakarta_num} #${r.melakarta_num} ${r.melakarta_num}` : "";
      if (nameLow.includes(q) || slugLow.includes(q) || swarasLow.includes(q) || numStr.includes(q)) {
        return true;
      }
      if (qClean && nameLow.replace(/[^a-z0-9]+/g, "").includes(qClean)) return true;
      for (const al of r.aliases || []) {
        if (al.toLowerCase().includes(q) || (qClean && al.toLowerCase().replace(/[^a-z0-9]+/g, "").includes(qClean))) {
          return true;
        }
      }
      return false;
    };

    const seenInSearch = new Set();
    let flatIdx = 0;
    for (const grp of groups) {
      const items = (grp.ragas || []).filter((r) => {
        if (!matchesQuery(r)) return false;
        // Deduplicate across Popular + Melakarta/Janya when user is actively filtering
        if (q) {
          if (seenInSearch.has(r.slug)) return false;
          seenInSearch.add(r.slug);
        }
        return true;
      });
      if (!items.length) continue;

      const hdr = document.createElement("div");
      hdr.className = "raga-group-header";
      hdr.textContent = `${grp.label} (${items.length})`;
      menu.appendChild(hdr);

      for (const r of items) {
        const idx = flatIdx++;
        this._ragaPickerFiltered.push(r);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.role = "option";
        btn.dataset.ragaIdx = String(idx);
        const isSelected = r.slug === this.activeRaga;
        btn.className = "raga-option-item" + (isSelected ? " selected" : "") + (idx === 0 ? " highlighted" : "");
        btn.title = `${r.display_name}\nAro: ${r.arohanam}\nAva: ${r.avarohanam}`;
        const badge = r.melakarta_num
          ? `<span class="raga-opt-num">${r.category === "melakarta" ? `M${r.melakarta_num}` : `J·M${r.melakarta_num}`}</span>`
          : "";
        btn.innerHTML =
          `<span class="raga-opt-left"><span class="raga-opt-name">${r.display_name}</span>${badge}</span>` +
          `<span class="raga-opt-swaras">${r.swara_summary}</span>`;
        btn.addEventListener("mousedown", (ev) => {
          ev.preventDefault();
          this._selectRagaSlug(r.slug, true);
          this._closeRagaPicker();
          if (this.el.ragaSearchInput) this.el.ragaSearchInput.blur();
        });
        menu.appendChild(btn);
      }
    }

    if (this._ragaPickerFiltered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "raga-picker-empty";
      empty.textContent = `No ragas matching "${queryStr}"`;
      menu.appendChild(empty);
    }

    this._positionRagaPickerMenu();
    menu.classList.remove("hidden");
    this._ragaPickerOpen = true;
    if (this.el.ragaSearchInput) {
      this.el.ragaSearchInput.setAttribute("aria-expanded", "true");
    }
  }

  _updateRagaPickerHighlight() {
    if (!this.el.ragaPickerMenu) return;
    const items = this.el.ragaPickerMenu.querySelectorAll(".raga-option-item");
    items.forEach((el) => {
      const active = Number(el.dataset.ragaIdx) === this._ragaPickerHighlightIdx;
      el.classList.toggle("highlighted", active);
      if (active) el.scrollIntoView({ block: "nearest" });
    });
  }

  _closeRagaPicker() {
    if (!this.el.ragaPickerMenu) return;
    this.el.ragaPickerMenu.classList.add("hidden");
    this._ragaPickerOpen = false;
    if (this.el.ragaSearchInput) {
      this.el.ragaSearchInput.setAttribute("aria-expanded", "false");
    }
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
          auto_reattribute: this.autoReattribute,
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
        opt.title = clip.channel ? `${clip.title} — ${clip.channel}` : clip.title;
        this.el.clipSelect.appendChild(opt);
      }

      const targetId = selectClipId || this.activeClipId || this.clips[0].clip_id;
      this.el.clipSelect.value = targetId;
      const activeClipMeta = this.clips.find((c) => c.clip_id === targetId);
      if (activeClipMeta) {
        this.el.clipSelect.title = activeClipMeta.channel
          ? `${activeClipMeta.title} — ${activeClipMeta.channel}`
          : activeClipMeta.title;
      }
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
      params.set("auto_reattribute", String(this.autoReattribute));
      if (this.classifierMode && this.classifierMode !== "rules") {
        params.set("classifier", this.classifierMode);
      }
      const qs = params.toString() ? `?${params.toString()}` : "";
      const res = await fetch(`/api/clips/${encodeURIComponent(clipId)}/analysis${qs}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const analysis = await res.json();
      this.analysisData = analysis;
      this._applyTrackRolesToUi(analysis.track_roles);
      this._syncVoiceAttributionUi(analysis);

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

      // Sync searchable Raga Highlight picker with clip's active raga on initial load
      if (!preserveViewport) {
        const uiRaga = this.activeRaga === "chromatic" ? "none" : this.activeRaga;
        this.swaraView.ragaKey = uiRaga;
        this._syncRagaPickerDisplay();
        await this.refreshClipAnnotations(clipId);
      } else {
        this._syncRagaPickerDisplay();
      }

      this.swaraView.setData(analysis, preserveViewport);

      if (!preserveViewport) {
        this.audio.loadClip(clipId, analysis.duration_s, analysis.available_stems);
        this._syncMixerUi();
        this.activeLoop = null;
        this.audio.clearLoop();
        this.swaraView.setLoop(null, null);
        this._clearMotifMatches();
        this._clearPhaseGhost();
        this._clearPracticeAttempt();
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

      // Refresh Raga Intelligence, directional KDE & Dual-Voice Interplay whenever clip/tonic/raga updates
      this.refreshRagaProfile();
      this.refreshInterplay();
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
      if (this.el.practiceLoopLabel) this.el.practiceLoopLabel.textContent = "A–B: Auto Phrase";
      return;
    }
    const txt = `${startS.toFixed(2)}s–${endS.toFixed(2)}s (${(endS - startS).toFixed(2)}s)`;
    this.el.loopRangeBadge.textContent = `Loop: ${txt}`;
    this.el.loopRangeBadge.classList.remove("hidden");
    if (this.el.practiceLoopLabel) this.el.practiceLoopLabel.textContent = `A–B: ${txt}`;
  }

  setActiveLoop(startS, endS, seekToStart = false) {
    this.activeLoop = { start: startS, end: endS };
    this.audio.setLoop(startS, endS);
    this.swaraView.setLoop(startS, endS);
    this.interplayView.render();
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
    this.interplayView.render();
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
            auto_reattribute: this.autoReattribute,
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

      this.currentPhraseMetrics = m;
      this.phaseView.setMetrics(m);
      this._renderMetricCards(m);
      this._updateFindSimilarAvailability();
      this._updateGhostDeltaReadout();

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
    if (ev.voice === "vocal" || ev.voice === "violin") {
      this._setRagaVoice(ev.voice, true);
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

    let mlBadge = "";
    if (this.classifierMode === "ml" && Array.isArray(ev.ml_top2) && ev.ml_top2.length > 0) {
      const topTxt = ev.ml_top2
        .map((t) => `${t.label} ${Math.round((t.prob || 0) * 100)}%`)
        .join(" · ");
      const disagrees = ev.ml_label && ev.primitive_id && ev.ml_label !== ev.primitive_id;
      const cls = disagrees ? "insp-ml-badge disagree" : "insp-ml-badge";
      mlBadge = `<span class="${cls}" title="ML Challenger soft top-2 probabilities (Rules: ${ev.primitive_id})">ML: ${topTxt}</span>`;
    }

    box.innerHTML =
      `<div class="insp-telemetry">` +
        `<span style="color:${voiceColor};font-weight:700">${voiceLabel}</span>` +
        `<span style="color:${mInfo.hex};font-weight:700">${lbls.unified || ev.primitive_id}</span>` +
        `<span style="color:#94A3B8">${physBits.join(" · ")}</span>` +
        sourceBadge +
        mlBadge +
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
    const leadLbl = this._voiceDisplayLabel("vocal");
    const accLbl = this._voiceDisplayLabel("violin");
    this.el.mExcursionSub.textContent =
      `Half-swing: ${leadLbl} ±${fmtNum(m.vocal.excursion_amplitude_cents, 1, "¢")} · ${accLbl} ±${fmtNum(m.violin.excursion_amplitude_cents, 1, "¢")}`;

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
        `${accLbl} ${sh.lag_ms >= 0 ? "trails" : "leads"} ${leadLbl} · DTW dist ${fmtNum(sh.dtw_distance_cents, 1, "¢")} (${sh.aligned_frames} frames)`;
    } else {
      this.el.mShadowLag.textContent = "N/A";
      this.el.mShadowOctave.textContent = "--";
      this.el.mShadowSub.textContent = "Insufficient mutually voiced frames in window";
    }
  }

  _setRagaVoice(voice, fetchNow = false) {
    const norm = voice === "violin" ? "violin" : "vocal";
    const changed = norm !== this.ragaVoice;
    this.ragaVoice = norm;
    document.querySelectorAll("[data-raga-voice]").forEach((b) => {
      b.classList.toggle("active", b.dataset.ragaVoice === norm);
    });
    if (this.el.annoVoiceSelect && this.el.annoVoiceSelect.value !== norm) {
      this.el.annoVoiceSelect.value = norm;
    }
    if (fetchNow && changed && this.activeClipId) {
      this.refreshRagaProfile();
    }
  }

  async refreshRagaProfile() {
    if (!this.activeClipId) return;
    const seq = ++this._ragaFetchSeq;
    const ragaParam = this.activeRaga || "chromatic";
    const params = new URLSearchParams({
      raga: ragaParam,
      voice: this.ragaVoice,
      auto_reattribute: String(this.autoReattribute),
    });
    if (this.effectiveTonicHz > 0) {
      params.set("tonic_hz", this.effectiveTonicHz.toFixed(4));
    }

    try {
      const res = await fetch(
        `/api/clips/${encodeURIComponent(this.activeClipId)}/raga_profile?${params.toString()}`
      );
      if (!res.ok) return;
      const profile = await res.json();
      if (seq !== this._ragaFetchSeq) return; // drop stale response

      this.ragaProfile = profile;
      this._trigramCycleState.clear();
      this._activeTrigramKey = null;
      this.kdeView.setRagaProfile(profile);
      this._renderRagaIntelligence(profile);
    } catch (_) {
      // Ignore transient aborts during rapid raga/tonic switches
    }
  }

  _renderRagaIntelligence(profile) {
    if (!profile) return;
    if (this.el.ragaIntelRagaBadge) {
      this.el.ragaIntelRagaBadge.textContent = profile.raga || "chromatic";
    }
    if (this.el.ragaIntelMeta) {
      const voiceLbl = this._voiceDisplayLabel(profile.voice);
      const pct = profile.n_frames > 0 ? ((100 * profile.n_voiced) / profile.n_frames).toFixed(0) : "0";
      this.el.ragaIntelMeta.textContent =
        `${voiceLbl} · ${profile.n_voiced}/${profile.n_frames} voiced frames (${pct}%) · hop ${Number(profile.hop_ms || 10).toFixed(1)} ms`;
    }

    this._renderSwaraMicroTable(profile.swara_profiles || []);
    this._renderSancharaHeatmap(profile.sanchara || null);
    this._renderSancharaTrigrams((profile.sanchara && profile.sanchara.top_trigrams) || []);
    this._renderTonicDriftSparkline(profile.tonic_drift || []);
  }

  _renderSwaraMicroTable(profiles) {
    const tbody = this.el.swaraMicroTableBody;
    if (!tbody) return;
    if (!profiles.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="raga-empty-cell">No raga rails available</td></tr>`;
      return;
    }

    const fmtSigned = (val) => {
      if (val === null || val === undefined || !Number.isFinite(val)) return `<span class="val-null">—</span>`;
      const sign = val >= 0 ? "+" : "";
      return `${sign}${val.toFixed(1)}¢`;
    };
    const fmtUnsigned = (val, suffix = "¢") => {
      if (val === null || val === undefined || !Number.isFinite(val)) return `<span class="val-null">—</span>`;
      return `${val.toFixed(1)}${suffix}`;
    };

    tbody.innerHTML = profiles
      .map((sp) => {
        const isAnchor = sp.swara === "S" || sp.swara === "P";
        let dirClass = "val-null";
        if (sp.dir_shift_cents !== null && sp.dir_shift_cents !== undefined && Number.isFinite(sp.dir_shift_cents)) {
          if (sp.dir_shift_cents > 2.0) dirClass = "dir-pos";
          else if (sp.dir_shift_cents < -2.0) dirClass = "dir-neg";
          else dirClass = "";
        }
        return (
          `<tr>` +
            `<td class="swara-cell${isAnchor ? " anchor-swara" : ""}">${sp.swara}</td>` +
            `<td>${fmtSigned(sp.mode_offset_cents)}</td>` +
            `<td class="${dirClass}">${fmtSigned(sp.dir_shift_cents)}</td>` +
            `<td>${fmtUnsigned(sp.footprint_iqr_cents, "¢")}</td>` +
            `<td>${sp.residence_pct.toFixed(1)}%</td>` +
          `</tr>`
        );
      })
      .join("");
  }

  _renderSancharaHeatmap(sanchara) {
    const wrap = this.el.sancharaHeatmapWrap;
    if (!wrap) return;
    const swaras = (sanchara && sanchara.swaras) || [];
    const counts = (sanchara && sanchara.counts) || [];
    const probs = (sanchara && sanchara.probs) || [];
    const k = swaras.length;
    if (k === 0) {
      wrap.innerHTML = `<span class="pill-empty">No transitions</span>`;
      return;
    }

    const padL = 26;
    const padT = 20;
    const cell = Math.max(14, Math.min(26, Math.floor(178 / k)));
    const w = padL + k * cell + 6;
    const h = padT + k * cell + 6;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    // Column & row headers
    for (let i = 0; i < k; i++) {
      const colTxt = document.createElementNS(svgNS, "text");
      colTxt.setAttribute("x", String(padL + i * cell + cell / 2));
      colTxt.setAttribute("y", String(padT - 6));
      colTxt.setAttribute("text-anchor", "middle");
      colTxt.setAttribute("fill", swaras[i] === "S" || swaras[i] === "P" ? "#F5B041" : "#94A3B8");
      colTxt.setAttribute("font-size", k > 9 ? "8" : "9.5");
      colTxt.setAttribute("font-family", "JetBrains Mono, Consolas, monospace");
      colTxt.textContent = swaras[i];
      svg.appendChild(colTxt);

      const rowTxt = document.createElementNS(svgNS, "text");
      rowTxt.setAttribute("x", String(padL - 5));
      rowTxt.setAttribute("y", String(padT + i * cell + cell / 2 + 3));
      rowTxt.setAttribute("text-anchor", "end");
      rowTxt.setAttribute("fill", swaras[i] === "S" || swaras[i] === "P" ? "#F5B041" : "#94A3B8");
      rowTxt.setAttribute("font-size", k > 9 ? "8" : "9.5");
      rowTxt.setAttribute("font-family", "JetBrains Mono, Consolas, monospace");
      rowTxt.textContent = swaras[i];
      svg.appendChild(rowTxt);
    }

    for (let r = 0; r < k; r++) {
      for (let c = 0; c < k; c++) {
        const cnt = (counts[r] && counts[r][c]) || 0;
        const p = (probs[r] && probs[r][c]) || 0;
        const rect = document.createElementNS(svgNS, "rect");
        rect.setAttribute("x", String(padL + c * cell + 1));
        rect.setAttribute("y", String(padT + r * cell + 1));
        rect.setAttribute("width", String(cell - 2));
        rect.setAttribute("height", String(cell - 2));
        rect.setAttribute("rx", "2");
        rect.setAttribute("class", "sanchara-cell");

        if (r === c) {
          rect.setAttribute("fill", "#0D131F");
          rect.setAttribute("stroke", "#162033");
        } else if (cnt === 0) {
          rect.setAttribute("fill", "#101726");
          rect.setAttribute("stroke", "#1A2438");
        } else {
          const alpha = Math.min(0.92, 0.18 + 0.74 * Math.sqrt(p));
          rect.setAttribute("fill", `rgba(45, 212, 191, ${alpha.toFixed(3)})`);
          rect.setAttribute("stroke", "rgba(45, 212, 191, 0.45)");
        }
        rect.setAttribute("stroke-width", "0.75");

        const tooltipText = `${swaras[r]} → ${swaras[c]}: ${cnt} (${(p * 100).toFixed(1)}%)`;
        const titleEl = document.createElementNS(svgNS, "title");
        titleEl.textContent = tooltipText;
        rect.appendChild(titleEl);

        rect.addEventListener("mouseenter", () => {
          if (this.el.sancharaHoverInfo) {
            this.el.sancharaHoverInfo.textContent = tooltipText;
            this.el.sancharaHoverInfo.style.color = cnt > 0 ? "#5EEAD4" : "#94A3B8";
          }
        });
        rect.addEventListener("mouseleave", () => {
          if (this.el.sancharaHoverInfo) {
            this.el.sancharaHoverInfo.textContent = "Hover cell for From → To";
            this.el.sancharaHoverInfo.style.color = "";
          }
        });

        svg.appendChild(rect);
      }
    }

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  _renderSancharaTrigrams(trigrams) {
    const wrap = this.el.sancharaTrigramsWrap;
    if (!wrap) return;
    if (!trigrams.length) {
      wrap.innerHTML = `<span class="pill-empty">No recurring 3-swara sancharas in this voice</span>`;
      if (this.el.trigramCycleHint) this.el.trigramCycleHint.textContent = "Click chip to seek & cycle";
      return;
    }

    wrap.innerHTML = "";
    for (const tg of trigrams) {
      const label = (tg.phrase || []).join(" → ");
      const spans = tg.timestamps || [];
      const chip = document.createElement("button");
      chip.type = "button";
      const isActive = this._activeTrigramKey === label;
      chip.className = "trigram-chip" + (isActive ? " active" : "");

      const curIdx = this._trigramCycleState.has(label) ? this._trigramCycleState.get(label) : null;
      const occHtml = isActive && curIdx !== null && spans.length > 0
        ? `<span class="trigram-occ">${curIdx + 1}/${spans.length}</span>`
        : `<span class="trigram-count">(${tg.count})</span>`;

      chip.innerHTML = `<span>${label}</span>${occHtml}`;
      chip.title = `Jump to ${label} (${tg.count} occurrence${tg.count === 1 ? "" : "s"})`;

      chip.addEventListener("click", () => {
        if (!spans.length) return;
        const prev = this._trigramCycleState.has(label) ? this._trigramCycleState.get(label) : -1;
        const nextIdx = (prev + 1) % spans.length;
        this._trigramCycleState.set(label, nextIdx);
        this._activeTrigramKey = label;

        const [t0, t1] = spans[nextIdx];
        const dur = this.analysisData ? this.analysisData.duration_s : t1 + 0.15;
        const loopStart = Math.max(0, t0);
        const loopEnd = Math.min(dur, Math.max(t1, loopStart + 0.16));

        this.swaraView.focusTimeWindow(loopStart, loopEnd);
        this.setActiveLoop(loopStart, loopEnd, true);

        if (this.el.trigramCycleHint) {
          this.el.trigramCycleHint.textContent = `${label} · ${nextIdx + 1}/${spans.length} (${t0.toFixed(2)}s–${t1.toFixed(2)}s)`;
        }
        this._renderSancharaTrigrams(trigrams);
      });

      wrap.appendChild(chip);
    }
  }

  _renderTonicDriftSparkline(points) {
    const wrap = this.el.tonicDriftSparkWrap;
    const rangeEl = this.el.tonicDriftRange;
    if (!wrap) return;

    if (!points || points.length === 0) {
      wrap.innerHTML = `<span class="pill-empty">Insufficient S/P anchors</span>`;
      if (rangeEl) rangeEl.textContent = "10 s windows";
      return;
    }

    const drifts = points.map((p) => p.drift_cents);
    const minD = Math.min(...drifts);
    const maxD = Math.max(...drifts);
    if (rangeEl) {
      const fmt = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}¢`;
      rangeEl.textContent = `${fmt(minD)} .. ${fmt(maxD)} (${points.length} win)`;
    }

    const w = 320;
    const h = 56;
    const padL = 32;
    const padR = 10;
    const padT = 8;
    const padB = 12;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const maxAbs = Math.max(12, Math.ceil(Math.max(Math.abs(minD), Math.abs(maxD)) / 5) * 5);
    const dur = Math.max(
      this.analysisData ? this.analysisData.duration_s : 10,
      points[points.length - 1].t_sec + 5
    );

    const toX = (t) => padL + Math.max(0, Math.min(1, t / Math.max(1e-6, dur))) * plotW;
    const toY = (d) => padT + (1 - (d + maxAbs) / (2 * maxAbs)) * plotH;
    const yZero = toY(0);

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");

    // Dashed 0c baseline
    const baseLine = document.createElementNS(svgNS, "line");
    baseLine.setAttribute("x1", String(padL));
    baseLine.setAttribute("x2", String(padL + plotW));
    baseLine.setAttribute("y1", yZero.toFixed(1));
    baseLine.setAttribute("y2", yZero.toFixed(1));
    baseLine.setAttribute("stroke", "rgba(148, 163, 184, 0.45)");
    baseLine.setAttribute("stroke-width", "1");
    baseLine.setAttribute("stroke-dasharray", "3 3");
    svg.appendChild(baseLine);

    // Y-axis ticks (+maxAbs, 0, -maxAbs)
    const addLabel = (x, y, txt, anchor = "end") => {
      const el = document.createElementNS(svgNS, "text");
      el.setAttribute("x", String(x));
      el.setAttribute("y", String(y));
      el.setAttribute("text-anchor", anchor);
      el.setAttribute("fill", "#64748B");
      el.setAttribute("font-size", "8.5");
      el.setAttribute("font-family", "JetBrains Mono, Consolas, monospace");
      el.textContent = txt;
      svg.appendChild(el);
    };
    addLabel(padL - 4, padT + 4, `+${maxAbs}¢`);
    addLabel(padL - 4, yZero + 3, "0¢");
    addLabel(padL - 4, padT + plotH + 2, `-${maxAbs}¢`);

    if (points.length >= 2) {
      const poly = document.createElementNS(svgNS, "polyline");
      poly.setAttribute(
        "points",
        points.map((p) => `${toX(p.t_sec).toFixed(1)},${toY(p.drift_cents).toFixed(1)}`).join(" ")
      );
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", "#2DD4BF");
      poly.setAttribute("stroke-width", "1.7");
      svg.appendChild(poly);
    }

    for (const p of points) {
      const circle = document.createElementNS(svgNS, "circle");
      circle.setAttribute("cx", toX(p.t_sec).toFixed(1));
      circle.setAttribute("cy", toY(p.drift_cents).toFixed(1));
      circle.setAttribute("r", "3");
      circle.setAttribute("fill", "#5EEAD4");
      circle.setAttribute("stroke", "#0B0E14");
      circle.setAttribute("stroke-width", "1");
      const title = document.createElementNS(svgNS, "title");
      const sign = p.drift_cents >= 0 ? "+" : "";
      title.textContent = `t=${p.t_sec.toFixed(1)}s: ${sign}${p.drift_cents.toFixed(1)}¢ (${p.n_frames} anchors)`;
      circle.appendChild(title);
      svg.appendChild(circle);
    }

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  async refreshInterplay() {
    if (!this.activeClipId) return;
    const seq = ++this._interplayFetchSeq;
    const params = new URLSearchParams({
      auto_reattribute: String(this.autoReattribute),
    });
    if (this.effectiveTonicHz > 0) {
      params.set("tonic_hz", this.effectiveTonicHz.toFixed(4));
    }
    const qs = params.toString() ? `?${params.toString()}` : "";

    try {
      const res = await fetch(`/api/clips/${encodeURIComponent(this.activeClipId)}/interplay${qs}`);
      if (!res.ok) return;
      const data = await res.json();
      if (seq !== this._interplayFetchSeq) return;

      this.interplayData = data;
      this.interplayView.setData(data);
      this._renderInterplaySummary(data);
      this._renderInterplayLagSparkline(data.windows || []);
    } catch (_) {
      // Ignore transient fetch aborts
    }
  }

  _renderInterplaySummary(data) {
    const s = (data && data.summary) || {};
    if (this.el.ipMedianLag) {
      this.el.ipMedianLag.textContent =
        s.median_shadow_lag_ms !== null && s.median_shadow_lag_ms !== undefined
          ? `${s.median_shadow_lag_ms >= 0 ? "+" : ""}${s.median_shadow_lag_ms.toFixed(0)} ms`
          : "—";
    }
    if (this.el.ipAlignedMae) {
      this.el.ipAlignedMae.textContent =
        s.median_aligned_mae_cents !== null && s.median_aligned_mae_cents !== undefined
          ? `${s.median_aligned_mae_cents.toFixed(1)}¢`
          : "—";
    }
    if (this.el.ipRoleShares) {
      const shares = s.role_shares_pct || {};
      const shortName = {
        vocal_solo: `${this._voiceDisplayLabel("vocal")} Solo`,
        violin_solo: `${this._voiceDisplayLabel("violin")} Solo`,
        unison: "Unison",
        shadowing: "Shadow",
        independent_or_drone: "Drone/Ind",
      };
      const top = Object.entries(shares)
        .filter(([, pct]) => pct > 0.4)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, pct]) => `${shortName[k] || k} ${Math.round(pct)}%`)
        .join(" · ");
      this.el.ipRoleShares.textContent = top || "No active windows";
    }
  }

  _renderInterplayLagSparkline(windows) {
    const wrap = this.el.interplayLagSparkWrap;
    const rangeEl = this.el.ipSparkRange;
    if (!wrap) return;

    const validLags = windows.filter((w) => w.lag_ms !== null && w.lag_ms !== undefined && Number.isFinite(w.lag_ms));
    if (validLags.length === 0) {
      wrap.innerHTML = `<span class="pill-empty">No correlated lag windows</span>`;
      if (rangeEl) rangeEl.textContent = "0 ms ref";
      return;
    }

    const lagVals = validLags.map((w) => w.lag_ms);
    const minL = Math.min(0, ...lagVals);
    const maxL = Math.max(0, ...lagVals);
    if (rangeEl) {
      const lo = Math.min(...lagVals);
      const hi = Math.max(...lagVals);
      rangeEl.textContent = `${lo >= 0 ? "+" : ""}${Math.round(lo)}..${hi >= 0 ? "+" : ""}${Math.round(hi)} ms`;
    }

    const yMin = Math.min(-100, Math.floor((minL - 40) / 100) * 100);
    const yMax = Math.max(300, Math.ceil((maxL + 40) / 100) * 100);
    const dur = Math.max(
      this.analysisData ? this.analysisData.duration_s : 1,
      windows.length ? windows[windows.length - 1].t_end : 1
    );

    const w = 220;
    const h = 34;
    const padL = 4;
    const padR = 4;
    const padT = 3;
    const padB = 3;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const toX = (t) => padL + Math.max(0, Math.min(1, t / Math.max(1e-6, dur))) * plotW;
    const toY = (v) => padT + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
    const yZero = toY(0);

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");

    // Dashed 0 ms unison reference line
    const zeroLine = document.createElementNS(svgNS, "line");
    zeroLine.setAttribute("x1", String(padL));
    zeroLine.setAttribute("x2", String(padL + plotW));
    zeroLine.setAttribute("y1", yZero.toFixed(1));
    zeroLine.setAttribute("y2", yZero.toFixed(1));
    zeroLine.setAttribute("stroke", "rgba(52, 211, 153, 0.45)");
    zeroLine.setAttribute("stroke-width", "1");
    zeroLine.setAttribute("stroke-dasharray", "3 2");
    svg.appendChild(zeroLine);

    // Build separate contiguous polylines leaving clean gaps where lag_ms is null
    let segPts = [];
    const flushSeg = () => {
      if (segPts.length >= 2) {
        const poly = document.createElementNS(svgNS, "polyline");
        poly.setAttribute("points", segPts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "));
        poly.setAttribute("fill", "none");
        poly.setAttribute("stroke", "#A78BFA");
        poly.setAttribute("stroke-width", "1.5");
        svg.appendChild(poly);
      } else if (segPts.length === 1) {
        const dot = document.createElementNS(svgNS, "circle");
        dot.setAttribute("cx", segPts[0][0].toFixed(1));
        dot.setAttribute("cy", segPts[0][1].toFixed(1));
        dot.setAttribute("r", "1.7");
        dot.setAttribute("fill", "#A78BFA");
        svg.appendChild(dot);
      }
      segPts = [];
    };

    for (const win of windows) {
      if (win.lag_ms === null || win.lag_ms === undefined || !Number.isFinite(win.lag_ms)) {
        flushSeg();
      } else {
        segPts.push([toX(win.t_center), toY(win.lag_ms)]);
      }
    }
    flushSeg();

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  _getActiveSearchWindow() {
    if (this.activeLoop && this.activeLoop.end > this.activeLoop.start) {
      return { start: this.activeLoop.start, end: this.activeLoop.end };
    }
    if (this.currentPhraseMetrics && this.currentPhraseMetrics.end_s > this.currentPhraseMetrics.start_s) {
      return { start: this.currentPhraseMetrics.start_s, end: this.currentPhraseMetrics.end_s };
    }
    return null;
  }

  _voiceDisplayLabel(voiceSlot) {
    const roles = this.trackRoles || {};
    if (voiceSlot === "violin") return roles.accompaniment_label || "Violin";
    return roles.lead_label || "Vocal";
  }

  _applyTrackRolesToUi(trackRoles) {
    const roles = trackRoles || {
      lead_instrument: "vocal",
      accompaniment_instrument: "violin",
      lead_label: "Vocal",
      accompaniment_label: "Violin",
      inferred_from: "default",
    };
    this.trackRoles = roles;
    const leadLbl = roles.lead_label || "Vocal";
    const accLbl = roles.accompaniment_label || "Violin";

    if (this.el.leadInstrumentSelect) {
      this.el.leadInstrumentSelect.value = roles.lead_instrument || "vocal";
    }
    if (this.el.accompInstrumentSelect) {
      this.el.accompInstrumentSelect.value = roles.accompaniment_instrument || "violin";
    }

    document.querySelectorAll("[data-role-label]").forEach((node) => {
      const role = node.getAttribute("data-role-label");
      const prefix = node.getAttribute("data-role-prefix") || "";
      const suffix = node.getAttribute("data-role-suffix") || "";
      const base = role === "accomp" ? accLbl : leadLbl;
      node.textContent = `${prefix}${base}${suffix}`;
    });

    if (this.el.flipVoiceBtn) {
      this.el.flipVoiceBtn.textContent = `Flip ${leadLbl} ↔ ${accLbl}`;
      this.el.flipVoiceBtn.title = `Flip ${leadLbl} ↔ ${accLbl} attribution for the active selection`;
    }
    if (this.el.autoReattributeLabel) {
      this.el.autoReattributeLabel.textContent =
        roles.lead_instrument === "vocal" && roles.accompaniment_instrument === "violin"
          ? "Auto-Fix Violin Bleed"
          : `Auto-Route ${leadLbl}/${accLbl}`;
    }
    if (this.swaraView && typeof this.swaraView.setTrackLabels === "function") {
      this.swaraView.setTrackLabels(leadLbl, accLbl);
    }
  }

  async updateClipInstruments() {
    if (!this.activeClipId || !this.el.leadInstrumentSelect || !this.el.accompInstrumentSelect) return;
    const lead_instrument = this.el.leadInstrumentSelect.value;
    const accompaniment_instrument = this.el.accompInstrumentSelect.value;
    try {
      const res = await fetch(`/api/clips/${encodeURIComponent(this.activeClipId)}/instruments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lead_instrument, accompaniment_instrument }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      this._applyTrackRolesToUi(data.track_roles);
      await this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
    } catch (err) {
      this._flashAnnotationFeedback(`Instrument update error: ${err.message || err}`, true);
    }
  }

  _syncVoiceAttributionUi(analysis) {
    const va = (analysis && analysis.voice_attribution) || null;
    const overrides = (analysis && analysis.voice_overrides) || [];
    const leadLbl = this._voiceDisplayLabel("vocal");
    const accLbl = this._voiceDisplayLabel("violin");

    const revFrames = (va && va.reverse_bleed_frames_suppressed) || 0;
    const revPct = (va && va.reverse_bleed_pct_removed) || 0;

    if (this.el.autoReattributeBtn) {
      this.el.autoReattributeBtn.classList.toggle("active", this.autoReattribute);
      this.el.autoReattributeBtn.setAttribute("aria-pressed", String(this.autoReattribute));
      if (!this.autoReattribute) {
        this.el.autoReattributeBtn.title = "Auto-Route: off (showing raw separator stems)";
      } else if (va && va.applied) {
        const parts = [];
        if (va.phrases_reattributed > 0) {
          const n = va.phrases_reattributed;
          parts.push(`${n} phrase${n === 1 ? "" : "s"} re-attributed`);
        }
        if (revFrames > 0) {
          parts.push(`${revFrames} ghost frames suppressed (-${revPct.toFixed(1)}%)`);
        }
        this.el.autoReattributeBtn.title =
          `Auto-Route (${va.mode || "auto"}): ${parts.join(" · ")} ` +
          `(${leadLbl} ${va.vocal_voiced_pct_before}% → ${va.vocal_voiced_pct_after}%, ` +
          `${accLbl} ${va.violin_voiced_pct_before}% → ${va.violin_voiced_pct_after}%)`;
      } else {
        this.el.autoReattributeBtn.title = `Auto-Route (${(va && va.mode) || "auto"}): active (0 changes)`;
      }
    }

    if (this.el.bleedFixCountBadge) {
      const nMoved = this.autoReattribute && va && va.applied ? (va.phrases_reattributed || 0) : 0;
      const showRev = this.autoReattribute && va && va.applied && nMoved <= 0 && revFrames > 0;
      if (nMoved > 0) {
        this.el.bleedFixCountBadge.textContent = String(nMoved);
        this.el.bleedFixCountBadge.classList.remove("hidden");
      } else if (showRev) {
        this.el.bleedFixCountBadge.textContent = `-${Math.max(1, Math.round(revPct))}%`;
        this.el.bleedFixCountBadge.classList.remove("hidden");
      } else {
        this.el.bleedFixCountBadge.textContent = "0";
        this.el.bleedFixCountBadge.classList.add("hidden");
      }
    }

    if (this.el.resetFlipsBtn) {
      const nOv = overrides.length;
      this.el.resetFlipsBtn.classList.toggle("hidden", nOv === 0);
      this.el.resetFlipsBtn.textContent = nOv > 0 ? `Reset Flips (${nOv})` : "Reset Flips";
    }
  }

  _inferTargetFlipVoice(startS, endS) {
    if (!this.analysisData || !Array.isArray(this.analysisData.time_s)) {
      return "violin";
    }
    const times = this.analysisData.time_s;
    const vocV = (this.analysisData.vocal && this.analysisData.vocal.voiced) || [];
    const vlnV = (this.analysisData.violin && this.analysisData.violin.voiced) || [];
    let vocCount = 0;
    let vlnCount = 0;
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      if (t >= startS && t <= endS) {
        if (vocV[i]) vocCount++;
        if (vlnV[i]) vlnCount++;
      }
    }
    return vocCount >= vlnCount ? "violin" : "vocal";
  }

  async flipActiveSelectionVoice() {
    if (!this.activeClipId) return;
    const win = this._getActiveSearchWindow();
    if (!win || win.end <= win.start) return;

    const targetVoice = this._inferTargetFlipVoice(win.start, win.end);
    if (this.el.flipVoiceBtn) {
      this.el.flipVoiceBtn.disabled = true;
    }
    try {
      const res = await fetch(`/api/clips/${encodeURIComponent(this.activeClipId)}/voice_override`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          t_start: win.start,
          t_end: win.end,
          target_voice: targetVoice,
          auto_reattribute: this.autoReattribute,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      await this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
    } catch (err) {
      this._flashAnnotationFeedback(`Voice flip error: ${err.message || err}`, true);
    } finally {
      this._updateFindSimilarAvailability();
    }
  }

  async resetManualVoiceFlips() {
    if (!this.activeClipId) return;
    try {
      const res = await fetch(
        `/api/clips/${encodeURIComponent(this.activeClipId)}/voice_override?auto_reattribute=${this.autoReattribute}`,
        { method: "DELETE" }
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await this.loadClip(this.activeClipId, this.effectiveTonicHz, true, this.activeRaga);
    } catch (err) {
      this._flashAnnotationFeedback(`Reset flips error: ${err.message || err}`, true);
    }
  }

  _updateFindSimilarAvailability() {
    const win = this._getActiveSearchWindow();
    if (this.el.findSimilarBtn) {
      const ok = Boolean(this.activeClipId && win && (win.end - win.start) >= 0.35);
      this.el.findSimilarBtn.disabled = !ok;
    }
    if (this.el.flipVoiceBtn) {
      const canFlip = !this.publicDemo && Boolean(this.activeClipId && win && (win.end - win.start) > 0.02);
      this.el.flipVoiceBtn.disabled = !canFlip;
      if (this.publicDemo) {
        this.el.flipVoiceBtn.title = "Read-only public showcase";
      }
    }
  }

  _clearMotifMatches() {
    this.motifResult = null;
    this.selectedMotifRank = null;
    this.overlayVisibleRanks.clear();
    this.swaraView.setMotifMatches([], null);
    if (this.el.sangatiCountBadge) {
      this.el.sangatiCountBadge.textContent = "0";
      this.el.sangatiCountBadge.classList.add("hidden");
    }
    if (this.el.sangatiQueryBadge) {
      this.el.sangatiQueryBadge.textContent = "No query yet";
    }
    if (this.el.sangatiStatusText) {
      this.el.sangatiStatusText.textContent = "Drag a phrase on the Swara-Canvas and click Find Similar";
    }
    this._renderSangatiStack();
  }

  async runMotifSearch() {
    if (!this.activeClipId) return;
    const win = this._getActiveSearchWindow();
    if (!win || (win.end - win.start) < 0.35) return;

    const targetMode = this.el.motifTargetSelect ? this.el.motifTargetSelect.value : "both";
    const targetVoices =
      targetMode === "vocal" ? ["vocal"] : targetMode === "violin" ? ["violin"] : ["vocal", "violin"];

    if (this.el.findSimilarBtn) {
      this.el.findSimilarBtn.disabled = true;
      this.el.findSimilarBtn.textContent = "Searching…";
    }
    if (this.el.sangatiStatusText) {
      this.el.sangatiStatusText.textContent = "Running Subsequence DTW across clip…";
    }

    try {
      const payload = {
        voice: this.ragaVoice || "vocal",
        target_voices: targetVoices,
        t_start: win.start,
        t_end: win.end,
        top_k: 8,
        max_mae_cents: 160.0,
        octave_invariant: this.motifOctaveInvariant,
        tonic_hz: this.effectiveTonicHz,
        auto_reattribute: this.autoReattribute,
      };
      const res = await fetch(`/api/clips/${encodeURIComponent(this.activeClipId)}/motif_search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      this.motifResult = data;
      this.selectedMotifRank = data.matches && data.matches.length > 0 ? data.matches[0].rank : null;
      this.overlayVisibleRanks = new Set((data.matches || []).slice(0, 4).map((m) => m.rank));
      this.swaraView.setMotifMatches(data.matches || [], this.selectedMotifRank);

      const nMatches = (data.matches || []).length;
      if (this.el.sangatiCountBadge) {
        this.el.sangatiCountBadge.textContent = String(nMatches);
        this.el.sangatiCountBadge.classList.toggle("hidden", nMatches === 0);
      }
      if (this.el.sangatiQueryBadge && data.query) {
        const q = data.query;
        const spanTxt = q.pitch_span_cents !== null ? ` · Span ${Math.round(q.pitch_span_cents)}¢` : "";
        this.el.sangatiQueryBadge.textContent =
          `Query (${this._voiceDisplayLabel(q.voice)}): ${q.t_start.toFixed(2)}s–${q.t_end.toFixed(2)}s${spanTxt}`;
      }
      if (this.el.sangatiStatusText) {
        this.el.sangatiStatusText.textContent =
          nMatches > 0
            ? `${nMatches} match${nMatches === 1 ? "" : "es"} found · click a row to jump & compare`
            : "No recurring matches below 160¢ DTW MAE";
      }

      this._renderSangatiStack();
      if (this._setSangatiDrawerOpen) {
        this._setSangatiDrawerOpen(true);
      }
    } catch (err) {
      if (this.el.sangatiStatusText) {
        this.el.sangatiStatusText.textContent = `Motif search error: ${err.message || err}`;
      }
      if (this._setSangatiDrawerOpen) {
        this._setSangatiDrawerOpen(true);
      }
    } finally {
      if (this.el.findSimilarBtn) {
        this.el.findSimilarBtn.textContent = "Find Similar";
        this._updateFindSimilarAvailability();
      }
    }
  }

  _sortedMotifMatches() {
    const matches = (this.motifResult && this.motifResult.matches) ? [...this.motifResult.matches] : [];
    if (this.sangatiSortMode === "chronological") {
      matches.sort((a, b) => a.t_start - b.t_start);
    } else {
      matches.sort((a, b) => a.dtw_mae_cents - b.dtw_mae_cents);
    }
    return matches;
  }

  _buildContourPath(contour, w, h, padX, padY, yMin, yMax) {
    const plotW = Math.max(1, w - 2 * padX);
    const plotH = Math.max(1, h - 2 * padY);
    const n = contour.length;
    const parts = [];
    let penDown = false;
    for (let i = 0; i < n; i++) {
      const val = contour[i];
      if (val === null || val === undefined || !Number.isFinite(val)) {
        penDown = false;
        continue;
      }
      const x = padX + (i / Math.max(1, n - 1)) * plotW;
      const y = padY + (1 - (val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
      parts.push(`${penDown ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`);
      penDown = true;
    }
    return parts.join(" ");
  }

  _renderSangatiStack() {
    const cardsWrap = this.el.sangatiBodyCards;
    const overlayWrap = this.el.sangatiBodyOverlay;
    if (!cardsWrap || !overlayWrap) return;

    const showOverlay = this.sangatiViewMode === "overlay";
    cardsWrap.classList.toggle("hidden", showOverlay);
    overlayWrap.classList.toggle("hidden", !showOverlay);

    if (!this.motifResult || !this.motifResult.matches || this.motifResult.matches.length === 0) {
      cardsWrap.innerHTML =
        `<div class="sangati-empty-state">Select or drag a voiced phrase (≥ 0.35 s) and click <strong>Find Similar</strong> to discover recurring motifs and sangati variations.</div>`;
      if (this.el.sangatiOverlayChips) this.el.sangatiOverlayChips.innerHTML = "";
      if (this.el.sangatiOverlaySvgWrap) {
        this.el.sangatiOverlaySvgWrap.innerHTML = `<div class="sangati-empty-state">No motif matches to overlay</div>`;
      }
      return;
    }

    const matches = this._sortedMotifMatches();
    if (showOverlay) {
      this._renderSangatiOverlay(this.motifResult.query, matches);
    } else {
      this._renderSangatiCards(this.motifResult.query, matches);
    }
  }

  _renderSangatiCards(query, matches) {
    const wrap = this.el.sangatiBodyCards;
    wrap.innerHTML = "";

    const qContour = (query && query.aligned_contour_cents) || [];

    for (const m of matches) {
      const row = document.createElement("div");
      row.className = "sangati-card-row" + (this.selectedMotifRank === m.rank ? " active" : "");

      const octTxt = m.octave_offset === 0 ? "0 oct" : `${m.octave_offset > 0 ? "+" : ""}${m.octave_offset} oct`;
      const spanDelta = m.delta_span_cents;
      const spanTxt = spanDelta === null || spanDelta === undefined ? "—" : `${spanDelta >= 0 ? "+" : ""}${Math.round(spanDelta)}¢`;
      const spanCls = spanDelta === null || spanDelta === undefined ? "" : spanDelta > 15 ? " pos" : spanDelta < -15 ? " neg" : "";

      // Compute shared Y bounds for mini SVG (query + match)
      const finiteVals = [...qContour, ...(m.aligned_contour_cents || [])].filter(
        (v) => v !== null && v !== undefined && Number.isFinite(v)
      );
      let yMin = finiteVals.length ? Math.min(...finiteVals) - 25 : 0;
      let yMax = finiteVals.length ? Math.max(...finiteVals) + 25 : 1200;
      if (yMax - yMin < 80) {
        const mid = 0.5 * (yMin + yMax);
        yMin = mid - 40;
        yMax = mid + 40;
      }

      const qPath = this._buildContourPath(qContour, 180, 28, 4, 3, yMin, yMax);
      const mPath = this._buildContourPath(m.aligned_contour_cents || [], 180, 28, 4, 3, yMin, yMax);
      const mStroke = m.voice === "violin" ? "#2DD4BF" : "#F5B041";

      const badgeLbl = this._voiceDisplayLabel(m.voice).slice(0, 3).toUpperCase();
      row.innerHTML =
        `<span class="sg-rank">#${m.rank}</span>` +
        `<span class="sg-time">${m.t_start.toFixed(2)}s–${m.t_end.toFixed(2)}s</span>` +
        `<span class="sg-voice ${m.voice}">${badgeLbl}</span>` +
        `<div class="sg-stat"><span class="sg-stat-k">DTW MAE</span><span class="sg-stat-v">${m.dtw_mae_cents.toFixed(1)}¢</span></div>` +
        `<div class="sg-stat"><span class="sg-stat-k">Dur Ratio</span><span class="sg-stat-v">${m.duration_ratio.toFixed(2)}×</span></div>` +
        `<div class="sg-stat"><span class="sg-stat-k">Octave</span><span class="sg-stat-v">${octTxt}</span></div>` +
        `<div class="sg-stat"><span class="sg-stat-k">Span Δ</span><span class="sg-stat-v${spanCls}">${spanTxt}</span></div>` +
        `<div class="sg-mini-svg"><svg viewBox="0 0 180 28" preserveAspectRatio="none">` +
          `<path d="${qPath}" fill="none" stroke="rgba(226,232,240,0.38)" stroke-width="1.2" stroke-dasharray="3 2"/>` +
          `<path d="${mPath}" fill="none" stroke="${mStroke}" stroke-width="1.6"/>` +
        `</svg></div>` +
        `<button class="sg-pin-btn" type="button" title="Pin #${m.rank} to Phase Portrait Ghost">📌 Ghost</button>`;

      row.addEventListener("click", (e) => {
        if (e.target && e.target.closest(".sg-pin-btn")) return;
        this.selectedMotifRank = m.rank;
        this.swaraView.setMotifMatches(this.motifResult.matches, m.rank);
        this.swaraView.focusTimeWindow(m.t_start, m.t_end);
        this.setActiveLoop(m.t_start, m.t_end, true);
        this._renderSangatiStack();
      });

      const pinBtn = row.querySelector(".sg-pin-btn");
      if (pinBtn) {
        pinBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          this._pinMotifMatchGhost(m);
        });
      }

      wrap.appendChild(row);
    }
  }

  _renderSangatiOverlay(query, matches) {
    const chipsWrap = this.el.sangatiOverlayChips;
    const svgWrap = this.el.sangatiOverlaySvgWrap;
    if (!chipsWrap || !svgWrap) return;

    const palette = ["#2DD4BF", "#F5B041", "#38BDF8", "#A78BFA", "#F472B6", "#34D399", "#FB923C", "#60A5FA"];

    chipsWrap.innerHTML = "";
    const qChip = document.createElement("span");
    qChip.className = "sg-ov-chip active";
    qChip.innerHTML = `<i class="sg-ov-swatch" style="background:#F8FAFC"></i>Query (${query.t_start.toFixed(1)}s)`;
    chipsWrap.appendChild(qChip);

    matches.forEach((m, idx) => {
      const color = palette[idx % palette.length];
      const active = this.overlayVisibleRanks.has(m.rank);
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "sg-ov-chip" + (active ? " active" : "");
      chip.style.borderColor = active ? color : "";
      chip.innerHTML = `<i class="sg-ov-swatch" style="background:${color}"></i>#${m.rank} (${m.t_start.toFixed(1)}s · ${m.dtw_mae_cents.toFixed(0)}¢)`;
      chip.addEventListener("click", () => {
        if (this.overlayVisibleRanks.has(m.rank)) {
          this.overlayVisibleRanks.delete(m.rank);
        } else {
          this.overlayVisibleRanks.add(m.rank);
        }
        this._renderSangatiOverlay(query, matches);
      });
      chipsWrap.appendChild(chip);
    });

    const visibleMatches = matches.filter((m) => this.overlayVisibleRanks.has(m.rank));
    const allVals = [
      ...(query.aligned_contour_cents || []),
      ...visibleMatches.flatMap((m) => m.aligned_contour_cents || []),
    ].filter((v) => v !== null && v !== undefined && Number.isFinite(v));

    if (allVals.length < 2) {
      svgWrap.innerHTML = `<div class="sangati-empty-state">Select at least one contour to display</div>`;
      return;
    }

    let yMin = Math.min(...allVals) - 40;
    let yMax = Math.max(...allVals) + 40;
    if (yMax - yMin < 140) {
      const mid = 0.5 * (yMin + yMax);
      yMin = mid - 70;
      yMax = mid + 70;
    }

    const w = 780;
    const h = 180;
    const padX = 44;
    const padY = 16;

    // 100c swara horizontal guide lines
    const firstSemi = Math.ceil(yMin / 100) * 100;
    const guides = [];
    for (let sc = firstSemi; sc <= yMax; sc += 100) {
      const y = padY + (1 - (sc - yMin) / (yMax - yMin)) * (h - 2 * padY);
      const isSa = ((sc % 1200) + 1200) % 1200 === 0;
      guides.push(
        `<line x1="${padX}" x2="${w - padX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${isSa ? "rgba(245,176,65,0.38)" : "rgba(30,41,59,0.6)"}" stroke-width="${isSa ? 1.2 : 0.8}"/>` +
        `<text x="${padX - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="${isSa ? "#F5B041" : "#64748B"}" font-size="9" font-family="JetBrains Mono, Consolas, monospace">${Math.round(sc)}¢</text>`
      );
    }

    const matchPaths = matches
      .map((m, idx) => {
        if (!this.overlayVisibleRanks.has(m.rank)) return "";
        const color = palette[idx % palette.length];
        const d = this._buildContourPath(m.aligned_contour_cents || [], w, h, padX, padY, yMin, yMax);
        return `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.7" opacity="0.88"><title>#${m.rank} (${m.voice}) ${m.t_start.toFixed(2)}s–${m.t_end.toFixed(2)}s · MAE ${m.dtw_mae_cents.toFixed(1)}¢</title></path>`;
      })
      .join("");

    const qPath = this._buildContourPath(query.aligned_contour_cents || [], w, h, padX, padY, yMin, yMax);

    svgWrap.innerHTML =
      `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">` +
        guides.join("") +
        matchPaths +
        `<path d="${qPath}" fill="none" stroke="#F8FAFC" stroke-width="2.4"/>` +
        `<text x="${padX}" y="${h - 3}" fill="#64748B" font-size="9" font-family="JetBrains Mono, Consolas, monospace">0%</text>` +
        `<text x="${(w / 2).toFixed(1)}" y="${h - 3}" text-anchor="middle" fill="#64748B" font-size="9" font-family="JetBrains Mono, Consolas, monospace">Normalized Sangati Progress (50%)</text>` +
        `<text x="${w - padX}" y="${h - 3}" text-anchor="end" fill="#64748B" font-size="9" font-family="JetBrains Mono, Consolas, monospace">100%</text>` +
      `</svg>`;
  }

  _extractPhaseStatsFromPoints(pts, durationSec) {
    if (!pts || pts.length === 0) {
      return { excursionCents: null, peakVelCps: null, durationSec };
    }
    const cSorted = pts.map((p) => p.c).sort((a, b) => a - b);
    const vSorted = pts.map((p) => Math.abs(p.dc_dt)).sort((a, b) => a - b);
    const excursionCents = cSorted.length >= 4
      ? quantileSorted(cSorted, 0.95) - quantileSorted(cSorted, 0.05)
      : cSorted[cSorted.length - 1] - cSorted[0];
    const peakVelCps = quantileSorted(vSorted, 0.95);
    return { excursionCents, peakVelCps, durationSec };
  }

  _pinCurrentPhaseGhost() {
    const m = this.currentPhraseMetrics;
    if (!m) return;
    const filter = this.phaseView.voiceFilter;
    let voice = filter === "violin" ? "violin" : "vocal";
    let pts = (m[voice] && m[voice].phase_portrait) || [];
    if (pts.length < 2) {
      voice = voice === "vocal" ? "violin" : "vocal";
      pts = (m[voice] && m[voice].phase_portrait) || [];
    }
    if (pts.length < 2) return;

    const stats = this._extractPhaseStatsFromPoints(pts, m.duration_s);
    this._applyPinnedGhost({
      pts,
      label: `Ghost (${voice === "violin" ? "VLN" : "VCL"} ${m.start_s.toFixed(1)}–${m.end_s.toFixed(1)}s)`,
      voice,
      tStart: m.start_s,
      tEnd: m.end_s,
      excursionCents: stats.excursionCents,
      peakVelCps: stats.peakVelCps,
      durationSec: m.duration_s,
    });
  }

  _pinMotifMatchGhost(match) {
    if (!this.analysisData || !match) return;
    const vData = this.analysisData[match.voice];
    const times = this.analysisData.time_s || [];
    if (!vData || !times.length) return;

    const cents = vData.cents_smooth || vData.cents || [];
    const vel = vData.velocity_cps || [];
    const voiced = vData.voiced || [];
    const pts = [];
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      if (t < match.t_start || t > match.t_end) continue;
      if (!voiced[i]) continue;
      const c = cents[i];
      const v = vel[i];
      if (c === null || c === undefined || v === null || v === undefined) continue;
      pts.push({ t, c: c - 1200 * (match.octave_offset || 0), dc_dt: v });
    }
    if (pts.length < 2) return;

    const stats = this._extractPhaseStatsFromPoints(pts, match.duration_sec);
    this._applyPinnedGhost({
      pts,
      label: `Ghost (#${match.rank} ${match.voice === "violin" ? "VLN" : "VCL"} ${match.t_start.toFixed(1)}–${match.t_end.toFixed(1)}s)`,
      voice: match.voice,
      tStart: match.t_start,
      tEnd: match.t_end,
      excursionCents: stats.excursionCents,
      peakVelCps: stats.peakVelCps,
      durationSec: match.duration_sec,
    });
  }

  _applyPinnedGhost(ghostObj) {
    this.pinnedGhost = ghostObj;
    this.phaseView.setGhost(ghostObj);
    if (this.el.pinGhostBtn) this.el.pinGhostBtn.classList.add("pinned");
    if (this.el.clearGhostBtn) this.el.clearGhostBtn.classList.remove("hidden");
    if (this.el.phaseGhostBar) this.el.phaseGhostBar.classList.remove("hidden");
    if (this.el.ghostLegendLabel) this.el.ghostLegendLabel.textContent = ghostObj.label;
    this._updateGhostDeltaReadout();
  }

  _clearPhaseGhost() {
    this.pinnedGhost = null;
    this.phaseView.clearGhost();
    if (this.el.pinGhostBtn) this.el.pinGhostBtn.classList.remove("pinned");
    if (this.el.clearGhostBtn) this.el.clearGhostBtn.classList.add("hidden");
    if (this.el.phaseGhostBar) this.el.phaseGhostBar.classList.add("hidden");
  }

  _updateGhostDeltaReadout() {
    if (!this.pinnedGhost || !this.el.ghostDeltaReadout) return;
    const m = this.currentPhraseMetrics;
    if (!m) {
      this.el.ghostDeltaReadout.textContent = "Span Δ — · Peak Vel Δ — · Dur Δ —";
      return;
    }

    const activeVoice = this.pinnedGhost.voice === "violin" && (m.violin?.phase_portrait?.length || 0) >= 2
      ? "violin"
      : (m.vocal?.phase_portrait?.length || 0) >= 2
        ? "vocal"
        : "violin";
    const activePts = (m[activeVoice] && m[activeVoice].phase_portrait) || [];
    const activeStats = this._extractPhaseStatsFromPoints(activePts, m.duration_s);

    const fmtDelta = (cur, base, digits = 0, unit = "") => {
      if (cur === null || base === null || !Number.isFinite(cur) || !Number.isFinite(base)) return "—";
      const d = cur - base;
      return `${d >= 0 ? "+" : ""}${d.toFixed(digits)}${unit}`;
    };

    const spanD = fmtDelta(activeStats.excursionCents, this.pinnedGhost.excursionCents, 0, "¢");
    const velD = fmtDelta(activeStats.peakVelCps, this.pinnedGhost.peakVelCps, 0, " ¢/s");
    const durD = fmtDelta(activeStats.durationSec, this.pinnedGhost.durationSec, 2, "s");
    this.el.ghostDeltaReadout.textContent = `Span Δ ${spanD} · Peak Vel Δ ${velD} · Dur Δ ${durD}`;
  }

  _syncMixerUi() {
    const stems = ["mix", "vocal", "violin", "drone"];
    for (const s of stems) {
      const avail = this.audio.availableStems.has(s);
      const row = document.querySelector(`.mixer-row[data-stem="${s}"]`);
      const soloBtn = document.querySelector(`[data-stem-solo="${s}"]`);
      const muteBtn = document.querySelector(`[data-stem-mute="${s}"]`);
      const slider = document.querySelector(`[data-stem-vol="${s}"]`);
      const pct = document.querySelector(`[data-stem-pct="${s}"]`);

      if (row) row.classList.toggle("disabled", !avail);
      if (soloBtn) soloBtn.classList.toggle("active", Boolean(this.audio.soloed[s]));
      if (muteBtn) muteBtn.classList.toggle("active", Boolean(this.audio.muted[s]));
      if (slider) {
        slider.disabled = !avail;
        slider.value = this.audio.volumes[s] ?? 0;
      }
      if (pct) {
        pct.textContent = avail ? `${Math.round((this.audio.volumes[s] ?? 0) * 100)}%` : "N/A";
      }
    }
  }

  _resolveUserShrutiHz() {
    const val = this.el.userShrutiSelect ? this.el.userShrutiSelect.value : "match";
    if (val === "match") return this.effectiveTonicHz || 138.59;
    const hz = parseFloat(val);
    return Number.isFinite(hz) && hz > 40 ? hz : (this.effectiveTonicHz || 138.59);
  }

  _clearPracticeAttempt() {
    if (this._practiceAutoStopTimer) {
      clearTimeout(this._practiceAutoStopTimer);
      this._practiceAutoStopTimer = null;
    }
    if (this.mic && this.mic.isRecording) {
      this.mic.stop();
    }
    this.practiceRecordMode = null;
    this._practiceTrace = [];
    this._practiceOrbit = [];
    this.swaraView.setLiveUserTrace([]);
    this.phaseView.setLiveUserOrbit([]);
    this._setRecordingButtonsState(false);

    if (this.el.liveMicReadout) this.el.liveMicReadout.textContent = "Idle";
    if (this.el.practiceWorstBadge) this.el.practiceWorstBadge.textContent = "Record an attempt to evaluate";
    if (this.el.scDtwMae) this.el.scDtwMae.textContent = "—";
    if (this.el.scBias) this.el.scBias.textContent = "—";
    if (this.el.scSpan) this.el.scSpan.textContent = "—";
    if (this.el.scTiming) this.el.scTiming.textContent = "—";
    if (this.el.scOctave) this.el.scOctave.textContent = "—";
    if (this.el.practiceOverlaySvgWrap) {
      this.el.practiceOverlaySvgWrap.innerHTML =
        `<span class="pill-empty">Aligned Master (gold) vs. Attempt (cyan) overlay will appear here</span>`;
    }
  }

  _setRecordingButtonsState(recording) {
    if (this.el.recordShadowBtn) this.el.recordShadowBtn.classList.toggle("hidden", recording);
    if (this.el.callRespRecordBtn) this.el.callRespRecordBtn.classList.toggle("hidden", recording);
    if (this.el.stopRecordBtn) this.el.stopRecordBtn.classList.toggle("hidden", !recording);
  }

  async _startPracticeRecording(mode) {
    if (!this.activeClipId) return;
    const win = this._getActiveSearchWindow();
    if (!win || (win.end - win.start) < 0.35) {
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent = "Select or drag a loop >= 0.35 s first.";
      }
      return;
    }

    this._clearPracticeAttempt();
    this.practiceRecordMode = mode;
    this._practiceRefWindow = { start: win.start, end: win.end };

    // Ensure A-B loop is set & pin master window as Phase Portrait ghost automatically
    this.setActiveLoop(win.start, win.end, true);
    this._pinCurrentPhaseGhost();
    this._setRecordingButtonsState(true);

    const userTonicHz = this._resolveUserShrutiHz();
    const loopDur = Math.max(0.5, win.end - win.start);

    const beginMicCapture = async () => {
      this._practiceTrace = [];
      this._practiceOrbit = [];
      this.mic.onFrame = ({ elapsedSec, f0Hz, cents, velCps }) => {
        if (this.el.liveMicReadout) {
          this.el.liveMicReadout.textContent =
            f0Hz !== null ? `${f0Hz.toFixed(1)} Hz · ${centsToSwaraLabel(cents)}` : "Unvoiced / quiet";
        }
        const plotT =
          mode === "shadow"
            ? (this.audio.currentTime || win.start)
            : Math.min(win.end, win.start + (elapsedSec / (loopDur * 1.25)) * loopDur);

        this._practiceTrace.push({ t: plotT, c: cents });
        this.swaraView.setLiveUserTrace(this._practiceTrace);

        if (cents !== null) {
          this._practiceOrbit.push({ t: elapsedSec, c: cents, dc_dt: velCps || 0 });
          this.phaseView.setLiveUserOrbit(this._practiceOrbit);
        }
      };

      try {
        await this.mic.start(userTonicHz);
        if (this.el.practiceMicStatus) {
          this.el.practiceMicStatus.textContent =
            mode === "shadow"
              ? `Recording Shadow over [${win.start.toFixed(2)}s–${win.end.toFixed(2)}s]…`
              : `Your turn! Recording Call & Response (${(loopDur * 1.25).toFixed(1)}s)…`;
        }
        if (mode === "callresp") {
          this._practiceAutoStopTimer = window.setTimeout(() => {
            this._stopAndScorePractice();
          }, Math.round(loopDur * 1.25 * 1000));
        }
      } catch (err) {
        this._setRecordingButtonsState(false);
        this.audio.pause();
        if (this.el.practiceMicStatus) {
          this.el.practiceMicStatus.textContent = `Mic error: ${err.message || err}`;
        }
      }
    };

    if (mode === "shadow") {
      this.audio.setLoopEnabled(true);
      await this.audio.play();
      await beginMicCapture();
    } else {
      // Call & Response: play A-B once, then automatically record for 1.25x loop duration
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent = `Listen to master phrase [${win.start.toFixed(2)}s–${win.end.toFixed(2)}s]…`;
      }
      await this.audio.play(() => {
        beginMicCapture();
      });
    }
  }

  async _stopAndScorePractice() {
    if (this._practiceAutoStopTimer) {
      clearTimeout(this._practiceAutoStopTimer);
      this._practiceAutoStopTimer = null;
    }
    this.audio.pause();
    const capture = this.mic.isRecording ? this.mic.stop() : { userCents: [], hopMs: 20.0 };
    this._setRecordingButtonsState(false);

    if (!this.activeClipId || !this._practiceRefWindow) return;
    if (!capture.userCents || capture.userCents.length === 0) {
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent = "Recording stopped before mic capture began.";
      }
      return;
    }

    const refVoice = this.el.practiceRefVoiceSelect ? this.el.practiceRefVoiceSelect.value : "vocal";
    if (this.el.practiceMicStatus) {
      this.el.practiceMicStatus.textContent = "Scoring attempt via Banded DTW…";
    }

    try {
      const res = await fetch(`/api/clips/${encodeURIComponent(this.activeClipId)}/practice_eval`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice: refVoice,
          t_start: this._practiceRefWindow.start,
          t_end: this._practiceRefWindow.end,
          user_cents: capture.userCents,
          user_hop_ms: capture.hopMs || 20.0,
          octave_invariant: true,
          tonic_hz: this.effectiveTonicHz,
          auto_reattribute: this.autoReattribute,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      this._renderPracticeScorecard(data);
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent =
          `Scored (${data.voiced_coverage_pct.toFixed(0)}% voiced coverage · ${data.user_active_dur_sec.toFixed(2)}s active)`;
      }
    } catch (err) {
      if (this.el.practiceMicStatus) {
        this.el.practiceMicStatus.textContent = `Evaluation error: ${err.message || err}`;
      }
    }
  }

  _renderPracticeScorecard(ev) {
    if (!ev) return;
    if (this.el.scDtwMae) {
      this.el.scDtwMae.textContent = ev.dtw_mae_cents !== null ? `${ev.dtw_mae_cents.toFixed(1)}¢` : "—";
    }
    if (this.el.scBias) {
      if (ev.median_bias_cents !== null && ev.median_bias_cents !== undefined) {
        const tag = ev.median_bias_cents > 5 ? "Sharp" : ev.median_bias_cents < -5 ? "Flat" : "Center";
        const sign = ev.median_bias_cents >= 0 ? "+" : "";
        this.el.scBias.textContent = `${sign}${ev.median_bias_cents.toFixed(1)}¢ (${tag})`;
      } else {
        this.el.scBias.textContent = "—";
      }
    }
    if (this.el.scSpan) {
      if (ev.user_span_cents !== null && ev.ref_span_cents !== null) {
        this.el.scSpan.textContent = `${Math.round(ev.user_span_cents)} / ${Math.round(ev.ref_span_cents)}¢`;
      } else {
        this.el.scSpan.textContent = "—";
      }
    }
    if (this.el.scTiming) {
      this.el.scTiming.textContent = ev.duration_ratio !== null ? `${ev.duration_ratio.toFixed(2)}×` : "—";
    }
    if (this.el.scOctave) {
      const oct = ev.octave_offset || 0;
      this.el.scOctave.textContent = oct === 0 ? "0 oct" : `${oct > 0 ? "+" : ""}${oct} oct`;
    }
    if (this.el.practiceWorstBadge) {
      this.el.practiceWorstBadge.textContent = ev.worst_window_pct
        ? `Drift hotspot: ${ev.worst_window_pct[0]}%–${ev.worst_window_pct[1]}%`
        : "Aligned Master (gold) vs. Attempt (cyan)";
    }

    const wrap = this.el.practiceOverlaySvgWrap;
    if (!wrap) return;
    const refArr = ev.aligned_ref_cents || [];
    const usrArr = ev.aligned_user_cents || [];
    const allVals = [...refArr, ...usrArr].filter((v) => v !== null && v !== undefined && Number.isFinite(v));
    if (allVals.length < 2) {
      wrap.innerHTML = `<span class="pill-empty">Insufficient aligned frames for overlay</span>`;
      return;
    }

    let yMin = Math.min(...allVals) - 35;
    let yMax = Math.max(...allVals) + 35;
    if (yMax - yMin < 120) {
      const mid = 0.5 * (yMin + yMax);
      yMin = mid - 60;
      yMax = mid + 60;
    }

    const w = 360;
    const h = 76;
    const padX = 8;
    const padY = 6;
    const refPath = this._buildContourPath(refArr, w, h, padX, padY, yMin, yMax);
    const usrPath = this._buildContourPath(usrArr, w, h, padX, padY, yMin, yMax);

    let worstRect = "";
    if (ev.worst_window_pct && ev.worst_window_pct.length === 2) {
      const x0 = padX + (ev.worst_window_pct[0] / 100) * (w - 2 * padX);
      const x1 = padX + (ev.worst_window_pct[1] / 100) * (w - 2 * padX);
      worstRect = `<rect x="${x0.toFixed(1)}" y="${padY}" width="${Math.max(2, x1 - x0).toFixed(1)}" height="${h - 2 * padY}" fill="rgba(251, 113, 133, 0.22)" stroke="rgba(251, 113, 133, 0.55)" stroke-width="0.8"/>`;
    }

    wrap.innerHTML =
      `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">` +
        worstRect +
        `<path d="${refPath}" fill="none" stroke="#F5B041" stroke-width="1.6" stroke-dasharray="4 2"/>` +
        `<path d="${usrPath}" fill="none" stroke="#22D3EE" stroke-width="2.0"/>` +
      `</svg>`;
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.swaraScopeApp = new SwaraScopeWorkbench();
});

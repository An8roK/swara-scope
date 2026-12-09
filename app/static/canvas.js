/**
 * SwaraScope 60 FPS Dual-Ribbon Swara-Canvas & Locked Y-Axis Intonation Fingerprint (KDE)
 */

const SWARA_12TET = [
  { cents: 0, label: "S", anchor: true, isSa: true },
  { cents: 100, label: "R₁" },
  { cents: 200, label: "R₂" },
  { cents: 300, label: "G₂" },
  { cents: 400, label: "G₃" },
  { cents: 500, label: "M₁" },
  { cents: 600, label: "M₂" },
  { cents: 700, label: "P", anchor: true },
  { cents: 800, label: "D₁" },
  { cents: 900, label: "D₂" },
  { cents: 1000, label: "N₂" },
  { cents: 1100, label: "N₃" },
];

// Standard 22-Shruti Just Intonation offsets within an octave (cents)
const SHRUTI_22_JI = [
  { cents: 0, label: "S", swara12: 0, anchor: true, isSa: true },
  { cents: 90.2, label: "R₁⁻", swara12: 100 },
  { cents: 111.7, label: "R₁⁺", swara12: 100 },
  { cents: 182.4, label: "R₂⁻", swara12: 200 },
  { cents: 203.9, label: "R₂⁺", swara12: 200 },
  { cents: 294.1, label: "G₂⁻", swara12: 300 },
  { cents: 315.6, label: "G₂⁺", swara12: 300 },
  { cents: 386.3, label: "G₃⁻", swara12: 400 },
  { cents: 407.8, label: "G₃⁺", swara12: 400 },
  { cents: 498.0, label: "M₁⁻", swara12: 500 },
  { cents: 519.6, label: "M₁⁺", swara12: 500 },
  { cents: 590.2, label: "M₂⁻", swara12: 600 },
  { cents: 611.7, label: "M₂⁺", swara12: 600 },
  { cents: 702.0, label: "P", swara12: 700, anchor: true },
  { cents: 792.2, label: "D₁⁻", swara12: 800 },
  { cents: 813.7, label: "D₁⁺", swara12: 800 },
  { cents: 884.4, label: "D₂⁻", swara12: 900 },
  { cents: 905.9, label: "D₂⁺", swara12: 900 },
  { cents: 996.1, label: "N₂⁻", swara12: 1000 },
  { cents: 1017.6, label: "N₂⁺", swara12: 1000 },
  { cents: 1088.3, label: "N₃⁻", swara12: 1100 },
  { cents: 1109.8, label: "N₃⁺", swara12: 1100 },
];

const RAGA_PRESETS = {
  none: null,
  chromatic: null,
  shanmukhapriya: new Set([0, 200, 300, 600, 700, 800, 1000]),
  thodi: new Set([0, 100, 300, 500, 700, 800, 1000]),
  hanumatodi: new Set([0, 100, 300, 500, 700, 800, 1000]),
  sankarabharanam: new Set([0, 200, 400, 500, 700, 900, 1100]),
  dheerasankarabharanam: new Set([0, 200, 400, 500, 700, 900, 1100]),
  bhairavi: new Set([0, 200, 300, 500, 700, 800, 900, 1000]),
  kalyani: new Set([0, 200, 400, 600, 700, 900, 1100]),
  mechakalyani: new Set([0, 200, 400, 600, 700, 900, 1100]),
  mayamalavagowla: new Set([0, 100, 400, 500, 700, 800, 1100]),
  nalinakanthi: new Set([0, 200, 400, 500, 700, 1100]),
};

function registerRagaCatalogPresets(catalog) {
  if (!catalog || !Array.isArray(catalog.ragas)) return;
  for (const r of catalog.ragas) {
    if (!r || !r.slug) continue;
    const presetSet =
      r.slug === "chromatic" || r.category === "chromatic"
        ? null
        : new Set(Object.values(r.rails || {}).map((v) => Math.round(Number(v)) % 1200));
    RAGA_PRESETS[r.slug] = presetSet;
    if (Array.isArray(r.aliases)) {
      for (const alias of r.aliases) {
        if (alias) RAGA_PRESETS[alias] = presetSet;
      }
    }
  }
}

const TARA_LETTER_MAP = { S: "Ṡ", R: "Ṙ", G: "Ġ", M: "Ṁ", P: "Ṗ", D: "Ḋ", N: "Ṅ" };
const MANDRA_LETTER_MAP = { S: "Ṣ", R: "Ṛ", G: "G̣", M: "Ṃ", P: "P̣", D: "Ḍ", N: "Ṇ" };

// Max discontinuous jump & temporal gap before lifting the stroke
const MAX_RIBBON_JUMP_CENTS = 220;
const MAX_RIBBON_GAP_S = 0.022;

function formatOctaveSwara(baseLabel, octaveIdx) {
  const head = baseLabel[0];
  const rest = baseLabel.slice(1);
  if (octaveIdx >= 2) return `${head}\u0308${rest}`;
  if (octaveIdx === 1) return `${TARA_LETTER_MAP[head] || `${head}\u0307`}${rest}`;
  if (octaveIdx === -1) return `${MANDRA_LETTER_MAP[head] || `${head}\u0323`}${rest}`;
  if (octaveIdx <= -2) return `${head}\u0324${rest}`;
  return baseLabel;
}

function centsToSwaraLabel(cents) {
  if (cents === null || cents === undefined || !Number.isFinite(cents)) return "--";
  const nearestSemi = Math.round(cents / 100);
  const offset = Math.round(cents - nearestSemi * 100);
  const oct = Math.floor(nearestSemi / 12);
  const pc = ((nearestSemi % 12) + 12) % 12;
  const swara = formatOctaveSwara(SWARA_12TET[pc].label, oct);
  const sign = offset >= 0 ? "+" : "";
  return `${swara} (${sign}${offset}¢)`;
}

function velocityGlowColor(absVelocityCps, alpha) {
  // Cool deep sapphire/cyan on steady nyasa -> emerald -> warm gold -> incandescent rose/white on fast kampita/jaru
  const t = Math.max(0, Math.min(1, absVelocityCps / 2600));
  let r, g, b;
  if (t < 0.35) {
    const u = t / 0.35;
    r = Math.round(45 + 15 * u);
    g = Math.round(140 + 80 * u);
    b = Math.round(248 - 40 * u);
  } else if (t < 0.72) {
    const u = (t - 0.35) / 0.37;
    r = Math.round(60 + 190 * u);
    g = Math.round(220 - 35 * u);
    b = Math.round(208 - 140 * u);
  } else {
    const u = (t - 0.72) / 0.28;
    r = Math.round(250 + 5 * u);
    g = Math.round(185 - 75 * u);
    b = Math.round(68 + 75 * u);
  }
  return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
}

// Shared vertical geometry keeps Swara-Canvas and KDE Fingerprint pixel-locked
const SHARED_PAD_TOP = 26;
const SHARED_PAD_BOTTOM = 28;

// 4-Color Gamaka Macro Palette (v0.2.0)
const GAMAKA_MACRO_COLORS = {
  0: { hex: "#334155", rgb: "51, 65, 85", label: "Unvoiced" },
  1: { hex: "#34D399", rgb: "52, 211, 153", label: "Nyasa" },
  2: { hex: "#F5B041", rgb: "245, 176, 65", label: "Oscillation" },
  3: { hex: "#F472B6", rgb: "244, 114, 182", label: "Glide/Accent" },
  4: { hex: "#A78BFA", rgb: "167, 139, 250", label: "Strike" },
  5: { hex: "#94A3B8", rgb: "148, 163, 184", label: "Transition" },
};

function formatTreatiseLabel(ev, lens = "unified") {
  if (!ev) return { text: "", isDimmed: false };
  const labels = ev.treatise_labels || {};
  const unified = labels.unified || ev.primitive_id || "";
  if (lens === "unified") {
    return { text: unified, isDimmed: false };
  }
  const projected = labels[lens];
  if (projected) {
    return { text: projected, isDimmed: false };
  }
  return { text: `— (${unified})`, isDimmed: true };
}

class SwaraCanvasView {
  constructor(canvasEl, hoverHudEl) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.hoverHud = hoverHudEl;

    this.padLeft = 58;
    this.padRight = 14;
    this.padTop = SHARED_PAD_TOP;
    this.padBottom = SHARED_PAD_BOTTOM;

    this.data = null;
    this.duration = 0;

    // Viewport bounds
    this.tMin = 0;
    this.tMax = 47;
    this.yMin = -200;
    this.yMax = 1500;
    this.defaultYMin = -200;
    this.defaultYMax = 1500;

    // Visual options
    this.railMode = "12tet"; // "12tet" | "22shruti"
    this.ragaKey = "shanmukhapriya";
    this.leadLabel = "Vocal";
    this.accompLabel = "Violin";
    this.showVocal = true;
    this.showViolin = true;
    this.ribbonMode = "voice"; // "voice" | "velocity" | "gamaka"
    this.treatiseLens = "unified"; // "unified" | "ratnakara" | "dasavidha" | "ssp"

    // Playback & Loop state
    this.playheadS = 0;
    this.loopStart = null;
    this.loopEnd = null;
    this.loopEnabled = true;
    this.hoverPos = null;
    this.motifMatches = [];
    this.activeMotifRank = null;
    this.liveUserTrace = []; // [{ t, c }] live mic shadow contour in cents

    // Interaction state
    this._dragMode = null; // "create" | "resize-left" | "resize-right" | "pan"
    this._dragAnchorT = 0;
    this._dragStartX = 0;
    this._dragStartY = 0;
    this._dragOrigTMin = 0;
    this._dragOrigTMax = 0;
    this._dragOrigYMin = 0;
    this._dragOrigYMax = 0;
    this._didDragMove = false;

    // Callbacks
    this.onSeek = null;
    this.onLoopChange = null;
    this.onLoopCommit = null;
    this.onViewportChange = null;

    this._bindEvents();
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cssWidth = Math.max(100, rect.width);
    this.cssHeight = Math.max(120, rect.height);
    this.canvas.width = Math.round(this.cssWidth * dpr);
    this.canvas.height = Math.round(this.cssHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  _computeDynamicYBounds(analysisData) {
    if (!analysisData) return { yMin: -250, yMax: 2650 };
    const collectClean = (track) => {
      if (!track || !Array.isArray(track.cents) || !Array.isArray(track.voiced)) return [];
      const vals = [];
      for (let i = 0; i < track.cents.length; i++) {
        const c = track.cents[i];
        if (track.voiced[i] && c !== null && c !== undefined && Number.isFinite(c)) {
          vals.push(c);
        }
      }
      if (vals.length < 5) return vals;
      // Ignore isolated 1-2 frame octave spikes > 600c away from both immediate neighbors
      const filtered = [];
      for (let i = 0; i < vals.length; i++) {
        if (
          i > 0 &&
          i < vals.length - 1 &&
          Math.abs(vals[i] - vals[i - 1]) > 600 &&
          Math.abs(vals[i] - vals[i + 1]) > 600
        ) {
          continue;
        }
        filtered.push(vals[i]);
      }
      return filtered.length >= 3 ? filtered : vals;
    };

    const combined = [...collectClean(analysisData.vocal), ...collectClean(analysisData.violin)];
    if (combined.length < 5) {
      const vd = analysisData.view_defaults || {};
      return {
        yMin: Number.isFinite(vd.y_min_cents) ? vd.y_min_cents : -250,
        yMax: Number.isFinite(vd.y_max_cents) ? vd.y_max_cents : 2650,
      };
    }
    combined.sort((a, b) => a - b);
    const pct = (q) => {
      const pos = Math.max(0, Math.min(combined.length - 1, q * (combined.length - 1)));
      const lo = Math.floor(pos);
      const hi = Math.ceil(pos);
      return combined[lo] * (1 - (pos - lo)) + combined[hi] * (pos - lo);
    };
    const dataMin = pct(0.005);
    const dataMax = pct(0.995);
    const yMin = Math.max(-1400, Math.min(-250, Math.floor((dataMin - 200) / 100) * 100));
    const yMax = Math.min(3800, Math.max(2650, Math.ceil((dataMax + 250) / 100) * 100));
    return { yMin, yMax };
  }

  setTrackLabels(leadLabel, accompLabel) {
    this.leadLabel = leadLabel || "Vocal";
    this.accompLabel = accompLabel || "Violin";
  }

  setData(analysisData, preserveViewport = false) {
    this.data = analysisData;
    this.duration = analysisData ? analysisData.duration_s : 0;
    if (analysisData && analysisData.track_roles) {
      this.leadLabel = analysisData.track_roles.lead_label || "Vocal";
      this.accompLabel = analysisData.track_roles.accompaniment_label || "Violin";
    }
    if (analysisData) {
      const dyn = this._computeDynamicYBounds(analysisData);
      this.defaultYMin = dyn.yMin;
      this.defaultYMax = dyn.yMax;
      if (!preserveViewport) {
        this.tMin = 0;
        this.tMax = Math.max(1, this.duration);
        this.yMin = this.defaultYMin;
        this.yMax = this.defaultYMax;
      }
    }
    if (this.onViewportChange) this.onViewportChange();
    this.render();
  }

  resetZoom() {
    if (!this.data) return;
    this.tMin = 0;
    this.tMax = Math.max(1, this.duration);
    this.yMin = this.defaultYMin;
    this.yMax = this.defaultYMax;
    if (this.onViewportChange) this.onViewportChange();
    this.render();
  }

  focusTimeWindow(startS, endS) {
    if (!this.data || this.duration <= 0) return;
    const mid = 0.5 * (startS + endS);
    const desiredSpan = Math.min(this.duration, Math.max(3.6, (endS - startS) * 3.2));
    let nextMin = mid - 0.5 * desiredSpan;
    let nextMax = mid + 0.5 * desiredSpan;
    if (nextMin < 0) {
      nextMin = 0;
      nextMax = Math.min(this.duration, desiredSpan);
    }
    if (nextMax > this.duration) {
      nextMax = this.duration;
      nextMin = Math.max(0, this.duration - desiredSpan);
    }
    this.tMin = nextMin;
    this.tMax = nextMax;
    if (this.onViewportChange) this.onViewportChange();
    this.render();
  }

  setLoop(startS, endS) {
    this.loopStart = startS;
    this.loopEnd = endS;
    this.render();
  }

  setLoopEnabled(enabled) {
    this.loopEnabled = Boolean(enabled);
    this.render();
  }

  setLiveUserTrace(points) {
    this.liveUserTrace = Array.isArray(points) ? points : [];
    this.render();
  }

  setMotifMatches(matches, activeRank = null) {
    this.motifMatches = Array.isArray(matches) ? matches : [];
    this.activeMotifRank = activeRank;
    this.render();
  }

  setPlayhead(timeS) {
    this.playheadS = timeS;
    this.render();
  }

  plotWidth() {
    return Math.max(10, this.cssWidth - this.padLeft - this.padRight);
  }

  plotHeight() {
    return Math.max(10, this.cssHeight - this.padTop - this.padBottom);
  }

  timeToX(t) {
    return this.padLeft + ((t - this.tMin) / Math.max(1e-6, this.tMax - this.tMin)) * this.plotWidth();
  }

  xToTime(x) {
    const frac = (x - this.padLeft) / this.plotWidth();
    return this.tMin + frac * (this.tMax - this.tMin);
  }

  centsToY(c) {
    const frac = (c - this.yMin) / Math.max(1e-6, this.yMax - this.yMin);
    return this.padTop + (1 - frac) * this.plotHeight();
  }

  yToCents(y) {
    const frac = 1 - (y - this.padTop) / this.plotHeight();
    return this.yMin + frac * (this.yMax - this.yMin);
  }

  _buildVisibleRails() {
    const rails = [];
    const ragaSet = RAGA_PRESETS[this.ragaKey] || null;
    const baseSet = this.railMode === "22shruti" ? SHRUTI_22_JI : SWARA_12TET;

    const minOct = Math.floor(this.yMin / 1200) - 1;
    const maxOct = Math.ceil(this.yMax / 1200) + 1;

    for (let oct = minOct; oct <= maxOct; oct++) {
      for (const item of baseSet) {
        const c = oct * 1200 + item.cents;
        if (c < this.yMin - 5 || c > this.yMax + 5) continue;
        const swara12 = item.swara12 !== undefined ? item.swara12 : item.cents;
        const inRaga = ragaSet ? ragaSet.has(swara12) : true;
        rails.push({
          cents: c,
          label: formatOctaveSwara(item.label, oct),
          anchor: Boolean(item.anchor),
          isSa: Boolean(item.isSa),
          octave: oct,
          inRaga,
          ragaActive: Boolean(ragaSet),
        });
      }
    }
    return rails;
  }

  _drawOctaveBands(ctx, left, width, showRegisterTags = true) {
    const bands = [
      { lo: -2400, hi: -1200, fill: "rgba(15, 23, 42, 0.56)", tag: "ANU-MANDRA" },
      { lo: -1200, hi: 0, fill: "rgba(15, 23, 42, 0.44)", tag: "MANDRA" },
      { lo: 0, hi: 1200, fill: "rgba(13, 17, 25, 0.0)", tag: "MADHYA" },
      { lo: 1200, hi: 2400, fill: "rgba(30, 41, 59, 0.24)", tag: "TARA" },
      { lo: 2400, hi: 3600, fill: "rgba(45, 55, 78, 0.30)", tag: "ATI-TARA" },
      { lo: 3600, hi: 4800, fill: "rgba(30, 41, 59, 0.18)", tag: "ATI-TARA+" },
    ];
    const plotTop = this.padTop;
    const plotBottom = this.padTop + this.plotHeight();

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, plotTop, width, this.plotHeight());
    ctx.clip();

    for (const band of bands) {
      const yTop = Math.max(plotTop, this.centsToY(band.hi));
      const yBot = Math.min(plotBottom, this.centsToY(band.lo));
      if (yBot <= yTop) continue;
      if (band.fill !== "rgba(13, 17, 25, 0.0)") {
        ctx.fillStyle = band.fill;
        ctx.fillRect(left, yTop, width, yBot - yTop);
      }
      if (showRegisterTags && (yBot - yTop) > 28) {
        ctx.fillStyle = "rgba(148, 163, 184, 0.16)";
        ctx.font = '600 9.5px "JetBrains Mono", Consolas, monospace';
        ctx.textAlign = "right";
        ctx.textBaseline = "top";
        ctx.fillText(band.tag, left + width - 8, yTop + 6);
      }
    }
    ctx.restore();
  }

  render() {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.clearRect(0, 0, w, h);

    // Obsidian studio backdrop
    ctx.fillStyle = "#0B0E14";
    ctx.fillRect(0, 0, w, h);

    // Plot area subtle vignette + alternating octave register shading
    ctx.fillStyle = "#0D1119";
    ctx.fillRect(this.padLeft, this.padTop, this.plotWidth(), this.plotHeight());
    this._drawOctaveBands(ctx, this.padLeft, this.plotWidth(), true);

    this._drawTimeGrid(ctx);
    this._drawSwaraRails(ctx);

    if (this.data) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(this.padLeft, this.padTop, this.plotWidth(), this.plotHeight());
      ctx.clip();

      this._drawMotifBrackets(ctx);
      this._drawLoopHighlight(ctx);

      if (this.showViolin) {
        this._drawVoiceRibbon(ctx, this.data.violin, "violin");
      }
      if (this.showVocal) {
        this._drawVoiceRibbon(ctx, this.data.vocal, "vocal");
      }
      if (this.liveUserTrace.length >= 2) {
        this._drawLiveUserTrace(ctx);
      }

      this._drawPlayhead(ctx);
      ctx.restore();
    }

    // Crisp plot border
    ctx.strokeStyle = "#1E293B";
    ctx.lineWidth = 1;
    ctx.strokeRect(this.padLeft + 0.5, this.padTop + 0.5, this.plotWidth() - 1, this.plotHeight() - 1);
  }

  _drawTimeGrid(ctx) {
    const span = this.tMax - this.tMin;
    const rawStep = span / 10;
    const niceSteps = [0.2, 0.5, 1, 2, 5, 10, 15, 30];
    let step = niceSteps[niceSteps.length - 1];
    for (const s of niceSteps) {
      if (s >= rawStep) {
        step = s;
        break;
      }
    }

    const first = Math.ceil(this.tMin / step) * step;
    ctx.font = '10.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    for (let t = first; t <= this.tMax + 1e-6; t += step) {
      const x = Math.round(this.timeToX(t)) + 0.5;
      ctx.strokeStyle = "rgba(30, 41, 59, 0.52)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, this.padTop);
      ctx.lineTo(x, this.padTop + this.plotHeight());
      ctx.stroke();

      ctx.fillStyle = "#64748B";
      const label = step < 1 ? `${t.toFixed(1)}s` : `${t.toFixed(0)}s`;
      ctx.fillText(label, x, this.padTop + this.plotHeight() + 7);
    }
  }

  _drawSwaraRails(ctx) {
    const rails = this._buildVisibleRails();
    const dense = this.railMode === "22shruti" && (this.yMax - this.yMin) > 1300;
    const minLabelGapPx = 13;
    const labelCandidates = [];

    // Pass 1: Render all horizontal reference rail lines and collect prioritized Y-axis labels
    for (const r of rails) {
      const y = Math.round(this.centsToY(r.cents)) + 0.5;
      if (y < this.padTop || y > this.padTop + this.plotHeight()) continue;

      if (r.isSa) {
        // Bold tonic octave divider at every S (-1200c, 0c, 1200c, 2400c)
        ctx.strokeStyle = "rgba(245, 176, 65, 0.52)";
        ctx.lineWidth = 1.75;
      } else if (r.ragaActive) {
        if (r.inRaga) {
          ctx.strokeStyle = r.anchor
            ? "rgba(245, 176, 65, 0.36)"
            : "rgba(56, 189, 248, 0.28)";
          ctx.lineWidth = r.anchor ? 1.3 : 1.0;
        } else {
          ctx.strokeStyle = "rgba(30, 41, 59, 0.22)";
          ctx.lineWidth = 0.7;
        }
      } else {
        ctx.strokeStyle = r.anchor
          ? "rgba(148, 163, 184, 0.34)"
          : "rgba(51, 65, 85, 0.34)";
        ctx.lineWidth = r.anchor ? 1.2 : 0.8;
      }

      ctx.beginPath();
      ctx.moveTo(this.padLeft, y);
      ctx.lineTo(this.padLeft + this.plotWidth(), y);
      ctx.stroke();

      // Skip crowded secondary 22-shruti labels when zoomed far out
      if (!dense || r.anchor || (r.ragaActive && r.inRaga)) {
        const mod1200 = ((r.cents % 1200) + 1200) % 1200;
        const isPa = Math.abs(mod1200 - 700) < 15;
        let priority = 4;
        if (r.isSa) priority = 1;
        else if (isPa) priority = 2;
        else if (r.ragaActive && r.inRaga) priority = 3;
        labelCandidates.push({ r, y, priority });
      }
    }

    // Pass 2: Draw prioritized Y-axis tick labels with >= 13 px vertical de-crowding
    // Priority: 1) Tonic S across octaves, 2) P across octaves, 3) active raga swaras, 4) remaining chromatic
    labelCandidates.sort((a, b) => a.priority - b.priority || a.r.cents - b.r.cents);
    const drawnY = [];
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (const item of labelCandidates) {
      const { r, y } = item;
      let overlaps = false;
      for (let i = 0; i < drawnY.length; i++) {
        if (Math.abs(y - drawnY[i]) < minLabelGapPx) {
          overlaps = true;
          break;
        }
      }
      if (overlaps) continue;
      drawnY.push(y);

      if (r.isSa) {
        ctx.fillStyle = "#F5B041";
        ctx.font = '700 11px "JetBrains Mono", Consolas, monospace';
      } else {
        ctx.font = '10.5px "JetBrains Mono", Consolas, monospace';
        if (r.ragaActive && !r.inRaga) {
          ctx.fillStyle = "rgba(100, 116, 139, 0.40)";
        } else if (r.anchor) {
          ctx.fillStyle = "#FCD34D";
        } else if (r.ragaActive && r.inRaga) {
          ctx.fillStyle = "#BAE6FD";
        } else {
          ctx.fillStyle = "#94A3B8";
        }
      }
      ctx.fillText(r.label, this.padLeft - 7, y);
    }

    // Subtle Y-axis title at top-left
    ctx.fillStyle = "#64748B";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = '10px "Inter", sans-serif';
    ctx.fillText("SWARA / CENTS", 8, 7);
  }

  _drawMotifBrackets(ctx) {
    if (!this.motifMatches || this.motifMatches.length === 0) return;

    const plotTop = this.padTop;
    const plotH = this.plotHeight();
    ctx.font = '700 9.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";

    for (const m of this.motifMatches) {
      if (m.t_end < this.tMin || m.t_start > this.tMax) continue;
      const x1 = this.timeToX(m.t_start);
      const x2 = this.timeToX(m.t_end);
      const left = Math.min(x1, x2);
      const width = Math.max(2, Math.abs(x2 - x1));
      const isSelected = this.activeMotifRank === m.rank;
      const isViolin = m.voice === "violin";
      const rgb = isViolin ? "45, 212, 191" : "245, 176, 65";

      // Subtle vertical shaded bracket region
      ctx.fillStyle = `rgba(${rgb}, ${isSelected ? "0.14" : "0.06"})`;
      ctx.fillRect(left, plotTop, width, plotH);

      // Top horizontal bracket & end ticks
      const brY = plotTop + 2.5;
      ctx.strokeStyle = `rgba(${rgb}, ${isSelected ? "0.95" : "0.62"})`;
      ctx.lineWidth = isSelected ? 2 : 1.3;
      ctx.beginPath();
      ctx.moveTo(left + 0.5, brY + 7);
      ctx.lineTo(left + 0.5, brY);
      ctx.lineTo(left + width - 0.5, brY);
      ctx.lineTo(left + width - 0.5, brY + 7);
      ctx.stroke();

      // Compact rank pill (#1, #2, ...)
      const badgeTxt = `#${m.rank}`;
      const badgeW = ctx.measureText(badgeTxt).width + 8;
      const badgeX = Math.max(this.padLeft + 2, left + 2);
      const badgeY = plotTop + 6;
      ctx.fillStyle = isSelected ? `rgba(${rgb}, 0.92)` : `rgba(11, 14, 20, 0.88)`;
      ctx.fillRect(badgeX, badgeY, badgeW, 13);
      ctx.strokeStyle = `rgba(${rgb}, 0.78)`;
      ctx.lineWidth = 1;
      ctx.strokeRect(badgeX + 0.5, badgeY + 0.5, badgeW - 1, 12);
      ctx.fillStyle = isSelected ? "#0B0E14" : `rgb(${rgb})`;
      ctx.fillText(badgeTxt, badgeX + 4, badgeY + 7);
    }
  }

  _drawLoopHighlight(ctx) {
    if (this.loopStart === null || this.loopEnd === null || this.loopEnd <= this.loopStart) {
      return;
    }
    const x1 = this.timeToX(this.loopStart);
    const x2 = this.timeToX(this.loopEnd);
    const left = Math.min(x1, x2);
    const width = Math.abs(x2 - x1);
    const active = this.loopEnabled;

    ctx.fillStyle = active ? "rgba(245, 176, 65, 0.10)" : "rgba(148, 163, 184, 0.05)";
    ctx.fillRect(left, this.padTop, width, this.plotHeight());

    // Luminous A-B loop boundary rails
    ctx.save();
    if (!active) ctx.setLineDash([4, 3]);
    ctx.strokeStyle = active ? "rgba(245, 176, 65, 0.82)" : "rgba(148, 163, 184, 0.50)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(left + 0.5, this.padTop);
    ctx.lineTo(left + 0.5, this.padTop + this.plotHeight());
    ctx.moveTo(left + width - 0.5, this.padTop);
    ctx.lineTo(left + width - 0.5, this.padTop + this.plotHeight());
    ctx.stroke();
    ctx.restore();

    // Crisp A and B boundary flag tags
    const tagBg = active ? "#F5B041" : "#475569";
    const tagFg = active ? "#090C12" : "#E2E8F0";
    ctx.font = '700 9.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.fillStyle = tagBg;
    ctx.fillRect(left - 6, this.padTop, 13, 14);
    ctx.fillRect(left + width - 7, this.padTop, 13, 14);
    ctx.fillStyle = tagFg;
    ctx.fillText("A", left + 0.5, this.padTop + 7.5);
    ctx.fillText("B", left + width - 0.5, this.padTop + 7.5);
  }

  _drawLiveUserTrace(ctx) {
    const pts = this.liveUserTrace;
    if (!pts || pts.length < 2) return;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Soft electric cyan glow under live user contour
    for (let pass = 0; pass < 2; pass++) {
      ctx.strokeStyle = pass === 0 ? "rgba(34, 211, 238, 0.28)" : "#22D3EE";
      ctx.lineWidth = pass === 0 ? 5.2 : 2.1;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (p.c === null || p.c === undefined || !Number.isFinite(p.c)) {
          penDown = false;
          continue;
        }
        if (penDown && i > 0) {
          const prev = pts[i - 1];
          if (Math.abs(p.c - prev.c) > 260 || (p.t - prev.t) > 0.08) {
            penDown = false;
          }
        }
        const x = this.timeToX(p.t);
        const y = this.centsToY(p.c);
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawVoiceRibbon(ctx, voice, voiceName) {
    const times = this.data.time_s;
    const cents = voice.cents_smooth || voice.cents;
    const voiced = voice.voiced;
    const vel = voice.velocity_cps;
    const rms = voice.rms;
    const conf = voice.confidence;

    const n = times.length;
    if (n < 2) return;

    const isVocal = voiceName === "vocal";
    const baseRgb = isVocal ? "245, 176, 65" : "56, 189, 248";
    const macroStates = isVocal ? this.data.vocal_states : this.data.violin_states;
    const mode = this.ribbonMode;

    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Draw contiguous voiced micro-segments with loudness/confidence-modulated stroke width & glow
    for (let i = 1; i < n; i++) {
      const t0 = times[i - 1];
      const t1 = times[i];
      if (t1 < this.tMin || t0 > this.tMax) continue;
      if (!voiced[i - 1] || !voiced[i]) continue;

      const c0 = cents[i - 1];
      const c1 = cents[i];
      if (c0 === null || c1 === null) continue;
      // Lift stroke cleanly across discontinuous jumps (> 220c) or unvoiced gaps (> 20 ms)
      if (Math.abs(c1 - c0) > MAX_RIBBON_JUMP_CENTS || (t1 - t0) > MAX_RIBBON_GAP_S) continue;

      const x0 = this.timeToX(t0);
      const y0 = this.centsToY(c0);
      const x1 = this.timeToX(t1);
      const y1 = this.centsToY(c1);

      const energy = 0.5 * ((rms[i - 1] || 0.4) + (rms[i] || 0.4));
      const cScore = 0.5 * ((conf[i - 1] || 0.6) + (conf[i] || 0.6));
      const width = mode === "gamaka"
        ? (isVocal ? 1.8 + energy * 2.7 : 1.15 + energy * 1.65)
        : (isVocal ? 1.5 : 1.2) + energy * (isVocal ? 2.8 : 2.2);
      const alpha = Math.max(0.24, Math.min(0.98, 0.28 + 0.70 * cScore));

      let color;
      let glowColor = null;

      if (mode === "gamaka") {
        const st = (macroStates && macroStates[i]) ? macroStates[i] : 5;
        const mInfo = GAMAKA_MACRO_COLORS[st] || GAMAKA_MACRO_COLORS[5];
        color = `rgba(${mInfo.rgb}, ${alpha.toFixed(3)})`;
        if (!isVocal) {
          // Subtle electric cyan halo keeps Violin distinctly readable over Vocal in Gamaka mode
          glowColor = `rgba(56, 189, 248, ${(alpha * 0.50).toFixed(3)})`;
        } else if (energy > 0.35) {
          glowColor = `rgba(${mInfo.rgb}, ${(alpha * 0.22).toFixed(3)})`;
        }
      } else if (mode === "velocity") {
        const speed = Math.abs(0.5 * ((vel[i - 1] || 0) + (vel[i] || 0)));
        color = velocityGlowColor(speed, alpha);
        if (energy > 0.35) {
          glowColor = velocityGlowColor(Math.abs(vel[i] || 0), alpha * 0.22);
        }
      } else {
        color = `rgba(${baseRgb}, ${alpha.toFixed(3)})`;
        if (energy > 0.35) {
          glowColor = `rgba(${baseRgb}, ${(alpha * 0.22).toFixed(3)})`;
        }
      }

      if (glowColor) {
        ctx.strokeStyle = glowColor;
        ctx.lineWidth = !isVocal && mode === "gamaka" ? width + 3.2 : width + 4.2;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }

      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
  }

  _drawPlayhead(ctx) {
    const x = this.timeToX(this.playheadS);
    if (x < this.padLeft || x > this.padLeft + this.plotWidth()) return;

    ctx.strokeStyle = "rgba(248, 250, 252, 0.92)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, this.padTop);
    ctx.lineTo(x + 0.5, this.padTop + this.plotHeight());
    ctx.stroke();

    // Top playhead diamond
    ctx.fillStyle = "#F8FAFC";
    ctx.beginPath();
    ctx.moveTo(x + 0.5, this.padTop + 7);
    ctx.lineTo(x - 4.5, this.padTop);
    ctx.lineTo(x + 5.5, this.padTop);
    ctx.closePath();
    ctx.fill();
  }

  _bindEvents() {
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("mousedown", (e) => {
      if (!this.data) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x < this.padLeft || x > this.cssWidth - this.padRight) return;

      this._didDragMove = false;
      this._dragStartX = x;
      this._dragStartY = y;

      // Middle/right button or Alt+click pans time & cents
      if (e.button === 1 || e.button === 2 || e.altKey) {
        this._dragMode = "pan";
        this._dragOrigTMin = this.tMin;
        this._dragOrigTMax = this.tMax;
        this._dragOrigYMin = this.yMin;
        this._dragOrigYMax = this.yMax;
        return;
      }

      // Check if grabbing existing loop handles (within 8 px)
      if (this.loopStart !== null && this.loopEnd !== null) {
        const lx1 = this.timeToX(this.loopStart);
        const lx2 = this.timeToX(this.loopEnd);
        if (Math.abs(x - lx1) <= 8) {
          this._dragMode = "resize-left";
          return;
        }
        if (Math.abs(x - lx2) <= 8) {
          this._dragMode = "resize-right";
          return;
        }
      }

      this._dragMode = "create";
      this._dragAnchorT = Math.max(0, Math.min(this.duration, this.xToTime(x)));
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.data) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;

      if (!this._dragMode) {
        this._updateHoverHud(x, y);
        return;
      }

      const dx = x - this._dragStartX;
      const dy = y - this._dragStartY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        this._didDragMove = true;
      }

      if (this._dragMode === "pan") {
        const dt = -(dx / this.plotWidth()) * (this._dragOrigTMax - this._dragOrigTMin);
        const dc = (dy / this.plotHeight()) * (this._dragOrigYMax - this._dragOrigYMin);
        const spanT = this._dragOrigTMax - this._dragOrigTMin;
        let nextTMin = Math.max(0, Math.min(this.duration - spanT, this._dragOrigTMin + dt));
        this.tMin = nextTMin;
        this.tMax = Math.min(this.duration, nextTMin + spanT);

        const spanY = this._dragOrigYMax - this._dragOrigYMin;
        let nextYMin = Math.max(-1400, Math.min(3800 - spanY, this._dragOrigYMin + dc));
        this.yMin = nextYMin;
        this.yMax = nextYMin + spanY;
        if (this.onViewportChange) this.onViewportChange();
        this.render();
        return;
      }

      if (!this._didDragMove) return;

      const curT = Math.max(0, Math.min(this.duration, this.xToTime(x)));
      if (this._dragMode === "create") {
        this.loopStart = Math.min(this._dragAnchorT, curT);
        this.loopEnd = Math.max(this._dragAnchorT, curT);
      } else if (this._dragMode === "resize-left") {
        this.loopStart = Math.min(curT, this.loopEnd - 0.15);
      } else if (this._dragMode === "resize-right") {
        this.loopEnd = Math.max(curT, this.loopStart + 0.15);
      }
      if (this.onLoopChange) this.onLoopChange(this.loopStart, this.loopEnd);
      this.render();
    });

    window.addEventListener("mouseup", () => {
      if (!this._dragMode) return;
      const mode = this._dragMode;
      this._dragMode = null;

      if (mode === "create" && !this._didDragMove) {
        // Simple click -> seek playhead
        if (this.onSeek) this.onSeek(this._dragAnchorT);
      } else if (mode === "create" || mode === "resize-left" || mode === "resize-right") {
        if (this.loopStart !== null && this.loopEnd !== null && this.loopEnd - this.loopStart >= 0.15) {
          if (this.onLoopCommit) this.onLoopCommit(this.loopStart, this.loopEnd);
        }
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.hoverHud) this.hoverHud.classList.add("hidden");
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.data) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const zoomFactor = e.deltaY > 0 ? 1.18 : 1 / 1.18;

        if (e.shiftKey) {
          // Vertical cent zoom centered around cursor
          const centerC = this.yToCents(y);
          const span = Math.max(300, Math.min(5200, (this.yMax - this.yMin) * zoomFactor));
          const frac = (centerC - this.yMin) / Math.max(1e-6, this.yMax - this.yMin);
          let nextMin = centerC - frac * span;
          let nextMax = nextMin + span;
          if (nextMin < -1400) {
            nextMin = -1400;
            nextMax = nextMin + span;
          }
          if (nextMax > 3800) {
            nextMax = 3800;
            nextMin = Math.max(-1400, nextMax - span);
          }
          this.yMin = nextMin;
          this.yMax = nextMax;
        } else {
          // Horizontal time zoom centered around cursor
          const centerT = this.xToTime(x);
          const span = Math.max(1.5, Math.min(this.duration, (this.tMax - this.tMin) * zoomFactor));
          const frac = (centerT - this.tMin) / Math.max(1e-6, this.tMax - this.tMin);
          let nextMin = centerT - frac * span;
          let nextMax = nextMin + span;
          if (nextMin < 0) {
            nextMin = 0;
            nextMax = Math.min(this.duration, span);
          }
          if (nextMax > this.duration) {
            nextMax = this.duration;
            nextMin = Math.max(0, this.duration - span);
          }
          this.tMin = nextMin;
          this.tMax = nextMax;
        }

        if (this.onViewportChange) this.onViewportChange();
        this.render();
      },
      { passive: false }
    );
  }

  _findActiveEvent(voice, t) {
    const events = this.data?.gamaka_events;
    if (!events || events.length === 0) return null;
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (ev.voice === voice && t >= ev.start_s && t <= ev.end_s) {
        return ev;
      }
    }
    return null;
  }

  _formatHoverOrnament(voice, t, idx) {
    const ev = this._findActiveEvent(voice, t);
    if (ev) {
      const proj = formatTreatiseLabel(ev, this.treatiseLens);
      const mColor = (GAMAKA_MACRO_COLORS[ev.macro_state] || GAMAKA_MACRO_COLORS[5]).hex;
      const cls = proj.isDimmed ? "opacity:0.65;font-style:italic" : `color:${mColor};font-weight:700`;
      const misr = ev.is_misrita ? ` <span style="color:#C4B5FD">[Misrita]</span>` : "";
      return ` · <span style="${cls}">${proj.text}</span>${misr}`;
    }
    const states = voice === "vocal" ? this.data.vocal_states : this.data.violin_states;
    const st = states && states[idx] ? states[idx] : 0;
    if (st > 0) {
      const mInfo = GAMAKA_MACRO_COLORS[st] || GAMAKA_MACRO_COLORS[5];
      return ` · <span style="color:${mInfo.hex}">${mInfo.label}</span>`;
    }
    return "";
  }

  _updateHoverHud(x, y) {
    if (!this.hoverHud || !this.data) return;
    if (
      x < this.padLeft ||
      x > this.padLeft + this.plotWidth() ||
      y < this.padTop ||
      y > this.padTop + this.plotHeight()
    ) {
      this.hoverHud.classList.add("hidden");
      return;
    }

    const t = this.xToTime(x);
    const cCursor = this.yToCents(y);
    const idx = Math.max(
      0,
      Math.min(this.data.time_s.length - 1, Math.round(t / Math.max(1e-6, this.data.dt_s)))
    );

    const vc = this.data.vocal.voiced[idx] ? this.data.vocal.cents[idx] : null;
    const ac = this.data.violin.voiced[idx] ? this.data.violin.cents[idx] : null;
    const vOrn = vc !== null ? this._formatHoverOrnament("vocal", t, idx) : "";
    const aOrn = ac !== null ? this._formatHoverOrnament("violin", t, idx) : "";

    this.hoverHud.innerHTML =
      `<div><span style="color:#94A3B8">t=</span>${t.toFixed(2)}s · ${centsToSwaraLabel(cCursor)}</div>` +
      `<div style="color:#F5B041">${this.leadLabel}: ${vc !== null ? `${vc.toFixed(1)}¢ (${centsToSwaraLabel(vc)})${vOrn}` : "unvoiced"}</div>` +
      `<div style="color:#38BDF8">${this.accompLabel}: ${ac !== null ? `${ac.toFixed(1)}¢ (${centsToSwaraLabel(ac)})${aOrn}` : "unvoiced"}</div>`;

    this.hoverHud.classList.remove("hidden");
    const hudW = this.hoverHud.offsetWidth || 250;
    const left = x + 14 + hudW > this.cssWidth ? x - hudW - 14 : x + 14;
    const top = Math.max(8, Math.min(this.cssHeight - 76, y - 14));
    this.hoverHud.style.left = `${left}px`;
    this.hoverHud.style.top = `${top}px`;
  }
}

class KdeFingerprintView {
  constructor(canvasEl, swaraView, hoverHudEl = null) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.swaraView = swaraView;
    this.hoverHud = hoverHudEl;

    this.padLeftSynced = 8;
    this.padLeftFolded = 38;
    this.padRight = 12;
    this.padTop = SHARED_PAD_TOP;
    this.padBottom = SHARED_PAD_BOTTOM;

    this.viewMode = "synced"; // "synced" | "folded"
    this.directionalMode = "all"; // "all" | "directional"
    this.kde = null;
    this.foldedKde = null;
    this.ragaProfile = null;
    this.hoveredSwaraNominal = null;

    this._bindEvents();
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cssWidth = Math.max(120, rect.width);
    this.cssHeight = Math.max(120, rect.height);
    this.canvas.width = Math.round(this.cssWidth * dpr);
    this.canvas.height = Math.round(this.cssHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setViewMode(mode) {
    this.viewMode = mode === "folded" ? "folded" : "synced";
    this.hoveredSwaraNominal = null;
    if (this.hoverHud) this.hoverHud.classList.add("hidden");
    this.render();
  }

  setDirectionalMode(mode) {
    this.directionalMode = mode === "directional" ? "directional" : "all";
    this.hoveredSwaraNominal = null;
    if (this.hoverHud) this.hoverHud.classList.add("hidden");
    this.render();
  }

  setRagaProfile(profile) {
    this.ragaProfile = profile || null;
    if (this.viewMode === "folded" && this.directionalMode === "directional") {
      this.render();
    }
  }

  setKde(kdePayload, foldedKdePayload = null) {
    this.kde = kdePayload;
    if (foldedKdePayload !== null) {
      this.foldedKde = foldedKdePayload;
    }
    this.render();
  }

  _plotHeight() {
    return Math.max(10, this.cssHeight - this.padTop - this.padBottom);
  }

  _foldedCentsToY(c) {
    const frac = c / 1200.0;
    return this.padTop + (1 - frac) * this._plotHeight();
  }

  _foldedYToCents(y) {
    const frac = 1 - (y - this.padTop) / this._plotHeight();
    return frac * 1200.0;
  }

  _buildFoldedRails() {
    const ragaSet = RAGA_PRESETS[this.swaraView.ragaKey] || null;
    const baseSet = this.swaraView.railMode === "22shruti" ? SHRUTI_22_JI : SWARA_12TET;
    const rails = [];
    for (const item of baseSet) {
      const swara12 = item.swara12 !== undefined ? item.swara12 : item.cents;
      rails.push({
        cents: item.cents,
        label: item.label,
        anchor: Boolean(item.anchor),
        isSa: Boolean(item.isSa),
        inRaga: ragaSet ? ragaSet.has(swara12) : true,
        ragaActive: Boolean(ragaSet),
      });
    }
    // Top octave closure Ṡ at 1200c
    rails.push({
      cents: 1200,
      label: "Ṡ",
      anchor: true,
      isSa: true,
      inRaga: true,
      ragaActive: Boolean(ragaSet),
    });
    return rails;
  }

  render() {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0C1018";
    ctx.fillRect(0, 0, w, h);

    if (this.viewMode === "folded") {
      this._renderFolded(ctx, w, h);
    } else {
      this._renderSynced(ctx, w, h);
    }
  }

  _renderSynced(ctx, w, h) {
    const padLeft = this.padLeftSynced;
    const plotW = Math.max(10, w - padLeft - this.padRight);
    const plotH = this._plotHeight();

    // Matching subtle octave register shading aligned horizontally with SwaraCanvasView
    this.swaraView._drawOctaveBands(ctx, padLeft, plotW, false);

    // Draw horizontally locked swara rails matching SwaraCanvasView pixel-for-pixel
    const rails = this.swaraView._buildVisibleRails();
    for (const r of rails) {
      const y = Math.round(this.swaraView.centsToY(r.cents)) + 0.5;
      if (y < this.padTop || y > this.padTop + plotH) continue;
      if (r.isSa) {
        ctx.strokeStyle = "rgba(245, 176, 65, 0.48)";
        ctx.lineWidth = 1.65;
      } else if (r.ragaActive) {
        ctx.strokeStyle = r.inRaga
          ? (r.anchor ? "rgba(245, 176, 65, 0.34)" : "rgba(56, 189, 248, 0.24)")
          : "rgba(30, 41, 59, 0.22)";
        ctx.lineWidth = r.anchor ? 1.2 : 0.8;
      } else {
        ctx.strokeStyle = r.anchor ? "rgba(148, 163, 184, 0.30)" : "rgba(51, 65, 85, 0.28)";
        ctx.lineWidth = r.anchor ? 1.2 : 0.8;
      }
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
    }

    if (this.kde && this.kde.grid_cents && this.kde.grid_cents.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, this.padTop, plotW, plotH);
      ctx.clip();

      const mapY = (c) => this.swaraView.centsToY(c);
      if (this.swaraView.showViolin) {
        this._drawDensityCurve(
          ctx,
          this.kde.grid_cents,
          this.kde.violin_density,
          padLeft,
          plotW,
          mapY,
          this.swaraView.yMin - 20,
          this.swaraView.yMax + 20,
          "rgba(56, 189, 248, 0.92)",
          "rgba(56, 189, 248, 0.20)"
        );
      }
      if (this.swaraView.showVocal) {
        this._drawDensityCurve(
          ctx,
          this.kde.grid_cents,
          this.kde.vocal_density,
          padLeft,
          plotW,
          mapY,
          this.swaraView.yMin - 20,
          this.swaraView.yMax + 20,
          "rgba(245, 176, 65, 0.95)",
          "rgba(245, 176, 65, 0.22)"
        );
      }
      ctx.restore();
    }

    this._drawAxesFooter(ctx, padLeft, plotW, plotH, "0.0", "Density 1.0");
  }

  _renderFolded(ctx, w, h) {
    const padLeft = this.padLeftFolded;
    const plotW = Math.max(10, w - padLeft - this.padRight);
    const plotH = this._plotHeight();
    const mapY = (c) => this._foldedCentsToY(c);

    // Subtle dark plot box
    ctx.fillStyle = "#0D121B";
    ctx.fillRect(padLeft, this.padTop, plotW, plotH);

    // Highlight hovered swara band (+/-45c)
    if (this.hoveredSwaraNominal !== null) {
      const nom = this.hoveredSwaraNominal;
      const drawBand = (loC, hiC) => {
        const yTop = Math.max(this.padTop, mapY(Math.min(1200, hiC)));
        const yBot = Math.min(this.padTop + plotH, mapY(Math.max(0, loC)));
        if (yBot > yTop) {
          ctx.fillStyle = "rgba(148, 163, 184, 0.09)";
          ctx.fillRect(padLeft, yTop, plotW, yBot - yTop);
        }
      };
      if (nom === 0) {
        drawBand(0, 45);
        drawBand(1155, 1200);
      } else {
        drawBand(nom - 45, nom + 45);
      }
    }

    // Single-octave 12-TET or 22-Shruti rails + crisp internal swara labels
    const rails = this._buildFoldedRails();
    const dense22 = this.swaraView.railMode === "22shruti" && plotH < 360;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (const r of rails) {
      const y = Math.round(mapY(r.cents)) + 0.5;
      if (r.isSa) {
        ctx.strokeStyle = "rgba(245, 176, 65, 0.52)";
        ctx.lineWidth = 1.65;
      } else if (r.ragaActive) {
        ctx.strokeStyle = r.inRaga
          ? (r.anchor ? "rgba(245, 176, 65, 0.36)" : "rgba(56, 189, 248, 0.28)")
          : "rgba(30, 41, 59, 0.22)";
        ctx.lineWidth = r.anchor ? 1.2 : 0.85;
      } else {
        ctx.strokeStyle = r.anchor ? "rgba(148, 163, 184, 0.32)" : "rgba(51, 65, 85, 0.30)";
        ctx.lineWidth = r.anchor ? 1.2 : 0.8;
      }

      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();

      if (!dense22 || r.anchor || (r.ragaActive && r.inRaga)) {
        if (r.isSa) {
          ctx.fillStyle = "#F5B041";
          ctx.font = '700 10.5px "JetBrains Mono", Consolas, monospace';
        } else {
          ctx.font = '9.5px "JetBrains Mono", Consolas, monospace';
          if (r.ragaActive && !r.inRaga) {
            ctx.fillStyle = "rgba(100, 116, 139, 0.40)";
          } else if (r.anchor) {
            ctx.fillStyle = "#FCD34D";
          } else if (r.ragaActive && r.inRaga) {
            ctx.fillStyle = "#BAE6FD";
          } else {
            ctx.fillStyle = "#94A3B8";
          }
        }
        ctx.fillText(r.label, padLeft - 5, y);
      }
    }

    // Overlay either Directional Ascent vs. Descent KDE or Dual-Voice Folded KDE on [0, 1200]
    if (this.directionalMode === "directional") {
      const rp = this.ragaProfile;
      if (rp && rp.kde_grid_cents && rp.kde_grid_cents.length > 0) {
        const gridClosed = [...rp.kde_grid_cents, 1200.0];
        const ascRaw = [...rp.kde_ascent, rp.kde_ascent[0] || 0];
        const descRaw = [...rp.kde_descent, rp.kde_descent[0] || 0];

        let sharedMax = 0;
        for (let i = 0; i < ascRaw.length; i++) {
          if (ascRaw[i] > sharedMax) sharedMax = ascRaw[i];
          if (descRaw[i] > sharedMax) sharedMax = descRaw[i];
        }
        const scale = sharedMax > 1e-12 ? 1.0 / sharedMax : 0.0;
        const ascNorm = ascRaw.map((v) => v * scale);
        const descNorm = descRaw.map((v) => v * scale);

        ctx.save();
        ctx.beginPath();
        ctx.rect(padLeft, this.padTop, plotW, plotH);
        ctx.clip();

        this._drawDensityCurve(
          ctx,
          gridClosed,
          descNorm,
          padLeft,
          plotW,
          mapY,
          -1,
          1201,
          "rgba(245, 158, 11, 0.94)",
          "rgba(245, 158, 11, 0.20)"
        );
        this._drawDensityCurve(
          ctx,
          gridClosed,
          ascNorm,
          padLeft,
          plotW,
          mapY,
          -1,
          1201,
          "rgba(45, 212, 191, 0.95)",
          "rgba(45, 212, 191, 0.22)"
        );

        // Compact legend box at bottom-right inside the plot
        const voiceTitle = rp.voice === "violin" ? "Violin" : "Vocal";
        const legH = 34;
        const legW = Math.min(plotW - 10, 116);
        const legX = padLeft + plotW - legW - 4;
        const legY = this.padTop + plotH - legH - 6;
        ctx.fillStyle = "rgba(11, 14, 20, 0.86)";
        ctx.strokeStyle = "rgba(51, 65, 85, 0.8)";
        ctx.lineWidth = 1;
        ctx.fillRect(legX, legY, legW, legH);
        ctx.strokeRect(legX + 0.5, legY + 0.5, legW - 1, legH - 1);

        ctx.font = '600 9.5px "JetBrains Mono", Consolas, monospace';
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#2DD4BF";
        ctx.fillText(`▲ Ascent (${voiceTitle})`, legX + 6, legY + 11);
        ctx.fillStyle = "#F59E0B";
        ctx.fillText("▼ Descent", legX + 6, legY + 24);
        ctx.restore();
      }
      this._drawAxesFooter(ctx, padLeft, plotW, plotH, "0–1200¢", "Asc vs Desc");
      return;
    }

    // Overlay folded Vocal & Violin KDE curves on [0, 1200]
    if (this.foldedKde && this.foldedKde.grid_cents && this.foldedKde.grid_cents.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, this.padTop, plotW, plotH);
      ctx.clip();

      if (this.swaraView.showViolin) {
        this._drawDensityCurve(
          ctx,
          this.foldedKde.grid_cents,
          this.foldedKde.violin_density,
          padLeft,
          plotW,
          mapY,
          -1,
          1201,
          "rgba(56, 189, 248, 0.94)",
          "rgba(56, 189, 248, 0.22)"
        );
      }
      if (this.swaraView.showVocal) {
        this._drawDensityCurve(
          ctx,
          this.foldedKde.grid_cents,
          this.foldedKde.vocal_density,
          padLeft,
          plotW,
          mapY,
          -1,
          1201,
          "rgba(245, 176, 65, 0.96)",
          "rgba(245, 176, 65, 0.24)"
        );
      }

      // Draw subtle horizontal peak tick markers for each active swara peak
      const peaks = this.foldedKde.swara_peaks || [];
      const ragaSet = RAGA_PRESETS[this.swaraView.ragaKey] || null;
      for (const pk of peaks) {
        if (ragaSet && !ragaSet.has(pk.nominal_cents)) continue;
        const wrapPos = (c) => ((c % 1200) + 1200) % 1200;

        if (this.swaraView.showVocal && pk.vocal_peak_cents !== null && pk.vocal_peak_cents !== undefined) {
          const yv = mapY(wrapPos(pk.vocal_peak_cents));
          ctx.strokeStyle = "rgba(245, 176, 65, 0.95)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(padLeft + plotW - 10, yv);
          ctx.lineTo(padLeft + plotW - 1, yv);
          ctx.stroke();
        }
        if (this.swaraView.showViolin && pk.violin_peak_cents !== null && pk.violin_peak_cents !== undefined) {
          const ya = mapY(wrapPos(pk.violin_peak_cents));
          ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(padLeft + 1, ya);
          ctx.lineTo(padLeft + 10, ya);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    this._drawAxesFooter(ctx, padLeft, plotW, plotH, "0–1200¢", "mod 1-Oct");
  }

  _drawAxesFooter(ctx, padLeft, plotW, plotH, leftLabel, rightLabel) {
    ctx.strokeStyle = "#1E293B";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padLeft + 0.5, this.padTop);
    ctx.lineTo(padLeft + 0.5, this.padTop + plotH);
    ctx.stroke();

    ctx.fillStyle = "#64748B";
    ctx.font = '10px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(leftLabel, padLeft, this.padTop + plotH + 7);
    ctx.textAlign = "right";
    ctx.fillText(rightLabel, padLeft + plotW, this.padTop + plotH + 7);
  }

  _drawDensityCurve(ctx, gridCents, density, baseX, plotW, mapY, minC, maxC, strokeStyle, fillStyle) {
    const pts = [];
    for (let i = 0; i < gridCents.length; i++) {
      const c = gridCents[i];
      if (c < minC || c > maxC) continue;
      const y = mapY(c);
      const x = baseX + Math.max(0, Math.min(1, density[i] || 0)) * (plotW - 4);
      pts.push([x, y]);
    }
    if (pts.length < 2) return;

    ctx.beginPath();
    ctx.moveTo(baseX, pts[0][1]);
    for (const [x, y] of pts) {
      ctx.lineTo(x, y);
    }
    ctx.lineTo(baseX, pts[pts.length - 1][1]);
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = 1.75;
    ctx.stroke();
  }

  _bindEvents() {
    this.canvas.addEventListener("mousemove", (e) => {
      if (this.viewMode !== "folded" || !this.foldedKde || !this.hoverHud) {
        if (this.hoverHud) this.hoverHud.classList.add("hidden");
        return;
      }
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const plotH = this._plotHeight();
      if (y < this.padTop || y > this.padTop + plotH || x < this.padLeftFolded - 10) {
        this.hoveredSwaraNominal = null;
        this.hoverHud.classList.add("hidden");
        this.render();
        return;
      }

      const cCursor = Math.max(0, Math.min(1200, this._foldedYToCents(y)));
      const nearestSemi = Math.round(cCursor / 100) % 12;
      const nominal = nearestSemi * 100;
      const swaraInfo = SWARA_12TET[nearestSemi];
      const peaks = this.foldedKde.swara_peaks || [];
      const pk = peaks.find((p) => Math.round(p.nominal_cents) === nominal) || null;

      if (this.hoveredSwaraNominal !== nominal) {
        this.hoveredSwaraNominal = nominal;
        this.render();
      }

      const fmtOff = (off) => {
        if (off === null || off === undefined || !Number.isFinite(off)) return "—";
        return `${off >= 0 ? "+" : ""}${off.toFixed(1)}¢`;
      };

      if (this.directionalMode === "directional" && this.ragaProfile) {
        const sp = (this.ragaProfile.swara_profiles || []).find(
          (p) => Math.round(p.rail_cents) === nominal
        );
        const voiceLbl = this.ragaProfile.voice === "violin" ? "Violin" : "Vocal";
        if (sp) {
          const dirColor =
            sp.dir_shift_cents === null
              ? "#94A3B8"
              : sp.dir_shift_cents >= 0
                ? "#2DD4BF"
                : "#F59E0B";
          this.hoverHud.innerHTML =
            `<div><span style="color:#E6EDF7;font-weight:700">${swaraInfo.label}</span> <span style="color:#94A3B8">(${nominal}¢ · ${voiceLbl})</span></div>` +
            `<div style="color:#CBD5E1">Center Δ: <strong>${fmtOff(sp.mode_offset_cents)}</strong></div>` +
            `<div style="color:${dirColor}">Asc−Desc: <strong>${fmtOff(sp.dir_shift_cents)}</strong></div>` +
            `<div style="color:#94A3B8">IQR: ${sp.footprint_iqr_cents !== null ? `${sp.footprint_iqr_cents.toFixed(1)}¢` : "—"} · ${sp.residence_pct.toFixed(1)}%</div>`;
        } else {
          this.hoverHud.innerHTML =
            `<div><span style="color:#E6EDF7;font-weight:700">${swaraInfo.label}</span> <span style="color:#94A3B8">(${nominal}¢)</span></div>` +
            `<div style="color:#64748B">Not an active rail in ${this.ragaProfile.raga}</div>`;
        }
      } else {
        const vLine = pk && pk.vocal_offset_cents !== null
          ? `${fmtOff(pk.vocal_offset_cents)} (${pk.vocal_peak_cents.toFixed(1)}¢)`
          : "—";
        const aLine = pk && pk.violin_offset_cents !== null
          ? `${fmtOff(pk.violin_offset_cents)} (${pk.violin_peak_cents.toFixed(1)}¢)`
          : "—";
        const dLine = pk && pk.delta_cents !== null
          ? `${pk.delta_cents >= 0 ? "+" : ""}${pk.delta_cents.toFixed(1)}¢`
          : "—";

        this.hoverHud.innerHTML =
          `<div><span style="color:#E6EDF7;font-weight:700">${swaraInfo.label}</span> <span style="color:#94A3B8">(${nominal}¢)</span></div>` +
          `<div style="color:#F5B041">Vocal : ${vLine}</div>` +
          `<div style="color:#38BDF8">Violin: ${aLine}</div>` +
          `<div style="color:#CBD5E1">Δ (Vln − Vcl): <strong>${dLine}</strong></div>`;
      }

      this.hoverHud.classList.remove("hidden");
      const hudW = this.hoverHud.offsetWidth || 180;
      const left = Math.max(6, Math.min(this.cssWidth - hudW - 6, x - hudW - 10));
      const top = Math.max(26, Math.min(this.cssHeight - 86, y - 34));
      this.hoverHud.style.left = `${left}px`;
      this.hoverHud.style.top = `${top}px`;
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.hoveredSwaraNominal !== null) {
        this.hoveredSwaraNominal = null;
        this.render();
      }
      if (this.hoverHud) this.hoverHud.classList.add("hidden");
    });
  }
}

const INTERPLAY_ROLE_META = {
  vocal_solo: { color: "#F5B041", fill: "rgba(245, 176, 65, 0.78)", label: "Vocal Solo" },
  violin_solo: { color: "#38BDF8", fill: "rgba(56, 189, 248, 0.78)", label: "Violin Solo" },
  unison: { color: "#34D399", fill: "rgba(52, 211, 153, 0.80)", label: "Unison" },
  shadowing: { color: "#A78BFA", fill: "rgba(167, 139, 250, 0.82)", label: "Shadowing" },
  independent_or_drone: { color: "#475569", fill: "rgba(71, 85, 105, 0.52)", label: "Drone / Indep." },
};

class InterplayRibbonView {
  constructor(canvasEl, swaraView, hoverHudEl = null) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.swaraView = swaraView;
    this.hoverHud = hoverHudEl;

    this.data = null;
    this.playheadS = 0;
    this.onSeek = null;

    this._bindEvents();
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cssWidth = Math.max(100, rect.width);
    this.cssHeight = Math.max(20, rect.height);
    this.canvas.width = Math.round(this.cssWidth * dpr);
    this.canvas.height = Math.round(this.cssHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setData(interplayData) {
    this.data = interplayData || null;
    this.render();
  }

  setPlayhead(timeS) {
    this.playheadS = timeS;
    this.render();
  }

  _plotBounds() {
    const padLeft = this.swaraView.padLeft;
    const padRight = this.swaraView.padRight;
    const plotW = Math.max(10, this.cssWidth - padLeft - padRight);
    return { padLeft, padRight, plotW };
  }

  _timeToX(t) {
    const { padLeft, plotW } = this._plotBounds();
    const span = Math.max(1e-6, this.swaraView.tMax - this.swaraView.tMin);
    return padLeft + ((t - this.swaraView.tMin) / span) * plotW;
  }

  _xToTime(x) {
    const { padLeft, plotW } = this._plotBounds();
    const frac = (x - padLeft) / plotW;
    return this.swaraView.tMin + frac * (this.swaraView.tMax - this.swaraView.tMin);
  }

  render() {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0A0E16";
    ctx.fillRect(0, 0, w, h);

    const { padLeft, plotW } = this._plotBounds();
    const barY = 4;
    const barH = Math.max(10, h - 8);

    // Left gutter label aligned with Swara-Canvas Y-axis labels
    ctx.fillStyle = "#64748B";
    ctx.font = '700 8.5px "Inter", sans-serif';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("INTERPLAY", padLeft - 7, h * 0.5);

    // Plot track background
    ctx.fillStyle = "#111726";
    ctx.fillRect(padLeft, barY, plotW, barH);

    if (this.data && Array.isArray(this.data.role_spans)) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, barY, plotW, barH);
      ctx.clip();

      for (const sp of this.data.role_spans) {
        if (sp.t_end < this.swaraView.tMin || sp.t_start > this.swaraView.tMax) continue;
        const x0 = Math.max(padLeft, this._timeToX(sp.t_start));
        const x1 = Math.min(padLeft + plotW, this._timeToX(sp.t_end));
        const segW = Math.max(1.5, x1 - x0);
        const meta = INTERPLAY_ROLE_META[sp.role] || INTERPLAY_ROLE_META.independent_or_drone;
        ctx.fillStyle = meta.fill;
        ctx.fillRect(x0, barY, segW, barH);

        // Subtle separator tick between adjacent spans
        ctx.fillStyle = "rgba(11, 14, 20, 0.55)";
        ctx.fillRect(x0, barY, 1, barH);
      }

      // Active loop highlight echoed onto ribbon
      if (
        this.swaraView.loopStart !== null &&
        this.swaraView.loopEnd !== null &&
        this.swaraView.loopEnd > this.swaraView.loopStart
      ) {
        const lx1 = this._timeToX(this.swaraView.loopStart);
        const lx2 = this._timeToX(this.swaraView.loopEnd);
        ctx.strokeStyle = "rgba(245, 176, 65, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(lx1 + 0.5, barY + 0.5, Math.max(1, lx2 - lx1 - 1), barH - 1);
      }

      // Synced live playhead line
      const px = this._timeToX(this.playheadS);
      if (px >= padLeft && px <= padLeft + plotW) {
        ctx.strokeStyle = "rgba(248, 250, 252, 0.95)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(px + 0.5, 0);
        ctx.lineTo(px + 0.5, h);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.strokeStyle = "#1E293B";
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft + 0.5, barY + 0.5, plotW - 1, barH - 1);
  }

  _findNearestWindow(t) {
    const wins = this.data?.windows;
    if (!wins || wins.length === 0) return null;
    let best = wins[0];
    let bestDist = Math.abs(t - best.t_center);
    for (let i = 1; i < wins.length; i++) {
      const d = Math.abs(t - wins[i].t_center);
      if (d < bestDist) {
        best = wins[i];
        bestDist = d;
      }
    }
    return best;
  }

  _bindEvents() {
    this.canvas.addEventListener("click", (e) => {
      if (!this.swaraView.data) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const { padLeft, plotW } = this._plotBounds();
      if (x < padLeft || x > padLeft + plotW) return;
      const t = Math.max(0, Math.min(this.swaraView.duration, this._xToTime(x)));
      if (this.onSeek) this.onSeek(t);
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (!this.hoverHud || !this.data) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const { padLeft, plotW } = this._plotBounds();
      if (x < padLeft || x > padLeft + plotW) {
        this.hoverHud.classList.add("hidden");
        return;
      }

      const t = Math.max(0, Math.min(this.swaraView.duration, this._xToTime(x)));
      const win = this._findNearestWindow(t);
      if (!win) {
        this.hoverHud.classList.add("hidden");
        return;
      }

      const meta = INTERPLAY_ROLE_META[win.role] || INTERPLAY_ROLE_META.independent_or_drone;
      let roleLabel = meta.label;
      if (win.role === "vocal_solo") roleLabel = `${this.swaraView.leadLabel || "Vocal"} Solo`;
      else if (win.role === "violin_solo") roleLabel = `${this.swaraView.accompLabel || "Violin"} Solo`;
      const lagTxt = win.lag_ms !== null && win.lag_ms !== undefined
        ? `${win.lag_ms >= 0 ? "+" : ""}${win.lag_ms.toFixed(0)} ms`
        : "—";
      const corrTxt = win.corr_r !== null && win.corr_r !== undefined
        ? win.corr_r.toFixed(2)
        : "—";
      const octTxt = win.octave_offset !== null && win.octave_offset !== undefined
        ? `${win.octave_offset >= 0 ? "+" : ""}${win.octave_offset} oct`
        : "—";
      const maeTxt = win.aligned_mae_cents !== null && win.aligned_mae_cents !== undefined
        ? `${win.aligned_mae_cents.toFixed(1)}¢`
        : "—";

      this.hoverHud.innerHTML =
        `<div><span style="color:${meta.color};font-weight:700">${roleLabel}</span> <span style="color:#94A3B8">t=${t.toFixed(2)}s</span></div>` +
        `<div>Lag: <strong>${lagTxt}</strong> · r: <strong>${corrTxt}</strong> · Oct: <strong>${octTxt}</strong> · MAE: <strong>${maeTxt}</strong></div>`;

      this.hoverHud.classList.remove("hidden");
      const hudW = this.hoverHud.offsetWidth || 260;
      const left = Math.max(8, Math.min(this.cssWidth - hudW - 8, x + 12));
      this.hoverHud.style.left = `${left}px`;
      this.hoverHud.style.top = `-52px`;
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.hoverHud) this.hoverHud.classList.add("hidden");
    });
  }
}

window.SwaraCanvasView = SwaraCanvasView;
window.KdeFingerprintView = KdeFingerprintView;
window.InterplayRibbonView = InterplayRibbonView;
window.INTERPLAY_ROLE_META = INTERPLAY_ROLE_META;
window.centsToSwaraLabel = centsToSwaraLabel;
window.GAMAKA_MACRO_COLORS = GAMAKA_MACRO_COLORS;
window.formatTreatiseLabel = formatTreatiseLabel;

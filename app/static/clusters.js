/**
 * SwaraScope v0.6.0 — Unsupervised Gamaka Archetype Explorer
 * High-DPI HTML5 Canvas 2D scatter explorer (UMAP + HDBSCAN / PCA + Ward),
 * interactive click-to-audition, medoid exemplar cards, and bulk-verify bridge.
 */

const CLUSTER_PALETTE = [
  "#F5B041", "#38BDF8", "#34D399", "#F472B6", "#A78BFA", "#FB7185",
  "#2DD4BF", "#FACC15", "#60A5FA", "#C084FC", "#4ADE80", "#FB923C",
  "#E879F9", "#22D3EE", "#A3E635", "#F87171",
];

const INSTRUMENT_COLORS = {
  vocal: "#F5B041",
  violin: "#38BDF8",
  veena: "#34D399",
  flute: "#A78BFA",
  nadaswaram: "#F472B6",
  chitravina: "#2DD4BF",
  mandolin: "#FB923C",
  other: "#94A3B8",
};

const HEURISTIC_COLORS = {
  nyasa: "#34D399",
  kampita: "#F5B041",
  andolita: "#FACC15",
  tiripa: "#FB923C",
  plavita: "#FDE047",
  lina: "#D97706",
  etrajaru: "#F472B6",
  irakkajaru: "#FB7185",
  dhalu: "#EC4899",
  nokku: "#E879F9",
  orikkai: "#F43F5E",
  odukkal: "#DB2777",
  namita: "#BE185D",
  ravai_khandippu: "#FDA4AF",
  sphurita: "#A78BFA",
  tripuccha: "#8B5CF6",
  ahata: "#60A5FA",
  pratyahata: "#38BDF8",
  vali_kurula: "#2DD4BF",
  murchana: "#22D3EE",
  multi_swara: "#818CF8",
};

class GamakaClusterExplorer {
  constructor(opts) {
    this.canvas = opts.canvas;
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.hoverHud = opts.hoverHud;
    this.cardsWrap = opts.cardsWrap;
    this.axisInfoEl = opts.axisInfoEl;
    this.statsEl = opts.statsEl;
    this.detailBox = opts.detailBox;
    this.bulkLabelSelect = opts.bulkLabelSelect;
    this.bulkVerifyBtn = opts.bulkVerifyBtn;
    this.bulkFeedbackEl = opts.bulkFeedbackEl;
    this.onSelectSpan = opts.onSelectSpan || null;
    this.onBulkVerified = opts.onBulkVerified || null;

    this.data = null;
    this.pointById = new Map();
    this.method = "umap_hdbscan";
    this.colorBy = "cluster"; // "cluster" | "heuristic" | "instrument" | "raga"
    this.hideNoise = false;
    this.autoAudition = true;
    this.publicDemo = false;
    this.selectedClusterId = null;
    this.hoveredPoint = null;
    this.selectedPointId = null;

    // 2D viewport (data coordinates)
    this.xMin = -1;
    this.xMax = 1;
    this.yMin = -1;
    this.yMax = 1;
    this.defBounds = { xMin: -1, xMax: 1, yMin: -1, yMax: 1 };
    this.pad = { left: 38, right: 14, top: 14, bottom: 26 };

    this._panActive = false;
    this._panMoved = false;
    this._panStartX = 0;
    this._panStartY = 0;
    this._panOrig = null;
    this._ragaColorMap = new Map();

    this._bindCanvasEvents();
    this.resize();
  }

  resize() {
    if (!this.canvas || !this.ctx || !this.canvas.parentElement) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.cssWidth = Math.max(200, rect.width);
    this.cssHeight = Math.max(160, rect.height);
    this.canvas.width = Math.round(this.cssWidth * dpr);
    this.canvas.height = Math.round(this.cssHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setData(payload) {
    this.data = payload || null;
    this.pointById.clear();
    this._ragaColorMap.clear();
    this.selectedClusterId = null;
    this.hoveredPoint = null;

    const pts = (this.data && this.data.points) || [];
    let xLo = Infinity, xHi = -Infinity, yLo = Infinity, yHi = -Infinity;
    let ragaIdx = 0;
    for (const p of pts) {
      this.pointById.set(p.id, p);
      if (p.x < xLo) xLo = p.x;
      if (p.x > xHi) xHi = p.x;
      if (p.y < yLo) yLo = p.y;
      if (p.y > yHi) yHi = p.y;
      if (p.raga && !this._ragaColorMap.has(p.raga)) {
        this._ragaColorMap.set(p.raga, CLUSTER_PALETTE[ragaIdx++ % CLUSTER_PALETTE.length]);
      }
    }
    if (!Number.isFinite(xLo) || !Number.isFinite(xHi)) {
      xLo = -1; xHi = 1; yLo = -1; yHi = 1;
    }
    const dx = Math.max(1e-3, xHi - xLo);
    const dy = Math.max(1e-3, yHi - yLo);
    this.defBounds = {
      xMin: xLo - 0.08 * dx,
      xMax: xHi + 0.08 * dx,
      yMin: yLo - 0.08 * dy,
      yMax: yHi + 0.08 * dy,
    };
    this.resetViewport(false);

    this._renderHeaderStats();
    this._renderClusterCards();
    this._renderActiveClusterDetail();
    this.render();
  }

  resetViewport(redraw = true) {
    this.xMin = this.defBounds.xMin;
    this.xMax = this.defBounds.xMax;
    this.yMin = this.defBounds.yMin;
    this.yMax = this.defBounds.yMax;
    if (redraw) this.render();
  }

  setColorBy(mode) {
    this.colorBy = mode || "cluster";
    this.render();
  }

  setHideNoise(hide) {
    this.hideNoise = Boolean(hide);
    this.render();
  }

  setAutoAudition(on) {
    this.autoAudition = Boolean(on);
  }

  setPublicDemo(on) {
    this.publicDemo = Boolean(on);
    this._renderActiveClusterDetail();
  }

  selectCluster(clusterId) {
    this.selectedClusterId = this.selectedClusterId === clusterId ? null : clusterId;
    this._renderClusterCards();
    this._renderActiveClusterDetail();
    this.render();
  }

  _plotW() {
    return Math.max(10, (this.cssWidth || 300) - this.pad.left - this.pad.right);
  }

  _plotH() {
    return Math.max(10, (this.cssHeight || 200) - this.pad.top - this.pad.bottom);
  }

  _toX(val) {
    return this.pad.left + ((val - this.xMin) / Math.max(1e-9, this.xMax - this.xMin)) * this._plotW();
  }

  _toY(val) {
    return this.pad.top + (1 - (val - this.yMin) / Math.max(1e-9, this.yMax - this.yMin)) * this._plotH();
  }

  _pointColor(p) {
    if (this.colorBy === "cluster") {
      if (p.cluster_id < 0) return "#64748B";
      return CLUSTER_PALETTE[p.cluster_id % CLUSTER_PALETTE.length];
    }
    if (this.colorBy === "instrument") {
      return INSTRUMENT_COLORS[p.instrument] || "#94A3B8";
    }
    if (this.colorBy === "heuristic") {
      return HEURISTIC_COLORS[p.heuristic_label] || "#94A3B8";
    }
    if (this.colorBy === "raga") {
      return this._ragaColorMap.get(p.raga) || "#94A3B8";
    }
    return "#38BDF8";
  }

  _renderHeaderStats() {
    if (!this.data) return;
    if (this.statsEl) {
      const silTxt =
        this.data.silhouette_score !== null && this.data.silhouette_score !== undefined
          ? `Sil ${this.data.silhouette_score.toFixed(3)}`
          : "Sil —";
      const mLbl = this.data.effective_method === "umap_hdbscan" ? "UMAP+HDBSCAN" : "PCA+Ward";
      this.statsEl.textContent =
        `${mLbl} · ${this.data.n_clips} clips · ${this.data.n_spans} spans · ` +
        `${this.data.n_clusters} clusters · Noise ${this.data.noise_pct.toFixed(1)}% · ${silTxt}`;
    }
    if (this.axisInfoEl) {
      const ax = this.data.axis_info || {};
      const fsTag = ax.feature_space === "pitch_only"
        ? `Pitch-Only (${ax.n_features_used || 19}f)`
        : `All (${ax.n_features_used || 25}f)`;
      if (ax.type === "pca" && ax.pc1_loadings && ax.pc2_loadings) {
        const fmtLoads = (obj) => {
          const p = (obj.positive || []).slice(0, 2).map((d) => `+${d.label}`).join(" ");
          const n = (obj.negative || []).slice(0, 2).map((d) => `-${d.label}`).join(" ");
          return [p, n].filter(Boolean).join(" / ");
        };
        this.axisInfoEl.textContent =
          `${fsTag} · ${ax.x_label}: ${fmtLoads(ax.pc1_loadings)}  |  ${ax.y_label}: ${fmtLoads(ax.pc2_loadings)}`;
      } else {
        this.axisInfoEl.textContent =
          `${fsTag} · ${ax.cluster_embedding_dims || 8}D UMAP (nn=${ax.n_neighbors || 25}) → HDBSCAN (min_cs=${ax.min_cluster_size || 25})`;
      }
    }
  }

  _renderClusterCards() {
    const wrap = this.cardsWrap;
    if (!wrap) return;
    const clusters = (this.data && this.data.clusters) || [];
    if (!clusters.length) {
      wrap.innerHTML = `<span class="pill-empty">Click Run / Refresh to discover gamaka archetypes across cached clips</span>`;
      return;
    }

    wrap.innerHTML = "";
    for (const c of clusters) {
      const card = document.createElement("div");
      const isSelected = this.selectedClusterId === c.cluster_id;
      card.className = "cluster-card" + (c.is_noise ? " noise" : "") + (isSelected ? " active" : "");

      const dotColor = c.is_noise ? "#64748B" : CLUSTER_PALETTE[c.cluster_id % CLUSTER_PALETTE.length];
      const titleText = c.is_noise ? "Noise (-1)" : `Cluster #${c.cluster_id}`;
      const devsHtml = (c.top_deviations || [])
        .slice(0, 3)
        .map((d) => {
          const sign = d.z_score >= 0 ? "+" : "";
          const cls = d.z_score >= 0 ? "pos" : "neg";
          return `<span class="cl-dev-chip ${cls}">${d.label} ${sign}${d.z_score.toFixed(1)}σ</span>`;
        })
        .join("");

      const topHeur = (c.heuristic_breakdown || [])
        .slice(0, 2)
        .map((h) => `${h.label} ${h.pct.toFixed(0)}%`)
        .join(" · ");
      const topInst = (c.instrument_breakdown || [])
        .slice(0, 3)
        .map((i) => `${i.instrument} ${i.pct.toFixed(0)}%`)
        .join(" · ");

      const exBtns = (c.exemplar_ids || [])
        .map((pid, idx) => `<button class="cl-play-btn" type="button" data-exemplar-id="${pid}" title="Jump & audition medoid exemplar #${idx + 1}">▶ #${idx + 1}</button>`)
        .join("");

      card.innerHTML =
        `<div class="cl-card-top">` +
          `<span class="cl-title"><i class="cl-dot" style="background:${dotColor}"></i>${titleText}</span>` +
          `<span class="cl-size">${c.size} (${c.share_pct.toFixed(1)}%)</span>` +
        `</div>` +
        `<div class="cl-devs">${devsHtml}</div>` +
        `<div class="cl-medians">` +
          `Exc ${Math.round(c.median_excursion_cents)}¢ · ${c.median_kampita_hz.toFixed(1)} Hz · ` +
          `Δ ${c.median_net_disp_cents >= 0 ? "+" : ""}${Math.round(c.median_net_disp_cents)}¢ · ${Math.round(c.median_duration_ms)} ms` +
        `</div>` +
        `<div class="cl-meta-line"><span>Heur: ${topHeur || "—"}</span></div>` +
        `<div class="cl-meta-line"><span>Inst: ${topInst || "—"}</span></div>` +
        `<div class="cl-exemplars">${exBtns}</div>`;

      card.addEventListener("click", (ev) => {
        const playBtn = ev.target.closest("[data-exemplar-id]");
        if (playBtn) {
          ev.stopPropagation();
          const pid = Number(playBtn.dataset.exemplarId);
          const pt = this.pointById.get(pid);
          if (pt) {
            this.selectedPointId = pt.id;
            this.render();
            if (this.onSelectSpan) this.onSelectSpan(pt, true);
          }
          return;
        }
        this.selectCluster(c.cluster_id);
      });

      wrap.appendChild(card);
    }
  }

  _getCorePointsForCluster(clusterId, minProb = 0.70) {
    const pts = (this.data && this.data.points) || [];
    return pts.filter((p) => p.cluster_id === clusterId && p.prob >= minProb);
  }

  _renderActiveClusterDetail() {
    if (!this.detailBox) return;
    if (this.selectedClusterId === null || !this.data) {
      this.detailBox.classList.add("hidden");
      return;
    }
    const c = (this.data.clusters || []).find((cl) => cl.cluster_id === this.selectedClusterId);
    if (!c) {
      this.detailBox.classList.add("hidden");
      return;
    }

    this.detailBox.classList.remove("hidden");
    const corePts = this._getCorePointsForCluster(c.cluster_id, 0.70);
    const titleEl = this.detailBox.querySelector("#clBulkTitle");
    if (titleEl) {
      const lbl = c.is_noise ? "Noise (-1)" : `Cluster #${c.cluster_id}`;
      titleEl.textContent = `${lbl} · ${corePts.length} core spans (prob ≥ 0.70)`;
    }
    if (this.bulkLabelSelect && c.heuristic_breakdown && c.heuristic_breakdown.length > 0 && !c.is_noise) {
      const dom = c.heuristic_breakdown[0].label;
      if ([...this.bulkLabelSelect.options].some((o) => o.value === dom)) {
        this.bulkLabelSelect.value = dom;
      }
    }
    if (this.bulkVerifyBtn) {
      this.bulkVerifyBtn.textContent = `Bulk Verify (${corePts.length})`;
      this.bulkVerifyBtn.disabled = this.publicDemo || corePts.length === 0;
      if (this.publicDemo) {
        this.bulkVerifyBtn.title = "Read-only public showcase";
      }
    }
    if (this.bulkLabelSelect) {
      this.bulkLabelSelect.disabled = this.publicDemo;
      if (this.publicDemo) {
        this.bulkLabelSelect.title = "Read-only public showcase";
      }
    }
  }

  async submitBulkVerify() {
    if (this.publicDemo) return;
    if (this.selectedClusterId === null || !this.bulkLabelSelect || !this.data) return;
    const label = this.bulkLabelSelect.value;
    if (!label) return;
    const corePts = this._getCorePointsForCluster(this.selectedClusterId, 0.70);
    if (!corePts.length) return;

    if (this.bulkVerifyBtn) this.bulkVerifyBtn.disabled = true;
    if (this.bulkFeedbackEl) {
      this.bulkFeedbackEl.textContent = `Verifying ${corePts.length} spans as ${label}…`;
      this.bulkFeedbackEl.style.color = "#94A3B8";
    }

    try {
      const payload = {
        items: corePts.map((p) => ({
          clip_id: p.clip_id,
          voice: p.voice,
          t_start: p.t_start,
          t_end: p.t_end,
          predicted_primitive: p.heuristic_label,
        })),
        label,
        cluster_id: this.selectedClusterId,
        source: "cluster_bulk_v0.6",
      };
      const res = await fetch("/api/clusters/bulk_label", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.detail || `HTTP ${res.status}`);

      for (const p of corePts) {
        p.verified_label = label;
      }
      this.render();
      if (this.bulkFeedbackEl) {
        this.bulkFeedbackEl.textContent = `Added ${out.added} verified (${out.skipped || 0} unchanged) · Total ${out.total_verified}`;
        this.bulkFeedbackEl.style.color = "#6EE7B7";
      }
      if (this.onBulkVerified) this.onBulkVerified(out);
    } catch (err) {
      if (this.bulkFeedbackEl) {
        this.bulkFeedbackEl.textContent = `Bulk verify error: ${err.message || err}`;
        this.bulkFeedbackEl.style.color = "#FDA4AF";
      }
    } finally {
      this._renderActiveClusterDetail();
    }
  }

  _hitTest(mouseX, mouseY) {
    const pts = (this.data && this.data.points) || [];
    let best = null;
    let bestDistSq = 100; // 10 px radius
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (this.hideNoise && p.cluster_id < 0) continue;
      const px = this._toX(p.x);
      const py = this._toY(p.y);
      const dx = px - mouseX;
      const dy = py - mouseY;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        best = p;
      }
    }
    return best;
  }

  _bindCanvasEvents() {
    if (!this.canvas) return;

    this.canvas.addEventListener("mousedown", (e) => {
      if (!this.data) return;
      const rect = this.canvas.getBoundingClientRect();
      this._panActive = true;
      this._panMoved = false;
      this._panStartX = e.clientX - rect.left;
      this._panStartY = e.clientY - rect.top;
      this._panOrig = { xMin: this.xMin, xMax: this.xMax, yMin: this.yMin, yMax: this.yMax };
    });

    window.addEventListener("mousemove", (e) => {
      if (!this._panActive || !this._panOrig) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const dxPx = x - this._panStartX;
      const dyPx = y - this._panStartY;
      if (Math.hypot(dxPx, dyPx) > 4) this._panMoved = true;
      if (!this._panMoved) return;

      const dxData = -(dxPx / this._plotW()) * (this._panOrig.xMax - this._panOrig.xMin);
      const dyData = (dyPx / this._plotH()) * (this._panOrig.yMax - this._panOrig.yMin);
      this.xMin = this._panOrig.xMin + dxData;
      this.xMax = this._panOrig.xMax + dxData;
      this.yMin = this._panOrig.yMin + dyData;
      this.yMax = this._panOrig.yMax + dyData;
      this.render();
    });

    window.addEventListener("mouseup", (e) => {
      if (!this._panActive) return;
      const moved = this._panMoved;
      this._panActive = false;
      this._panOrig = null;
      if (!moved && this.canvas) {
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const hit = this._hitTest(x, y);
        if (hit) {
          this.selectedPointId = hit.id;
          this.render();
          if (this.onSelectSpan) this.onSelectSpan(hit, this.autoAudition);
        }
      }
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (this._panActive || !this.data || !this.hoverHud) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const hit = this._hitTest(x, y);
      if (hit !== this.hoveredPoint) {
        this.hoveredPoint = hit;
        this.render();
      }
      if (!hit) {
        this.hoverHud.classList.add("hidden");
        return;
      }

      const clTxt = hit.cluster_id < 0 ? "Noise (-1)" : `Cluster #${hit.cluster_id}`;
      const verTxt = hit.verified_label ? ` · <span style="color:#6EE7B7">✓ ${hit.verified_label}</span>` : "";
      this.hoverHud.innerHTML =
        `<div><strong style="color:${this._pointColor(hit)}">${clTxt}</strong> · ` +
        `<span style="text-transform:capitalize">${hit.instrument}</span> · ${hit.clip_label}</div>` +
        `<div>[${hit.t_start.toFixed(2)}s–${hit.t_end.toFixed(2)}s] · ${hit.heuristic_label}${verTxt} · ` +
        `Exc ${Math.round(hit.excursion_cents)}¢ · ${Math.round(hit.duration_ms)} ms</div>`;
      this.hoverHud.classList.remove("hidden");
      const hudW = this.hoverHud.offsetWidth || 260;
      const left = x + 12 + hudW > this.cssWidth ? Math.max(6, x - hudW - 12) : x + 12;
      const top = Math.max(6, Math.min(this.cssHeight - 52, y - 14));
      this.hoverHud.style.left = `${left}px`;
      this.hoverHud.style.top = `${top}px`;
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoveredPoint = null;
      if (this.hoverHud) this.hoverHud.classList.add("hidden");
      this.render();
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.data) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const factor = e.deltaY > 0 ? 1.18 : 1 / 1.18;
        const fx = Math.max(0, Math.min(1, (x - this.pad.left) / this._plotW()));
        const fy = Math.max(0, Math.min(1, 1 - (y - this.pad.top) / this._plotH()));
        const cx = this.xMin + fx * (this.xMax - this.xMin);
        const cy = this.yMin + fy * (this.yMax - this.yMin);
        const nextW = (this.xMax - this.xMin) * factor;
        const nextH = (this.yMax - this.yMin) * factor;
        this.xMin = cx - fx * nextW;
        this.xMax = this.xMin + nextW;
        this.yMin = cy - fy * nextH;
        this.yMax = this.yMin + nextH;
        this.render();
      },
      { passive: false }
    );
  }

  render() {
    if (!this.canvas || !this.ctx) return;
    const ctx = this.ctx;
    const w = this.cssWidth || 300;
    const h = this.cssHeight || 200;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#090C12";
    ctx.fillRect(0, 0, w, h);

    const pL = this.pad.left;
    const pT = this.pad.top;
    const pW = this._plotW();
    const pH = this._plotH();

    // Subtle grid box
    ctx.strokeStyle = "#1B2538";
    ctx.lineWidth = 1;
    ctx.strokeRect(pL + 0.5, pT + 0.5, pW - 1, pH - 1);

    const pts = (this.data && this.data.points) || [];
    if (!pts.length) {
      ctx.fillStyle = "#64748B";
      ctx.font = '11.5px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Click Run / Refresh to map all cached gamaka spans", pL + pW / 2, pT + pH / 2);
      return;
    }

    // Axis labels
    const ax = (this.data && this.data.axis_info) || {};
    ctx.fillStyle = "#64748B";
    ctx.font = '9.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(ax.x_label || "Dim 1", pL + pW / 2, pT + pH + 8);
    ctx.save();
    ctx.translate(12, pT + pH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "top";
    ctx.fillText(ax.y_label || "Dim 2", 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(pL, pT, pW, pH);
    ctx.clip();

    const hasSelCluster = this.selectedClusterId !== null;
    const rBase = pts.length > 2500 ? 2.4 : pts.length > 900 ? 3.1 : 3.8;

    // Pass 1: noise & non-selected background dots
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (this.hideNoise && p.cluster_id < 0) continue;
      const isFocus = !hasSelCluster || p.cluster_id === this.selectedClusterId;
      if (isFocus && p.cluster_id >= 0) continue;

      const px = this._toX(p.x);
      const py = this._toY(p.y);
      if (px < pL - 6 || px > pL + pW + 6 || py < pT - 6 || py > pT + pH + 6) continue;

      ctx.globalAlpha = p.cluster_id < 0 ? 0.30 : 0.16;
      ctx.fillStyle = this._pointColor(p);
      ctx.beginPath();
      ctx.arc(px, py, p.cluster_id < 0 ? Math.max(1.8, rBase - 0.7) : rBase, 0, Math.PI * 2);
      ctx.fill();
    }

    // Pass 2: active foreground dots + verified emerald rings
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (this.hideNoise && p.cluster_id < 0) continue;
      const isFocus = !hasSelCluster || p.cluster_id === this.selectedClusterId;
      if (!isFocus || p.cluster_id < 0) continue;

      const px = this._toX(p.x);
      const py = this._toY(p.y);
      if (px < pL - 6 || px > pL + pW + 6 || py < pT - 6 || py > pT + pH + 6) continue;

      ctx.globalAlpha = 0.88;
      ctx.fillStyle = this._pointColor(p);
      ctx.beginPath();
      ctx.arc(px, py, hasSelCluster ? rBase + 0.6 : rBase, 0, Math.PI * 2);
      ctx.fill();

      if (p.verified_label) {
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = "#34D399";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(px, py, rBase + 2.0, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Pass 3: selected & hovered highlights
    ctx.globalAlpha = 1.0;
    for (const special of [
      this.selectedPointId !== null ? this.pointById.get(this.selectedPointId) : null,
      this.hoveredPoint,
    ]) {
      if (!special) continue;
      const px = this._toX(special.x);
      const py = this._toY(special.y);
      ctx.fillStyle = this._pointColor(special);
      ctx.strokeStyle = "#F8FAFC";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, rBase + 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }
}

window.GamakaClusterExplorer = GamakaClusterExplorer;

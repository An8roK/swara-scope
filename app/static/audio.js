/**
 * SwaraScope v0.5.0 Synchronized Stem Audio Engine & Active Practice Transport
 *
 * Manages up to 4 synchronized HTML5 <audio> stems (mix, vocal, violin, drone)
 * fetched via /api/clips/{clip_id}/audio?stem=..., routed through a shared
 * AudioContext (MediaElementAudioSourceNode -> GainNode -> destination) with:
 * - preservesPitch = true across 0.5x, 0.65x, 0.75x, 0.85x, 1.0x slow-down
 * - Per-stem Solo (S), Mute (M), and volume sliders
 * - 35 ms inter-stem sync guard on play, pause, seek, speed change & A-B wrap
 * - A-B Loop On/Off + Call & Response silent gap (Off | 1.5s | Match Loop)
 */

class StemAudioEngine {
  constructor() {
    this.stems = ["mix", "vocal", "violin", "drone"];
    this.availableStems = new Set(["mix", "vocal", "violin"]);
    this.elements = {};
    this.sources = {};
    this.gains = {};
    this.audioCtx = null;
    this.graphWired = false;

    this.volumes = { mix: 1.0, vocal: 0.0, violin: 0.0, drone: 0.0 };
    this.muted = { mix: false, vocal: false, violin: false, drone: false };
    this.soloed = { mix: false, vocal: false, violin: false, drone: false };
    this.mixMode = "mix";
    this.playbackRate = 1.0;
    this.isPlaying = false;
    this.inCallResponseGap = false;
    this.duration = 0;

    this.loopStart = null;
    this.loopEnd = null;
    this.loopEnabled = true;
    this.callResponseGapMode = "off"; // "off" | "1.5s" | "match"
    this.currentTime = 0;

    this.onTimeUpdate = null;
    this.onPlayStateChange = null;
    this.onGapStateChange = null;
    this._rafId = null;
    this._gapTimerId = null;
    this._oneShotCallback = null;
    this._lastDriftCheckMs = 0;

    for (const name of this.stems) {
      const el = document.createElement("audio");
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      this._enforcePitchPreservation(el);
      this.elements[name] = el;
    }

    this.primaryStem = "mix";
    this.master = this.elements.mix;
    this.master.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(this.master.duration) && this.master.duration > 0) {
        this.duration = this.master.duration;
      }
    });
    this.master.addEventListener("ended", () => {
      if (this._oneShotCallback) {
        const cb = this._oneShotCallback;
        this._oneShotCallback = null;
        this.pause();
        cb();
        return;
      }
      if (this.hasActiveLoop()) {
        this._handleLoopWrap();
      } else {
        this.pause();
        this.seek(0);
      }
    });
  }

  _normalizeStemKey(stem) {
    return stem === "original" ? "mix" : stem;
  }

  _enforcePitchPreservation(el) {
    el.preservesPitch = true;
    el.webkitPreservesPitch = true;
    el.mozPreservesPitch = true;
  }

  _ensureAudioGraph() {
    if (this.graphWired) return;
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;

    this.audioCtx = new Ctx();
    for (const name of this.stems) {
      const el = this.elements[name];
      const src = this.audioCtx.createMediaElementSource(el);
      const gain = this.audioCtx.createGain();
      gain.gain.value = this._effectiveGain(name);
      src.connect(gain);
      gain.connect(this.audioCtx.destination);
      this.sources[name] = src;
      this.gains[name] = gain;
    }
    this.graphWired = true;
  }

  _activeStemNames() {
    return this.stems.filter((s) => this.availableStems.has(s));
  }

  _effectiveGain(name) {
    if (!this.availableStems.has(name)) return 0.0;
    if (this.muted[name]) return 0.0;
    const anySolo = this._activeStemNames().some((s) => this.soloed[s]);
    if (anySolo) {
      if (!this.soloed[name]) return 0.0;
      return this.volumes[name] > 0.01 ? this.volumes[name] : 1.0;
    }
    return this.volumes[name];
  }

  loadClip(clipId, durationHint = 0, availableStems = null) {
    this.pause();
    this._clearGapTimer();
    this._oneShotCallback = null;
    this.currentTime = 0;
    this.duration = durationHint || 0;

    const avail = Array.isArray(availableStems) && availableStems.length > 0
      ? availableStems.filter((s) => this.stems.includes(s))
      : ["mix", "vocal", "violin"];
    this.availableStems = new Set(avail);
    this.primaryStem = this.availableStems.has("mix") ? "mix" : (avail[0] || "mix");
    this.master = this.elements[this.primaryStem];

    for (const name of this.stems) {
      const el = this.elements[name];
      if (this.availableStems.has(name)) {
        el.src = `/api/clips/${encodeURIComponent(clipId)}/audio?stem=${encodeURIComponent(name)}`;
        el.playbackRate = this.playbackRate;
        this._enforcePitchPreservation(el);
        el.load();
      } else {
        el.removeAttribute("src");
        el.load();
      }
    }
    this._applyGains(true);
    if (this.onTimeUpdate) this.onTimeUpdate(0);
  }

  hasLoop() {
    return (
      this.loopStart !== null &&
      this.loopEnd !== null &&
      this.loopEnd - this.loopStart >= 0.08
    );
  }

  hasActiveLoop() {
    return this.loopEnabled && this.hasLoop();
  }

  setLoopEnabled(enabled) {
    this.loopEnabled = Boolean(enabled);
    if (!this.loopEnabled) {
      this._clearGapTimer();
    }
  }

  setCallResponseGapMode(mode) {
    this.callResponseGapMode = mode === "1.5s" || mode === "match" ? mode : "off";
  }

  setLoop(startS, endS) {
    if (startS === null || endS === null || endS <= startS) {
      this.loopStart = null;
      this.loopEnd = null;
      return;
    }
    this.loopStart = Math.max(0, startS);
    this.loopEnd = this.duration > 0 ? Math.min(this.duration, endS) : endS;
  }

  clearLoop() {
    this._clearGapTimer();
    this.loopStart = null;
    this.loopEnd = null;
  }

  setPlaybackRate(rate) {
    this.playbackRate = Number(rate) || 1.0;
    const refT = this.master ? (this.master.currentTime || this.currentTime) : this.currentTime;
    for (const name of this._activeStemNames()) {
      const el = this.elements[name];
      this._enforcePitchPreservation(el);
      el.playbackRate = this.playbackRate;
      if (name !== this.primaryStem && el.readyState >= 2 && Math.abs(el.currentTime - refT) > 0.035) {
        try {
          el.currentTime = refT;
        } catch (_) {}
      }
    }
  }

  setMixMode(mode) {
    const m = this._normalizeStemKey(mode);
    this.mixMode = m;
    for (const s of this.stems) {
      this.muted[s] = false;
      this.soloed[s] = false;
    }
    if (m === "mix") {
      this.volumes = { mix: 1.0, vocal: 0.0, violin: 0.0, drone: 0.0 };
    } else if (m === "vocal") {
      this.volumes = { mix: 0.0, vocal: 1.0, violin: 0.0, drone: 0.0 };
    } else if (m === "violin") {
      this.volumes = { mix: 0.0, vocal: 0.0, violin: 1.0, drone: 0.0 };
    } else if (m === "duet") {
      this.volumes = { mix: 0.0, vocal: 0.9, violin: 0.9, drone: 0.0 };
    }
    this._applyGains(false);
    return { ...this.volumes, original: this.volumes.mix };
  }

  setStemVolume(stem, value) {
    const key = this._normalizeStemKey(stem);
    const clamped = Math.max(0, Math.min(1, Number(value)));
    if (!(key in this.volumes)) return;
    this.volumes[key] = clamped;
    this._applyGains(false);
  }

  toggleMute(stem) {
    const key = this._normalizeStemKey(stem);
    if (!(key in this.muted)) return false;
    this.muted[key] = !this.muted[key];
    this._applyGains(false);
    return this.muted[key];
  }

  toggleSolo(stem) {
    const key = this._normalizeStemKey(stem);
    if (!(key in this.soloed)) return false;
    this.soloed[key] = !this.soloed[key];
    this._applyGains(false);
    return this.soloed[key];
  }

  _applyGains(immediate = false) {
    if (this.graphWired && this.audioCtx) {
      const now = this.audioCtx.currentTime;
      for (const name of this.stems) {
        const target = this._effectiveGain(name);
        const g = this.gains[name].gain;
        if (immediate) {
          g.cancelScheduledValues(now);
          g.setValueAtTime(target, now);
        } else {
          g.setTargetAtTime(target, now, 0.015);
        }
      }
    } else {
      for (const name of this.stems) {
        this.elements[name].volume = this._effectiveGain(name);
      }
    }
  }

  _syncSecondaryStems(refT, thresholdS = 0.035) {
    for (const name of this._activeStemNames()) {
      if (name === this.primaryStem) continue;
      const slave = this.elements[name];
      if (slave.readyState >= 2 && Math.abs((slave.currentTime || 0) - refT) > thresholdS) {
        try {
          slave.currentTime = refT;
        } catch (_) {}
      }
    }
  }

  seek(timeS) {
    const maxT = this.duration > 0 ? this.duration : 1e6;
    const clamped = Math.max(0, Math.min(maxT, Number(timeS) || 0));
    this.currentTime = clamped;
    for (const name of this._activeStemNames()) {
      const el = this.elements[name];
      try {
        if (Math.abs((el.currentTime || 0) - clamped) > 0.005) {
          el.currentTime = clamped;
        }
      } catch (_) {}
    }
    if (this.onTimeUpdate) this.onTimeUpdate(clamped);
  }

  async play(oneShotEndCallback = null) {
    this._clearGapTimer();
    this._oneShotCallback = oneShotEndCallback;
    this._ensureAudioGraph();
    if (this.audioCtx && this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    if (this.hasActiveLoop() || oneShotEndCallback) {
      if (
        this.loopStart !== null &&
        this.loopEnd !== null &&
        (this.currentTime < this.loopStart || this.currentTime >= this.loopEnd - 0.02)
      ) {
        this.seek(this.loopStart);
      }
    } else if (this.duration > 0 && this.currentTime >= this.duration - 0.05) {
      this.seek(0);
    }

    const startTime = this.currentTime;
    const active = this._activeStemNames();
    for (const name of active) {
      const el = this.elements[name];
      this._enforcePitchPreservation(el);
      el.playbackRate = this.playbackRate;
      try {
        el.currentTime = startTime;
      } catch (_) {}
    }

    this._applyGains(true);
    const promises = active.map((name) => this.elements[name].play().catch(() => {}));
    await Promise.all(promises);

    this.isPlaying = true;
    if (this.onPlayStateChange) this.onPlayStateChange(true);
    this._startRafLoop();
  }

  pause() {
    this._clearGapTimer();
    this._oneShotCallback = null;
    const refT = this.master ? (this.master.currentTime || this.currentTime) : this.currentTime;
    for (const name of this._activeStemNames()) {
      this.elements[name].pause();
    }
    this._syncSecondaryStems(refT, 0.005);
    this.isPlaying = false;
    this._stopRafLoop();
    if (this.onPlayStateChange) this.onPlayStateChange(false);
  }

  togglePlay() {
    if (this.isPlaying || this.inCallResponseGap) {
      this.pause();
    } else {
      this.play();
    }
  }

  _clearGapTimer() {
    if (this._gapTimerId !== null) {
      clearTimeout(this._gapTimerId);
      this._gapTimerId = null;
    }
    if (this.inCallResponseGap) {
      this.inCallResponseGap = false;
      if (this.onGapStateChange) this.onGapStateChange(false, 0);
    }
  }

  _handleLoopWrap() {
    if (!this.hasLoop()) return;
    let gapSec = 0;
    if (this.callResponseGapMode === "1.5s") {
      gapSec = 1.5;
    } else if (this.callResponseGapMode === "match") {
      gapSec = Math.max(0.5, (this.loopEnd - this.loopStart) / Math.max(0.25, this.playbackRate));
    }

    if (gapSec <= 0) {
      this.seek(this.loopStart);
      this._syncSecondaryStems(this.loopStart, 0.005);
      return;
    }

    // Pause silently at B for Call & Response sing-back gap, then resume at A
    for (const name of this._activeStemNames()) {
      this.elements[name].pause();
    }
    this._stopRafLoop();
    this.inCallResponseGap = true;
    if (this.onGapStateChange) this.onGapStateChange(true, gapSec);

    this._gapTimerId = window.setTimeout(() => {
      this._gapTimerId = null;
      this.inCallResponseGap = false;
      if (this.onGapStateChange) this.onGapStateChange(false, 0);
      if (!this.isPlaying) return;
      this.seek(this.loopStart);
      this.play();
    }, Math.round(gapSec * 1000));
  }

  _startRafLoop() {
    this._stopRafLoop();
    const tick = (nowMs) => {
      if (!this.isPlaying || this.inCallResponseGap) return;
      const t = this.master ? (this.master.currentTime || 0) : 0;
      this.currentTime = t;

      // One-shot Call & Response playback completion
      if (this._oneShotCallback && this.loopEnd !== null && t >= this.loopEnd) {
        const cb = this._oneShotCallback;
        this._oneShotCallback = null;
        this.pause();
        cb();
        return;
      }

      // A-B loop wrap (with optional Call & Response gap)
      if (this.hasActiveLoop() && t >= this.loopEnd) {
        this._handleLoopWrap();
        if (this.inCallResponseGap) return;
      }

      // Periodic 35 ms inter-stem sync guard across slowed playback rates
      if (nowMs - this._lastDriftCheckMs > 160) {
        this._lastDriftCheckMs = nowMs;
        const refT = this.master ? (this.master.currentTime || 0) : 0;
        this._syncSecondaryStems(refT, 0.035);
      }

      if (this.onTimeUpdate) this.onTimeUpdate(this.currentTime);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _stopRafLoop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }
}

window.StemAudioEngine = StemAudioEngine;

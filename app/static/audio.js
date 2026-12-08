/**
 * SwaraScope Synchronized Stem Audio Engine
 *
 * Uses three synchronized HTML5 <audio> elements (original, vocal, violin) routed
 * through Web Audio GainNodes with preservesPitch = true (and webkitPreservesPitch)
 * so 0.5x and 0.75x slow-down preserves exact microtonal pitch without dropping an octave.
 */

class StemAudioEngine {
  constructor() {
    this.stems = ["original", "vocal", "violin"];
    this.elements = {};
    this.sources = {};
    this.gains = {};
    this.audioCtx = null;
    this.graphWired = false;

    this.volumes = { original: 1.0, vocal: 0.0, violin: 0.0 };
    this.mixMode = "original";
    this.playbackRate = 1.0;
    this.isPlaying = false;
    this.duration = 0;

    this.loopStart = null;
    this.loopEnd = null;
    this.currentTime = 0;

    this.onTimeUpdate = null;
    this.onPlayStateChange = null;
    this._rafId = null;
    this._lastDriftCheckMs = 0;

    for (const name of this.stems) {
      const el = document.createElement("audio");
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      this._enforcePitchPreservation(el);
      this.elements[name] = el;
    }

    this.master = this.elements.original;
    this.master.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(this.master.duration) && this.master.duration > 0) {
        this.duration = this.master.duration;
      }
    });
    this.master.addEventListener("ended", () => {
      if (this.hasLoop()) {
        this.seek(this.loopStart);
        this.play();
      } else {
        this.pause();
        this.seek(0);
      }
    });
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
      gain.gain.value = this.volumes[name];
      src.connect(gain);
      gain.connect(this.audioCtx.destination);
      this.sources[name] = src;
      this.gains[name] = gain;
    }
    this.graphWired = true;
  }

  loadClip(clipId, durationHint = 0) {
    this.pause();
    this.currentTime = 0;
    this.duration = durationHint || 0;

    for (const name of this.stems) {
      const el = this.elements[name];
      el.src = `/api/clips/${encodeURIComponent(clipId)}/audio/${name}`;
      el.playbackRate = this.playbackRate;
      this._enforcePitchPreservation(el);
      el.load();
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
    this.loopStart = null;
    this.loopEnd = null;
  }

  setPlaybackRate(rate) {
    this.playbackRate = Number(rate) || 1.0;
    for (const name of this.stems) {
      const el = this.elements[name];
      this._enforcePitchPreservation(el);
      el.playbackRate = this.playbackRate;
    }
  }

  setMixMode(mode) {
    this.mixMode = mode;
    if (mode === "original") {
      this.volumes = { original: 1.0, vocal: 0.0, violin: 0.0 };
    } else if (mode === "vocal") {
      this.volumes = { original: 0.0, vocal: 1.0, violin: 0.0 };
    } else if (mode === "violin") {
      this.volumes = { original: 0.0, vocal: 0.0, violin: 1.0 };
    } else if (mode === "duet") {
      this.volumes = { original: 0.0, vocal: 0.9, violin: 0.9 };
    }
    this._applyGains(false);
    return { ...this.volumes };
  }

  setStemVolume(stem, value) {
    const clamped = Math.max(0, Math.min(1, Number(value)));
    if (!(stem in this.volumes)) return;
    this.volumes[stem] = clamped;
    this._applyGains(false);
  }

  _applyGains(immediate = false) {
    if (this.graphWired && this.audioCtx) {
      const now = this.audioCtx.currentTime;
      for (const name of this.stems) {
        const g = this.gains[name].gain;
        if (immediate) {
          g.cancelScheduledValues(now);
          g.setValueAtTime(this.volumes[name], now);
        } else {
          g.setTargetAtTime(this.volumes[name], now, 0.015);
        }
      }
    } else {
      for (const name of this.stems) {
        this.elements[name].volume = this.volumes[name];
      }
    }
  }

  seek(timeS) {
    const maxT = this.duration > 0 ? this.duration : 1e6;
    const clamped = Math.max(0, Math.min(maxT, Number(timeS) || 0));
    this.currentTime = clamped;
    for (const name of this.stems) {
      const el = this.elements[name];
      try {
        if (Math.abs((el.currentTime || 0) - clamped) > 0.005) {
          el.currentTime = clamped;
        }
      } catch (_) {
        // Ignore seek errors while media metadata is still initializing
      }
    }
    if (this.onTimeUpdate) this.onTimeUpdate(clamped);
  }

  async play() {
    this._ensureAudioGraph();
    if (this.audioCtx && this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    if (this.hasLoop()) {
      if (this.currentTime < this.loopStart || this.currentTime >= this.loopEnd - 0.02) {
        this.seek(this.loopStart);
      }
    } else if (this.duration > 0 && this.currentTime >= this.duration - 0.05) {
      this.seek(0);
    }

    const startTime = this.currentTime;
    for (const name of this.stems) {
      const el = this.elements[name];
      this._enforcePitchPreservation(el);
      el.playbackRate = this.playbackRate;
      try {
        el.currentTime = startTime;
      } catch (_) {}
    }

    this._applyGains(true);
    const promises = this.stems.map((name) =>
      this.elements[name].play().catch(() => {})
    );
    await Promise.all(promises);

    this.isPlaying = true;
    if (this.onPlayStateChange) this.onPlayStateChange(true);
    this._startRafLoop();
  }

  pause() {
    for (const name of this.stems) {
      this.elements[name].pause();
    }
    this.isPlaying = false;
    this._stopRafLoop();
    if (this.onPlayStateChange) this.onPlayStateChange(false);
  }

  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  _startRafLoop() {
    this._stopRafLoop();
    const tick = (nowMs) => {
      if (!this.isPlaying) return;
      const t = this.master.currentTime || 0;
      this.currentTime = t;

      // Seamless loop wrapping when an active loop region is set
      if (this.hasLoop() && t >= this.loopEnd) {
        this.seek(this.loopStart);
      }

      // Periodically correct inter-stem drift (> 35 ms) across slowed playback rates
      if (nowMs - this._lastDriftCheckMs > 180) {
        this._lastDriftCheckMs = nowMs;
        const refT = this.master.currentTime || 0;
        for (const name of this.stems) {
          if (name === "original") continue;
          const slave = this.elements[name];
          if (slave.readyState >= 2 && Math.abs(slave.currentTime - refT) > 0.035) {
            try {
              slave.currentTime = refT;
            } catch (_) {}
          }
        }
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

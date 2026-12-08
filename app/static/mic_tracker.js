/**
 * SwaraScope Live Mic Pitch Tracker (Pure-JS YIN, 20 ms hop)
 *
 * Captures raw microphone audio (AEC/NS/AGC disabled for musical fidelity) via
 * Web Audio AnalyserNode (fftSize = 2048), runs YIN with parabolic refinement
 * and RMS voicing gating, and emits tonic-relative cents and velocity at ~50 Hz.
 */

class LiveMicTracker {
  constructor() {
    this.stream = null;
    this.audioCtx = null;
    this.source = null;
    this.analyser = null;
    this.buffer = null;

    this.isRecording = false;
    this.hopMs = 20.0;
    this.userTonicHz = 138.59;
    this.rmsGate = 0.014;
    this.yinThreshold = 0.15;
    this.minHz = 70.0;
    this.maxHz = 1200.0;

    this._timerId = null;
    this._startWallMs = 0;
    this._prevCents = null;
    this.userCents = [];
    this.tracePoints = []; // [{ elapsedSec, c, dc_dt }]

    this.onFrame = null;
    this.onError = null;
  }

  setTonicHz(hz) {
    if (Number.isFinite(hz) && hz > 40 && hz < 1500) {
      this.userTonicHz = hz;
    }
  }

  async start(tonicHz = null) {
    if (tonicHz) this.setTonicHz(tonicHz);
    if (this.isRecording) return;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error("Microphone API (getUserMedia) is unavailable in this browser context.");
      if (this.onError) this.onError(err);
      throw err;
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.audioCtx = new Ctx();
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    this.source = this.audioCtx.createMediaStreamSource(this.stream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyser.smoothingTimeConstant = 0;
    this.source.connect(this.analyser);
    this.buffer = new Float32Array(this.analyser.fftSize);

    this.userCents = [];
    this.tracePoints = [];
    this._prevCents = null;
    this._startWallMs = performance.now();
    this.isRecording = true;

    this._timerId = window.setInterval(() => this._sampleFrame(), this.hopMs);
  }

  stop() {
    if (this._timerId !== null) {
      clearInterval(this._timerId);
      this._timerId = null;
    }
    this.isRecording = false;

    if (this.source) {
      try {
        this.source.disconnect();
      } catch (_) {}
      this.source = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.analyser = null;

    return {
      userCents: [...this.userCents],
      tracePoints: [...this.tracePoints],
      hopMs: this.hopMs,
    };
  }

  _sampleFrame() {
    if (!this.isRecording || !this.analyser || !this.buffer || !this.audioCtx) return;
    this.analyser.getFloatTimeDomainData(this.buffer);

    const sr = this.audioCtx.sampleRate || 44100;
    const elapsedSec = (performance.now() - this._startWallMs) / 1000.0;

    // RMS energy gate
    let sumSq = 0;
    for (let i = 0; i < this.buffer.length; i++) {
      const s = this.buffer[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / this.buffer.length);

    let f0Hz = null;
    let cents = null;
    let velCps = null;

    if (rms >= this.rmsGate) {
      f0Hz = this._estimateYinPitch(this.buffer, sr);
      if (f0Hz !== null && f0Hz >= this.minHz && f0Hz <= this.maxHz) {
        cents = 1200.0 * Math.log2(f0Hz / this.userTonicHz);
        if (this._prevCents !== null && Math.abs(cents - this._prevCents) <= 260) {
          velCps = (cents - this._prevCents) / (this.hopMs / 1000.0);
        } else {
          velCps = 0.0;
        }
      }
    }

    this._prevCents = cents;
    this.userCents.push(cents !== null ? Number(cents.toFixed(2)) : null);
    if (cents !== null) {
      this.tracePoints.push({
        elapsedSec,
        c: cents,
        dc_dt: velCps !== null ? velCps : 0.0,
      });
    }

    if (this.onFrame) {
      this.onFrame({
        elapsedSec,
        f0Hz,
        cents,
        velCps,
        rms,
      });
    }
  }

  _estimateYinPitch(buf, sampleRate) {
    const halfLen = buf.length >> 1;
    const tauMin = Math.max(2, Math.floor(sampleRate / this.maxHz));
    const tauMax = Math.min(halfLen - 2, Math.ceil(sampleRate / this.minHz));
    if (tauMax <= tauMin + 2) return null;

    const diff = new Float32Array(tauMax + 2);
    for (let tau = tauMin; tau <= tauMax + 1; tau++) {
      let sum = 0;
      for (let i = 0; i < halfLen; i++) {
        const delta = buf[i] - buf[i + tau];
        sum += delta * delta;
      }
      diff[tau] = sum;
    }

    // Cumulative mean normalized difference function (CMNDF)
    const cmndf = new Float32Array(tauMax + 2);
    cmndf[0] = 1.0;
    let runningSum = 0.0;
    for (let tau = 1; tau <= tauMax + 1; tau++) {
      runningSum += diff[tau];
      cmndf[tau] = runningSum > 1e-12 ? (diff[tau] * tau) / runningSum : 1.0;
    }

    // Absolute threshold search for first local minimum below yinThreshold
    let bestTau = -1;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      if (cmndf[tau] < this.yinThreshold) {
        while (tau + 1 <= tauMax && cmndf[tau + 1] < cmndf[tau]) {
          tau++;
        }
        bestTau = tau;
        break;
      }
    }

    if (bestTau < 0) {
      // Fallback to global minimum only if strongly periodic (< 0.25)
      let minVal = 1.0;
      let minIdx = -1;
      for (let tau = tauMin; tau <= tauMax; tau++) {
        if (cmndf[tau] < minVal) {
          minVal = cmndf[tau];
          minIdx = tau;
        }
      }
      if (minVal > 0.25 || minIdx < 0) return null;
      bestTau = minIdx;
    }

    // Parabolic interpolation around bestTau
    let refinedTau = bestTau;
    if (bestTau > tauMin && bestTau < tauMax) {
      const y0 = cmndf[bestTau - 1];
      const y1 = cmndf[bestTau];
      const y2 = cmndf[bestTau + 1];
      const denom = y0 - 2.0 * y1 + y2;
      if (Math.abs(denom) > 1e-12) {
        const shift = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
        refinedTau = bestTau + shift;
      }
    }

    return refinedTau > 0 ? sampleRate / refinedTau : null;
  }
}

window.LiveMicTracker = LiveMicTracker;

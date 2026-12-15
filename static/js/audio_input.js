// Local-only Web Audio API feature extractor matching Audio Dream Lab (audio_dream_lab.html).
// Audio files are decoded and analyzed strictly in the browser — bytes are never uploaded.

const AUDIO_EXT_RE = /\.(mp3|wav|ogg|oga|opus|flac|m4a|aac|weba|webm|aif|aiff)$/i;

function clamp01(v) {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
}

function bandMean(spectrum, sampleRate, minHz, maxHz) {
  const binHz = sampleRate / (spectrum.length * 2);
  const start = Math.max(1, Math.floor(minHz / binHz));
  const end = Math.min(spectrum.length - 1, Math.ceil(maxHz / binHz));
  let total = 0;
  let count = 0;
  for (let i = start; i <= end; i++) {
    total += spectrum[i];
    count++;
  }
  return count ? total / count / 255 : 0;
}

export function isAudioFile(file) {
  if (!file) return false;
  if (typeof file.type === "string" && file.type.startsWith("audio/")) return true;
  return AUDIO_EXT_RE.test(file.name || "");
}

export function describeAudioSample(sample) {
  if (!sample) {
    return { tag: "STANDBY", label: "Ready — press play" };
  }
  if (sample.activation >= 0.72) return { tag: "SURGE", label: "High simulated activation" };
  if (sample.activation >= 0.50) return { tag: "RISING", label: "Activation building" };
  if (sample.flux >= 0.48) return { tag: "SHIFT", label: "Rapid spectral change" };
  if (sample.low >= 0.35) return { tag: "PULSE", label: "Low-band energy present" };
  if (sample.high >= 0.25) return { tag: "GLIMMER", label: "High-band texture present" };
  return { tag: "DRIFT", label: "Low activity" };
}

export class LocalAudioAnalyzer {
  constructor(audioEl) {
    this.player = audioEl;
    this.ctx = null;
    this.analyser = null;
    this.source = null;
    this.spectrum = null;
    this.waveform = null;
    this.prevSpectrum = null;
    this.activation = 0;
    this.objectUrl = null;
    this.fileName = "";
    this.lastSample = null;
  }

  async ensureGraph() {
    if (!this.player) throw new Error("Audio element missing.");
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) throw new Error("This browser does not support Web Audio analysis.");
      this.ctx = new AudioCtx();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0.55;
      this.source = this.ctx.createMediaElementSource(this.player);
      this.source.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
      this.spectrum = new Uint8Array(this.analyser.frequencyBinCount);
      this.waveform = new Uint8Array(this.analyser.fftSize);
      this.prevSpectrum = new Uint8Array(this.analyser.frequencyBinCount);
    }
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
  }

  loadFile(file) {
    if (!this.player) return;
    this.player.pause();
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
    this.objectUrl = URL.createObjectURL(file);
    this.fileName = file.name || "audio";
    this.activation = 0;
    this.lastSample = null;
    if (this.prevSpectrum) this.prevSpectrum.fill(0);
    this._hasPrev = false;
    this.player.src = this.objectUrl;
    this.player.load();
  }

  clear() {
    if (this.player) {
      this.player.pause();
      this.player.removeAttribute("src");
      this.player.load();
    }
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
    this.fileName = "";
    this.activation = 0;
    this.lastSample = null;
    this._hasPrev = false;
  }

  isPlaying() {
    return Boolean(this.player && this.objectUrl && !this.player.paused && !this.player.ended && this.analyser);
  }

  readFeatures() {
    if (!this.analyser || !this.ctx || !this.spectrum || !this.waveform) return null;
    this.analyser.getByteFrequencyData(this.spectrum);
    this.analyser.getByteTimeDomainData(this.waveform);

    let sq = 0;
    for (let i = 0; i < this.waveform.length; i++) {
      const s = (this.waveform[i] - 128) / 128;
      sq += s * s;
    }
    const rms = Math.sqrt(sq / this.waveform.length);
    const energy = clamp01(rms * 3.2);
    const sr = this.ctx.sampleRate || 44100;
    const low = bandMean(this.spectrum, sr, 30, 200);
    const mid = bandMean(this.spectrum, sr, 200, 2000);
    const high = bandMean(this.spectrum, sr, 2000, 8000);

    let fluxSum = 0;
    if (this._hasPrev) {
      for (let i = 1; i < this.spectrum.length; i++) {
        const diff = this.spectrum[i] - this.prevSpectrum[i];
        if (diff > 0) fluxSum += diff;
      }
    }
    const flux = clamp01(fluxSum / Math.max(1, this.spectrum.length - 1) / 16);
    this.prevSpectrum.set(this.spectrum);
    this._hasPrev = true;

    const target = clamp01(energy * 0.46 + flux * 0.34 + low * 0.20);
    this.activation = clamp01(this.activation * 0.88 + target * 0.12);
    this.lastSample = {
      time: this.player.currentTime || 0,
      energy,
      low,
      mid,
      high,
      flux,
      activation: this.activation,
    };
    return this.lastSample;
  }
}

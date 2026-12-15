// Optional Web Audio API neuro-sonification (muted by default).
// Maps EEG oscillation bands into a soft harmonic pad and spikes/events into gentle tones.

const PENTATONIC_HZ = [110.0, 130.81, 146.83, 164.81, 196.0, 220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25];

export class NeuroSonifier {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.master = null;
    this.voices = [];
    this._lastPing = 0;
  }

  toggle() {
    return this.enabled ? this.stop() : this.start();
  }

  start() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.0001;
      const filter = this.ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.value = 1100;
      this.master.connect(filter);
      filter.connect(this.ctx.destination);

      // 5 soft sine drones for delta, theta, alpha, beta, gamma
      const freqs = [110.0, 164.81, 220.0, 293.66, 392.0];
      this.voices = freqs.map((f) => {
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = f;
        gain.gain.value = 0.0;
        osc.connect(gain);
        gain.connect(this.master);
        osc.start();
        return { osc, gain, base: f };
      });
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
    this.master.gain.setTargetAtTime(0.08, this.ctx.currentTime, 0.25);
    this.enabled = true;
    return true;
  }

  stop() {
    this.enabled = false;
    if (this.ctx && this.master) {
      this.master.gain.setTargetAtTime(0.0001, this.ctx.currentTime, 0.15);
    }
    return false;
  }

  update(bio, ai) {
    if (!this.enabled || !this.ctx || !bio) return;
    const now = this.ctx.currentTime;
    const b = bio.oscillation_bands || {};
    const vals = [b.delta || 0, b.theta || 0, b.alpha || 0, b.beta || 0, b.gamma || 0];
    const detuneShift = ai && Number.isFinite(ai.loss) ? Math.max(-18, Math.min(18, (3.0 - ai.loss) * 5)) : 0;
    this.voices.forEach((v, i) => {
      const targetGain = Math.min(0.32, vals[i] * 0.45);
      v.gain.gain.setTargetAtTime(targetGain, now, 0.18);
      v.osc.detune.setTargetAtTime(detuneShift * (i === 2 ? 1 : 0.4), now, 0.3);
    });
    if ((bio.spike_count || 0) > 28 && now - this._lastPing > 0.24) {
      this._lastPing = now;
      const idx = Math.floor(Math.random() * PENTATONIC_HZ.length);
      this.ping(PENTATONIC_HZ[idx] * 2, 0.035, 0.18);
    }
  }

  ping(freq = 523.25, volume = 0.06, duration = 0.3) {
    if (!this.enabled || !this.ctx || !this.master) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(freq, now);
    g.gain.setValueAtTime(0.0001, now);
    g.gain.exponentialRampToValueAtTime(volume, now + 0.015);
    g.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(g);
    g.connect(this.master);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }
}

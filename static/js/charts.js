// High-FPS, zero-dependency HiDPI Canvas2D visualization library for Neural-Sim v2.

const DPR = () => Math.min(window.devicePixelRatio || 1, 2);

export function prepCanvas(canvas, fallbackW = 300, fallbackH = 120) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const w = Math.floor(rect.width || canvas.clientWidth || fallbackW);
  const h = Math.floor(rect.height || canvas.clientHeight || fallbackH);
  if (w < 8 || h < 8) return null;
  const dpr = DPR();
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function drawSparkline(canvas, dataA, dataB = null, opts = {}) {
  const c = prepCanvas(canvas, 200, 42);
  if (!c) return;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);

  const colorA = opts.colorA || "#38d9f5";
  const colorB = opts.colorB || "#ff8b4a";
  const pad = 3;

  const plot = (arr, color, fill) => {
    const vals = (arr || []).filter(Number.isFinite);
    if (vals.length < 2) return;
    let mn = Math.min(...vals);
    let mx = Math.max(...vals);
    if (mx - mn < 1e-8) { mn -= 0.5; mx += 0.5; }
    const stepX = (w - pad * 2) / Math.max(1, vals.length - 1);

    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - ((v - mn) / (mx - mn)) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = opts.lineWidth || 1.6;
    ctx.lineJoin = "round";
    ctx.stroke();

    if (fill) {
      ctx.lineTo(pad + (vals.length - 1) * stepX, h - pad);
      ctx.lineTo(pad, h - pad);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, color + "38");
      grad.addColorStop(1, color + "02");
      ctx.fillStyle = grad;
      ctx.fill();
    }
  };

  if (dataB && dataB.length >= 2) plot(dataB, colorB, false);
  plot(dataA, colorA, true);
}

export function drawLineChart(canvas, datasets, opts = {}) {
  const c = prepCanvas(canvas, 500, 170);
  if (!c) return;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);

  const padL = opts.padL ?? 46;
  const padR = opts.dualAxis ? 46 : 14;
  const padT = 18;
  const padB = 22;
  const pw = Math.max(20, w - padL - padR);
  const ph = Math.max(20, h - padT - padB);

  // Subtle horizontal grid
  ctx.strokeStyle = "rgba(148, 180, 232, 0.09)";
  ctx.lineWidth = 1;
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillStyle = "#6f809e";

  const leftSets = datasets.filter((d) => !d.rightAxis);
  const rightSets = datasets.filter((d) => d.rightAxis);

  const rangeOf = (sets) => {
    let mn = Infinity, mx = -Infinity;
    for (const s of sets) {
      for (const v of (s.data || [])) {
        if (Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
    }
    if (!Number.isFinite(mn)) return [0, 1];
    if (mx - mn < 1e-6) return [mn - 0.5, mx + 0.5];
    const margin = (mx - mn) * 0.08;
    return [mn - margin, mx + margin];
  };

  const [lMin, lMax] = opts.yRange || rangeOf(leftSets.length ? leftSets : datasets);
  const [rMin, rMax] = rangeOf(rightSets);

  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const y = padT + ph * (1 - t);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();

    const lv = lMin + t * (lMax - lMin);
    ctx.textAlign = "right";
    ctx.fillStyle = "#6f809e";
    ctx.fillText(Math.abs(lv) < 0.01 && lv !== 0 ? lv.toExponential(1) : lv.toFixed(lv >= 100 ? 0 : 2), padL - 6, y + 3);

    if (opts.dualAxis && rightSets.length) {
      const rv = rMin + t * (rMax - rMin);
      ctx.textAlign = "left";
      ctx.fillStyle = "#ff8b4a99";
      ctx.fillText(rv.toFixed(rv >= 100 ? 0 : 1), padL + pw + 6, y + 3);
    }
  }

  let maxLen = 0;
  for (const s of datasets) maxLen = Math.max(maxLen, (s.data || []).length);
  if (maxLen < 2) {
    ctx.textAlign = "center";
    ctx.fillStyle = "#6f809e";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(opts.emptyText || "Awaiting live telemetry…", padL + pw / 2, padT + ph / 2);
    return;
  }

  datasets.forEach((ds) => {
    const arr = ds.data || [];
    if (arr.length < 2) return;
    const [mn, mx] = ds.rightAxis && opts.dualAxis ? [rMin, rMax] : [lMin, lMax];
    ctx.beginPath();
    let started = false;
    arr.forEach((v, i) => {
      if (!Number.isFinite(v)) { started = false; return; }
      const x = padL + (i / Math.max(1, maxLen - 1)) * pw;
      const y = padT + ph * (1 - (v - mn) / (mx - mn));
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = ds.color || "#38d9f5";
    ctx.lineWidth = ds.width || 1.9;
    ctx.setLineDash(ds.dash || []);
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.setLineDash([]);

    if (ds.fill && started) {
      const lastX = padL + ((arr.length - 1) / Math.max(1, maxLen - 1)) * pw;
      ctx.lineTo(lastX, padT + ph);
      ctx.lineTo(padL, padT + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
      grad.addColorStop(0, (ds.color || "#38d9f5") + "2b");
      grad.addColorStop(1, (ds.color || "#38d9f5") + "00");
      ctx.fillStyle = grad;
      ctx.fill();
    }
  });

  // Compact top legend
  let lx = padL;
  ctx.font = '10px "Inter", sans-serif';
  ctx.textAlign = "left";
  datasets.forEach((ds) => {
    if (!ds.label) return;
    ctx.fillStyle = ds.color || "#38d9f5";
    ctx.fillRect(lx, 5, 10, 3);
    ctx.fillStyle = "#a9b8d4";
    ctx.fillText(ds.label, lx + 14, 10);
    lx += ctx.measureText(ds.label).width + 28;
  });

  ctx.fillStyle = "#6f809e";
  ctx.font = '9.5px "JetBrains Mono", monospace';
  ctx.textAlign = "left";
  ctx.fillText("0", padL, h - 6);
  ctx.textAlign = "right";
  ctx.fillText(`${maxLen} pts`, padL + pw, h - 6);
}

// ── 10-Channel Scrolling EEG Oscilloscope ──────────────────────────
const EEG_LABELS = ["Fp1", "F3", "P3", "T7", "O1", "Fp2", "P4", "T8", "O2", "Cz"];
const EEG_COLORS = ["#ff8b4a", "#ff9e5e", "#34d399", "#38bdf8", "#c084fc", "#f6c46e", "#2dd4bf", "#60a5fa", "#a78bfa", "#fbbf24"];

export class EEGScope {
  constructor(maxCols = 220) {
    this.maxCols = maxCols;
    this.channels = Array.from({ length: 10 }, () => []);
    this.gain = 1.0;
  }
  push(vals) {
    if (!Array.isArray(vals) || vals.length < 10) return;
    for (let i = 0; i < 10; i++) {
      this.channels[i].push(Number(vals[i]) || 0);
      if (this.channels[i].length > this.maxCols) this.channels[i].shift();
    }
  }
  draw(canvas) {
    const c = prepCanvas(canvas, 560, 220);
    if (!c) return;
    const { ctx, w, h } = c;
    ctx.clearRect(0, 0, w, h);
    const padL = 34;
    const rowH = h / 10;
    ctx.font = '9.5px "JetBrains Mono", monospace';
    for (let ch = 0; ch < 10; ch++) {
      const cy = rowH * (ch + 0.5);
      ctx.strokeStyle = "rgba(148,180,232,0.06)";
      ctx.beginPath(); ctx.moveTo(padL, cy); ctx.lineTo(w, cy); ctx.stroke();
      ctx.fillStyle = EEG_COLORS[ch];
      ctx.textAlign = "right";
      ctx.fillText(EEG_LABELS[ch], padL - 6, cy + 3);

      const arr = this.channels[ch];
      if (arr.length < 2) continue;
      const dx = (w - padL - 6) / (this.maxCols - 1);
      const xOff = padL + (this.maxCols - arr.length) * dx;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const y = cy - Math.max(-rowH * 0.44, Math.min(rowH * 0.44, arr[i] * rowH * 0.55 * this.gain));
        if (i === 0) ctx.moveTo(xOff, y);
        else ctx.lineTo(xOff + i * dx, y);
      }
      ctx.strokeStyle = EEG_COLORS[ch];
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
  }
}

// ── PSD FFT Spectrum (0..80 Hz) ────────────────────────────────────
const BAND_SPANS = [
  { name: "δ", lo: 0.5, hi: 4, color: "rgba(124,122,255,0.16)" },
  { name: "θ", lo: 4, hi: 8, color: "rgba(56,189,248,0.16)" },
  { name: "α", lo: 8, hi: 13, color: "rgba(52,211,153,0.17)" },
  { name: "β", lo: 13, hi: 30, color: "rgba(246,196,110,0.13)" },
  { name: "γ", lo: 30, hi: 80, color: "rgba(255,139,74,0.13)" },
];

export function drawPSD(canvas, freqs, power, bands) {
  const c = prepCanvas(canvas, 440, 150);
  if (!c) return;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);
  const padL = 32, padR = 10, padT = 16, padB = 20;
  const pw = w - padL - padR, ph = h - padT - padB;
  const fx = (f) => padL + (f / 80) * pw;

  ctx.font = '9.5px "JetBrains Mono", monospace';
  BAND_SPANS.forEach((b) => {
    const x1 = fx(b.lo), x2 = fx(b.hi);
    ctx.fillStyle = b.color;
    ctx.fillRect(x1, padT, x2 - x1, ph);
    ctx.fillStyle = "#a9b8d4";
    ctx.textAlign = "center";
    ctx.fillText(b.name, (x1 + x2) / 2, padT - 4);
  });

  if (Array.isArray(freqs) && Array.isArray(power) && freqs.length >= 2) {
    const logs = power.map((p) => Math.log10(Math.max(p, 1e-6)));
    const mn = Math.min(...logs);
    const mx = Math.max(...logs, mn + 1e-3);
    ctx.beginPath();
    freqs.forEach((f, i) => {
      const x = fx(f);
      const y = padT + ph * (1 - (logs[i] - mn) / (mx - mn));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#f6c46e";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.lineTo(fx(freqs[freqs.length - 1]), padT + ph);
    ctx.lineTo(fx(freqs[0]), padT + ph);
    ctx.closePath();
    const g = ctx.createLinearGradient(0, padT, 0, padT + ph);
    g.addColorStop(0, "rgba(246,196,110,0.28)");
    g.addColorStop(1, "rgba(246,196,110,0.0)");
    ctx.fillStyle = g;
    ctx.fill();
  }

  ctx.fillStyle = "#6f809e";
  ctx.textAlign = "center";
  [0, 10, 20, 40, 60, 80].forEach((hz) => ctx.fillText(`${hz}`, fx(hz), h - 5));
  ctx.textAlign = "right";
  ctx.fillText("dB", padL - 6, padT + 8);
}

// ── Live 1,090-Neuron Spike Raster ─────────────────────────────────
function neuronColor(id) {
  if (id < 200) return "#ff8b4a";       // Frontal L
  if (id < 300) return "#34d399";       // Parietal L
  if (id < 400) return "#38bdf8";       // Temporal L
  if (id < 500) return "#c084fc";       // Occipital L
  if (id < 600) return "#f6c46e";       // Frontal R
  if (id < 700) return "#2dd4bf";       // Parietal R
  if (id < 800) return "#60a5fa";       // Temporal R
  if (id < 900) return "#a78bfa";       // Occipital R
  if (id < 1000) return "#fbbf24";      // Limbic
  if (id < 1040) return "#f472b6";      // Thalamus
  return "#94a3b8";                     // Cerebellum
}

export class SpikeRaster {
  constructor(maxCols = 180) {
    this.maxCols = maxCols;
    this.frames = [];
  }
  push(ids) {
    this.frames.push(Array.isArray(ids) ? ids : []);
    if (this.frames.length > this.maxCols) this.frames.shift();
  }
  draw(canvas) {
    const c = prepCanvas(canvas, 440, 125);
    if (!c) return;
    const { ctx, w, h } = c;
    ctx.clearRect(0, 0, w, h);
    const histH = 18;
    const rh = h - histH - 2;
    const colW = w / this.maxCols;
    const startX = (this.maxCols - this.frames.length) * colW;

    for (let t = 0; t < this.frames.length; t++) {
      const ids = this.frames[t];
      const x = startX + t * colW;
      for (let k = 0; k < ids.length; k++) {
        const nid = ids[k];
        const y = (nid / 1090) * rh;
        ctx.fillStyle = neuronColor(nid);
        ctx.fillRect(x, y, Math.max(1.3, colW * 0.85), 1.6);
      }
      // Bottom firing-count histogram bar
      const bh = Math.min(histH - 2, (ids.length / 80) * (histH - 2));
      ctx.fillStyle = "rgba(255, 139, 74, 0.55)";
      ctx.fillRect(x, h - bh, Math.max(1, colW - 0.5), bh);
    }
    // Region separator lines (cortex / thalamus / cerebellum)
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 0.8;
    [1000, 1040].forEach((n) => {
      const y = (n / 1090) * rh;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    });
  }
}

// ── Heatmap Matrix (CKA, Synchrony, Attention) ─────────────────────
function colormap(t, scheme = "viridis") {
  t = Math.max(0, Math.min(1, t));
  if (scheme === "amber") {
    const r = Math.round(14 + 241 * Math.pow(t, 0.72));
    const g = Math.round(18 + 195 * Math.pow(t, 1.35));
    const b = Math.round(34 + 92 * Math.pow(t, 2.2));
    return `rgb(${r},${g},${b})`;
  }
  if (scheme === "cyan") {
    const r = Math.round(10 + 140 * Math.pow(t, 2.0));
    const g = Math.round(18 + 215 * Math.pow(t, 0.9));
    const b = Math.round(38 + 217 * Math.pow(t, 0.65));
    return `rgb(${r},${g},${b})`;
  }
  // Magma-like perceptually clear scale
  const r = Math.round(12 + 243 * Math.pow(t, 0.78));
  const g = Math.round(12 + 198 * Math.pow(t, 1.65));
  const b = Math.round(44 + 190 * Math.sin(t * Math.PI * 0.85));
  return `rgb(${r},${g},${b})`;
}

export function drawHeatmap(canvas, matrix, opts = {}) {
  const c = prepCanvas(canvas, 280, 260);
  if (!c) return null;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);
  if (!Array.isArray(matrix) || !matrix.length || !Array.isArray(matrix[0])) return null;
  const rows = matrix.length;
  const cols = matrix[0].length;
  const rowLabels = opts.rowLabels || [];
  const colLabels = opts.colLabels || [];
  const padL = rowLabels.length ? 30 : 6;
  const padT = colLabels.length ? 22 : 6;
  const cw = (w - padL - 6) / cols;
  const ch = (h - padT - 6) / rows;
  const vMin = opts.min ?? 0;
  const vMax = opts.max ?? 1;
  const span = Math.max(1e-6, vMax - vMin);

  for (let r = 0; r < rows; r++) {
    for (let k = 0; k < cols; k++) {
      const val = Number(matrix[r][k]) || 0;
      const t = (val - vMin) / span;
      ctx.fillStyle = colormap(t, opts.scheme || "cyan");
      ctx.fillRect(padL + k * cw, padT + r * ch, cw + 0.3, ch + 0.3);
      if (opts.showValues && cw >= 26 && ch >= 18) {
        ctx.fillStyle = t > 0.6 ? "#050911" : "#eef3ff";
        ctx.font = '9.5px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(val.toFixed(2), padL + (k + 0.5) * cw, padT + (r + 0.5) * ch + 3);
      }
    }
  }

  ctx.font = `${Math.max(7.5, Math.min(10, Math.min(cw, ch) * 0.72))}px "JetBrains Mono", monospace`;
  ctx.fillStyle = "#a9b8d4";
  if (colLabels.length) {
    ctx.textAlign = "center";
    const step = cols > 28 ? 2 : 1;
    for (let k = 0; k < cols; k += step) {
      ctx.fillText(String(colLabels[k]).slice(0, 4), padL + (k + 0.5) * cw, padT - 6);
    }
  }
  if (rowLabels.length) {
    ctx.textAlign = "right";
    const step = rows > 28 ? 2 : 1;
    for (let r = 0; r < rows; r += step) {
      ctx.fillText(String(rowLabels[r]).slice(0, 4), padL - 4, padT + (r + 0.5) * ch + 3);
    }
  }
  return { padL, padT, cw, ch, rows, cols };
}

// ── Per-Layer 16-Bin Activation Histograms ─────────────────────────
export function drawHistograms(canvas, hists) {
  const c = prepCanvas(canvas, 320, 180);
  if (!c) return;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);
  if (!Array.isArray(hists) || !hists.length) return;
  const n = hists.length;
  const padL = 26, padR = 8, padT = 8, padB = 10;
  const rowH = (h - padT - padB) / n;
  const colors = ["#38d9f5", "#60a5fa", "#818cf8", "#a78bfa", "#c084fc", "#f472b6"];

  ctx.font = '9.5px "JetBrains Mono", monospace';
  hists.forEach((bins, li) => {
    const baseY = padT + (li + 1) * rowH - 2;
    const mx = Math.max(...bins, 1e-4);
    const bw = (w - padL - padR) / bins.length;
    ctx.fillStyle = "#6f809e";
    ctx.textAlign = "right";
    ctx.fillText(`L${li}`, padL - 5, baseY - rowH * 0.25);
    ctx.fillStyle = colors[li % colors.length] + "cc";
    bins.forEach((v, bi) => {
      const bh = (v / mx) * (rowH - 6);
      ctx.fillRect(padL + bi * bw + 1, baseY - bh, Math.max(2, bw - 2), bh);
    });
  });
}

// ── Pareto Front Scatter (Loss vs Forgetting vs Efficiency) ────────
export function drawPareto(canvas, points) {
  const c = prepCanvas(canvas, 400, 230);
  if (!c) return [];
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);
  const padL = 44, padR = 16, padT = 18, padB = 30;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = "rgba(148,180,232,0.1)";
  for (let i = 0; i <= 4; i++) {
    const x = padL + (i / 4) * pw;
    const y = padT + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
  }

  ctx.font = '10px "Inter", sans-serif';
  ctx.fillStyle = "#6f809e";
  ctx.textAlign = "center";
  ctx.fillText("Training Loss (lower is better)", padL + pw / 2, h - 7);
  ctx.save();
  ctx.translate(12, padT + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Forgetting (lower is better)", 0, 0);
  ctx.restore();

  if (!Array.isArray(points) || !points.length) {
    ctx.textAlign = "center";
    ctx.fillText("Train or click Evaluate Now to populate the Pareto front", padL + pw / 2, padT + ph / 2);
    return [];
  }

  const sorted = [...points].sort((a, b) => a.loss - b.loss);
  const lMin = Math.min(...sorted.map((p) => p.loss)) * 0.94;
  const lMax = Math.max(...sorted.map((p) => p.loss), lMin + 0.1) * 1.04;
  const fMin = 0;
  const fMax = Math.max(0.25, ...sorted.map((p) => p.forgetting)) * 1.1;

  const hits = [];
  ctx.beginPath();
  sorted.forEach((p, i) => {
    const x = padL + ((p.loss - lMin) / Math.max(1e-6, lMax - lMin)) * pw;
    const y = padT + ph * (1 - (p.forgetting - fMin) / Math.max(1e-6, fMax - fMin));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    hits.push({ x, y, r: 7, point: p });
  });
  ctx.strokeStyle = "rgba(192, 132, 252, 0.55)";
  ctx.lineWidth = 1.6;
  ctx.stroke();

  hits.forEach(({ x, y, point }) => {
    const rad = Math.max(5, Math.min(11, 5 + (point.efficiency || 1) * 0.4));
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(192, 132, 252, 0.85)";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.font = '8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = "#eef3ff";
    ctx.textAlign = "center";
    ctx.fillText(`s${point.step}`, x, y - rad - 3);
  });
  return hits;
}

// ── Rotatable 3D Wireframe / Shaded Loss Landscape Viewer ──────────
export class LandscapeViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.data = null;
    this.yaw = 0.68;
    this.pitch = 0.56;
    this._drag = null;
    if (canvas) {
      canvas.addEventListener("pointerdown", (e) => {
        this._drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener("pointermove", (e) => {
        if (!this._drag) return;
        this.yaw = this._drag.yaw + (e.clientX - this._drag.x) * 0.008;
        this.pitch = Math.max(0.18, Math.min(1.32, this._drag.pitch + (e.clientY - this._drag.y) * 0.008));
        this.draw();
      });
      canvas.addEventListener("pointerup", () => { this._drag = null; });
    }
  }
  setData(d) {
    this.data = d;
    this.draw();
  }
  draw() {
    const c = prepCanvas(this.canvas, 420, 260);
    if (!c) return;
    const { ctx, w, h } = c;
    ctx.clearRect(0, 0, w, h);
    if (!this.data || !this.data.z) {
      ctx.fillStyle = "#6f809e";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click “Compute Surface” to probe a filter-normalized 2D slice L(θ + αd₁ + βd₂)", w / 2, h / 2);
      return;
    }
    const z = this.data.z;
    const n = z.length;
    const zMin = this.data.min_loss;
    const zMax = Math.max(this.data.max_loss, zMin + 1e-4);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const scale = Math.min(w, h) * 0.36;

    const proj = (ix, iy, val) => {
      const gx = (ix / (n - 1) - 0.5) * 2;
      const gy = (iy / (n - 1) - 0.5) * 2;
      const gz = ((val - zMin) / (zMax - zMin) - 0.45) * 1.15;
      const rx = gx * cy - gy * sy;
      const ry = gx * sy + gy * cy;
      const rz = gz * cp + ry * sp;
      const depth = ry * cp - gz * sp + 3.4;
      const f = (scale * 2.5) / depth;
      return { x: w / 2 + rx * f, y: h * 0.56 - rz * f, depth, t: (val - zMin) / (zMax - zMin) };
    };

    const grid = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => proj(i, j, z[i][j])));
    const quads = [];
    for (let i = 0; i < n - 1; i++) {
      for (let j = 0; j < n - 1; j++) {
        const p0 = grid[i][j], p1 = grid[i + 1][j], p2 = grid[i + 1][j + 1], p3 = grid[i][j + 1];
        quads.push({
          pts: [p0, p1, p2, p3],
          depth: (p0.depth + p1.depth + p2.depth + p3.depth) * 0.25,
          t: (p0.t + p1.t + p2.t + p3.t) * 0.25,
        });
      }
    }
    quads.sort((a, b) => b.depth - a.depth);
    for (const q of quads) {
      ctx.beginPath();
      ctx.moveTo(q.pts[0].x, q.pts[0].y);
      ctx.lineTo(q.pts[1].x, q.pts[1].y);
      ctx.lineTo(q.pts[2].x, q.pts[2].y);
      ctx.lineTo(q.pts[3].x, q.pts[3].y);
      ctx.closePath();
      ctx.fillStyle = colormap(q.t, "magma");
      ctx.globalAlpha = 0.86;
      ctx.fill();
      ctx.globalAlpha = 0.55;
      ctx.strokeStyle = "#050911";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;

    // Pin current weights theta* at center
    const mid = Math.floor(n / 2);
    const cp0 = grid[mid][mid];
    ctx.beginPath();
    ctx.moveTo(cp0.x, cp0.y);
    ctx.lineTo(cp0.x, cp0.y - 22);
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cp0.x, cp0.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#34d399";
    ctx.fill();
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = "#bff7e1";
    ctx.textAlign = "center";
    ctx.fillText(`θ* ${this.data.center_loss.toFixed(3)}`, cp0.x, cp0.y - 26);

    ctx.fillStyle = "#a9b8d4";
    ctx.textAlign = "left";
    ctx.fillText(`min ${zMin.toFixed(3)} · max ${zMax.toFixed(3)} · r=${this.data.radius} (drag to rotate)`, 8, h - 8);
  }
}

// ── Live Canonical Laminar Microcircuit Diagram ────────────────────
export function drawLaminarCircuit(canvas, laminarRates = {}, apicalError = 0, tSec = 0) {
  const c = prepCanvas(canvas, 400, 210);
  if (!c) return;
  const { ctx, w, h } = c;
  ctx.clearRect(0, 0, w, h);

  const layers = [
    { key: "L1",   label: "L1  Apical / VIP Inh", y: 0.14, color: "#f472b6" },
    { key: "L23",  label: "L2/3 Lateral / Assoc", y: 0.31, color: "#38d9f5" },
    { key: "L4",   label: "L4  Sensory Granular", y: 0.49, color: "#34d399" },
    { key: "L5",   label: "L5  Pyramidal (Err)",  y: 0.67, color: "#ff8b4a" },
    { key: "L6",   label: "L6  Corticothalamic",  y: 0.85, color: "#c084fc" },
  ];

  const boxX = 18, boxW = w * 0.56, boxH = 26;
  const pos = {};

  layers.forEach((ly) => {
    const rate = Number(laminarRates[ly.key]) || 0;
    const norm = Math.min(1, rate / 35);
    const cy = ly.y * h;
    pos[ly.key] = { x: boxX + boxW / 2, y: cy, right: boxX + boxW };
    ctx.fillStyle = `rgba(12, 20, 36, 0.9)`;
    ctx.fillRect(boxX, cy - boxH / 2, boxW, boxH);
    ctx.fillStyle = ly.color + Math.round(35 + norm * 140).toString(16).padStart(2, "0");
    ctx.fillRect(boxX, cy - boxH / 2, boxW * norm, boxH);
    ctx.strokeStyle = ly.color + "88";
    ctx.lineWidth = 1;
    ctx.strokeRect(boxX, cy - boxH / 2, boxW, boxH);

    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = "#eef3ff";
    ctx.textAlign = "left";
    ctx.fillText(ly.label, boxX + 8, cy + 3);
    ctx.textAlign = "right";
    ctx.fillText(`${rate.toFixed(1)} Hz`, boxX + boxW - 7, cy + 3);
  });

  // Thalamus & Cerebellum right nodes
  const rx = w * 0.78;
  const drawNode = (key, label, cy, color) => {
    const rate = Number(laminarRates[key]) || 0;
    const r = 20 + Math.min(8, rate / 8);
    ctx.beginPath();
    ctx.arc(rx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = color + "28";
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = "#eef3ff";
    ctx.textAlign = "center";
    ctx.fillText(label, rx, cy - 1);
    ctx.fillStyle = "#a9b8d4";
    ctx.fillText(`${rate.toFixed(1)}Hz`, rx, cy + 10);
    return { x: rx - r, y: cy };
  };
  const th = drawNode("THAL", "THAL", h * 0.42, "#fbbf24");
  const cb = drawNode("CEREB", "CEREB", h * 0.78, "#94a3b8");

  // Animated canonical flow arrows
  const drawFlow = (x1, y1, x2, y2, color) => {
    ctx.strokeStyle = color + "66";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    const u = (tSec * 0.9) % 1;
    const px = x1 + (x2 - x1) * u, py = y1 + (y2 - y1) * u;
    ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
  };
  drawFlow(th.x, th.y, pos.L4.right, pos.L4.y, "#fbbf24");
  drawFlow(pos.L6.right, pos.L6.y, th.x, th.y + 8, "#c084fc");
  drawFlow(cb.x, cb.y, pos.L5.right, pos.L5.y, "#94a3b8");
  drawFlow(pos.L4.right - 22, pos.L4.y - 13, pos.L23.right - 22, pos.L23.y + 13, "#34d399");
  drawFlow(pos.L23.right - 12, pos.L23.y + 13, pos.L5.right - 12, pos.L5.y - 13, "#38d9f5");
  drawFlow(pos.L1.right - 34, pos.L1.y + 13, pos.L5.right - 34, pos.L5.y - 13, "#f472b6");

  // Apical error badge
  ctx.font = '9.5px "JetBrains Mono", monospace';
  ctx.fillStyle = apicalError > 2.5 ? "#fb7185" : "#34d399";
  ctx.textAlign = "center";
  ctx.fillText(`L5 ε=${apicalError.toFixed(2)}`, rx, h * 0.16);
}

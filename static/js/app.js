// Neural-Sim v2 — Main Observatory Controller
import { DualBrainStage } from "./brain3d.js";
import {
  EEGScope, LandscapeViewer, SpikeRaster,
  drawHeatmap, drawHistograms, drawLaminarCircuit, drawLineChart, drawPSD, drawPareto, drawSparkline,
} from "./charts.js";
import { HYPERPARAM_SPECS, METRICS_CATALOG, METRIC_CATEGORIES, extractScalar } from "./metrics_catalog.js";
import { NeuroSonifier } from "./sonify.js";
import { LocalAudioAnalyzer, describeAudioSample, isAudioFile } from "./audio_input.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const LOBES = ["frontal", "parietal", "temporal", "occipital", "limbic", "thalamus", "cerebellum"];
const BAND_META = [
  { key: "delta", label: "Delta", color: "#7c7aff" },
  { key: "theta", label: "Theta", color: "#38bdf8" },
  { key: "alpha", label: "Alpha", color: "#34d399" },
  { key: "beta",  label: "Beta",  color: "#f6c46e" },
  { key: "gamma", label: "Gamma", color: "#ff8b4a" },
];
const NM_META = [
  { key: "dopamine",       label: "Dopamine",       short: "DA",   color: "#ff8b4a" },
  { key: "acetylcholine",  label: "Acetylcholine",  short: "ACh",  color: "#38d9f5" },
  { key: "norepinephrine", label: "Norepinephrine", short: "NE",   color: "#fb7185" },
  { key: "serotonin",      label: "Serotonin",      short: "5-HT", color: "#c084fc" },
];
const COL_LABELS = ["Fp1", "F3", "P3", "T7", "O1", "Fp2", "P4", "T8", "O2", "Cz"];

const MAX_HIST = 240;

const state = {
  activeTab: "observatory",
  connected: false,
  training: { running: false, paused: false, step: 0, preset: "micro" },
  runtime: { can_shutdown: false, saved_checkpoint: null, data_dir: "", is_frozen: false, python_gpu: "None (CPU)" },
  bioState: { preset_name: "awake", lesioned_lobes: [], clamps: {}, receptor_gains: { ampa: 1, nmda: 1, gaba: 1 }, presets: {} },
  bridge: { mode: "coupled", strength: 0.65 },
  ai: {},
  bio: {},
  opt: {},
  smHistory: [],
  corpora: [],
  experiments: [],
  hist: {}, // metricKey -> number[]
  lossSeries: [],
  rateSeries: [],
  recording: false,
  recBuf: { loss: [], perplexity: [], accuracy: [], forgetting_score: [], mean_firing_rate: [], criticality_sigma: [], coherence: [] },
  diagCat: "all",
  diagSearch: "",
  inspectData: null,
  viewLayer: 0,
  viewHead: 0,
  attnGeom: null,
  paretoHits: [],
  dsFrames: [],
  dsTrainText: "",
  dsPlayTimer: null,
  morphOn: false,
  openMetricModal: null,
};

let stage = null;
let ws = null;
let wsRetry = 1000;
const eegScope = new EEGScope(200);
const spikeRaster = new SpikeRaster(180);
const sonifier = new NeuroSonifier();
let audioAnalyzer = null;
let audioDrive3D = true;
let audioFeedCortex = false;
let audioWasActive = false;
let lastAudioUiAt = 0;
let lastAudioWsAt = 0;
let landscapeViewer = null;
let dirtyRender = false;
let lastFrameAt = 0;

// ── Toast & Events ─────────────────────────────────────────────────
function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $("toast-stack").appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity 0.25s"; setTimeout(() => el.remove(), 260); }, 3400);
}

function logEvent(tag, text, cls = "") {
  const box = $("obs-events");
  if (!box) return;
  const timeStr = new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const item = document.createElement("div");
  item.className = `log-item ${cls === "danger" ? "rollback" : ""}`;
  item.innerHTML = `<div class="log-meta"><span class="badge ${cls}">${esc(tag)}</span><span class="card-sub">${timeStr}</span></div><div>${esc(text)}</div>`;
  box.prepend(item);
  while (box.children.length > 40) box.lastChild.remove();
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opts,
  });
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!res.ok) throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  return data;
}

// ── Tabs ───────────────────────────────────────────────────────────
function switchTab(name) {
  state.activeTab = name;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "audio") {
    const frame = $("iframe-audio-lab");
    if (frame && !frame.getAttribute("src") && frame.dataset.src) {
      frame.setAttribute("src", frame.dataset.src);
    }
  }
  requestAnimationFrame(() => renderActiveTab(true));
}

// ── Modal ──────────────────────────────────────────────────────────
function openModal(title, html) {
  $("modal-title").textContent = title;
  $("modal-body").innerHTML = html;
  $("modal").hidden = false;
}
function closeModal() {
  $("modal").hidden = true;
  state.openMetricModal = null;
}

// ── History helpers ────────────────────────────────────────────────
function pushHist(key, val) {
  if (!Number.isFinite(val)) return;
  if (!state.hist[key]) state.hist[key] = [];
  const arr = state.hist[key];
  arr.push(val);
  if (arr.length > MAX_HIST) arr.shift();
}

function ingestTelemetry(ai, bio, bridge, isAmbient) {
  if (bio && Object.keys(bio).length) {
    state.bio = bio;
    if (Array.isArray(bio.eeg_channels)) eegScope.push(bio.eeg_channels);
    if (Array.isArray(bio.spike_raster_ids)) spikeRaster.push(bio.spike_raster_ids);
    if (Number.isFinite(bio.mean_firing_rate)) {
      state.rateSeries.push(bio.mean_firing_rate);
      if (state.rateSeries.length > MAX_HIST) state.rateSeries.shift();
    }
    if (Array.isArray(bio.lesioned_lobes)) state.bioState.lesioned_lobes = bio.lesioned_lobes;
    if (bio.preset_name) state.bioState.preset_name = bio.preset_name;
    for (const m of METRICS_CATALOG) {
      if (m.src === "bio") pushHist(`bio:${m.key}`, extractScalar(bio, m.key));
      if (m.pairKey) pushHist(`bio:${m.pairKey}`, extractScalar(bio, m.pairKey));
    }
  }
  if (ai && Object.keys(ai).length) {
    state.ai = ai;
    state.training.step = ai.step ?? state.training.step;
    if (!isAmbient) {
      if (Number.isFinite(ai.loss)) {
        state.lossSeries.push(ai.loss);
        if (state.lossSeries.length > MAX_HIST) state.lossSeries.shift();
      }
      for (const m of METRICS_CATALOG) {
        if (m.src === "ai") pushHist(`ai:${m.key}`, extractScalar(ai, m.key));
      }
      if (state.recording) {
        for (const k of Object.keys(state.recBuf)) {
          const v = k in ai ? ai[k] : (k in (bio || {}) ? bio[k] : (bridge || {})[k]);
          if (Number.isFinite(v)) state.recBuf[k].push(v);
        }
      }
    }
  }
  if (bridge && Object.keys(bridge).length) {
    state.bridge = bridge;
    for (const m of METRICS_CATALOG) {
      if (m.src === "bridge") pushHist(`bridge:${m.key}`, extractScalar(bridge, m.key));
    }
  }
  if (stage) stage.updateMetrics(state.ai, state.bio, state.bridge);
  sonifier.update(state.bio, state.ai);
  dirtyRender = true;
}

// ── Build Static Sub-Widgets ───────────────────────────────────────
function buildObservatoryWidgets() {
  $("obs-bands").innerHTML = BAND_META.map((b) => `
    <div class="band-col">
      <div class="band-track"><div class="band-fill" id="bf-${b.key}" style="height:10%;background:${b.color};"></div></div>
      <div class="band-name">${b.label}</div>
      <div class="band-pct" id="bp-${b.key}">0%</div>
    </div>
  `).join("");

  $("obs-nms").innerHTML = NM_META.map((n) => `
    <div class="nm-card">
      <div class="nm-top"><strong style="color:${n.color}">${n.short}</strong><span id="nmv-${n.key}">50%</span></div>
      <div class="nm-bar"><div id="nmb-${n.key}" style="width:50%;background:${n.color};"></div></div>
      <div class="row" style="gap:4px;">
        <button class="btn ghost sm" style="flex:1;min-height:20px;padding:1px;font-size:9.5px;" data-nm-nudge="${n.key}" data-delta="-0.25">−</button>
        <button class="btn ghost sm" style="flex:1;min-height:20px;padding:1px;font-size:9.5px;" data-nm-nudge="${n.key}" data-delta="0.25">+</button>
        <button class="btn ghost sm" style="min-height:20px;padding:1px 5px;font-size:9px;" data-nm-free="${n.key}" title="Release clamp">Free</button>
      </div>
    </div>
  `).join("");

  document.querySelectorAll("[data-nm-nudge]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const k = btn.dataset.nmNudge;
      const cur = (state.bio.neuromodulator_levels || {})[k] ?? 0.5;
      const nv = Math.max(0.05, Math.min(1.0, cur + Number(btn.dataset.delta)));
      try {
        const r = await api("/api/bio/pharmacology", { method: "POST", body: JSON.stringify({ modulator: k, value: nv, locked: true }) });
        state.bioState = r.state;
        syncPharmControls();
        toast(`${k} clamped to ${(nv * 100).toFixed(0)}%`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
  });
  document.querySelectorAll("[data-nm-free]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const k = btn.dataset.nmFree;
      try {
        const r = await api("/api/bio/pharmacology", { method: "POST", body: JSON.stringify({ modulator: k, value: null, locked: false }) });
        state.bioState = r.state;
        syncPharmControls();
        toast(`${k} released to autonomous dynamics`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
  });
}

function buildDiagnosticsWidgets() {
  $("diag-filters").innerHTML = METRIC_CATEGORIES.map((c) => `
    <button class="filter-pill ${c.id === "all" ? "active" : ""}" data-cat="${c.id}">${esc(c.label)}</button>
  `).join("");
  document.querySelectorAll(".filter-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.diagCat = b.dataset.cat;
      document.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x.dataset.cat === state.diagCat));
      rebuildDiagnosticsGrid();
    });
  });
  $("inp-diag-search").addEventListener("input", (e) => {
    state.diagSearch = e.target.value.trim().toLowerCase();
    rebuildDiagnosticsGrid();
  });
  rebuildDiagnosticsGrid();
}

function rebuildDiagnosticsGrid() {
  const q = state.diagSearch;
  const list = METRICS_CATALOG.filter((m) => {
    if (state.diagCat !== "all" && !m.cats.includes(state.diagCat)) return false;
    if (q && !m.label.toLowerCase().includes(q) && !m.desc.toLowerCase().includes(q) && !m.key.toLowerCase().includes(q)) return false;
    return true;
  });
  $("diag-count").textContent = `${list.length} metrics`;
  $("diag-grid").innerHTML = list.map((m) => `
    <div class="metric-card" data-mid="${m.id}">
      <div class="mc-head">
        <div class="mc-name">${esc(m.label)}</div>
        <div class="mc-cat">${esc(m.src)}</div>
      </div>
      <div class="mc-vals">
        <div class="mc-val-main" id="mv-${m.id}" style="color:${m.src === "bio" ? "var(--bio)" : m.src === "bridge" ? "var(--bridge)" : "var(--ai)"}">—</div>
        ${m.pairKey ? `<div class="mc-val-pair" id="mp-${m.id}">${esc(m.pairLabel)} —</div>` : ""}
      </div>
      <canvas id="mc-${m.id}"></canvas>
    </div>
  `).join("");

  document.querySelectorAll(".metric-card").forEach((el) => {
    el.addEventListener("click", () => {
      const m = METRICS_CATALOG.find((x) => x.id === el.dataset.mid);
      if (m) showMetricInspector(m);
    });
  });
  renderDiagnostics(true);
}

function showMetricInspector(m) {
  state.openMetricModal = m;
  openModal(m.label, `
    <p style="margin-top:0;color:var(--text-dim);">${esc(m.desc)}</p>
    <div class="stat-row" id="insp-m-stats" style="margin-bottom:12px;"></div>
    <canvas class="viz" id="cv-modal-metric" style="height:260px;"></canvas>
    <div class="row" style="margin-top:10px;justify-content:space-between;">
      <span class="card-sub mono">key: ${esc(m.src)}.${esc(m.key)}${m.pairKey ? ` · pair: bio.${esc(m.pairKey)}` : ""}</span>
      <button class="btn sm" id="btn-export-metric">↓ Export CSV</button>
    </div>
  `);
  updateMetricInspector();
  $("btn-export-metric")?.addEventListener("click", () => {
    const a = state.hist[`${m.src}:${m.key}`] || [];
    const b = m.pairKey ? (state.hist[`bio:${m.pairKey}`] || []) : [];
    const rows = [m.pairKey ? `index,${m.key},${m.pairKey}` : `index,${m.key}`];
    for (let i = 0; i < a.length; i++) rows.push(m.pairKey ? `${i},${a[i]},${b[i] ?? ""}` : `${i},${a[i]}`);
    downloadBlob(rows.join("\n"), `${m.key}.csv`, "text/csv");
  });
}

function updateMetricInspector() {
  const m = state.openMetricModal;
  if (!m || $("modal").hidden) return;
  const arr = state.hist[`${m.src}:${m.key}`] || [];
  const pair = m.pairKey ? (state.hist[`bio:${m.pairKey}`] || []) : null;
  const mean = arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN;
  const mn = arr.length ? Math.min(...arr) : NaN;
  const mx = arr.length ? Math.max(...arr) : NaN;
  const cur = arr.length ? arr[arr.length - 1] : NaN;
  const st = $("insp-m-stats");
  if (st) {
    st.innerHTML = `
      <div class="stat-box"><span>Current</span><strong>${m.format(cur)}</strong></div>
      <div class="stat-box"><span>Mean</span><strong>${m.format(mean)}</strong></div>
      <div class="stat-box"><span>Min</span><strong>${m.format(mn)}</strong></div>
      <div class="stat-box"><span>Max</span><strong>${m.format(mx)}</strong></div>
      <div class="stat-box"><span>Samples</span><strong>${arr.length}</strong></div>
    `;
  }
  const sets = [{ label: m.label, data: arr, color: m.src === "bio" ? "#ff8b4a" : "#38d9f5", fill: true }];
  if (pair && pair.length) sets.push({ label: m.pairLabel, data: pair, color: "#ff8b4a", rightAxis: true });
  drawLineChart($("cv-modal-metric"), sets, { dualAxis: Boolean(pair && pair.length) });
}

function buildBioWidgets() {
  // Pharmacology & receptor sliders
  const host = $("bio-pharm-controls");
  host.innerHTML = NM_META.map((n) => `
    <div class="row" style="gap:6px;">
      <label style="width:105px;font-size:11px;color:${n.color};font-weight:650;">${n.label}</label>
      <input type="range" class="bio-slider" id="ph-${n.key}" min="0" max="1" step="0.02" value="0.5" style="flex:1;" />
      <span class="mono" id="phv-${n.key}" style="width:36px;text-align:right;font-size:10.5px;">50%</span>
      <label style="font-size:10px;color:var(--muted);cursor:pointer;display:flex;align-items:center;gap:3px;">
        <input type="checkbox" id="phl-${n.key}" /> Lock
      </label>
    </div>
  `).join("") + `<div style="border-top:1px solid var(--line);margin:4px 0;"></div>` + [
    { key: "ampa", label: "AMPA Gain (Exc)", color: "#ff8b4a" },
    { key: "nmda", label: "NMDA Gain (Mg²⁺)", color: "#f6c46e" },
    { key: "gaba", label: "GABA_A Gain (Inh)", color: "#38d9f5" },
  ].map((r) => `
    <div class="row" style="gap:6px;">
      <label style="width:105px;font-size:11px;color:${r.color};">${r.label}</label>
      <input type="range" id="rc-${r.key}" min="0.1" max="2.5" step="0.05" value="1.0" style="flex:1;" />
      <span class="mono" id="rcv-${r.key}" style="width:42px;text-align:right;font-size:10.5px;">1.00×</span>
    </div>
  `).join("");

  NM_META.forEach((n) => {
    const sl = $(`ph-${n.key}`), lk = $(`phl-${n.key}`);
    const send = async () => {
      try {
        const r = await api("/api/bio/pharmacology", { method: "POST", body: JSON.stringify({ modulator: n.key, value: Number(sl.value), locked: lk.checked }) });
        state.bioState = r.state;
      } catch (e) { toast(e.message, "err"); }
    };
    sl.addEventListener("input", () => { $(`phv-${n.key}`).textContent = `${Math.round(sl.value * 100)}%`; });
    sl.addEventListener("change", () => { lk.checked = true; send(); });
    lk.addEventListener("change", send);
  });

  ["ampa", "nmda", "gaba"].forEach((k) => {
    const sl = $(`rc-${k}`);
    sl.addEventListener("input", () => { $(`rcv-${k}`).textContent = `${Number(sl.value).toFixed(2)}×`; });
    sl.addEventListener("change", async () => {
      try {
        const r = await api("/api/bio/receptors", { method: "POST", body: JSON.stringify({ [k]: Number(sl.value) }) });
        state.bioState.receptor_gains = r.receptor_gains;
      } catch (e) { toast(e.message, "err"); }
    });
  });

  // Lobe TMS & Lesion controls
  $("lobe-controls").innerHTML = LOBES.map((l) => `
    <div class="row-between" style="padding:4px 7px;border-radius:7px;background:rgba(6,11,22,0.55);border:1px solid var(--line);">
      <span style="text-transform:capitalize;font-size:11px;font-weight:600;width:82px;">${l}</span>
      <span class="mono card-sub" id="lr-${l}" style="width:52px;">0.0 Hz</span>
      <div class="row" style="gap:4px;">
        <button class="btn bio sm" style="min-height:22px;padding:1px 7px;font-size:10px;" data-stim="${l}" data-sign="1">+ Stim</button>
        <button class="btn sm" style="min-height:22px;padding:1px 7px;font-size:10px;" data-stim="${l}" data-sign="-1">− Inhib</button>
        <button class="btn ghost sm" style="min-height:22px;padding:1px 7px;font-size:10px;" id="les-${l}" data-lesion="${l}">Lesion</button>
      </div>
    </div>
  `).join("");

  document.querySelectorAll("[data-stim]").forEach((b) => {
    b.addEventListener("click", () => fireTMS(b.dataset.stim, Number(b.dataset.sign)));
  });
  document.querySelectorAll("[data-lesion]").forEach((b) => {
    b.addEventListener("click", async () => {
      const lobe = b.dataset.lesion;
      const isLes = (state.bioState.lesioned_lobes || []).includes(lobe);
      try {
        const r = await api("/api/bio/lesion", { method: "POST", body: JSON.stringify({ lobe, lesioned: !isLes }) });
        state.bioState.lesioned_lobes = r.lesioned_lobes;
        syncLesionButtons();
        logEvent("LESION", `${lobe} ${!isLes ? "silenced (TTX)" : "restored"}`, !isLes ? "danger" : "bridge");
      } catch (e) { toast(e.message, "err"); }
    });
  });
}

function renderBioPresets() {
  const presets = state.bioState.presets || {};
  const grid = $("bio-preset-grid");
  if (!grid || !Object.keys(presets).length) return;
  grid.innerHTML = Object.entries(presets).map(([k, p]) => `
    <button class="preset-btn ${state.bioState.preset_name === k ? "active" : ""}" data-bpreset="${esc(k)}">
      <strong>${esc(p.label)}</strong>
      <span>${esc(p.description)}</span>
    </button>
  `).join("");
  document.querySelectorAll("[data-bpreset]").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        const r = await api("/api/bio/preset", { method: "POST", body: JSON.stringify({ preset: b.dataset.bpreset }) });
        state.bioState = r.state;
        renderBioPresets();
        syncPharmControls();
        logEvent("PHARM", `Applied preset: ${b.dataset.bpreset}`, "bio");
        toast(`Bio preset: ${b.dataset.bpreset}`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
  });
}

function syncPharmControls() {
  const clamps = state.bioState.clamps || {};
  const nms = state.bio.neuromodulator_levels || state.bioState.neuromodulators || {};
  NM_META.forEach((n) => {
    const lk = $(`phl-${n.key}`), sl = $(`ph-${n.key}`), vl = $(`phv-${n.key}`);
    if (!lk || !sl) return;
    const locked = clamps[n.key] !== null && clamps[n.key] !== undefined;
    lk.checked = locked;
    if (!document.activeElement || document.activeElement !== sl) {
      const v = locked ? clamps[n.key] : (nms[n.key] ?? 0.5);
      sl.value = v;
      if (vl) vl.textContent = `${Math.round(v * 100)}%`;
    }
  });
  const rg = state.bioState.receptor_gains || {};
  ["ampa", "nmda", "gaba"].forEach((k) => {
    const sl = $(`rc-${k}`), vl = $(`rcv-${k}`);
    if (sl && document.activeElement !== sl && rg[k] !== undefined) {
      sl.value = rg[k];
      if (vl) vl.textContent = `${Number(rg[k]).toFixed(2)}×`;
    }
  });
}

function syncLesionButtons() {
  const set = new Set(state.bioState.lesioned_lobes || []);
  LOBES.forEach((l) => {
    const b = $(`les-${l}`);
    if (!b) return;
    const on = set.has(l);
    b.classList.toggle("danger", on);
    b.classList.toggle("ghost", !on);
    b.textContent = on ? "Restore" : "Lesion";
  });
}

async function fireTMS(lobe, sign = 1) {
  const amp = Number($("inp-tms-amp")?.value || 24) * sign;
  const dur = Number($("inp-tms-dur")?.value || 30);
  const freq = Number($("inp-tms-freq")?.value || 0);
  const layer = $("sel-tms-layer")?.value || "all";
  if (stage) stage.triggerStimulus(lobe, sign);
  sonifier.ping(sign > 0 ? 587.33 : 196.0, 0.08, 0.28);
  try {
    await api("/api/bio/stimulate", { method: "POST", body: JSON.stringify({ target: lobe, amplitude: amp, duration_steps: dur, frequency_hz: freq, layer }) });
    logEvent("TMS", `${sign > 0 ? "+" : "−"}${Math.abs(amp)} pA → ${lobe} (${layer}, ${dur}ms${freq ? `, ${freq}Hz` : ""})`, "bio");
  } catch (e) { toast(e.message, "err"); }
}

function buildHyperparamRack() {
  const rack = $("hyperparam-rack");
  rack.innerHTML = HYPERPARAM_SPECS.map((h) => `
    <div style="padding:7px 9px;border-radius:9px;background:rgba(6,11,22,0.58);border:1px solid var(--line);">
      <div class="row-between" style="margin-bottom:4px;">
        <label style="font-size:11px;font-weight:650;">${esc(h.label)}</label>
        <div class="row" style="gap:6px;">
          <span class="badge opt" id="hpc-${h.key}">conf 65%</span>
          <span class="mono" id="hpv-${h.key}" style="font-size:11px;min-width:58px;text-align:right;">—</span>
        </div>
      </div>
      <input type="range" class="opt-slider" id="hpr-${h.key}" min="${h.log ? Math.log10(h.min) : h.min}" max="${h.log ? Math.log10(h.max) : h.max}" step="${h.log ? 0.02 : h.step}" />
    </div>
  `).join("");

  HYPERPARAM_SPECS.forEach((h) => {
    const sl = $(`hpr-${h.key}`);
    const valOf = () => (h.log ? Math.pow(10, Number(sl.value)) : Number(sl.value));
    sl.addEventListener("input", () => { $(`hpv-${h.key}`).textContent = h.fmt(valOf()); });
    sl.addEventListener("change", async () => {
      const v = valOf();
      try {
        await api("/api/param", { method: "POST", body: JSON.stringify({ name: h.key, value: v }) });
        state.training[h.key] = v;
        logEvent("PARAM", `${h.key} = ${h.fmt(v)}`, "ai");
      } catch (e) { toast(e.message, "err"); }
    });
  });
}

function syncHyperparamRack() {
  const confs = state.opt.confidence_by_param || {};
  HYPERPARAM_SPECS.forEach((h) => {
    const sl = $(`hpr-${h.key}`), vl = $(`hpv-${h.key}`), cf = $(`hpc-${h.key}`);
    const v = state.training[h.key];
    if (sl && v !== undefined && document.activeElement !== sl) {
      sl.value = h.log ? Math.log10(Math.max(h.min, v)) : v;
      if (vl) vl.textContent = h.fmt(Number(v));
    }
    if (cf && confs[h.key] !== undefined) cf.textContent = `conf ${Math.round(confs[h.key] * 100)}%`;
  });
}

// ── Rendering Pipeline ─────────────────────────────────────────────
function syncRuntimeChrome() {
  const rt = state.runtime || {};
  const tr = state.training || {};
  const arch = tr.architecture || {};
  const isTorch = tr.backend === "pytorch-hf";
  const sub = $("brand-sub");
  if (sub) {
    if (isTorch) {
      sub.textContent = `PyTorch GPU Backend · ${rt.python_gpu || "CUDA"}`;
    } else {
      const tp = arch.total_params || 516960;
      const k = tp >= 1_000_000 ? `${(tp / 1_000_000).toFixed(2)}M` : `${Math.round(tp / 1000)}K`;
      sub.textContent = `CPU Micro-Model Lab (${k} scratch) · Bio-Digital Observatory`;
    }
  }
  const note = $("lab-runtime-note");
  if (note && isTorch) {
    note.innerHTML = `<strong>PyTorch GPU Backend active:</strong> Fine-tuning an external Hugging Face model on <code>${esc(rt.python_gpu || "local device")}</code>.`;
  }
  const qBtn = $("btn-shutdown");
  if (qBtn) qBtn.hidden = !rt.can_shutdown;
  const rBtn = $("btn-ckpt-restore");
  if (rBtn) {
    const sc = rt.saved_checkpoint;
    if (sc && !isTorch) {
      rBtn.hidden = false;
      rBtn.textContent = `↺ Restore ${sc.preset || ""} #${sc.step ?? 0}`;
      rBtn.title = `Restore saved checkpoint (${sc.preset}, step ${sc.step}, loss ${Number(sc.loss || 0).toFixed(3)})`;
    } else {
      rBtn.hidden = true;
    }
  }
  const dirNote = $("exp-data-dir-note");
  if (dirNote && rt.data_dir) {
    dirNote.textContent = `Saved experiments & auto-saved checkpoints persist in: ${rt.data_dir}`;
  }
}

function renderTopbarAndHUD() {
  const ai = state.ai, bio = state.bio, br = state.bridge, tr = state.training;
  $("kpi-step").textContent = tr.step ?? 0;
  $("kpi-loss").textContent = Number.isFinite(ai.loss) ? ai.loss.toFixed(3) : "—";
  $("kpi-ppl").textContent = Number.isFinite(ai.perplexity) ? ai.perplexity.toFixed(1) : "—";
  $("kpi-hz").textContent = Number.isFinite(bio.mean_firing_rate) ? `${bio.mean_firing_rate.toFixed(1)} Hz` : "— Hz";
  $("kpi-sigma").textContent = Number.isFinite(bio.criticality_sigma) ? bio.criticality_sigma.toFixed(2) : "—";
  $("kpi-coh").textContent = Number.isFinite(br.coherence) ? `${Math.round(br.coherence * 100)}%` : "—";
  $("kpi-state").textContent = bio.brain_state || "resting";

  const badge = $("ws-badge");
  badge.classList.toggle("connected", state.connected && !tr.running);
  badge.classList.toggle("training", state.connected && Boolean(tr.running));
  $("ws-text").textContent = !state.connected ? "Reconnecting" : (tr.running ? (tr.paused ? "Paused" : "Training") : "Live Idle");

  $("btn-pause-resume").disabled = !tr.running;
  $("btn-pause-resume").textContent = tr.paused ? "▶ Resume" : "⏸ Pause";
  $("btn-stop").disabled = !tr.running;

  const arch = tr.architecture || {};
  $("hud-bio-val").textContent = `1,090 neurons · ${Number.isFinite(bio.mean_firing_rate) ? bio.mean_firing_rate.toFixed(1) : "—"} Hz`;
  $("hud-bio-sub").textContent = `${bio.brain_state || "resting"} · ${bio.preset_name || "awake"} · σ=${Number.isFinite(bio.criticality_sigma) ? bio.criticality_sigma.toFixed(2) : "—"}${(bio.lesioned_lobes || []).length ? ` · ${bio.lesioned_lobes.length} lesion` : ""}`;
  $("hud-ai-val").textContent = `${tr.preset || "micro"} · ${arch.n_layers || 4}L×${arch.d_model || 96}D×${arch.n_heads || 4}H`;
  $("hud-ai-sub").textContent = Number.isFinite(ai.loss)
    ? `Loss ${ai.loss.toFixed(3)} · PPL ${ai.perplexity?.toFixed(1) || "—"} · ${((arch.total_params || 0) / 1000).toFixed(0)}K params`
    : `${((arch.total_params || 0) / 1000).toFixed(0)}K params · press Quick Demo or Train`;

  $("hud-bridge-mode").textContent = (br.mode || "coupled").toUpperCase();
  $("hud-bridge-coh").textContent = `${Math.round((br.coherence ?? 0.5) * 100)}%`;
  $("hud-bridge-flux").textContent = `→ ${(br.bio_to_ai_flux || 0).toFixed(2)} | ← ${(br.ai_to_bio_flux || 0).toFixed(2)}`;
  $("br-lr").textContent = `LR ×${(br.lr_multiplier || 1).toFixed(2)}`;
  $("br-sam").textContent = `SAM ×${(br.sam_multiplier || 1).toFixed(2)}`;
  $("br-ewc").textContent = `EWC ×${(br.ewc_multiplier || 1).toFixed(2)}`;
  $("br-noise").textContent = `Noise ×${(br.noise_multiplier || 1).toFixed(2)}`;
}

function renderObservatory() {
  const ai = state.ai, bio = state.bio;
  drawLineChart($("cv-obs-loss"), [
    { label: "AI Loss", data: state.lossSeries, color: "#38d9f5", fill: true },
    { label: "Bio Rate (Hz)", data: state.rateSeries, color: "#ff8b4a", rightAxis: true },
  ], { dualAxis: true, emptyText: "Press Quick Demo to plot live Transformer loss alongside Bio firing rate" });

  $("obs-acc").textContent = `Acc ${Number.isFinite(ai.accuracy) ? (ai.accuracy * 100).toFixed(0) + "%" : "—"}`;
  $("obs-cka").textContent = `CKA ${Number.isFinite(ai.mean_cka) ? ai.mean_cka.toFixed(2) : "—"}`;
  $("obs-sam").textContent = `SAM ${Number.isFinite(ai.sam_sharpness) ? ai.sam_sharpness.toFixed(3) : "—"}`;
  $("obs-tps").textContent = `${Number.isFinite(ai.tokens_per_sec) ? Math.round(ai.tokens_per_sec) : "—"} tok/s`;
  $("obs-pac-lzc").textContent = `PAC ${Number.isFinite(bio.theta_gamma_pac) ? bio.theta_gamma_pac.toFixed(2) : "—"} · LZC ${Number.isFinite(bio.lzc_complexity) ? bio.lzc_complexity.toFixed(2) : "—"}`;

  const bands = bio.oscillation_bands || {};
  BAND_META.forEach((b) => {
    const v = Math.max(0, Math.min(1, bands[b.key] || 0));
    const f = $(`bf-${b.key}`), p = $(`bp-${b.key}`);
    if (f) f.style.height = `${Math.max(4, v * 100)}%`;
    if (p) p.textContent = `${Math.round(v * 100)}%`;
  });

  const nms = bio.neuromodulator_levels || {};
  NM_META.forEach((n) => {
    const v = Math.max(0, Math.min(1, nms[n.key] ?? 0.5));
    const bar = $(`nmb-${n.key}`), val = $(`nmv-${n.key}`);
    if (bar) bar.style.width = `${v * 100}%`;
    if (val) val.textContent = `${Math.round(v * 100)}%`;
  });

  spikeRaster.draw($("cv-obs-raster"));
  $("obs-spikes-meta").textContent = `${bio.spike_count || 0} spikes / ms · E/I ${Number.isFinite(bio.ei_ratio) ? bio.ei_ratio.toFixed(2) : "—"}`;
}

function renderDiagnostics() {
  if (Array.isArray(state.bio.column_sync) && state.bio.column_sync.length) {
    drawHeatmap($("cv-diag-sync"), state.bio.column_sync, { rowLabels: COL_LABELS, colLabels: COL_LABELS, scheme: "amber", min: 0, max: 1 });
  }
  if (Array.isArray(state.ai.cka_matrix) && state.ai.cka_matrix.length) {
    const lbs = state.ai.cka_matrix.map((_, i) => `L${i}`);
    drawHeatmap($("cv-diag-cka"), state.ai.cka_matrix, { rowLabels: lbs, colLabels: lbs, scheme: "cyan", min: 0, max: 1, showValues: true });
  }
  if (Array.isArray(state.ai.activation_histograms)) {
    drawHistograms($("cv-diag-hist"), state.ai.activation_histograms);
  }
  document.querySelectorAll(".metric-card").forEach((el) => {
    const m = METRICS_CATALOG.find((x) => x.id === el.dataset.mid);
    if (!m) return;
    const arr = state.hist[`${m.src}:${m.key}`] || [];
    const cur = arr.length ? arr[arr.length - 1] : NaN;
    const mv = $(`mv-${m.id}`);
    if (mv) mv.textContent = m.format(cur);
    let pair = null;
    if (m.pairKey) {
      pair = state.hist[`bio:${m.pairKey}`] || [];
      const pv = pair.length ? pair[pair.length - 1] : NaN;
      const mp = $(`mp-${m.id}`);
      if (mp) mp.textContent = `${m.pairLabel} ${Number.isFinite(pv) ? pv.toFixed(2) : "—"}`;
    }
    const cv = $(`mc-${m.id}`);
    if (cv) drawSparkline(cv, arr, pair, { colorA: m.src === "bio" ? "#ff8b4a" : m.src === "bridge" ? "#34d399" : "#38d9f5", colorB: "#ff8b4a" });
  });
}

function renderTransformerTab() {
  const tr = state.training, arch = tr.architecture || {};
  $("st-params").textContent = arch.total_params ? arch.total_params.toLocaleString() : "—";
  $("st-trainable").textContent = arch.trainable_params ? arch.trainable_params.toLocaleString() : "—";
  $("st-replay").textContent = tr.replay_buffer_size ?? 0;
  $("st-ewc").textContent = tr.ewc_anchored ? "Active" : "None";
  $("chk-lora-only").checked = Boolean(tr.lora_only);
  if (tr.preset) $("sel-model-preset").value = tr.preset;
  syncRuntimeChrome();
  renderAttentionAndLens();
  if (landscapeViewer) landscapeViewer.draw();
}

function renderBioTab() {
  const bio = state.bio;
  $("bio-state-badge").textContent = bio.brain_state || "resting";
  $("bio-st-hz").textContent = Number.isFinite(bio.mean_firing_rate) ? `${bio.mean_firing_rate.toFixed(1)} Hz` : "—";
  $("bio-st-sigma").textContent = Number.isFinite(bio.criticality_sigma) ? bio.criticality_sigma.toFixed(3) : "—";
  $("bio-st-lzc").textContent = Number.isFinite(bio.lzc_complexity) ? bio.lzc_complexity.toFixed(3) : "—";
  $("bio-st-pac").textContent = Number.isFinite(bio.theta_gamma_pac) ? bio.theta_gamma_pac.toFixed(3) : "—";
  $("bio-st-ei").textContent = Number.isFinite(bio.ei_ratio) ? bio.ei_ratio.toFixed(2) : "—";
  $("bio-st-struct").textContent = `${bio.synaptogenesis_count || 0} / ${bio.pruned_count || 0}`;

  const lr = bio.lobe_rates || {};
  LOBES.forEach((l) => { const el = $(`lr-${l}`); if (el) el.textContent = `${(lr[l] || 0).toFixed(1)} Hz`; });
  syncPharmControls();
  syncLesionButtons();
  eegScope.draw($("cv-eeg"));
  drawPSD($("cv-psd"), bio.psd_freqs, bio.psd_power, bio.oscillation_bands);
  spikeRaster.draw($("cv-bio-raster"));
  drawLaminarCircuit($("cv-laminar"), bio.laminar_rates, bio.apical_error || 0, performance.now() / 1000);
}

function renderSelfModTab() {
  const o = state.opt || {};
  $("chk-sm-enabled").checked = Boolean(o.enabled);
  if (o.strategy) $("sel-sm-strategy").value = o.strategy;
  if (o.eval_every) $("inp-sm-every").value = o.eval_every;
  $("btn-sm-rollback").disabled = !o.can_rollback;
  $("sm-meta-badge").textContent = `GP: ${o.gp_observations || 0} obs · Gen ${o.evolutionary_generation || 0} · Lvl ${o.curriculum_level || 1}`;
  $("sm-rb-count").textContent = `${o.rollback_count || 0} rollbacks`;

  state.paretoHits = drawPareto($("cv-pareto"), o.pareto_front || []);
  syncHyperparamRack();

  const tb = $("pop-tbody");
  const pop = o.population || [], fits = o.population_fitness || [], gm = o.gp_mean || [], gs = o.gp_std || [];
  tb.innerHTML = pop.map((g, i) => `
    <tr>
      <td class="mono">${i}${i === o.active_genome_idx ? " ★" : ""}</td>
      <td class="mono">${fits[i] !== null && fits[i] !== undefined ? Number(fits[i]).toFixed(3) : "—"}</td>
      <td class="mono">${gm[i] !== undefined ? `${Number(gm[i]).toFixed(2)} ± ${Number(gs[i] || 0).toFixed(2)}` : "—"}</td>
      <td class="mono">${Number(g.learning_rate || 0).toExponential(1)}</td>
      <td class="mono">${Number(g.sam_rho || 0).toFixed(3)}</td>
      <td class="mono">${Number(g.ewc_lambda || 0).toFixed(2)}</td>
      <td><button class="btn ghost sm" style="min-height:20px;padding:1px 6px;font-size:9.5px;" data-apply-genome="${i}">Apply</button></td>
    </tr>
  `).join("");
  tb.querySelectorAll("[data-apply-genome]").forEach((b) => {
    b.addEventListener("click", async () => {
      const idx = Number(b.dataset.applyGenome);
      const g = (state.opt.population || [])[idx];
      if (!g) return;
      try {
        const r = await api("/api/self_modify/apply", { method: "POST", body: JSON.stringify({ params: g, reason: `Applied genome #${idx}` }) });
        state.training = r.training;
        syncHyperparamRack();
        toast(`Applied evolutionary genome #${idx}`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
  });

  const histBox = $("sm-history");
  if (!state.smHistory.length) {
    histBox.innerHTML = `<div class="card-sub">No autonomous modifications yet. Train or click <strong>Evaluate Now</strong>.</div>`;
  } else {
    histBox.innerHTML = [...state.smHistory].reverse().slice(0, 40).map((m) => `
      <div class="log-item ${m.rolled_back ? "rollback" : ""}">
        <div class="log-meta">
          <span><strong>${esc(m.parameter)}</strong> ${Number(m.old_value).toPrecision(3)} → <span style="color:var(--opt)">${Number(m.new_value).toPrecision(3)}</span></span>
          <span class="badge ${m.rolled_back ? "danger" : "opt"}">${esc(m.source)} · s${m.step} · ${Math.round((m.confidence || 0.5) * 100)}%</span>
        </div>
        <div class="card-sub">${esc(m.reason)}</div>
      </div>
    `).join("");
  }
}

function renderActiveTab(force = false) {
  renderTopbarAndHUD();
  if (state.activeTab === "observatory") renderObservatory();
  else if (state.activeTab === "diagnostics") renderDiagnostics();
  else if (state.activeTab === "transformer") { if (force) renderTransformerTab(); }
  else if (state.activeTab === "bio") renderBioTab();
  else if (state.activeTab === "selfmod") renderSelfModTab();
  else if (state.activeTab === "datasets") { if (force) renderCompareChart(); }
  updateMetricInspector();
}

function sendAudioFeaturesWS(sample, active = true) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (!active || !sample) {
    ws.send(JSON.stringify({ type: "audio_features", active: false }));
    return;
  }
  ws.send(JSON.stringify({
    type: "audio_features",
    active: true,
    energy: Number(sample.energy.toFixed(4)),
    low: Number(sample.low.toFixed(4)),
    mid: Number(sample.mid.toFixed(4)),
    high: Number(sample.high.toFixed(4)),
    flux: Number(sample.flux.toFixed(4)),
    activation: Number(sample.activation.toFixed(4)),
  }));
}

function updateAudioMeters(sample) {
  const vals = sample
    ? { energy: sample.energy, low: sample.low, mid: sample.mid, high: sample.high, flux: sample.flux, act: sample.activation }
    : { energy: 0, low: 0, mid: 0, high: 0, flux: 0, act: 0 };
  for (const [k, v] of Object.entries(vals)) {
    const fill = $(`am-${k}`), lbl = $(`amv-${k}`);
    if (fill) fill.style.width = `${Math.round(v * 100)}%`;
    if (lbl) lbl.textContent = v.toFixed(2);
  }
  const tag = $("audio-state-tag");
  if (tag && audioAnalyzer?.fileName) {
    const desc = describeAudioSample(sample);
    tag.style.display = "inline-flex";
    tag.textContent = desc.tag;
  }
}

function updateAudioPrivacyPill() {
  const pill = $("audio-privacy-pill");
  if (!pill) return;
  if (audioFeedCortex) {
    pill.textContent = "Local audio · sending 6 band numbers";
    pill.classList.add("streaming");
  } else {
    pill.textContent = "Local only · no upload";
    pill.classList.remove("streaming");
  }
}

function loadLocalAudioFile(file) {
  if (!file || !audioAnalyzer) return;
  audioAnalyzer.loadFile(file);
  $("audio-deck-title").textContent = file.name;
  $("audio-deck-sub").textContent = "Loaded locally in your browser (never uploaded). Press Play to drive the 3D brains.";
  $("audio-deck-player").hidden = false;
  updateAudioMeters(null);
  switchTab("observatory");
  logEvent("AUDIO", `Loaded local track “${file.name}” (browser-only)`, "bio");
  toast(`Loaded “${file.name}” locally — press Play!`, "ok");
}

function rafTick(now) {
  requestAnimationFrame(rafTick);
  if (audioAnalyzer && audioAnalyzer.isPlaying()) {
    const sample = audioAnalyzer.readFeatures();
    if (sample) {
      audioWasActive = true;
      if (stage) stage.setAudioFeatures(audioDrive3D ? sample : null);
      if (now - lastAudioUiAt >= 80) {
        lastAudioUiAt = now;
        updateAudioMeters(sample);
      }
      if (audioFeedCortex && now - lastAudioWsAt >= 160) {
        lastAudioWsAt = now;
        sendAudioFeaturesWS(sample, true);
      }
    }
  } else if (audioWasActive) {
    audioWasActive = false;
    if (stage) stage.setAudioFeatures(null);
    updateAudioMeters(null);
    if (audioFeedCortex) sendAudioFeaturesWS(null, false);
  }
  if ((dirtyRender && now - lastFrameAt >= 85) || (state.activeTab === "bio" && now - lastFrameAt >= 120)) {
    dirtyRender = false;
    lastFrameAt = now;
    renderActiveTab(false);
  }
}

// ── Attention, Head Ablation & Logit Lens ──────────────────────────
function renderAttentionAndLens() {
  const d = state.inspectData;
  if (!d) return;
  $("insp-loss").textContent = `Loss ${d.loss.toFixed(3)}`;
  $("insp-ppl").textContent = `PPL ${d.perplexity.toFixed(2)}`;

  const L = d.n_layers, H = d.n_heads;
  state.viewLayer = Math.min(state.viewLayer, L - 1);
  state.viewHead = Math.min(state.viewHead, H - 1);
  const mat = d.attention[state.viewLayer][state.viewHead];
  state.attnGeom = drawHeatmap($("cv-attn"), mat, {
    rowLabels: d.tokens, colLabels: d.tokens, scheme: "magma", min: 0, max: 1,
  });

  const grid = $("head-grid");
  grid.innerHTML = Array.from({ length: L }, (_, li) => `
    <div class="head-row">
      <span class="head-lbl">L${li}</span>
      ${Array.from({ length: H }, (_, hi) => {
        const alive = d.ablation_mask[li][hi] === 1;
        const sel = li === state.viewLayer && hi === state.viewHead;
        return `<button class="head-btn ${alive ? "" : "ablated"} ${sel ? "viewing" : ""}" data-lh="${li}:${hi}" title="L${li}H${hi} (${alive ? "active" : "ablated"})">H${hi}</button>`;
      }).join("")}
    </div>
  `).join("");

  grid.querySelectorAll(".head-btn").forEach((b) => {
    b.addEventListener("click", async (e) => {
      const [li, hi] = b.dataset.lh.split(":").map(Number);
      state.viewLayer = li; state.viewHead = hi;
      if (e.shiftKey) await toggleAblate(li, hi);
      else renderAttentionAndLens();
    });
  });

  // Logit lens table
  const maxShow = Math.min(d.tokens.length, 28);
  let html = `<table class="lens-table"><thead><tr><th>Layer</th>`;
  for (let s = 0; s < maxShow; s++) html += `<th>${esc(d.tokens[s])}</th>`;
  html += `</tr></thead><tbody>`;
  for (let li = 0; li < L; li++) {
    html += `<tr><td class="row-hdr">L${li}</td>`;
    for (let s = 0; s < maxShow; s++) {
      const cell = d.logit_lens[li][s];
      const alpha = Math.max(0.06, Math.min(0.85, cell.prob));
      const bg = `rgba(56, 217, 245, ${alpha.toFixed(2)})`;
      const fg = alpha > 0.52 ? "#050911" : "#eef3ff";
      const tip = cell.candidates.map((c) => `${c.label}: ${(c.prob * 100).toFixed(1)}%`).join(" | ");
      html += `<td style="background:${bg};color:${fg};" title="${esc(tip)} (H=${cell.entropy})">${esc(cell.top)}</td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody></table>`;
  $("logit-lens").innerHTML = html;
}

async function runInspect() {
  const text = $("inp-inspect").value.trim();
  if (text.length < 2) return;
  try {
    state.inspectData = await api("/api/inspect", { method: "POST", body: JSON.stringify({ text, max_tokens: 34 }) });
    renderAttentionAndLens();
  } catch (e) { toast(e.message, "err"); }
}

async function toggleAblate(layer, head) {
  if (!state.inspectData) return;
  const alive = state.inspectData.ablation_mask[layer][head] === 1;
  try {
    await api("/api/ablate", { method: "POST", body: JSON.stringify({ layer, head, ablated: alive }) });
    toast(`${alive ? "Ablated" : "Restored"} head L${layer}H${head}`, alive ? "warn" : "ok");
    await runInspect();
  } catch (e) { toast(e.message, "err"); }
}

// ── Dataset Analyzer ───────────────────────────────────────────────
async function runDatasetFile(file) {
  if (isAudioFile(file)) {
    loadLocalAudioFile(file);
    return;
  }
  const fd = new FormData();
  fd.append("file", file);
  toast(`Analyzing ${file.name}…`);
  try {
    const res = await api("/api/analyze-dataset?max_frames=100", { method: "POST", body: fd });
    state.dsFrames = res.frames || [];
    state.dsTrainText = res.trainable_text || "";
    $("ds-result").style.display = "flex";
    const rng = $("rng-ds-frame");
    rng.max = Math.max(0, state.dsFrames.length - 1);
    rng.value = Math.max(0, state.dsFrames.length - 1);
    const sum = res.summary?.summary || res.summary || {};
    $("ds-stats").innerHTML = `
      <div class="stat-box"><span>File</span><strong style="font-size:11px;">${esc(res.filename)}</strong></div>
      <div class="stat-box"><span>Frames</span><strong>${res.frame_count}</strong></div>
      <div class="stat-box"><span>Rows / Chars</span><strong>${sum.rows ?? sum.lines ?? state.dsTrainText.length}</strong></div>
      <div class="stat-box"><span>Type</span><strong>${esc(sum.file_type || sum.format || "text")}</strong></div>
    `;
    $("ds-summary").textContent = JSON.stringify(sum, null, 2);
    applyDatasetFrame(state.dsFrames.length - 1);
    logEvent("DATASET", `Analyzed ${res.filename} (${res.frame_count} cognitive frames)`, "ai");
    toast(`Analysis complete: ${res.filename}`, "ok");
  } catch (e) { toast(e.message, "err"); }
}

function applyDatasetFrame(idx) {
  const f = state.dsFrames[idx];
  if (!f) return;
  $("ds-phase").textContent = `${f.phase || "encoding"} · ${Math.round((f.progress || 0) * 100)}%`;
  if (stage && f.human?.regions) {
    const fakeBio = { lobe_rates: f.human.regions, lesioned_lobes: state.bioState.lesioned_lobes, brain_state: f.phase === "consolidation" ? "consolidating" : "active" };
    const fakeAi = { layer_activation_norms: f.ai?.layer_activations || [0.4, 0.5, 0.7, 0.9] };
    stage.updateMetrics(fakeAi, fakeBio, state.bridge);
  }
}

// ── Experiments ────────────────────────────────────────────────────
async function refreshExperiments() {
  try {
    const r = await api("/api/experiments");
    state.experiments = r.experiments || [];
    renderExperiments();
  } catch {}
}

function renderExperiments() {
  const opts = state.experiments.map((e) => `<option value="${esc(e.id)}">${esc(e.name)} (${e.series?.loss?.length || 0} pts)</option>`).join("");
  const sa = $("sel-cmp-a"), sb = $("sel-cmp-b");
  const prevA = sa.value, prevB = sb.value;
  sa.innerHTML = `<option value="">— Run A —</option>${opts}`;
  sb.innerHTML = `<option value="">— Run B —</option>${opts}`;
  if (prevA) sa.value = prevA; else if (state.experiments[0]) sa.value = state.experiments[0].id;
  if (prevB) sb.value = prevB; else if (state.experiments[1]) sb.value = state.experiments[1].id;

  const box = $("exp-list");
  if (!state.experiments.length) {
    box.innerHTML = `<div class="card-sub">No saved experiments yet. Train a run and click <strong>Save Current Run</strong>.</div>`;
  } else {
    box.innerHTML = state.experiments.map((e) => {
      const ls = e.series?.loss || [];
      const lastL = ls.length ? ls[ls.length - 1].toFixed(3) : "—";
      return `
        <div class="log-item row-between">
          <div>
            <strong>${esc(e.name)}</strong>
            <div class="card-sub mono">Loss ${lastL} · ${ls.length} steps · ${esc(e.meta?.preset || "micro")} · ${esc(e.meta?.bridge_mode || "coupled")}</div>
          </div>
          <div class="row">
            <button class="btn ghost sm" data-exp-dl="${esc(e.id)}">↓ JSON</button>
            <button class="btn danger sm" data-exp-del="${esc(e.id)}">✕</button>
          </div>
        </div>
      `;
    }).join("");
    box.querySelectorAll("[data-exp-dl]").forEach((b) => b.addEventListener("click", () => {
      const e = state.experiments.find((x) => x.id === b.dataset.expDl);
      if (e) downloadBlob(JSON.stringify(e, null, 2), `neural-sim-${e.id}.json`, "application/json");
    }));
    box.querySelectorAll("[data-exp-del]").forEach((b) => b.addEventListener("click", async () => {
      await api(`/api/experiments/${b.dataset.expDel}`, { method: "DELETE" });
      refreshExperiments();
    }));
  }
  renderCompareChart();
}

function renderCompareChart() {
  const metric = $("sel-cmp-metric")?.value || "loss";
  const a = state.experiments.find((e) => e.id === $("sel-cmp-a")?.value);
  const b = state.experiments.find((e) => e.id === $("sel-cmp-b")?.value);
  const sets = [];
  if (a?.series?.[metric]?.length) sets.push({ label: a.name, data: a.series[metric], color: "#38d9f5" });
  if (b?.series?.[metric]?.length) sets.push({ label: b.name, data: b.series[metric], color: "#ff8b4a" });
  drawLineChart($("cv-compare"), sets, { emptyText: "Save two training runs to overlay their curves side-by-side" });
}

function downloadBlob(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ── WebSocket ──────────────────────────────────────────────────────
function connectWS() {
  const url = new URL("/ws", window.location.href);
  url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(url);

  ws.onopen = () => {
    state.connected = true;
    wsRetry = 1000;
    renderTopbarAndHUD();
  };

  ws.onmessage = (evt) => {
    let msg;
    try { msg = JSON.parse(evt.data); } catch { return; }
    if (msg.type === "hello") {
      if (msg.training) state.training = msg.training;
      if (msg.runtime) state.runtime = { ...state.runtime, ...msg.runtime };
      if (msg.bio_state) { state.bioState = msg.bio_state; renderBioPresets(); syncPharmControls(); syncLesionButtons(); }
      if (msg.self_modify) state.opt = msg.self_modify;
      if (Array.isArray(msg.history)) state.smHistory = msg.history;
      if (msg.bridge) {
        state.bridge = msg.bridge;
        $("sel-bridge-mode").value = msg.bridge.mode || "coupled";
        $("rng-bridge-strength").value = msg.bridge.strength ?? 0.65;
        $("val-bridge-strength").textContent = `${Math.round((msg.bridge.strength ?? 0.65) * 100)}%`;
      }
      ingestTelemetry(msg.ai, msg.bio, msg.bridge, true);
      syncRuntimeChrome();
      syncHyperparamRack();
      renderActiveTab(true);
    } else if (msg.type === "metrics") {
      if (msg.self_modify) state.opt = msg.self_modify;
      ingestTelemetry(msg.ai, msg.bio, msg.bridge, Boolean(msg.ambient));
    } else if (msg.type === "self_modify_event") {
      state.smHistory.push(msg);
      if (stage) stage.triggerSelfModifyRipple();
      sonifier.ping(msg.rolled_back ? 220 : 659.25, 0.08, 0.35);
      logEvent(msg.rolled_back ? "ROLLBACK" : "SELF-MOD", `${msg.parameter}: ${Number(msg.old_value).toPrecision(3)} → ${Number(msg.new_value).toPrecision(3)} (${msg.reason})`, msg.rolled_back ? "danger" : "opt");
      api("/api/status").then((s) => { state.training = s.training; state.opt = s.self_modify; syncHyperparamRack(); }).catch(() => {});
    } else if (msg.type === "train_state") {
      if (msg.action === "started") { state.training.running = true; state.training.paused = false; logEvent("TRAIN", "Training loop started", "ai"); }
      if (msg.action === "paused") { state.training.paused = true; logEvent("TRAIN", "Training paused", ""); }
      if (msg.action === "resumed") { state.training.paused = false; logEvent("TRAIN", "Training resumed", "ai"); }
      if (msg.action === "stopped" || msg.action === "completed") {
        state.training.running = false; state.training.paused = false;
        if (msg.saved_checkpoint) {
          state.runtime.saved_checkpoint = msg.saved_checkpoint;
          syncRuntimeChrome();
        }
        logEvent("TRAIN", `Training ${msg.action}`, "bridge");
      }
      renderTopbarAndHUD();
    } else if (msg.type === "bio_event") {
      if (msg.event === "stimulate" && stage) stage.triggerStimulus(msg.target, msg.amplitude >= 0 ? 1 : -1);
      if (msg.event === "lesion") { state.bioState.lesioned_lobes = msg.lesioned_lobes || []; syncLesionButtons(); }
    } else if (msg.type === "error") {
      toast(msg.message || "Server error", "err");
    }
  };

  ws.onclose = () => {
    state.connected = false;
    renderTopbarAndHUD();
    setTimeout(connectWS, wsRetry);
    wsRetry = Math.min(8000, Math.round(wsRetry * 1.4));
  };
  ws.onerror = () => {};
}

// ── Wire All UI Listeners ──────────────────────────────────────────
function bindUI() {
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("modal-close").addEventListener("click", closeModal);
  $("modal").addEventListener("click", (e) => { if (e.target === $("modal")) closeModal(); });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") return closeModal();
    if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    const tabs = ["observatory", "diagnostics", "transformer", "bio", "selfmod", "datasets", "audio"];
    if (e.key >= "1" && e.key <= "7") switchTab(tabs[Number(e.key) - 1]);
    if (e.key === " " && state.training.running) { e.preventDefault(); $("btn-pause-resume").click(); }
  });

  // Topbar actions
  $("btn-quick-demo").addEventListener("click", async () => {
    const cid = $("sel-quick-corpus").value || "neuro_ai";
    try {
      await api("/api/train/quick-demo", { method: "POST", body: JSON.stringify({ corpus_id: cid, num_steps: 220 }) });
      toast("Started live coupled training demo!", "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-pause-resume").addEventListener("click", async () => {
    try { await api(state.training.paused ? "/api/train/resume" : "/api/train/pause", { method: "POST" }); }
    catch (e) { toast(e.message, "err"); }
  });
  $("btn-stop").addEventListener("click", async () => {
    try { await api("/api/train/stop", { method: "POST" }); }
    catch (e) { toast(e.message, "err"); }
  });
  $("btn-sleep-top").addEventListener("click", async () => {
    try {
      toast("Entering coordinated NREM sleep replay…");
      const r = await api("/api/model/sleep-consolidate", { method: "POST", body: JSON.stringify({ ai_steps: 8, bio_steps: 80 }) });
      logEvent("SLEEP", `NREM replay: Bio 80ms + AI ${r.ai?.steps || 0} replay steps`, "opt");
      toast(`Sleep consolidation done (AI ${r.ai?.steps || 0} steps)`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-upload-audio").addEventListener("click", () => $("file-audio-local").click());
  $("btn-ds-audio").addEventListener("click", () => $("file-audio-local").click());
  $("btn-open-audio-tab").addEventListener("click", () => switchTab("audio"));
  $("btn-open-audio-tab-ds").addEventListener("click", () => switchTab("audio"));

  const faudio = $("file-audio-local");
  faudio.addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) loadLocalAudioFile(f);
    e.target.value = "";
  });
  const adeck = $("audio-deck");
  adeck.addEventListener("dragover", (e) => { e.preventDefault(); adeck.classList.add("drag"); });
  adeck.addEventListener("dragleave", () => adeck.classList.remove("drag"));
  adeck.addEventListener("drop", (e) => {
    e.preventDefault();
    adeck.classList.remove("drag");
    const f = e.dataTransfer?.files?.[0];
    if (!f) return;
    if (!isAudioFile(f)) {
      toast("Drop an audio file (MP3, WAV, OGG, FLAC, M4A) — or use Datasets & Runs for CSV/JSON.", "warn");
      return;
    }
    loadLocalAudioFile(f);
  });
  $("chk-audio-3d").addEventListener("change", (e) => {
    audioDrive3D = e.target.checked;
    if (!audioDrive3D && stage) stage.setAudioFeatures(null);
  });
  $("chk-audio-cortex").addEventListener("change", (e) => {
    audioFeedCortex = e.target.checked;
    updateAudioPrivacyPill();
    if (!audioFeedCortex) sendAudioFeaturesWS(null, false);
  });
  $("btn-audio-clear").addEventListener("click", () => {
    if (audioAnalyzer) audioAnalyzer.clear();
    audioWasActive = false;
    if (stage) stage.setAudioFeatures(null);
    if (audioFeedCortex) sendAudioFeaturesWS(null, false);
    $("audio-deck-player").hidden = true;
    $("audio-state-tag").style.display = "none";
    $("audio-deck-title").textContent = "Audio-Reactive Input";
    $("audio-deck-sub").textContent = "Choose or drop a local audio file (MP3, WAV, OGG, FLAC, M4A) to drive the 3D brains in real time. Audio stays in your browser.";
    updateAudioMeters(null);
  });
  $("audio-player").addEventListener("play", async () => {
    try {
      await audioAnalyzer?.ensureGraph();
      $("audio-deck-sub").textContent = "Playing locally in your browser — extracting RMS energy, low/mid/high bands, and spectral flux.";
    } catch (err) {
      toast(err.message || "Unable to start Web Audio analysis", "err");
    }
  });
  $("audio-player").addEventListener("pause", () => {
    if (audioAnalyzer?.fileName) $("audio-deck-sub").textContent = "Paused · press Play to resume live analysis.";
  });
  $("audio-player").addEventListener("ended", () => {
    if (audioAnalyzer?.fileName) $("audio-deck-sub").textContent = "Playback finished · replay or choose another local audio file.";
  });
  $("audio-player").addEventListener("error", () => {
    if (audioAnalyzer?.fileName) toast("Could not decode that audio file in this browser.", "err");
  });

  $("btn-sonify").addEventListener("click", () => {
    const on = sonifier.toggle();
    $("btn-sonify").textContent = on ? "♪ EEG Synth On" : "♪ EEG Synth Off";
    $("btn-sonify").classList.toggle("active", on);
  });
  $("btn-help").addEventListener("click", () => {
    openModal("About Neural-Sim v2 & API", `
      <p style="margin-top:0;color:var(--text-dim);">
        <strong>Neural-Sim v2</strong> runs two genuinely simulated, bidirectionally coupled neural systems side-by-side in real time:
      </p>
      <ul style="color:var(--text-dim);padding-left:18px;line-height:1.6;">
        <li><strong>Biological Cortex (1,090 neurons)</strong> — 10 laminar cortical columns (800 exc / 200 inh, strict Dale's law) + 40 thalamic (TC/TRN) + 50 cerebellar neurons with AMPA, NMDA (Jahr-Stevens Mg²⁺ block), GABA<sub>A</sub> conductances, axonal delays, tri-factor dopamine-gated STDP, synaptogenesis, 0.49 Hz Hann FFT PSD, criticality σ, LZC, and θ-γ PAC.</li>
        <li><strong>Artificial Transformer (Pure-NumPy, exact analytical backprop)</strong> — Lossless 256-byte UTF-8 decoder with RMSNorm, RoPE, causal multi-head attention, SwiGLU MLP, LoRA adapters, AdamW + LLRD + SGDR, SAM, prioritized replay + PCGrad, EWC Fisher regularization, and EMA teacher distillation.</li>
        <li><strong>Neuro-Bridge</strong> — Closed-loop modulation between AI loss/entropy/gradients and Bio neuromodulators/criticality/lobe currents.</li>
        <li><strong>Self-Modify Engine</strong> — Hybrid diagnostic planner, RBF Gaussian Process Expected Improvement, multi-objective Pareto front, evolutionary population, delayed confidence scoring, and auto-rollback.</li>
      </ul>
      <p class="card-sub">Shortcuts: <code>1–7</code> switch views · <code>Space</code> pause/resume · <code>Esc</code> close dialog · Click the Bio brain to deliver a live TMS pulse.</p>
      <p class="card-sub">Interactive OpenAPI docs available at <a href="/docs" target="_blank">/docs</a> · GPU/PyTorch mode: <code>python launch.py --backend torch --model &lt;path-or-hf-id&gt;</code></p>
    `);
  });

  // 3D Stage toolbar
  document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-cam]").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    stage?.setCamera(b.dataset.cam);
  }));
  $("btn-morph").addEventListener("click", () => {
    state.morphOn = !state.morphOn;
    stage?.setMorph(state.morphOn ? 1 : 0);
    $("btn-morph").textContent = state.morphOn ? "⬡ Morph: Transformer" : "⬡ Morph: Brain";
    $("btn-morph").classList.toggle("active", state.morphOn);
  });
  $("btn-autorotate").addEventListener("click", () => {
    const next = !$("btn-autorotate").classList.contains("active");
    $("btn-autorotate").classList.toggle("active", next);
    stage?.setAutoRotate(next);
  });
  const updateSlice = () => stage?.setSlice($("sel-slice-axis").value, $("rng-slice-pos").value);
  $("sel-slice-axis").addEventListener("change", updateSlice);
  $("rng-slice-pos").addEventListener("input", updateSlice);
  $("sel-points").addEventListener("change", (e) => stage?.setPointCount(Number(e.target.value)));

  // Bridge & Quick Train
  const pushBridge = async () => {
    const mode = $("sel-bridge-mode").value;
    const strength = Number($("rng-bridge-strength").value);
    $("val-bridge-strength").textContent = `${Math.round(strength * 100)}%`;
    try { state.bridge = await api("/api/bridge", { method: "POST", body: JSON.stringify({ mode, strength }) }); }
    catch (e) { toast(e.message, "err"); }
  };
  $("sel-bridge-mode").addEventListener("change", pushBridge);
  $("rng-bridge-strength").addEventListener("input", () => { $("val-bridge-strength").textContent = `${Math.round($("rng-bridge-strength").value * 100)}%`; });
  $("rng-bridge-strength").addEventListener("change", pushBridge);

  $("btn-quick-train").addEventListener("click", async () => {
    const cid = $("sel-quick-corpus").value;
    const c = state.corpora.find((x) => x.id === cid) || state.corpora[0];
    const steps = Number($("inp-quick-steps").value || 200);
    if (!c) return;
    try {
      await api("/api/train", { method: "POST", body: JSON.stringify({ text: c.text, num_steps: steps }) });
      toast(`Training on ${c.title} (${steps} steps)`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-quick-ewc").addEventListener("click", () => $("btn-lab-ewc").click());
  $("btn-quick-tms").addEventListener("click", () => fireTMS("frontal", 1));
  $("btn-clear-events").addEventListener("click", () => { $("obs-events").innerHTML = ""; });

  // Transformer Lab
  $("sel-model-preset").addEventListener("change", async (e) => {
    try {
      const r = await api("/api/model/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value }) });
      state.training = r.state; state.ai = {}; state.lossSeries = []; state.inspectData = null;
      renderTransformerTab();
      toast(`Switched Transformer preset to ${e.target.value}`, "ok");
    } catch (err) { toast(err.message, "err"); }
  });
  $("chk-lora-only").addEventListener("change", async (e) => {
    try {
      const r = await api("/api/model/lora-mode", { method: "POST", body: JSON.stringify({ lora_only: e.target.checked }) });
      state.training = r.state;
      renderTransformerTab();
      toast(e.target.checked ? "LoRA-only mode (base weights frozen)" : "Full + LoRA fine-tuning", "ok");
    } catch (err) { toast(err.message, "err"); }
  });
  $("sel-lab-corpus").addEventListener("change", (e) => {
    const c = state.corpora.find((x) => x.id === e.target.value);
    if (c) $("txt-corpus").value = c.text;
  });
  $("file-corpus").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    $("txt-corpus").value = (await f.text()).slice(0, 60000);
    toast(`Loaded ${f.name}`, "ok");
  });
  $("btn-lab-train").addEventListener("click", async () => {
    const text = $("txt-corpus").value;
    const steps = Number($("inp-lab-steps").value || 250);
    if (text.trim().length < 8) return toast("Provide at least 8 characters of training text.", "warn");
    try {
      await api("/api/train", { method: "POST", body: JSON.stringify({ text, num_steps: steps }) });
      toast(`Training started (${steps} steps)`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-lab-ewc").addEventListener("click", async () => {
    try {
      const r = await api("/api/model/ewc-snapshot", { method: "POST", body: JSON.stringify({ text: $("txt-corpus").value || null }) });
      if (r.status === "ok") {
        state.training.ewc_anchored = true;
        renderTransformerTab();
        logEvent("EWC", `Anchored ${(r.fisher_params || 0).toLocaleString()} Fisher weights (loss ${r.baseline_loss})`, "bridge");
        toast(`EWC Fisher snapshot saved (loss ${r.baseline_loss})`, "ok");
      } else toast("Train or paste text before snapshotting EWC.", "warn");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-lab-reset").addEventListener("click", async () => {
    try {
      const r = await api("/api/model/reset", { method: "POST" });
      state.training = r.state; state.ai = {}; state.lossSeries = []; state.inspectData = null;
      renderTransformerTab();
      toast("Transformer weights reset", "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-lab-prune")?.addEventListener("click", async () => {
    try {
      const r = await api("/api/model/prune", { method: "POST", body: JSON.stringify({}) });
      state.training = r.state || state.training;
      renderTransformerTab();
      logEvent("PRUNE", `Zeroed ${(r.pruned || 0).toLocaleString()} / ${(r.total || 0).toLocaleString()} LoRA weights (${Math.round((r.sparsity || 0) * 100)}% sparse, |w| < ${r.threshold})`, "ai");
      toast(`Pruned ${Math.round((r.sparsity || 0) * 100)}% of LoRA weights`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-ckpt-save-local")?.addEventListener("click", async () => {
    try {
      const r = await api("/api/checkpoint/save-local", { method: "POST" });
      state.runtime.saved_checkpoint = r.saved;
      syncRuntimeChrome();
      toast(`Saved checkpoint locally (${r.saved.preset}, step ${r.saved.step})`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-ckpt-restore")?.addEventListener("click", async () => {
    try {
      const r = await api("/api/checkpoint/restore", { method: "POST" });
      state.training = r.state;
      renderTransformerTab();
      syncRuntimeChrome();
      toast(`Restored saved checkpoint (${r.state.preset}, step ${r.state.step})`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-shutdown")?.addEventListener("click", async () => {
    if (!window.confirm("Save your latest checkpoint and stop the local Neural-Sim server?")) return;
    try {
      await api("/api/shutdown", { method: "POST" });
      toast("Neural-Sim saved & shutting down — you can close this browser tab.", "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-ckpt-export").addEventListener("click", async () => {
    try {
      const data = await api("/api/checkpoint/export");
      downloadBlob(JSON.stringify(data), `neural-sim-${data.preset}-step${data.step}.json`, "application/json");
      toast(`Exported checkpoint (${(data.bytes / 1024).toFixed(0)} KB)`, "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("file-ckpt").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const payload = JSON.parse(await f.text());
      const r = await api("/api/checkpoint/import", { method: "POST", body: JSON.stringify(payload) });
      state.training = r.state;
      renderTransformerTab();
      toast(`Imported checkpoint (${r.state.preset}, step ${r.state.step})`, "ok");
    } catch (err) { toast(err.message, "err"); }
  });

  // Generation & Token Microscope
  ["temp", "topk", "max"].forEach((k) => {
    $(`rng-gen-${k}`).addEventListener("input", (e) => { $(`val-gen-${k}`).textContent = e.target.value; });
  });
  $("btn-generate").addEventListener("click", async () => {
    const prompt = $("inp-chat-prompt").value;
    if (!prompt) return;
    $("btn-generate").disabled = true;
    try {
      const res = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          max_tokens: Number($("rng-gen-max").value),
          temperature: Number($("rng-gen-temp").value),
          top_k: Number($("rng-gen-topk").value),
        }),
      });
      const box = $("chat-tokens");
      box.innerHTML = `<span class="tok-chip prompt-tok">${esc(prompt)}</span>` + (res.tokens || []).map((t, i) => {
        const bg = `rgba(56, 217, 245, ${(0.08 + t.prob * 0.52).toFixed(2)})`;
        return `<span class="tok-chip" data-ti="${i}" style="background:${bg};" title="p=${(t.prob * 100).toFixed(1)}% H=${t.entropy}">${esc(t.label)}</span>`;
      }).join("");
      const showTok = (idx) => {
        const t = res.tokens[idx];
        if (!t) return;
        box.querySelectorAll(".tok-chip").forEach((el) => el.classList.toggle("selected", el.dataset.ti === String(idx)));
        const pb = $("token-probs");
        pb.style.display = "block";
        pb.innerHTML = `<div class="row-between" style="margin-bottom:5px;"><strong class="mono">Token “${esc(t.label)}” (p=${(t.prob * 100).toFixed(1)}%)</strong><span class="card-sub mono">H = ${t.entropy} nats</span></div>` +
          t.top_k.map((c) => `
            <div class="prob-bar-row">
              <span>${esc(c.label)}</span>
              <div class="prob-track"><div class="prob-fill" style="width:${(c.prob * 100).toFixed(1)}%;"></div></div>
              <span style="text-align:right;">${(c.prob * 100).toFixed(1)}%</span>
            </div>
          `).join("");
      };
      box.querySelectorAll("[data-ti]").forEach((el) => el.addEventListener("click", () => showTok(Number(el.dataset.ti))));
      if (res.tokens?.length) showTok(0);
    } catch (e) { toast(e.message, "err"); }
    finally { $("btn-generate").disabled = false; }
  });

  // Inspect, Ablate, Attention hover tooltip, Landscape
  $("btn-inspect").addEventListener("click", runInspect);
  $("btn-toggle-ablate-cur").addEventListener("click", () => toggleAblate(state.viewLayer, state.viewHead));
  $("btn-clear-ablate").addEventListener("click", async () => {
    await api("/api/ablate/clear", { method: "POST" });
    toast("All attention heads restored", "ok");
    runInspect();
  });
  const attnCv = $("cv-attn"), tip = $("tooltip");
  attnCv.addEventListener("pointermove", (e) => {
    const g = state.attnGeom, d = state.inspectData;
    if (!g || !d) return;
    const rect = attnCv.getBoundingClientRect();
    const col = Math.floor((e.clientX - rect.left - g.padL) / g.cw);
    const row = Math.floor((e.clientY - rect.top - g.padT) / g.ch);
    if (row >= 0 && row < g.rows && col >= 0 && col < g.cols) {
      const w = d.attention[state.viewLayer][state.viewHead][row][col];
      tip.style.display = "block";
      tip.style.left = `${e.clientX + 12}px`;
      tip.style.top = `${e.clientY + 12}px`;
      tip.textContent = `L${state.viewLayer}H${state.viewHead}\nQ[${row}] ${d.tokens[row]} → K[${col}] ${d.tokens[col]}\nweight = ${(w * 100).toFixed(1)}%`;
    } else tip.style.display = "none";
  });
  attnCv.addEventListener("pointerleave", () => { tip.style.display = "none"; });

  landscapeViewer = new LandscapeViewer($("cv-landscape"));
  $("btn-landscape").addEventListener("click", async () => {
    $("btn-landscape").disabled = true;
    try {
      const r = Number($("inp-land-r").value || 0.28);
      const data = await api("/api/landscape", { method: "POST", body: JSON.stringify({ grid_size: 11, radius: r }) });
      landscapeViewer.setData(data);
      toast(`Computed 11×11 loss surface (center ${data.center_loss.toFixed(3)})`, "ok");
    } catch (e) { toast(e.message, "err"); }
    finally { $("btn-landscape").disabled = false; }
  });

  // Bio Tab actions
  $("rng-eeg-gain").addEventListener("input", (e) => { eegScope.gain = Number(e.target.value); });
  $("btn-bio-sleep").addEventListener("click", async () => {
    await api("/api/bio/sleep?duration_steps=80", { method: "POST" });
    toast("Triggered 80ms NREM slow-wave sleep cycle", "ok");
  });
  $("btn-bio-reset").addEventListener("click", async () => {
    const r = await api("/api/bio/reset", { method: "POST" });
    state.bioState = r.state;
    renderBioPresets(); syncPharmControls(); syncLesionButtons();
    toast("Bio cortex reset to warm awake baseline", "ok");
  });
  $("btn-restore-lesions").addEventListener("click", async () => {
    const r = await api("/api/bio/lesion", { method: "POST", body: JSON.stringify({ lobe: "all", lesioned: false }) });
    state.bioState.lesioned_lobes = r.lesioned_lobes;
    syncLesionButtons();
    toast("All cortical regions restored", "ok");
  });

  // Self-Modify Tab actions
  const pushSMCfg = async () => {
    try {
      state.opt = await api("/api/self_modify/config", {
        method: "POST",
        body: JSON.stringify({
          enabled: $("chk-sm-enabled").checked,
          strategy: $("sel-sm-strategy").value,
          eval_every: Number($("inp-sm-every").value || 25),
        }),
      });
    } catch (e) { toast(e.message, "err"); }
  };
  $("chk-sm-enabled").addEventListener("change", pushSMCfg);
  $("sel-sm-strategy").addEventListener("change", pushSMCfg);
  $("inp-sm-every").addEventListener("change", pushSMCfg);
  $("btn-sm-eval").addEventListener("click", async () => {
    try {
      const r = await api("/api/self_modify", { method: "POST" });
      state.opt = r.state;
      renderSelfModTab();
      toast(r.status === "modified" ? `Modified ${r.modification.parameter}` : "Evaluated — no change needed", "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-sm-rollback").addEventListener("click", async () => {
    try {
      const r = await api("/api/self_modify/rollback", { method: "POST" });
      state.opt = r.state;
      const st = await api("/api/status");
      state.training = st.training;
      renderSelfModTab();
      toast("Rolled back to previous parameter checkpoint", "warn");
    } catch (e) { toast(e.message, "err"); }
  });
  $("btn-sm-reset").addEventListener("click", async () => {
    const r = await api("/api/self_modify/reset", { method: "POST" });
    state.opt = r.state; state.smHistory = [];
    renderSelfModTab();
    toast("Self-modification optimizer reset", "ok");
  });
  $("cv-pareto").addEventListener("click", async (e) => {
    const rect = $("cv-pareto").getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const hit = state.paretoHits.find((h) => Math.hypot(h.x - x, h.y - y) <= 13);
    if (!hit) return;
    const r = await api("/api/self_modify/apply", { method: "POST", body: JSON.stringify({ params: hit.point.parameters, reason: `Applied Pareto point (step ${hit.point.step})` }) });
    state.training = r.training;
    syncHyperparamRack();
    toast(`Applied Pareto config from step ${hit.point.step}`, "ok");
  });

  // Datasets & Experiments
  const dz = $("ds-dropzone"), fds = $("file-dataset");
  dz.addEventListener("click", () => fds.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("drag"); if (e.dataTransfer.files[0]) runDatasetFile(e.dataTransfer.files[0]); });
  fds.addEventListener("change", (e) => { if (e.target.files[0]) runDatasetFile(e.target.files[0]); });
  document.querySelectorAll("[data-sample-ds]").forEach((b) => b.addEventListener("click", async () => {
    const ds = await api(`/api/sample-dataset/${b.dataset.sampleDs}`);
    runDatasetFile(new File([ds.content], ds.filename, { type: ds.content_type }));
  }));
  $("rng-ds-frame").addEventListener("input", (e) => applyDatasetFrame(Number(e.target.value)));
  $("btn-ds-play").addEventListener("click", () => {
    if (state.dsPlayTimer) { clearInterval(state.dsPlayTimer); state.dsPlayTimer = null; $("btn-ds-play").textContent = "▶ Replay on 3D Brains"; return; }
    let i = 0;
    $("btn-ds-play").textContent = "■ Stop Replay";
    state.dsPlayTimer = setInterval(() => {
      if (i >= state.dsFrames.length) { clearInterval(state.dsPlayTimer); state.dsPlayTimer = null; $("btn-ds-play").textContent = "▶ Replay on 3D Brains"; return; }
      $("rng-ds-frame").value = i;
      applyDatasetFrame(i++);
    }, 65);
  });
  $("btn-ds-train").addEventListener("click", async () => {
    if (!state.dsTrainText) return;
    $("txt-corpus").value = state.dsTrainText;
    try {
      await api("/api/train", { method: "POST", body: JSON.stringify({ text: state.dsTrainText, num_steps: 200 }) });
      switchTab("observatory");
      toast("Training Transformer on uploaded dataset!", "ok");
    } catch (e) { toast(e.message, "err"); }
  });
  $("sel-3d-pts").addEventListener("change", (e) => { $("lnk-3d-lab").href = `/?cell=neural-observatory&brainPoints=${e.target.value}`; });

  $("btn-exp-record").addEventListener("click", async () => {
    if (!state.recording) {
      state.recording = true;
      for (const k of Object.keys(state.recBuf)) state.recBuf[k] = [];
      $("btn-exp-record").textContent = "■ Stop & Save";
      toast("Recording experiment telemetry…", "ok");
    } else {
      state.recording = false;
      $("btn-exp-record").textContent = "● Start Recording";
      const name = $("inp-exp-name").value.trim() || `Run ${new Date().toLocaleTimeString([], { hour12: false })}`;
      await api("/api/experiments", { method: "POST", body: JSON.stringify({ name, series: state.recBuf, meta: { preset: state.training.preset, bridge_mode: state.bridge.mode } }) });
      $("inp-exp-name").value = "";
      refreshExperiments();
      toast(`Saved experiment “${name}”`, "ok");
    }
  });
  $("btn-exp-snapshot").addEventListener("click", async () => {
    const name = $("inp-exp-name").value.trim() || `Snapshot ${new Date().toLocaleTimeString([], { hour12: false })}`;
    const series = {
      loss: [...state.lossSeries],
      perplexity: [...(state.hist["ai:perplexity"] || [])],
      accuracy: [...(state.hist["ai:accuracy"] || [])],
      forgetting_score: [...(state.hist["ai:forgetting_score"] || [])],
      mean_firing_rate: [...state.rateSeries],
      criticality_sigma: [...(state.hist["bio:criticality_sigma"] || [])],
      coherence: [...(state.hist["bridge:coherence"] || [])],
    };
    await api("/api/experiments", { method: "POST", body: JSON.stringify({ name, series, meta: { preset: state.training.preset, bridge_mode: state.bridge.mode } }) });
    $("inp-exp-name").value = "";
    refreshExperiments();
    toast(`Saved “${name}”`, "ok");
  });
  ["sel-cmp-a", "sel-cmp-b", "sel-cmp-metric"].forEach((id) => $(id).addEventListener("change", renderCompareChart));
}

// ── Bootstrap ──────────────────────────────────────────────────────
async function boot() {
  buildObservatoryWidgets();
  buildDiagnosticsWidgets();
  buildBioWidgets();
  buildHyperparamRack();
  audioAnalyzer = new LocalAudioAnalyzer($("audio-player"));
  bindUI();

  const urlParams = new URLSearchParams(window.location.search);
  const urlPts = Number(urlParams.get("brainPoints")) || 8192;
  const reqTab = (urlParams.get("tab") || "").trim().toLowerCase();
  if (["observatory", "diagnostics", "transformer", "bio", "selfmod", "datasets", "audio"].includes(reqTab)) {
    switchTab(reqTab);
  }
  stage = new DualBrainStage($("brain3d-mount"), {
    pointCount: urlPts,
    onStimulateLobe: (lobe) => fireTMS(lobe, 1),
  });
  $("sel-points").value = String(stage.pointCount);

  try {
    const cr = await api("/api/corpora");
    state.corpora = cr.corpora || [];
    const opts = state.corpora.map((c) => `<option value="${esc(c.id)}">${esc(c.title)} (${c.chars} chars)</option>`).join("");
    $("sel-quick-corpus").innerHTML = opts;
    $("sel-lab-corpus").innerHTML = opts;
    if (state.corpora[0]) $("txt-corpus").value = state.corpora[0].text;
  } catch (e) { console.warn("Corpora load failed", e); }

  refreshExperiments();
  connectWS();
  requestAnimationFrame(rafTick);
}

boot();

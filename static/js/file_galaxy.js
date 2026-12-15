// File Galaxy v2 — GPU-morphing 3D file universe controller for ARTEMIS / Neural-Sim.
// 100% client-side, offline-capable, zero uploads, zero external URLs.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  COLOR_MODES,
  FILE_CATEGORIES,
  LAYOUT_META,
  MAX_GALAXY_FILES,
  MIN_SIZE_STOPS,
  buildExportPayload,
  buildFolderIndex,
  computeColors,
  computeLayout,
  detectPreviewKind,
  escapeHtml,
  findDuplicateGroups,
  formatBytes,
  formatDate,
  getTopLargest,
  matchSearch,
  mergeDatasets,
  normalizeDataset,
  rawEntriesFromFileList,
} from './file_galaxy_core.js';

const LAYOUT_ORDER = ['spiral', 'tree', 'sphere', 'timeline', 'size'];
const COLOR_ORDER = ['source', 'type', 'size', 'age', 'depth'];
const TEXT_PREVIEW_BYTES = 12_288;
const MORPH_DURATION_MS = 950;
const TOUR_INTERVAL_MS = 4_200;

function makeStarTex(size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  const h = size / 2;
  const g = ctx.createRadialGradient(h, h, 0, h, h, h);
  g.addColorStop(0.0,  'rgba(255,255,255,1.0)');
  g.addColorStop(0.16, 'rgba(255,250,235,0.92)');
  g.addColorStop(0.42, 'rgba(255,235,200,0.32)');
  g.addColorStop(0.75, 'rgba(210,195,175,0.06)');
  g.addColorStop(1.0,  'rgba(0,0,0,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function makeNebulaTex(hue, size = 256) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  for (let k = 0; k < 5; k++) {
    const ox = size * (0.3 + Math.random() * 0.4);
    const oy = size * (0.3 + Math.random() * 0.4);
    const r  = size * (0.2 + Math.random() * 0.3);
    const g = ctx.createRadialGradient(ox, oy, 0, ox, oy, r);
    const hh = hue + (Math.random() - 0.5) * 30;
    g.addColorStop(0.0, `hsla(${hh}, 80%, 60%, 0.13)`);
    g.addColorStop(0.4, `hsla(${hh}, 70%, 40%, 0.06)`);
    g.addColorStop(1.0, `hsla(${hh}, 60%, 20%, 0)`);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function makeCoreTex(size = 256) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  const h = size / 2;
  const g = ctx.createRadialGradient(h, h, 0, h, h, h);
  g.addColorStop(0.0,  'rgba(255,250,230,0.95)');
  g.addColorStop(0.18, 'rgba(255,214,140,0.55)');
  g.addColorStop(0.45, 'rgba(195,125,255,0.18)');
  g.addColorStop(1.0,  'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

async function readAllDirectoryEntries(dirReader) {
  const out = [];
  while (true) {
    const batch = await new Promise((resolve, reject) => dirReader.readEntries(resolve, reject));
    if (!batch || batch.length === 0) break;
    for (const entry of batch) out.push(entry);
  }
  return out;
}

async function collectDroppedFiles(dataTransfer, onProgress) {
  const items = dataTransfer && dataTransfer.items ? Array.from(dataTransfer.items) : [];
  const hasEntryApi = items.length > 0 && typeof items[0].webkitGetAsEntry === 'function';
  if (!hasEntryApi) {
    return Array.from((dataTransfer && dataTransfer.files) || []);
  }
  const results = [];
  const queue = [];
  for (const item of items) {
    if (item.kind !== 'file') continue;
    const entry = item.webkitGetAsEntry();
    if (entry) queue.push({ entry, prefix: '' });
  }
  while (queue.length > 0 && results.length < MAX_GALAXY_FILES) {
    const { entry, prefix } = queue.shift();
    if (entry.isFile) {
      const file = await new Promise((resolve) => entry.file(resolve, () => resolve(null)));
      if (file) {
        try {
          Object.defineProperty(file, '_relPath', { value: prefix ? `${prefix}/${file.name}` : file.name });
        } catch { /* non-fatal */ }
        results.push(file);
        if (onProgress && results.length % 500 === 0) onProgress(results.length);
      }
    } else if (entry.isDirectory) {
      const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
      try {
        const children = await readAllDirectoryEntries(entry.createReader());
        for (const ch of children) queue.push({ entry: ch, prefix: nextPrefix });
      } catch { /* skip unreadable directory */ }
    }
  }
  return results;
}

function createStarMaterial(pixelRatio) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime:       { value: 0.0 },
      uOpacity:    { value: 1.0 },
      uMorph:      { value: 1.0 },
      uPixelRatio: { value: pixelRatio },
      uPulse:      { value: 0.0 },
      uStarTex:    { value: makeStarTex(128) },
    },
    vertexShader: `
      attribute vec3 aTarget;
      attribute float alpha;
      attribute float aSize;
      attribute float phase;
      attribute float aFlag;
      uniform float uTime;
      uniform float uMorph;
      uniform float uPixelRatio;
      uniform float uPulse;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vFlag;
      varying float vSpike;
      void main() {
        vColor = color;
        vFlag = aFlag;
        float twinkle = 0.86 + 0.14 * sin(uTime * 1.7 + phase * 6.28318);
        float flagBoost = aFlag > 2.5 ? 1.85 : (aFlag > 1.5 ? 1.35 : (aFlag > 0.5 ? 1.15 : 1.0));
        float pulseScale = 1.0 + uPulse * (0.28 + 0.45 * sin(phase * 12.56 + uTime * 6.0));
        vAlpha = alpha * twinkle;
        vSpike = clamp((aSize - 5.5) / 8.0, 0.0, 1.0);
        vec3 pos = mix(position, aTarget, uMorph);
        if (uPulse > 0.005) {
          float plen = length(pos);
          vec3 pdir = plen > 0.001 ? (pos / plen) : vec3(0.0, 1.0, 0.0);
          pos += pdir * (uPulse * (0.4 + phase * 1.1));
        }
        vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
        float dist = max(1.0, -mvPosition.z);
        float pt = aSize * flagBoost * pulseScale * uPixelRatio * (220.0 / dist);
        gl_PointSize = clamp(pt, alpha > 0.01 ? 1.4 * uPixelRatio : 0.0, 72.0 * uPixelRatio);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      uniform sampler2D uStarTex;
      uniform float uOpacity;
      uniform float uTime;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vFlag;
      varying float vSpike;
      void main() {
        if (vAlpha <= 0.005 || uOpacity <= 0.005) discard;
        vec2 uv = gl_PointCoord - vec2(0.5);
        float r = length(uv);
        if (r > 0.5) discard;
        vec4 texel = texture2D(uStarTex, gl_PointCoord);
        float glow = texel.r;

        // Subtle 4-point diffraction spikes on large or highlighted stars
        float spikeAmt = max(vSpike * 0.65, vFlag > 0.5 ? 0.9 : 0.0);
        float spike = 0.0;
        if (spikeAmt > 0.02) {
          float sx = exp(-abs(uv.y) * 34.0) * exp(-abs(uv.x) * 6.5);
          float sy = exp(-abs(uv.x) * 34.0) * exp(-abs(uv.y) * 6.5);
          spike = (sx + sy) * spikeAmt * 0.55;
        }

        // Crisp luminous ring on selected star (flag == 3)
        float ring = 0.0;
        if (vFlag > 2.5) {
          float targetR = 0.36 + 0.04 * sin(uTime * 5.0);
          float dr = (r - targetR) * 28.0;
          ring = exp(-(dr * dr)) * 0.9;
        }

        float intensity = clamp(glow + spike + ring, 0.0, 1.5);
        if (intensity < 0.01) discard;
        vec3 col = mix(vColor, vec3(1.0, 0.97, 0.90), clamp(glow * glow * 0.65 + ring, 0.0, 0.85));
        gl_FragColor = vec4(col * intensity, clamp(vAlpha * intensity * uOpacity, 0.0, 1.0));
      }
    `,
    transparent: true,
    depthWrite: false,
    vertexColors: true,
    blending: THREE.AdditiveBlending,
  });
}

export function createFileGalaxy(deps) {
  const {
    apiBase,
    getScene,
    getCamera,
    getRenderer,
    getComposer,
    getControls,
    getAudio,
    getMode,
    setMode,
    isAnyModalOpen,
    closeAllModals,
    showToast,
  } = deps;

  let scaffolded = false;
  let roomGroup = null;
  let galaxyGroup = null;
  let orbitControls = null;
  let starsObj = null;
  let bgGalaxy = null;
  let nebulaGroup = null;
  let coreGroup = null;
  let coreRing = null;
  let coreSprite = null;
  let filePoints = null;
  let edgeLines = null;
  let reticleMesh = null;
  let tetherLines = null;

  let dataset = null;
  let localFileMap = new Map();
  let folderIndex = new Map();
  let currentLayout = 'spiral';
  let layoutCache = new Map();
  let activePositions = null;
  let morphFrom = null;
  let morphStart = 0;
  let morphing = false;
  let colorMode = 'source';
  let baseRgb = null;
  let baseLogSizes = null;
  let maxLogSize = 1;
  let activeSources = new Set();
  let densityPct = 100;
  let pointSize = 3;
  let spinSpeed = 1;
  let minSizeIdx = 0;
  let timeCutoffFrac = 1.0;
  let timePlaying = false;
  let timePlayRaf = 0;
  let timePlayLast = 0;

  let labelsVisible = true;
  let edgesVisible = true;
  let autoOrbit = false;
  let tourTimer = 0;
  let tourQueue = [];
  let tourCursor = 0;

  let searchQuery = '';
  let searchIndices = [];
  let searchSet = new Set();
  let searchCursor = 0;
  let dupesMode = false;
  let dupesData = { groups: [], indexSet: new Set(), totalReclaimable: 0 };

  let loaded = false;
  let transitionId = 0;
  let flyId = 0;
  let abortCtrl = null;
  let hoveredIndex = -1;
  let selectedIndex = -1;
  let lastHoverTs = 0;
  let downX = 0, downY = 0;
  let galaxyCenter = new THREE.Vector3();
  let galaxyRadius = 50;
  let activeClusters = [];
  let labelNodes = [];
  let originalFog = null;
  let originalFogFar = null;
  let originalBackground = null;
  const savedFpsPos = new THREE.Vector3();
  const savedFpsQuat = new THREE.Quaternion();
  const raycaster = new THREE.Raycaster();
  const mouseNdc = new THREE.Vector2(-999, -999);
  const galKeys = new Set();

  // Audio-reactive preview state (only active when playing an audio file in inspector)
  let previewObjUrl = null;
  let previewAudioCtx = null;
  let previewAnalyser = null;
  let previewBins = null;
  let smoothedPulse = 0;
  let previewToken = 0;

  // Cinematic timers & audio
  let fxTimers = [];
  let fxMotes = null;
  let fxAudioOsc = null;
  let fxAudioGain = null;

  // Reusable scratch vectors
  const _vProj = new THREE.Vector3();
  const _vFwd = new THREE.Vector3();
  const _vRight = new THREE.Vector3();
  const _vUp = new THREE.Vector3(0, 1, 0);
  const _vStar = new THREE.Vector3();
  const _cWarm = new THREE.Color('#ffd89b');
  const _cCool = new THREE.Color('#7aa7ff');
  const _cHighlight = new THREE.Color('#ffe08a');
  const _cSibling = new THREE.Color('#5ce1e6');
  const _cSelected = new THREE.Color('#ffffff');
  const _cDupe = new THREE.Color('#ff7b9c');

  const $ = (id) => document.getElementById(id);

  function fxLater(fn, ms) {
    const id = setTimeout(() => {
      fxTimers = fxTimers.filter((t) => t !== id);
      fn();
    }, ms);
    fxTimers.push(id);
    return id;
  }

  function fxCancelTimers() {
    for (const id of fxTimers) clearTimeout(id);
    fxTimers = [];
  }

  function fxClearMotes() {
    if (fxMotes) {
      const scene = getScene();
      if (scene) scene.remove(fxMotes);
      fxMotes.geometry?.dispose();
      fxMotes.material?.dispose();
      fxMotes = null;
    }
    window.__fx_mote_update = null;
  }

  function fxStopAudio() {
    if (!fxAudioOsc) return;
    try {
      const { audioCtx } = getAudio();
      if (fxAudioGain && audioCtx) {
        const t = audioCtx.currentTime;
        fxAudioGain.gain.cancelScheduledValues(t);
        fxAudioGain.gain.setValueAtTime(fxAudioGain.gain.value, t);
        fxAudioGain.gain.linearRampToValueAtTime(0.0001, t + 0.08);
        fxAudioOsc.stop(t + 0.1);
      } else {
        fxAudioOsc.stop();
      }
    } catch { /* ignore */ }
    fxAudioOsc = null;
    fxAudioGain = null;
  }

  function fxResetAll() {
    fxCancelTimers();
    fxClearMotes();
    fxStopAudio();
    for (const id of ['fx-static', 'fx-supernova', 'fx-nebula', 'fx-shimmer', 'fx-vignette']) {
      const el = $(id);
      if (el) { el.style.transition = 'none'; el.style.opacity = '0'; }
    }
    const btn = $('galaxy-btn');
    btn?.classList.remove('detonating');
    btn?.querySelector('.g-dot')?.classList.remove('detonate');
    (getRenderer()?.domElement || document.body).classList.remove('fx-shudder');
  }

  function fxAudioSubBassDrop() {
    const { audioCtx, masterGain, ambientGain } = getAudio();
    if (!audioCtx) return;
    fxStopAudio();
    const osc = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    osc.type = 'sine';
    const t = audioCtx.currentTime;
    osc.frequency.setValueAtTime(110, t);
    osc.frequency.exponentialRampToValueAtTime(28, t + 1.6);
    g.gain.setValueAtTime(0.0, t);
    g.gain.linearRampToValueAtTime(0.48, t + 0.25);
    g.gain.linearRampToValueAtTime(0.30, t + 1.25);
    g.gain.exponentialRampToValueAtTime(0.001, t + 1.9);
    osc.connect(g);
    g.connect(masterGain || audioCtx.destination);
    osc.onended = () => { if (fxAudioOsc === osc) { fxAudioOsc = null; fxAudioGain = null; } };
    fxAudioOsc = osc;
    fxAudioGain = g;
    osc.start(t);
    osc.stop(t + 1.95);
    if (ambientGain) {
      const ag = ambientGain.gain;
      const v = ag.value;
      ag.cancelScheduledValues(t);
      ag.setValueAtTime(v, t);
      ag.linearRampToValueAtTime(v * 0.2, t + 0.5);
      ag.linearRampToValueAtTime(v, t + 1.9);
    }
  }

  function fxAudioCrack() {
    const { audioCtx, masterGain } = getAudio();
    if (!audioCtx) return;
    const dur = 0.9;
    const buf = audioCtx.createBuffer(1, Math.floor(audioCtx.sampleRate * dur), audioCtx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    const filt = audioCtx.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.value = 2200;
    filt.Q.value = 0.7;
    const g = audioCtx.createGain();
    const t = audioCtx.currentTime;
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.14, t + 0.03);
    g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    src.connect(filt); filt.connect(g); g.connect(masterGain || audioCtx.destination);
    src.start(t); src.stop(t + dur);
  }

  function fxSpawnMotes() {
    const scene = getScene();
    if (!roomGroup || !scene) return;
    const box = new THREE.Box3().setFromObject(roomGroup);
    if (!Number.isFinite(box.min.x)) return;
    fxClearMotes();
    const COUNT = 3200;
    const positions = new Float32Array(COUNT * 3);
    const colors = new Float32Array(COUNT * 3);
    const velocities = new Float32Array(COUNT * 3);
    const palette = [[0.30, 0.95, 0.52], [0.65, 0.42, 0.96], [1.0, 0.58, 0.24], [0.92, 0.85, 0.65]];
    const cx = (box.min.x + box.max.x) * 0.5;
    const cz = (box.min.z + box.max.z) * 0.5;
    for (let i = 0; i < COUNT; i++) {
      const i3 = i * 3;
      const x = box.min.x + Math.random() * (box.max.x - box.min.x);
      const y = box.min.y + Math.random() * (box.max.y - box.min.y);
      const z = box.min.z + Math.random() * (box.max.z - box.min.z);
      positions[i3] = x; positions[i3 + 1] = y; positions[i3 + 2] = z;
      const c = palette[(Math.random() * palette.length) | 0];
      colors[i3] = c[0]; colors[i3 + 1] = c[1]; colors[i3 + 2] = c[2];
      const len = Math.hypot(x - cx, z - cz) || 1;
      velocities[i3] = ((x - cx) / len) * (0.4 + Math.random() * 0.7);
      velocities[i3 + 1] = 0.8 + Math.random() * 1.6;
      velocities[i3 + 2] = ((z - cz) / len) * (0.4 + Math.random() * 0.7);
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.11, vertexColors: true, transparent: true, opacity: 0,
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
    });
    fxMotes = new THREE.Points(geom, mat);
    const t0 = performance.now();
    scene.add(fxMotes);
    window.__fx_mote_update = (delta) => {
      if (!fxMotes) return;
      const k = Math.min(1, (performance.now() - t0) / 1850);
      const fadeIn = Math.min(1, k / 0.25);
      const fadeOut = k > 0.65 ? (1 - (k - 0.65) / 0.35) : 1;
      mat.opacity = fadeIn * fadeOut * 0.9;
      const pos = geom.attributes.position.array;
      for (let i = 0; i < pos.length; i += 3) {
        pos[i] += velocities[i] * delta * 1.1;
        pos[i + 1] += velocities[i + 1] * delta * 1.1;
        pos[i + 2] += velocities[i + 2] * delta * 1.1;
      }
      geom.attributes.position.needsUpdate = true;
      if (k >= 1) fxClearMotes();
    };
  }

  function fxBeginEnter() {
    fxCancelTimers();
    const btn = $('galaxy-btn');
    btn?.classList.add('detonating');
    btn?.querySelector('.g-dot')?.classList.add('detonate');
    $('crosshair')?.classList.remove('visible');
    const target = getRenderer()?.domElement || document.body;
    target.classList.add('fx-shudder');
    fxLater(() => target.classList.remove('fx-shudder'), 360);
    const setOp = (id, op, tr) => {
      const el = $(id);
      if (el) { if (tr) el.style.transition = tr; el.style.opacity = String(op); }
    };
    setOp('fx-static', 0.42, 'opacity 0.4s ease-out');
    setOp('fx-vignette', 0.85, 'opacity 0.5s ease-out');
    fxAudioSubBassDrop();
    fxSpawnMotes();
    fxLater(() => setOp('fx-shimmer', 0.5, 'opacity 0.6s ease-out'), 240);
    fxLater(() => setOp('fx-nebula', 0.6, 'opacity 0.85s ease-out'), 380);
    fxLater(() => { setOp('fx-supernova', 0.68, 'opacity 0.4s ease-out'); fxAudioCrack(); }, 780);
    fxLater(() => setOp('fx-supernova', 0, 'opacity 0.7s ease-out'), 1150);
  }

  function fxEndEnter() {
    fxCancelTimers();
    const setOp = (id, op, tr) => {
      const el = $(id);
      if (el) { el.style.transition = tr; el.style.opacity = String(op); }
    };
    setOp('fx-supernova', 0, 'opacity 0.4s ease-out');
    setOp('fx-static', 0, 'opacity 0.5s ease-out');
    setOp('fx-vignette', 0, 'opacity 0.5s ease-out');
    setOp('fx-nebula', 0.14, 'opacity 0.9s ease-out');
    setOp('fx-shimmer', 0.09, 'opacity 1.0s ease-out');
    fxLater(() => {
      const btn = $('galaxy-btn');
      btn?.classList.remove('detonating');
      btn?.querySelector('.g-dot')?.classList.remove('detonate');
    }, 300);
  }

  function fxBeginExit() {
    fxCancelTimers();
    const target = getRenderer()?.domElement || document.body;
    target.classList.add('fx-shudder');
    fxLater(() => target.classList.remove('fx-shudder'), 300);
    const setOp = (id, op, tr) => {
      const el = $(id);
      if (el) { el.style.transition = tr; el.style.opacity = String(op); }
    };
    setOp('fx-static', 0.26, 'opacity 0.3s ease-out');
    setOp('fx-supernova', 0, 'opacity 0.3s ease-out');
    setOp('fx-nebula', 0, 'opacity 0.4s ease-out');
    setOp('fx-shimmer', 0, 'opacity 0.4s ease-out');
  }

  // ── Static cosmic backdrop ──────────────────────────────
  function createBackdrop() {
    // Deep background stars
    const sCount = 6500;
    const sPos = new Float32Array(sCount * 3);
    const sCol = new Float32Array(sCount * 3);
    const temps = ['#aaccff', '#ffffff', '#ffe8cc', '#ffccaa', '#d6c4ff'].map((h) => new THREE.Color(h));
    for (let i = 0; i < sCount; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = 280 + Math.random() * 560;
      sPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      sPos[i * 3 + 1] = r * Math.cos(phi);
      sPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
      const c = temps[(Math.random() * temps.length) | 0];
      sCol[i * 3] = c.r; sCol[i * 3 + 1] = c.g; sCol[i * 3 + 2] = c.b;
    }
    const sGeom = new THREE.BufferGeometry();
    sGeom.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
    sGeom.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
    starsObj = new THREE.Points(sGeom, new THREE.PointsMaterial({
      size: 1.05, sizeAttenuation: true, transparent: true, opacity: 0.82,
      vertexColors: true, depthWrite: false, blending: THREE.AdditiveBlending, map: makeStarTex(64),
    }));
    galaxyGroup.add(starsObj);

    // Subtle decorative dust spiral
    const bCount = 26000;
    const bPos = new Float32Array(bCount * 3);
    const bCol = new Float32Array(bCount * 3);
    const c1 = new THREE.Color('#ffcc77'), c2 = new THREE.Color('#cc88ff'), c3 = new THREE.Color('#4466cc');
    const tmp = new THREE.Color();
    for (let i = 0; i < bCount; i++) {
      const dist = Math.pow(Math.random(), 1.8) * 120;
      const arm = (Math.random() * 4) | 0;
      const spread = 0.8 + dist * 0.03;
      const angle = arm * (Math.PI / 2) + dist * 0.12 + (Math.random() - 0.5) * spread * 0.5;
      bPos[i * 3] = Math.cos(angle) * dist + (Math.random() - 0.5) * spread;
      bPos[i * 3 + 1] = (Math.random() - 0.5) * Math.exp(-dist * 0.05) * 3.5;
      bPos[i * 3 + 2] = Math.sin(angle) * dist + (Math.random() - 0.5) * spread;
      const t = dist / 120;
      if (t < 0.4) tmp.lerpColors(c1, c2, t / 0.4);
      else tmp.lerpColors(c2, c3, (t - 0.4) / 0.6);
      bCol[i * 3] = tmp.r; bCol[i * 3 + 1] = tmp.g; bCol[i * 3 + 2] = tmp.b;
    }
    const bGeom = new THREE.BufferGeometry();
    bGeom.setAttribute('position', new THREE.BufferAttribute(bPos, 3));
    bGeom.setAttribute('color', new THREE.BufferAttribute(bCol, 3));
    bgGalaxy = new THREE.Points(bGeom, new THREE.PointsMaterial({
      size: 0.13, sizeAttenuation: true, transparent: true, opacity: 0.075,
      vertexColors: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    bgGalaxy.rotation.set(0.28, 0, -0.08);
    galaxyGroup.add(bgGalaxy);

    // Luminous galactic core + accretion ring
    coreGroup = new THREE.Group();
    const coreMat = new THREE.SpriteMaterial({
      map: makeCoreTex(256), transparent: true, opacity: 0.62,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    coreSprite = new THREE.Sprite(coreMat);
    coreSprite.scale.set(22, 22, 1);
    coreGroup.add(coreSprite);

    const ringGeom = new THREE.RingGeometry(4.2, 6.2, 72);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#ffd89b', transparent: true, opacity: 0.18,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    coreRing = new THREE.Mesh(ringGeom, ringMat);
    coreRing.rotation.x = Math.PI / 2;
    coreGroup.add(coreRing);
    galaxyGroup.add(coreGroup);

    // 3D selection target reticle (billboard double ring)
    const retGroup = new THREE.Group();
    const rOuter = new THREE.Mesh(
      new THREE.RingGeometry(0.95, 1.18, 48),
      new THREE.MeshBasicMaterial({ color: '#ffe08a', transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthTest: false, blending: THREE.AdditiveBlending }),
    );
    const rInner = new THREE.Mesh(
      new THREE.RingGeometry(0.48, 0.58, 6),
      new THREE.MeshBasicMaterial({ color: '#5ce1e6', transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthTest: false, blending: THREE.AdditiveBlending }),
    );
    retGroup.add(rOuter, rInner);
    retGroup.renderOrder = 20;
    retGroup.visible = false;
    reticleMesh = retGroup;
    galaxyGroup.add(reticleMesh);
  }

  function rebuildNebulae(center, radius) {
    if (nebulaGroup) {
      nebulaGroup.traverse((o) => {
        if (o.material) { o.material.map?.dispose(); o.material.dispose(); }
      });
      galaxyGroup.remove(nebulaGroup);
      nebulaGroup = null;
    }
    nebulaGroup = new THREE.Group();
    const hues = [240, 272, 200, 320, 182, 292, 212];
    const count = 22;
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2 + Math.random() * 0.45;
      const dist = radius * (0.2 + Math.random() * 0.72);
      const hue = hues[i % hues.length];
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: makeNebulaTex(hue, 256), transparent: true,
        opacity: 0.10 + Math.random() * 0.06,
        blending: THREE.AdditiveBlending, depthWrite: false,
        color: new THREE.Color(`hsl(${hue}, 62%, 52%)`),
      }));
      sprite.position.set(center.x + Math.cos(angle) * dist, center.y + (Math.random() - 0.5) * 6, center.z + Math.sin(angle) * dist);
      const sz = 12 + Math.random() * 22;
      sprite.scale.set(sz, sz, 1);
      nebulaGroup.add(sprite);
    }
    galaxyGroup.add(nebulaGroup);
  }

  function rebuildEdges(edgeArray) {
    if (edgeLines) {
      galaxyGroup.remove(edgeLines);
      edgeLines.geometry.dispose();
      edgeLines.material.dispose();
      edgeLines = null;
    }
    if (!edgeArray || edgeArray.length === 0) return;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(edgeArray, 3));
    const baseOp = currentLayout === 'tree' ? 0.28 : 0.13;
    const col = currentLayout === 'tree' ? '#ffd996' : '#c9b48d';
    const mat = new THREE.LineBasicMaterial({
      color: col, transparent: true, opacity: edgesVisible ? baseOp : 0,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    mat.userData.__origOpacity = baseOp;
    edgeLines = new THREE.LineSegments(geom, mat);
    edgeLines.visible = edgesVisible;
    if (filePoints) edgeLines.rotation.y = filePoints.rotation.y;
    galaxyGroup.add(edgeLines);
  }

  function updateTethers(centerIdx, neighborIndices, colorHex = '#5ce1e6') {
    if (tetherLines) {
      galaxyGroup.remove(tetherLines);
      tetherLines.geometry.dispose();
      tetherLines.material.dispose();
      tetherLines = null;
    }
    if (!filePoints || !activePositions || centerIdx < 0 || !neighborIndices || neighborIndices.length === 0) return;
    const capped = neighborIndices.filter((i) => i !== centerIdx).slice(0, 32);
    if (capped.length === 0) return;
    const arr = new Float32Array(capped.length * 6);
    const sx = activePositions[centerIdx * 3];
    const sy = activePositions[centerIdx * 3 + 1];
    const sz = activePositions[centerIdx * 3 + 2];
    for (let k = 0; k < capped.length; k++) {
      const ni = capped[k];
      arr[k * 6] = sx; arr[k * 6 + 1] = sy; arr[k * 6 + 2] = sz;
      arr[k * 6 + 3] = activePositions[ni * 3];
      arr[k * 6 + 4] = activePositions[ni * 3 + 1];
      arr[k * 6 + 5] = activePositions[ni * 3 + 2];
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    tetherLines = new THREE.LineSegments(geom, new THREE.LineBasicMaterial({
      color: colorHex, transparent: true, opacity: 0.48,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    tetherLines.rotation.y = filePoints.rotation.y;
    galaxyGroup.add(tetherLines);
  }

  function styleCoreForLayout() {
    if (!coreGroup || !coreSprite || !coreRing) return;
    coreGroup.position.copy(galaxyCenter);
    if (currentLayout === 'size') {
      coreSprite.material.color.set('#d59bff');
      coreSprite.scale.set(30, 30, 1);
      coreRing.material.color.set('#ffb86c');
      coreRing.scale.set(1.5, 1.5, 1);
      coreRing.visible = true;
    } else if (currentLayout === 'tree') {
      coreSprite.material.color.set('#ffe2a8');
      coreSprite.scale.set(18, 18, 1);
      coreRing.material.color.set('#ffe2a8');
      coreRing.scale.set(0.9, 0.9, 1);
      coreRing.visible = true;
    } else if (currentLayout === 'timeline') {
      coreSprite.material.color.set('#7be3ff');
      coreSprite.scale.set(18, 18, 1);
      coreRing.visible = false;
    } else if (currentLayout === 'sphere') {
      coreSprite.material.color.set('#a8c5ff');
      coreSprite.scale.set(20, 20, 1);
      coreRing.visible = false;
    } else {
      coreSprite.material.color.set('#ffd9a0');
      coreSprite.scale.set(22, 22, 1);
      coreRing.material.color.set('#ffd89b');
      coreRing.scale.set(1.0, 1.0, 1);
      coreRing.visible = true;
    }
  }

  function getOrComputeLayout(name) {
    if (!dataset) return null;
    if (layoutCache.has(name)) return layoutCache.get(name);
    const res = computeLayout(dataset.files, name, dataset.meta);
    layoutCache.set(name, res);
    return res;
  }

  function rebuildClusterLabelNodes() {
    const container = $('galaxy-labels');
    if (!container) return;
    container.innerHTML = '';
    labelNodes = [];
    for (const c of activeClusters) {
      const el = document.createElement('div');
      el.className = 'gal-label';
      el.style.borderColor = c.color;
      el.innerHTML = `<span class="gal-lbl-dot" style="background:${escapeHtml(c.color)}"></span>`
        + `<span class="gal-lbl-name">${escapeHtml(c.label)}</span>`
        + `<span class="gal-lbl-cnt">${c.count.toLocaleString()}</span>`;
      el.style.display = 'none';
      container.appendChild(el);
      labelNodes.push({ el, cluster: c });
    }
  }

  function updateClusterLabels() {
    if (!labelNodes.length) return;
    if (!labelsVisible || getMode() !== 'galaxy' || morphing) {
      for (const item of labelNodes) item.el.style.display = 'none';
      return;
    }
    const camera = getCamera();
    if (!camera) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    const rotY = filePoints ? filePoints.rotation.y : 0;
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const placed = [];
    const sbOpen = $('galaxy-sidebar')?.classList.contains('open');
    const insOpen = $('galaxy-inspector')?.classList.contains('open');
    const minX = sbOpen ? 360 : 24;
    const maxX = insOpen ? w - 380 : w - 24;

    for (const { el, cluster } of labelNodes) {
      const rx = cluster.x * cosY + cluster.z * sinY;
      const rz = -cluster.x * sinY + cluster.z * cosY;
      _vProj.set(rx, cluster.y + 3.2, rz).project(camera);
      if (_vProj.z < -1 || _vProj.z > 1) { el.style.display = 'none'; continue; }
      const sx = (_vProj.x * 0.5 + 0.5) * w;
      const sy = (-_vProj.y * 0.5 + 0.5) * h;
      if (sx < minX || sx > maxX || sy < 110 || sy > h - 100) { el.style.display = 'none'; continue; }
      let collides = false;
      for (const p of placed) {
        if (Math.abs(p.x - sx) < 110 && Math.abs(p.y - sy) < 28) { collides = true; break; }
      }
      if (collides) { el.style.display = 'none'; continue; }
      placed.push({ x: sx, y: sy });
      el.style.display = 'flex';
      el.style.transform = `translate3d(${sx.toFixed(0)}px, ${sy.toFixed(0)}px, 0) translate(-50%, -50%)`;
    }
  }

  function getStarWorldPos(idx, out) {
    if (!filePoints || !activePositions || idx < 0) return null;
    if (morphing && morphFrom) {
      const k = Math.min(1, (performance.now() - morphStart) / MORPH_DURATION_MS);
      const e = k * k * (3 - 2 * k);
      out.set(
        morphFrom[idx * 3] + (activePositions[idx * 3] - morphFrom[idx * 3]) * e,
        morphFrom[idx * 3 + 1] + (activePositions[idx * 3 + 1] - morphFrom[idx * 3 + 1]) * e,
        morphFrom[idx * 3 + 2] + (activePositions[idx * 3 + 2] - morphFrom[idx * 3 + 2]) * e,
      );
    } else {
      out.set(activePositions[idx * 3], activePositions[idx * 3 + 1], activePositions[idx * 3 + 2]);
    }
    return out.applyMatrix4(filePoints.matrixWorld);
  }

  function buildPointsFromDataset() {
    if (filePoints) {
      galaxyGroup.remove(filePoints);
      filePoints.material?.uniforms?.uStarTex?.value?.dispose();
      filePoints.geometry.dispose();
      filePoints.material.dispose();
      filePoints = null;
    }
    const files = dataset ? dataset.files : [];
    const n = files.length;
    layoutCache.clear();
    morphing = false;
    morphFrom = null;

    const layout = getOrComputeLayout(currentLayout);
    activePositions = layout ? layout.positions : new Float32Array(0);
    galaxyCenter.set(...(layout ? layout.center : [0, 0, 0]));
    galaxyRadius = layout ? layout.radius : 50;
    activeClusters = layout ? layout.clusters : [];

    rebuildNebulae(galaxyCenter, galaxyRadius);
    styleCoreForLayout();
    rebuildEdges(layout ? layout.edges : null);
    rebuildClusterLabelNodes();

    if (n === 0) {
      baseLogSizes = new Float32Array(0);
      baseRgb = new Float32Array(0);
      updateTethers(-1, []);
      if (reticleMesh) reticleMesh.visible = false;
      return;
    }

    baseLogSizes = new Float32Array(n);
    maxLogSize = 1;
    for (let i = 0; i < n; i++) {
      const ls = Math.log10((files[i].s || 1) + 1);
      baseLogSizes[i] = ls;
      if (ls > maxLogSize) maxLogSize = ls;
    }

    const colRes = computeColors(files, colorMode, dataset.meta);
    baseRgb = colRes.colors;
    renderColorLegend(colRes.legend);

    const posCopy = new Float32Array(activePositions);
    const tgtCopy = new Float32Array(activePositions);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(posCopy, 3));
    geom.setAttribute('aTarget', new THREE.BufferAttribute(tgtCopy, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geom.setAttribute('alpha', new THREE.BufferAttribute(new Float32Array(n).fill(1), 1));
    geom.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(n), 1));
    geom.setAttribute('phase', new THREE.BufferAttribute(new Float32Array(n), 1));
    geom.setAttribute('aFlag', new THREE.BufferAttribute(new Float32Array(n), 1));
    const phaseArr = geom.getAttribute('phase').array;
    for (let i = 0; i < n; i++) phaseArr[i] = Math.random();

    const pr = Math.min(window.devicePixelRatio || 1, 2);
    const mat = createStarMaterial(pr);
    filePoints = new THREE.Points(geom, mat);
    galaxyGroup.add(filePoints);
  }

  function updateVisibility() {
    if (!dataset) return;
    const files = dataset.files;
    const n = files.length;
    const origin = dataset.meta.origin ? ` · ${dataset.meta.origin}` : '';
    const statsEl = $('gs-stats');

    if (!filePoints || n === 0) {
      if (statsEl) statsEl.textContent = `0 / 0 stars · 0 B${origin}`;
      return;
    }

    const alphaAttr = filePoints.geometry.getAttribute('alpha');
    const colorAttr = filePoints.geometry.getAttribute('color');
    const sizeAttr = filePoints.geometry.getAttribute('aSize');
    const flagAttr = filePoints.geometry.getAttribute('aFlag');
    const alphaArr = alphaAttr.array;
    const colorArr = colorAttr.array;
    const sizeArr = sizeAttr.array;
    const flagArr = flagAttr.array;

    const minBytes = MIN_SIZE_STOPS[minSizeIdx]?.bytes || 0;
    const minM = dataset.meta.min_mtime || 0;
    const maxM = dataset.meta.max_mtime || 0;
    const hasTimeFilter = maxM > minM && timeCutoffFrac < 0.999;
    const cutoffMs = hasTimeFilter ? minM + (maxM - minM) * timeCutoffFrac : Infinity;
    const hasSearch = searchQuery.length > 0;
    const useDupes = dupesMode && dupesData.indexSet.size > 0;
    const selectedSibs = selectedIndex >= 0 ? new Set(folderIndex.get(files[selectedIndex].dir || '') || []) : null;
    const cx = galaxyCenter.x, cz = galaxyCenter.z;
    const invMaxR = 1 / Math.max(1, galaxyRadius);
    const invMaxLog = 1 / Math.max(1, maxLogSize);

    let visCount = 0;
    let visBytes = 0;
    for (let i = 0; i < n; i++) {
      const f = files[i];
      const srcOn = activeSources.has(f.src);
      const densityOk = (i % 100) < densityPct;
      const sizeOk = f.s >= minBytes;
      const timeOk = !hasTimeFilter || (f.m > 0 && f.m <= cutoffMs);
      const visible = srcOn && densityOk && sizeOk && timeOk;

      const sizeFactor = 0.5 + baseLogSizes[i] * invMaxLog * 2.1;
      const baseSz = pointSize * sizeFactor;
      const i3 = i * 3;
      const br = baseRgb[i3], bg = baseRgb[i3 + 1], bb = baseRgb[i3 + 2];

      if (!visible) {
        alphaArr[i] = 0;
        flagArr[i] = 0;
        sizeArr[i] = 0;
        continue;
      }

      if (i === selectedIndex) {
        colorArr[i3] = _cSelected.r; colorArr[i3 + 1] = _cSelected.g; colorArr[i3 + 2] = _cSelected.b;
        sizeArr[i] = Math.max(baseSz * 1.9, 8);
        alphaArr[i] = 1.0;
        flagArr[i] = 3.0;
        visCount++; visBytes += f.s;
      } else if (hasSearch) {
        if (searchSet.has(i)) {
          colorArr[i3] = _cHighlight.r; colorArr[i3 + 1] = _cHighlight.g; colorArr[i3 + 2] = _cHighlight.b;
          sizeArr[i] = baseSz * 2.2;
          alphaArr[i] = 1.0;
          flagArr[i] = 2.0;
          visCount++; visBytes += f.s;
        } else {
          colorArr[i3] = br * 0.45; colorArr[i3 + 1] = bg * 0.45; colorArr[i3 + 2] = bb * 0.45;
          sizeArr[i] = baseSz * 0.7;
          alphaArr[i] = 0.06;
          flagArr[i] = 0;
        }
      } else if (useDupes) {
        if (dupesData.indexSet.has(i)) {
          colorArr[i3] = _cDupe.r; colorArr[i3 + 1] = _cDupe.g; colorArr[i3 + 2] = _cDupe.b;
          sizeArr[i] = baseSz * 2.0;
          alphaArr[i] = 1.0;
          flagArr[i] = 2.0;
          visCount++; visBytes += f.s;
        } else {
          colorArr[i3] = br * 0.4; colorArr[i3 + 1] = bg * 0.4; colorArr[i3 + 2] = bb * 0.4;
          sizeArr[i] = baseSz * 0.65;
          alphaArr[i] = 0.05;
          flagArr[i] = 0;
        }
      } else if (selectedSibs && selectedSibs.has(i)) {
        colorArr[i3] = _cSibling.r; colorArr[i3 + 1] = _cSibling.g; colorArr[i3 + 2] = _cSibling.b;
        sizeArr[i] = baseSz * 1.45;
        alphaArr[i] = 0.96;
        flagArr[i] = 1.0;
        visCount++; visBytes += f.s;
      } else {
        if (colorMode === 'source' && activePositions) {
          const dx = activePositions[i3] - cx;
          const dz = activePositions[i3 + 2] - cz;
          const rFrac = Math.min(1, Math.hypot(dx, dz) * invMaxR);
          const gr = _cWarm.r + (_cCool.r - _cWarm.r) * rFrac;
          const gg = _cWarm.g + (_cCool.g - _cWarm.g) * rFrac;
          const gb = _cWarm.b + (_cCool.b - _cWarm.b) * rFrac;
          colorArr[i3] = br * 0.72 + gr * 0.28;
          colorArr[i3 + 1] = bg * 0.72 + gg * 0.28;
          colorArr[i3 + 2] = bb * 0.72 + gb * 0.28;
        } else {
          colorArr[i3] = br; colorArr[i3 + 1] = bg; colorArr[i3 + 2] = bb;
        }
        sizeArr[i] = baseSz;
        alphaArr[i] = 0.9;
        flagArr[i] = 0;
        visCount++; visBytes += f.s;
      }
    }

    alphaAttr.needsUpdate = true;
    colorAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
    flagAttr.needsUpdate = true;

    if (statsEl) {
      statsEl.textContent = `${visCount.toLocaleString()} / ${n.toLocaleString()} stars · ${formatBytes(visBytes)}${origin}`;
    }
  }

  function updateSubtitle() {
    const sub = $('galaxy-subtitle');
    if (!sub || !dataset) return;
    const n = dataset.files.length;
    const total = dataset.meta.total_indexed;
    const bytes = formatBytes(dataset.meta.total_bytes || 0);
    const origin = dataset.meta.origin || '';
    const layoutLabel = (LAYOUT_META[currentLayout] && LAYOUT_META[currentLayout].label) || currentLayout;
    const countTxt = total > n
      ? `${n.toLocaleString()} of ${total.toLocaleString()} files`
      : `${n.toLocaleString()} files`;
    sub.textContent = `${countTxt} · ${bytes} · ${origin} · ${layoutLabel}`;
  }

  function renderColorLegend(legend) {
    const el = $('gs-color-legend');
    if (!el) return;
    if (!legend || legend.length === 0) { el.innerHTML = ''; return; }
    el.innerHTML = legend.slice(0, 10).map((item) =>
      `<span class="gs-leg-chip"><span class="gs-leg-dot" style="background:${escapeHtml(item.color)}"></span>`
      + `${escapeHtml(item.label)}${item.count ? ` (${item.count.toLocaleString()})` : ''}</span>`,
    ).join('');
  }

  function renderStorageBar() {
    const bar = $('gs-storage-bar');
    if (!bar || !dataset) return;
    const total = dataset.meta.total_bytes || 0;
    if (total <= 0) { bar.innerHTML = ''; return; }
    const entries = Object.entries(dataset.meta.categories || {})
      .sort((a, b) => b[1].bytes - a[1].bytes);
    bar.innerHTML = entries.map(([, v]) => {
      const pct = Math.max(1.2, (v.bytes / total) * 100);
      return `<div class="gs-sb-seg" style="width:${pct.toFixed(1)}%;background:${escapeHtml(v.color)}" title="${escapeHtml(`${v.label}: ${formatBytes(v.bytes)} (${v.count.toLocaleString()})`)}"></div>`;
    }).join('');
  }

  function renderTopLargest() {
    const root = $('gs-largest-list');
    if (!root || !dataset) return;
    const top = getTopLargest(dataset.files, 12);
    if (top.length === 0) { root.innerHTML = '<div class="gs-result-more">No files</div>'; return; }
    const maxS = Math.max(1, top[0].file.s);
    root.innerHTML = top.map(({ idx, file }) => {
      const col = (FILE_CATEGORIES[file.cat] && FILE_CATEGORIES[file.cat].color) || '#d4c5a9';
      const pct = Math.max(3, (file.s / maxS) * 100);
      return `<div class="gs-result gs-rank-row" data-idx="${idx}" title="${escapeHtml(file.p)}">`
        + `<div class="gs-rank-bar" style="width:${pct.toFixed(1)}%;background:${escapeHtml(col)}"></div>`
        + `<span class="gs-res-dot" style="background:${escapeHtml(col)};color:${escapeHtml(col)}"></span>`
        + `<span class="gs-res-name">${escapeHtml(file.n)}</span>`
        + `<span class="gs-res-ext">${escapeHtml(formatBytes(file.s))}</span></div>`;
    }).join('');
    root.querySelectorAll('.gs-result').forEach((el) => {
      el.addEventListener('click', () => selectStar(parseInt(el.dataset.idx, 10), { fly: true }));
    });
  }

  function renderDupesList() {
    const btn = $('gs-dupes-btn');
    const root = $('gs-dupes-list');
    if (!dataset) return;
    dupesData = findDuplicateGroups(dataset.files);
    if (btn) {
      btn.textContent = dupesData.groups.length > 0
        ? `Dupes: ${dupesData.groups.length} (${formatBytes(dupesData.totalReclaimable)})`
        : 'Dupes: none';
      btn.classList.toggle('active', dupesMode);
      btn.disabled = dupesData.groups.length === 0;
    }
    if (!root) return;
    if (!dupesMode || dupesData.groups.length === 0) {
      root.innerHTML = '';
      return;
    }
    root.innerHTML = '<div class="gs-hint" style="margin-bottom:6px">Matched by identical filename &amp; byte size (not content hash).</div>'
      + dupesData.groups.slice(0, 20).map((g) =>
        `<div class="gs-result" data-idx="${g.indices[0]}">`
        + `<span class="gs-res-dot" style="background:#ff7b9c;color:#ff7b9c"></span>`
        + `<span class="gs-res-name">${escapeHtml(g.name)} ×${g.count}</span>`
        + `<span class="gs-res-ext">${escapeHtml(formatBytes(g.size))}</span></div>`,
      ).join('')
      + (dupesData.groups.length > 20 ? `<div class="gs-result-more">…and ${dupesData.groups.length - 20} more groups</div>` : '');
    root.querySelectorAll('.gs-result').forEach((el) => {
      el.addEventListener('click', () => selectStar(parseInt(el.dataset.idx, 10), { fly: true }));
    });
  }

  function populateSourceToggles() {
    if (!dataset) return;
    const root = $('gs-source-toggles');
    if (!root) return;
    root.innerHTML = '';
    activeSources.clear();
    const entries = Object.entries(dataset.meta.sources || {})
      .sort((a, b) => (b[1].sampled_files || 0) - (a[1].sampled_files || 0));
    for (const [key, meta] of entries) {
      activeSources.add(key);
      const row = document.createElement('label');
      row.className = 'gs-src-row';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.className = 'gs-src-cb';
      cb.dataset.src = key;
      cb.checked = true;
      const dot = document.createElement('span');
      dot.className = 'gs-src-dot';
      dot.style.background = meta.color;
      dot.style.color = meta.color;
      const lbl = document.createElement('span');
      lbl.className = 'gs-src-label';
      lbl.textContent = meta.label || key;
      lbl.title = meta.label || key;
      const cnt = document.createElement('span');
      cnt.className = 'gs-src-count';
      cnt.textContent = `${Number(meta.sampled_files || 0).toLocaleString()} · ${formatBytes(meta.total_bytes || 0)}`;
      row.append(cb, dot, lbl, cnt);
      root.appendChild(row);
    }
    root.querySelectorAll('.gs-src-cb').forEach((cb) => {
      cb.addEventListener('change', () => {
        activeSources.clear();
        root.querySelectorAll('.gs-src-cb').forEach((x) => { if (x.checked) activeSources.add(x.dataset.src); });
        updateVisibility();
      });
    });
  }

  function setAllSources(checked) {
    const root = $('gs-source-toggles');
    if (!root) return;
    activeSources.clear();
    root.querySelectorAll('.gs-src-cb').forEach((cb) => {
      cb.checked = checked;
      if (checked) activeSources.add(cb.dataset.src);
    });
    updateVisibility();
  }

  function syncToolbarAndPills() {
    document.querySelectorAll('[data-gal-layout]').forEach((b) => {
      b.classList.toggle('active', b.dataset.galLayout === currentLayout);
    });
    document.querySelectorAll('[data-gal-color]').forEach((b) => {
      b.classList.toggle('active', b.dataset.galColor === colorMode);
    });
    $('gtb-labels')?.classList.toggle('active', labelsVisible);
    $('gtb-edges')?.classList.toggle('active', edgesVisible);
    $('gtb-orbit')?.classList.toggle('active', autoOrbit);
    $('gtb-tour')?.classList.toggle('active', Boolean(tourTimer));
  }

  function updateTimeSliceUI() {
    const wrap = $('gs-time-wrap');
    const slider = $('gs-time-slider');
    const lbl = $('gs-time-val');
    if (!wrap || !slider || !lbl || !dataset) return;
    const minM = dataset.meta.min_mtime || 0;
    const maxM = dataset.meta.max_mtime || 0;
    if (maxM <= minM) {
      wrap.style.display = 'none';
      return;
    }
    wrap.style.display = 'block';
    slider.value = String(Math.round(timeCutoffFrac * 1000));
    lbl.textContent = timeCutoffFrac >= 0.999 ? 'All time' : formatDate(minM + (maxM - minM) * timeCutoffFrac);
  }

  function stopTimePlay() {
    timePlaying = false;
    if (timePlayRaf) { cancelAnimationFrame(timePlayRaf); timePlayRaf = 0; }
    const btn = $('gs-time-play');
    if (btn) btn.textContent = '▶';
  }

  function toggleTimePlay() {
    if (!dataset || dataset.meta.max_mtime <= dataset.meta.min_mtime) return;
    if (timePlaying) { stopTimePlay(); return; }
    if (timeCutoffFrac >= 0.99) timeCutoffFrac = 0.02;
    timePlaying = true;
    const btn = $('gs-time-play');
    if (btn) btn.textContent = '⏸';
    timePlayLast = performance.now();
    const tick = (now) => {
      if (!timePlaying || getMode() !== 'galaxy') { stopTimePlay(); return; }
      const dt = Math.min(0.1, (now - timePlayLast) / 1000);
      timePlayLast = now;
      timeCutoffFrac = Math.min(1, timeCutoffFrac + dt * 0.14);
      updateTimeSliceUI();
      updateVisibility();
      if (timeCutoffFrac >= 1) { stopTimePlay(); return; }
      timePlayRaf = requestAnimationFrame(tick);
    };
    timePlayRaf = requestAnimationFrame(tick);
  }

  function applyDataset(nextData, nextFileMap = new Map(), { recenter = false } = {}) {
    flyId++;
    stopTour();
    stopTimePlay();
    closeInspector();
    dataset = nextData;
    localFileMap = nextFileMap;
    folderIndex = buildFolderIndex(dataset.files);
    hoveredIndex = -1;
    selectedIndex = -1;
    searchQuery = '';
    searchIndices = [];
    searchSet = new Set();
    searchCursor = 0;
    dupesMode = false;
    minSizeIdx = 0;
    timeCutoffFrac = 1.0;

    const n = dataset.files.length;
    pointSize = n < 150 ? 6.5 : (n < 800 ? 4.5 : (n < 15_000 ? 3.0 : 2.2));
    densityPct = 100;

    const setVal = (id, v) => { const el = $(id); if (el) el.value = String(v); };
    const setTxt = (id, v) => { const el = $(id); if (el) el.textContent = String(v); };
    setVal('gs-density', 100); setTxt('gs-density-val', '100%');
    setVal('gs-size', pointSize); setTxt('gs-size-val', pointSize);
    setVal('gs-minsize', 0); setTxt('gs-minsize-val', MIN_SIZE_STOPS[0].label);
    setVal('gs-spin', spinSpeed); setTxt('gs-spin-val', `${spinSpeed.toFixed(1)}×`);
    setVal('galaxy-search', '');
    if ($('galaxy-search-results')) $('galaxy-search-results').innerHTML = '';
    if ($('gs-search-nav')) $('gs-search-nav').style.display = 'none';
    $('galaxy-tooltip')?.classList.remove('visible');

    populateSourceToggles();
    buildPointsFromDataset();
    renderStorageBar();
    renderTopLargest();
    renderDupesList();
    updateTimeSliceUI();
    updateVisibility();
    updateSubtitle();
    syncToolbarAndPills();

    if (recenter && getMode() === 'galaxy') {
      setCameraPreset('overview', { instant: false });
    }
  }

  // ── Layout morphing & color mode ────────────────────────
  function setLayout(name) {
    if (!LAYOUT_ORDER.includes(name) || name === currentLayout) return;
    currentLayout = name;
    syncToolbarAndPills();
    updateSubtitle();
    if (!dataset) return;

    const next = getOrComputeLayout(name);
    if (!next) return;
    galaxyCenter.set(...next.center);
    galaxyRadius = next.radius;
    activeClusters = next.clusters;
    styleCoreForLayout();
    rebuildEdges(next.edges);
    rebuildClusterLabelNodes();

    if (filePoints && dataset.files.length > 0) {
      const posAttr = filePoints.geometry.getAttribute('position');
      const tgtAttr = filePoints.geometry.getAttribute('aTarget');
      // Bake any in-progress morph into `position` before starting the new morph
      if (morphing && morphFrom) {
        const k = Math.min(1, (performance.now() - morphStart) / MORPH_DURATION_MS);
        const e = k * k * (3 - 2 * k);
        const pArr = posAttr.array;
        const tArr = tgtAttr.array;
        for (let i = 0; i < pArr.length; i++) pArr[i] = pArr[i] + (tArr[i] - pArr[i]) * e;
      }
      morphFrom = new Float32Array(posAttr.array);
      tgtAttr.array.set(next.positions);
      posAttr.needsUpdate = true;
      tgtAttr.needsUpdate = true;
      activePositions = next.positions;
      filePoints.material.uniforms.uMorph.value = 0.0;
      morphStart = performance.now();
      morphing = true;
    } else {
      activePositions = next.positions;
    }

    if (selectedIndex >= 0) updateTethers(-1, []);
    if (getMode() === 'galaxy') setCameraPreset(name === 'timeline' ? 'edge' : 'overview');
  }

  function setColorMode(mode) {
    if (!COLOR_ORDER.includes(mode) || mode === colorMode) return;
    colorMode = mode;
    syncToolbarAndPills();
    if (!dataset) return;
    const res = computeColors(dataset.files, colorMode, dataset.meta);
    baseRgb = res.colors;
    renderColorLegend(res.legend);
    updateVisibility();
  }

  // ── Search ──────────────────────────────────────────────
  function runSearch(q) {
    searchQuery = String(q || '').trim();
    const resultsEl = $('galaxy-search-results');
    const navEl = $('gs-search-nav');
    if (!dataset || !searchQuery) {
      searchIndices = [];
      searchSet = new Set();
      searchCursor = 0;
      if (resultsEl) resultsEl.innerHTML = '';
      if (navEl) navEl.style.display = 'none';
      updateVisibility();
      return;
    }
    const res = matchSearch(dataset.files, searchQuery);
    if (res.error) {
      searchIndices = [];
      searchSet = new Set();
      if (resultsEl) resultsEl.innerHTML = `<div class="gs-result-more" style="color:#ff8c8c">${escapeHtml(res.error)}</div>`;
      if (navEl) navEl.style.display = 'none';
      updateVisibility();
      return;
    }
    searchIndices = res.indices;
    searchSet = new Set(res.indices);
    searchCursor = 0;
    updateVisibility();

    if (navEl) {
      navEl.style.display = searchIndices.length > 0 ? 'flex' : 'none';
      const cnt = $('gs-search-count');
      if (cnt) cnt.textContent = `${searchIndices.length.toLocaleString()} match${searchIndices.length === 1 ? '' : 'es'}`;
    }
    if (resultsEl) {
      const sources = dataset.meta.sources || {};
      const slice = searchIndices.slice(0, 60);
      resultsEl.innerHTML = slice.map((idx) => {
        const f = dataset.files[idx];
        const col = (sources[f.src] && sources[f.src].color) || '#d4c5a9';
        return `<div class="gs-result" data-idx="${idx}" title="${escapeHtml(f.p)}">`
          + `<span class="gs-res-dot" style="background:${escapeHtml(col)};color:${escapeHtml(col)}"></span>`
          + `<span class="gs-res-name">${escapeHtml(f.n)}</span>`
          + `<span class="gs-res-ext">${escapeHtml(formatBytes(f.s))}</span></div>`;
      }).join('')
        + (searchIndices.length > 60 ? `<div class="gs-result-more">…and ${(searchIndices.length - 60).toLocaleString()} more</div>` : '');
      resultsEl.querySelectorAll('.gs-result').forEach((el) => {
        el.addEventListener('click', () => selectStar(parseInt(el.dataset.idx, 10), { fly: true }));
      });
    }
  }

  function stepSearch(delta) {
    if (searchIndices.length === 0) return;
    searchCursor = (searchCursor + delta + searchIndices.length) % searchIndices.length;
    selectStar(searchIndices[searchCursor], { fly: true });
    const cnt = $('gs-search-count');
    if (cnt) cnt.textContent = `${searchCursor + 1} / ${searchIndices.length.toLocaleString()}`;
  }

  // ── Camera flight & presets ─────────────────────────────
  function glideCamera(destPos, destTarget, { duration = 850, instant = false } = {}) {
    const camera = getCamera();
    if (!camera || !orbitControls || getMode() !== 'galaxy') return;
    const myFly = ++flyId;
    if (instant || duration <= 0) {
      camera.position.copy(destPos);
      orbitControls.target.copy(destTarget);
      orbitControls.update();
      return;
    }
    const startPos = camera.position.clone();
    const startTarget = orbitControls.target.clone();
    const t0 = performance.now();
    const step = () => {
      if (myFly !== flyId || getMode() !== 'galaxy' || !orbitControls) return;
      const t = Math.min(1, (performance.now() - t0) / duration);
      const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      camera.position.lerpVectors(startPos, destPos, e);
      orbitControls.target.lerpVectors(startTarget, destTarget, e);
      orbitControls.update();
      if (t < 1) requestAnimationFrame(step);
    };
    step();
  }

  function setCameraPreset(preset, opts = {}) {
    const dist = Math.max(26, galaxyRadius * 1.55);
    const c = galaxyCenter.clone();
    if (preset === 'top') {
      glideCamera(new THREE.Vector3(c.x, c.y + dist * 1.15, c.z + 0.01), c, opts);
    } else if (preset === 'edge') {
      glideCamera(new THREE.Vector3(c.x + dist * 1.05, c.y + 4, c.z + dist * 0.25), c, opts);
    } else {
      glideCamera(new THREE.Vector3(c.x + dist * 0.52, c.y + dist * 0.36, c.z + dist * 0.52), c, opts);
    }
  }

  function flyToStar(idx, distance = 9.5) {
    const camera = getCamera();
    if (!camera || !orbitControls || getMode() !== 'galaxy') return;
    const target = getStarWorldPos(idx, new THREE.Vector3());
    if (!target) return;
    const dir = new THREE.Vector3().subVectors(camera.position, orbitControls.target);
    if (dir.lengthSq() < 1e-6) dir.set(0.4, 0.3, 0.85);
    dir.normalize();
    glideCamera(target.clone().add(dir.multiplyScalar(distance)), target, { duration: 850 });
  }

  // ── Warp Tour autopilot ─────────────────────────────────
  function stopTour() {
    if (tourTimer) { clearInterval(tourTimer); tourTimer = 0; }
    syncToolbarAndPills();
  }

  function toggleTour() {
    if (tourTimer) { stopTour(); showToast('Warp Tour stopped', 'info'); return; }
    if (!dataset || dataset.files.length === 0) return;
    // Mix largest files with sampled spread across the galaxy
    const picks = new Set(getTopLargest(dataset.files, 10).map((t) => t.idx));
    const n = dataset.files.length;
    const step = Math.max(1, Math.floor(n / 18));
    for (let i = 0; i < n && picks.size < 28; i += step) picks.add(i);
    tourQueue = Array.from(picks);
    tourCursor = 0;
    const hop = () => {
      if (getMode() !== 'galaxy' || tourQueue.length === 0) { stopTour(); return; }
      const idx = tourQueue[tourCursor % tourQueue.length];
      tourCursor++;
      selectStar(idx, { fly: true, openDrawer: false, fromTour: true });
      const f = dataset.files[idx];
      if (f) showToast(`✦ ${f.n} (${formatBytes(f.s)})`, 'info');
    };
    hop();
    tourTimer = setInterval(hop, TOUR_INTERVAL_MS);
    syncToolbarAndPills();
  }

  // ── Star selection & local-only Inspector Drawer ────────
  function revokePreview() {
    previewToken++;
    const box = $('gi-preview');
    if (box) {
      box.querySelectorAll('audio, video').forEach((el) => {
        try { el.pause(); el.removeAttribute('src'); el.load(); } catch { /* ignore */ }
      });
    }
    if (previewObjUrl) {
      try { URL.revokeObjectURL(previewObjUrl); } catch { /* ignore */ }
      previewObjUrl = null;
    }
    previewAnalyser = null;
    previewBins = null;
    smoothedPulse = 0;
  }

  function hookAudioPulse(audioEl) {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!previewAudioCtx) previewAudioCtx = new Ctx();
      if (previewAudioCtx.state === 'suspended') previewAudioCtx.resume().catch(() => {});
      const src = previewAudioCtx.createMediaElementSource(audioEl);
      const an = previewAudioCtx.createAnalyser();
      an.fftSize = 128;
      an.smoothingTimeConstant = 0.78;
      src.connect(an);
      an.connect(previewAudioCtx.destination);
      previewAnalyser = an;
      previewBins = new Uint8Array(an.frequencyBinCount);
    } catch { /* non-fatal if audio routing unavailable */ }
  }

  async function renderInspectorPreview(idx, fileMeta) {
    const box = $('gi-preview');
    if (!box) return;
    revokePreview();
    const myTok = previewToken;
    box.innerHTML = '';

    const localFile = localFileMap.get(idx);
    const kind = detectPreviewKind(fileMeta.ext, fileMeta.n);
    if (!localFile) {
      box.innerHTML = '<div class="gi-note">Metadata only (loaded from index JSON). Scan the folder locally to preview code, images, audio, or video — nothing leaves your device.</div>';
      return;
    }
    if (kind === 'text') {
      box.innerHTML = '<div class="gi-note">Reading local preview…</div>';
      try {
        const text = await localFile.slice(0, TEXT_PREVIEW_BYTES).text();
        if (myTok !== previewToken) return;
        const pre = document.createElement('pre');
        pre.className = 'gi-code';
        pre.textContent = text;
        box.innerHTML = '';
        box.appendChild(pre);
        if (localFile.size > TEXT_PREVIEW_BYTES) {
          const note = document.createElement('div');
          note.className = 'gi-note';
          note.textContent = `Showing first ${formatBytes(TEXT_PREVIEW_BYTES)} of ${formatBytes(localFile.size)}.`;
          box.appendChild(note);
        }
      } catch (err) {
        if (myTok !== previewToken) return;
        box.innerHTML = `<div class="gi-note">Could not read preview: ${escapeHtml(err.message)}</div>`;
      }
    } else if (kind === 'image') {
      const url = URL.createObjectURL(localFile);
      previewObjUrl = url;
      const img = document.createElement('img');
      img.className = 'gi-media';
      img.alt = fileMeta.n;
      img.src = url;
      box.appendChild(img);
    } else if (kind === 'audio') {
      const url = URL.createObjectURL(localFile);
      previewObjUrl = url;
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.src = url;
      audio.className = 'gi-audio';
      let hooked = false;
      audio.addEventListener('play', () => {
        if (!hooked) { hooked = true; hookAudioPulse(audio); }
        else if (previewAudioCtx?.state === 'suspended') previewAudioCtx.resume().catch(() => {});
      });
      const cap = document.createElement('div');
      cap.className = 'gi-note';
      cap.textContent = 'Press play to pulse the entire File Galaxy live to this track (100% local).';
      box.append(audio, cap);
    } else if (kind === 'video') {
      const url = URL.createObjectURL(localFile);
      previewObjUrl = url;
      const vid = document.createElement('video');
      vid.controls = true;
      vid.muted = true;
      vid.playsInline = true;
      vid.src = url;
      vid.className = 'gi-media';
      box.appendChild(vid);
    } else {
      box.innerHTML = '<div class="gi-note">Binary file — metadata only.</div>';
    }
  }

  function closeInspector() {
    revokePreview();
    selectedIndex = -1;
    $('galaxy-inspector')?.classList.remove('open');
    if (reticleMesh) reticleMesh.visible = false;
    updateTethers(-1, []);
    if (dataset) updateVisibility();
  }

  function selectStar(idx, { fly = true, openDrawer = true, fromTour = false } = {}) {
    if (!dataset || idx < 0 || idx >= dataset.files.length) return;
    if (!fromTour) stopTour();
    selectedIndex = idx;
    const f = dataset.files[idx];
    const sibs = folderIndex.get(f.dir || '') || [];
    const dupeKey = `${f.n.toLowerCase()}|${f.s}`;
    const dupeGroup = dupesMode ? dupesData.groups.find((g) => g.key === dupeKey) : null;
    updateTethers(idx, dupeGroup ? dupeGroup.indices : sibs, dupeGroup ? '#ff7b9c' : '#5ce1e6');
    updateVisibility();
    if (fly) flyToStar(idx, 9.5);
    if (!openDrawer) return;

    const drawer = $('galaxy-inspector');
    if (!drawer) return;
    const catInfo = FILE_CATEGORIES[f.cat] || FILE_CATEGORIES.other;
    const pct = dataset.meta.total_bytes > 0 ? ((f.s / dataset.meta.total_bytes) * 100).toFixed(2) : '0.00';
    $('gi-name').textContent = f.n;
    $('gi-path').textContent = f.p;
    const badge = $('gi-badge');
    if (badge) {
      badge.textContent = catInfo.label;
      badge.style.borderColor = catInfo.color;
      badge.style.color = catInfo.color;
    }
    const metaGrid = $('gi-meta');
    if (metaGrid) {
      metaGrid.innerHTML = [
        ['Size', `${formatBytes(f.s)} (${pct}%)`],
        ['Source', (dataset.meta.sources[f.src]?.label) || f.src],
        ['Modified', formatDate(f.m)],
        ['Folder', f.dir || '(root)'],
        ['Depth', String(f.d)],
        ['Siblings', String(sibs.length)],
      ].map(([k, v]) =>
        `<div class="gi-kv"><span class="gi-k">${escapeHtml(k)}</span><span class="gi-v" title="${escapeHtml(v)}">${escapeHtml(v)}</span></div>`,
      ).join('');
    }
    renderInspectorPreview(idx, f);

    const sibTitle = $('gi-sib-title');
    const sibList = $('gi-sib-list');
    const neighbors = (dupeGroup ? dupeGroup.indices : sibs).filter((i) => i !== idx);
    if (sibTitle) sibTitle.textContent = dupeGroup ? `Duplicate copies (${neighbors.length})` : `Same folder (${neighbors.length})`;
    if (sibList) {
      sibList.innerHTML = neighbors.slice(0, 30).map((ni) => {
        const nf = dataset.files[ni];
        const col = (FILE_CATEGORIES[nf.cat] || FILE_CATEGORIES.other).color;
        return `<div class="gs-result" data-idx="${ni}" title="${escapeHtml(nf.p)}">`
          + `<span class="gs-res-dot" style="background:${escapeHtml(col)};color:${escapeHtml(col)}"></span>`
          + `<span class="gs-res-name">${escapeHtml(dupeGroup ? nf.p : nf.n)}</span>`
          + `<span class="gs-res-ext">${escapeHtml(formatBytes(nf.s))}</span></div>`;
      }).join('')
        + (neighbors.length > 30 ? `<div class="gs-result-more">…and ${neighbors.length - 30} more</div>` : '');
      sibList.querySelectorAll('.gs-result').forEach((el) => {
        el.addEventListener('click', () => selectStar(parseInt(el.dataset.idx, 10), { fly: true }));
      });
    }
    drawer.classList.add('open');
  }

  function stepSelected(delta) {
    if (!dataset || selectedIndex < 0) return;
    if (searchIndices.length > 0) { stepSearch(delta); return; }
    const f = dataset.files[selectedIndex];
    const sibs = folderIndex.get(f.dir || '') || [];
    if (sibs.length < 2) return;
    const pos = sibs.indexOf(selectedIndex);
    const nextIdx = sibs[(pos + delta + sibs.length) % sibs.length];
    selectStar(nextIdx, { fly: true });
  }

  function copySelectedPath() {
    if (!dataset || selectedIndex < 0) return;
    const p = dataset.files[selectedIndex].p;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(p)
        .then(() => showToast('Copied path to clipboard', 'success'))
        .catch(() => showToast(p, 'info'));
    } else {
      showToast(p, 'info');
    }
  }

  function filterSelectedFolder() {
    if (!dataset || selectedIndex < 0) return;
    const dir = dataset.files[selectedIndex].dir || '';
    const q = dir ? `dir:"${dir}"` : dataset.files[selectedIndex].n;
    const input = $('galaxy-search');
    if (input) input.value = q;
    runSearch(q);
    $('galaxy-sidebar')?.classList.add('open');
    $('galaxy-sidebar-toggle')?.classList.add('shifted');
  }

  // ── Data ingestion (fetch, folder, merge, JSON, drop, export) ──
  async function loadBuiltinData(tid, { force = false } = {}) {
    if (loaded && !force) return;
    if (abortCtrl) { try { abortCtrl.abort(); } catch { /* ignore */ } }
    const ctrl = new AbortController();
    abortCtrl = ctrl;
    const status = $('gl-status');
    const fill = $('gl-fill');
    try {
      if (status) status.textContent = 'Fetching constellation data…';
      if (fill) fill.style.width = '20%';
      const resp = await fetch(`${apiBase}/galaxy_5k.json`, { signal: ctrl.signal });
      if (tid !== undefined && tid !== transitionId) return;
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      if (status) status.textContent = 'Parsing star catalogue…';
      if (fill) fill.style.width = '55%';
      const raw = await resp.json();
      if (tid !== undefined && tid !== transitionId) return;
      if (status) status.textContent = 'Rendering galactic disk…';
      if (fill) fill.style.width = '82%';
      applyDataset(normalizeDataset(raw, 'Neural-Sim'), new Map(), { recenter: force });
      if (fill) fill.style.width = '100%';
      loaded = true;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (status) status.textContent = `Load failed: ${err.message}`;
      throw err;
    } finally {
      if (abortCtrl === ctrl) abortCtrl = null;
    }
  }

  async function ingestFileList(fileList, { merge = false } = {}) {
    const prepared = rawEntriesFromFileList(fileList);
    if (!prepared) return;
    const loading = $('galaxy-loading');
    const status = $('gl-status');
    const fill = $('gl-fill');
    if (loading && prepared.list.length > 2000) loading.classList.add('visible');
    try {
      if (status) status.textContent = `Indexing ${prepared.list.length.toLocaleString()} local files…`;
      if (fill) fill.style.width = '45%';
      await new Promise((r) => requestAnimationFrame(r));
      const nextMap = new Map();
      const normalized = normalizeDataset(prepared.raw, prepared.rootName, nextMap, prepared.list);
      if (fill) fill.style.width = '85%';
      await new Promise((r) => requestAnimationFrame(r));
      if (merge && dataset && dataset.files.length > 0) {
        const merged = mergeDatasets(dataset, normalized, localFileMap, nextMap);
        applyDataset(merged.dataset, merged.fileMap, { recenter: true });
        showToast(`Merged ${normalized.files.length.toLocaleString()} files from ${prepared.rootName} (${merged.dataset.files.length.toLocaleString()} total).`, 'success');
      } else {
        applyDataset(normalized, nextMap, { recenter: true });
        const cappedNote = prepared.list.length > MAX_GALAXY_FILES
          ? `Sampled ${MAX_GALAXY_FILES.toLocaleString()} of ${prepared.list.length.toLocaleString()} files from ${prepared.rootName}.`
          : `Loaded ${normalized.files.length.toLocaleString()} files from ${prepared.rootName} (local only).`;
        showToast(cappedNote, 'success');
      }
      loaded = true;
    } finally {
      loading?.classList.remove('visible');
    }
  }

  async function ingestJsonFile(file, { merge = false } = {}) {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const normalized = normalizeDataset(parsed, file.name);
      if (merge && dataset && dataset.files.length > 0) {
        const merged = mergeDatasets(dataset, normalized, localFileMap, new Map());
        applyDataset(merged.dataset, merged.fileMap, { recenter: true });
        showToast(`Merged ${normalized.files.length.toLocaleString()} stars from ${file.name}.`, 'success');
      } else {
        applyDataset(normalized, new Map(), { recenter: true });
        showToast(`Loaded ${normalized.files.length.toLocaleString()} stars from ${file.name}.`, 'success');
      }
      loaded = true;
    } catch (err) {
      showToast(`Could not open ${file.name}: ${err.message}`, 'error');
    }
  }

  function exportGalaxyJson() {
    if (!dataset || dataset.files.length === 0) { showToast('Nothing to export yet.', 'info'); return; }
    const payload = buildExportPayload(dataset);
    const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const slug = (dataset.meta.origin || 'galaxy').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'galaxy';
    const a = document.createElement('a');
    a.href = url;
    a.download = `file-galaxy-${slug}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    const note = window.self !== window.top
      ? `Exported ${payload.files.length.toLocaleString()} stars (metadata only). If your embedded preview blocks downloads, export from NeuralSim.exe.`
      : `Exported file-galaxy-${slug}.json (${payload.files.length.toLocaleString()} stars, metadata only).`;
    showToast(note, 'success');
  }

  // ── Pointer & drag-and-drop ─────────────────────────────
  function findVisibleHit(clientX, clientY) {
    const camera = getCamera();
    if (!camera || !filePoints || !dataset) return -1;
    mouseNdc.x = (clientX / window.innerWidth) * 2 - 1;
    mouseNdc.y = -(clientY / window.innerHeight) * 2 + 1;
    raycaster.setFromCamera(mouseNdc, camera);
    const camDist = orbitControls ? camera.position.distanceTo(orbitControls.target) : 50;
    raycaster.params.Points.threshold = Math.max(0.35, Math.min(3.2, camDist * 0.018));
    const hits = raycaster.intersectObject(filePoints);
    if (hits.length === 0) return -1;
    const alphaArr = filePoints.geometry.getAttribute('alpha').array;
    for (let i = 0; i < hits.length; i++) {
      if (alphaArr[hits[i].index] > 0.05) return hits[i].index;
    }
    return -1;
  }

  function onPointerDown(e) {
    const renderer = getRenderer();
    if (renderer && e.target === renderer.domElement) {
      downX = e.clientX;
      downY = e.clientY;
    }
  }

  function onPointerMove(e) {
    const tip = $('galaxy-tooltip');
    const renderer = getRenderer();
    if (getMode() !== 'galaxy' || !filePoints || !dataset || morphing || (renderer && e.target !== renderer.domElement)) {
      hoveredIndex = -1;
      tip?.classList.remove('visible');
      if (getMode() === 'galaxy') document.body.style.cursor = 'default';
      return;
    }
    const n = dataset.files.length;
    if (n > 45_000) return; // keep 60 FPS on massive galaxies; click still raycasts
    const now = performance.now();
    if (n > 15_000 && now - lastHoverTs < 55) return;
    lastHoverTs = now;

    const idx = findVisibleHit(e.clientX, e.clientY);
    if (idx >= 0) {
      hoveredIndex = idx;
      const f = dataset.files[idx];
      tip.querySelector('.gt-name').textContent = f.n;
      tip.querySelector('.gt-path').textContent = f.p;
      tip.querySelector('.gt-meta').textContent = `${FILE_CATEGORIES[f.cat]?.label || f.cat} · ${formatBytes(f.s)}${f.m ? ` · ${formatDate(f.m)}` : ''}`;
      tip.style.left = `${Math.max(8, Math.min(e.clientX + 14, window.innerWidth - 372))}px`;
      tip.style.top = `${Math.max(8, Math.min(e.clientY + 14, window.innerHeight - 108))}px`;
      tip.classList.add('visible');
      document.body.style.cursor = 'pointer';
    } else {
      hoveredIndex = -1;
      tip?.classList.remove('visible');
      document.body.style.cursor = 'default';
    }
  }

  function onPointerClick(e) {
    const renderer = getRenderer();
    if (getMode() !== 'galaxy' || morphing || (renderer && e.target !== renderer.domElement)) return;
    if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
    const idx = (dataset && dataset.files.length > 45_000)
      ? findVisibleHit(e.clientX, e.clientY)
      : hoveredIndex;
    if (idx >= 0) selectStar(idx, { fly: true });
  }

  function bindDragDrop() {
    const zone = $('galaxy-dropzone');
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      if (getMode() !== 'galaxy') return;
      e.preventDefault();
      dragDepth++;
      zone?.classList.add('visible');
    });
    window.addEventListener('dragover', (e) => {
      if (getMode() !== 'galaxy') return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = e.shiftKey ? 'copy' : 'link';
    });
    window.addEventListener('dragleave', (e) => {
      if (getMode() !== 'galaxy') return;
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) zone?.classList.remove('visible');
    });
    window.addEventListener('drop', async (e) => {
      if (getMode() !== 'galaxy') return;
      e.preventDefault();
      dragDepth = 0;
      zone?.classList.remove('visible');
      const merge = Boolean(e.shiftKey);
      const loading = $('galaxy-loading');
      const status = $('gl-status');
      const fill = $('gl-fill');
      loading?.classList.add('visible');
      if (status) status.textContent = 'Scanning dropped folder…';
      if (fill) fill.style.width = '18%';
      try {
        const files = await collectDroppedFiles(e.dataTransfer, (cnt) => {
          if (status) status.textContent = `Scanning dropped folder (${cnt.toLocaleString()} files)…`;
        });
        loading?.classList.remove('visible');
        if (files.length === 1 && files[0].name.toLowerCase().endsWith('.json') && !files[0]._relPath?.includes('/')) {
          await ingestJsonFile(files[0], { merge });
        } else if (files.length > 0) {
          await ingestFileList(files, { merge });
        }
      } catch (err) {
        loading?.classList.remove('visible');
        showToast(`Drop failed: ${err.message}`, 'error');
      }
    });
  }

  // ── Enter / Exit / Abort ────────────────────────────────
  function restoreRoomMaterials() {
    if (!roomGroup) return;
    roomGroup.traverse((obj) => {
      if (!obj.material) return;
      const arr = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of arr) {
        if (m.userData.__origOpacity !== undefined) m.opacity = m.userData.__origOpacity;
        if (m.userData.__origTransparent !== undefined) m.transparent = m.userData.__origTransparent;
      }
    });
  }

  function restoreFpsImmediate() {
    flyId++;
    stopTour();
    stopTimePlay();
    revokePreview();
    galKeys.clear();
    fxResetAll();
    for (const id of ['galaxy-loading', 'galaxy-hud', 'galaxy-sidebar-toggle', 'galaxy-tooltip', 'galaxy-dropzone', 'galaxy-toolbar']) {
      $(id)?.classList.remove('visible', 'shifted');
    }
    $('galaxy-sidebar')?.classList.remove('open');
    $('galaxy-inspector')?.classList.remove('open');
    for (const item of labelNodes) item.el.style.display = 'none';
    if (orbitControls) orbitControls.enabled = false;
    if (galaxyGroup) galaxyGroup.visible = false;
    if (roomGroup) roomGroup.visible = true;
    restoreRoomMaterials();
    const scene = getScene();
    const camera = getCamera();
    const controls = getControls();
    if (scene && originalFog !== null) {
      if (originalFog && originalFogFar !== null) originalFog.far = originalFogFar;
      scene.fog = originalFog;
    }
    if (scene && originalBackground !== null) scene.background = originalBackground;
    if (camera) {
      camera.position.copy(savedFpsPos);
      camera.quaternion.copy(savedFpsQuat);
    }
    hoveredIndex = -1;
    selectedIndex = -1;
    if (reticleMesh) reticleMesh.visible = false;
    updateTethers(-1, []);
    document.body.style.cursor = 'default';
    $('hud')?.classList.add('visible');
    $('dataset-upload-btn')?.classList.add('visible');
    $('galaxy-btn')?.classList.remove('visible');
    if (!controls || !controls.isLocked) {
      if (!isAnyModalOpen()) $('lock-screen')?.classList.remove('hidden');
    } else {
      $('galaxy-btn')?.classList.add('visible');
      $('crosshair')?.classList.add('visible');
    }
    setMode('fps');
  }

  function abort() {
    const mode = getMode();
    if (mode === 'galaxy') { exit(); return; }
    if (mode !== 'transition') return;
    transitionId++;
    flyId++;
    if (abortCtrl) { try { abortCtrl.abort(); } catch { /* ignore */ } abortCtrl = null; }
    restoreFpsImmediate();
    showToast('Returned to Command Center', 'info');
  }

  async function enter() {
    if (getMode() !== 'fps' || !roomGroup || !galaxyGroup) return;
    const tid = ++transitionId;
    setMode('transition');
    const scene = getScene();
    const camera = getCamera();
    const renderer = getRenderer();
    const composer = getComposer();
    const controls = getControls();

    savedFpsPos.copy(camera.position);
    savedFpsQuat.copy(camera.quaternion);
    if (originalFog === null) {
      originalFog = scene.fog;
      originalFogFar = (scene.fog && typeof scene.fog.far === 'number') ? scene.fog.far : null;
      originalBackground = scene.background;
    }

    closeAllModals();
    if (controls && controls.isLocked) controls.unlock();
    $('crosshair')?.classList.remove('visible');
    $('hud')?.classList.remove('visible');
    $('dataset-upload-btn')?.classList.remove('visible');
    $('lock-screen')?.classList.add('hidden');
    document.body.style.cursor = 'default';

    try {
      fxBeginEnter();
      const loading = $('galaxy-loading');
      if (!loaded) {
        loading?.classList.add('visible');
        await loadBuiltinData(tid);
        loading?.classList.remove('visible');
        if (tid !== transitionId) return;
      }

      galaxyGroup.visible = true;
      galaxyGroup.traverse((obj) => {
        if (!obj.material) return;
        const arr = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of arr) {
          if (m.userData.__origOpacity === undefined) m.userData.__origOpacity = m.opacity ?? 1;
          if (m.userData.__origTransparent === undefined) m.userData.__origTransparent = Boolean(m.transparent);
          m.transparent = true;
          m.opacity = 0;
          if (m.uniforms && m.uniforms.uOpacity) m.uniforms.uOpacity.value = 0;
        }
      });

      try {
        const savedP = camera.position.clone();
        const savedQ = camera.quaternion.clone();
        camera.position.set(galaxyCenter.x + galaxyRadius * 0.8, galaxyCenter.y + galaxyRadius * 0.56, galaxyCenter.z + galaxyRadius * 0.8);
        camera.lookAt(galaxyCenter);
        renderer.compile(scene, camera);
        composer.render();
        camera.position.copy(savedP);
        camera.quaternion.copy(savedQ);
        await new Promise((r) => requestAnimationFrame(r));
        if (tid !== transitionId) return;
      } catch (e) {
        console.warn('[galaxy] precompile non-fatal', e);
      }

      const bgFrom = new THREE.Color((scene.background && scene.background.isColor) ? scene.background.getHex() : 0x1a1a1a);
      const bgTo = new THREE.Color('#050508');
      const bgAnim = bgFrom.clone();
      scene.background = bgAnim;
      const fogStartFar = (scene.fog && typeof scene.fog.far === 'number') ? scene.fog.far : null;

      const camStart = camera.position.clone();
      const camStartQuat = camera.quaternion.clone();
      const dist = Math.max(26, galaxyRadius * 1.55);
      const camEnd = new THREE.Vector3(galaxyCenter.x + dist * 0.52, galaxyCenter.y + dist * 0.36, galaxyCenter.z + dist * 0.52);
      const endCam = camera.clone();
      endCam.position.copy(camEnd);
      endCam.lookAt(galaxyCenter);
      const camEndQuat = endCam.quaternion.clone();

      const roomMats = [];
      roomGroup.traverse((obj) => {
        if (!obj.material) return;
        for (const m of (Array.isArray(obj.material) ? obj.material : [obj.material])) {
          if (m.userData.__origOpacity === undefined) m.userData.__origOpacity = m.opacity ?? 1;
          if (m.userData.__origTransparent === undefined) m.userData.__origTransparent = Boolean(m.transparent);
          m.transparent = true;
          roomMats.push({ mat: m, from: m.opacity });
        }
      });
      const galMats = [];
      galaxyGroup.traverse((obj) => {
        if (!obj.material) return;
        for (const m of (Array.isArray(obj.material) ? obj.material : [obj.material])) {
          galMats.push({ mat: m, to: m.userData.__origOpacity ?? 1 });
        }
      });

      const DURATION = 1800;
      const t0 = performance.now();
      await new Promise((resolve) => {
        const step = () => {
          if (tid !== transitionId) { resolve(); return; }
          const raw = Math.min(1, (performance.now() - t0) / DURATION);
          const t = raw * raw * (3 - 2 * raw);
          for (const r of roomMats) r.mat.opacity = r.from * (1 - t);
          const gt = Math.max(0, (t - 0.12) / 0.88);
          const ge = gt * gt * (3 - 2 * gt);
          for (const g of galMats) {
            const op = g.to * ge;
            g.mat.opacity = op;
            if (g.mat.uniforms && g.mat.uniforms.uOpacity) g.mat.uniforms.uOpacity.value = op;
          }
          camera.position.lerpVectors(camStart, camEnd, t);
          camera.quaternion.copy(camStartQuat).slerp(camEndQuat, t);
          bgAnim.copy(bgFrom).lerp(bgTo, t);
          if (scene.fog && fogStartFar !== null) scene.fog.far = fogStartFar + (800 - fogStartFar) * t;
          if (raw < 1) requestAnimationFrame(step);
          else resolve();
        };
        step();
      });
      if (tid !== transitionId) return;

      roomGroup.visible = false;
      scene.fog = null;
      scene.background = new THREE.Color('#050508');

      if (!orbitControls) {
        orbitControls = new OrbitControls(camera, renderer.domElement);
        orbitControls.enableDamping = true;
        orbitControls.dampingFactor = 0.06;
        orbitControls.minDistance = 2.5;
        orbitControls.maxDistance = 650;
        orbitControls.addEventListener('start', () => { flyId++; stopTour(); });
      }
      orbitControls.target.copy(galaxyCenter);
      orbitControls.enabled = true;
      orbitControls.autoRotate = autoOrbit;
      orbitControls.autoRotateSpeed = 0.9 * spinSpeed;
      orbitControls.update();

      $('galaxy-sidebar-toggle')?.classList.add('visible');
      $('galaxy-hud')?.classList.add('visible');
      $('galaxy-toolbar')?.classList.add('visible');
      fxEndEnter();
      setMode('galaxy');
    } catch (err) {
      if (tid !== transitionId) return;
      console.error('[galaxy] enter failed', err);
      restoreFpsImmediate();
      showToast(`File Galaxy failed to open — ${err?.message || err}`, 'error');
    }
  }

  async function exit() {
    if (getMode() !== 'galaxy') return;
    const tid = ++transitionId;
    flyId++;
    stopTour();
    stopTimePlay();
    revokePreview();
    galKeys.clear();
    setMode('transition');

    for (const id of ['galaxy-hud', 'galaxy-sidebar-toggle', 'galaxy-tooltip', 'galaxy-toolbar', 'galaxy-dropzone']) {
      $(id)?.classList.remove('visible', 'shifted');
    }
    $('galaxy-sidebar')?.classList.remove('open');
    $('galaxy-inspector')?.classList.remove('open');
    for (const item of labelNodes) item.el.style.display = 'none';
    hoveredIndex = -1;
    selectedIndex = -1;
    if (reticleMesh) reticleMesh.visible = false;
    updateTethers(-1, []);
    document.body.style.cursor = 'default';
    if (orbitControls) orbitControls.enabled = false;

    const scene = getScene();
    const camera = getCamera();
    try {
      fxBeginExit();
      roomGroup.visible = true;
      const roomMats = [];
      roomGroup.traverse((obj) => {
        if (!obj.material) return;
        for (const m of (Array.isArray(obj.material) ? obj.material : [obj.material])) {
          m.transparent = true;
          m.opacity = 0;
          roomMats.push({ mat: m, to: m.userData.__origOpacity ?? 1 });
        }
      });
      const galMats = [];
      galaxyGroup.traverse((obj) => {
        if (!obj.material) return;
        for (const m of (Array.isArray(obj.material) ? obj.material : [obj.material])) {
          galMats.push({ mat: m, from: m.opacity ?? 1 });
        }
      });
      const bgFrom = new THREE.Color(scene.background ? scene.background.getHex() : 0x050508);
      const bgTo = new THREE.Color((originalBackground && originalBackground.isColor) ? originalBackground.getHex() : 0x1a1a1a);
      const bgAnim = bgFrom.clone();
      scene.background = bgAnim;
      const camStart = camera.position.clone();
      const camStartQuat = camera.quaternion.clone();

      const DURATION = 1200;
      const t0 = performance.now();
      await new Promise((resolve) => {
        const step = () => {
          if (tid !== transitionId) { resolve(); return; }
          const raw = Math.min(1, (performance.now() - t0) / DURATION);
          const t = raw * raw * (3 - 2 * raw);
          const gt = Math.min(1, t / 0.7);
          const ge = gt * gt * (3 - 2 * gt);
          for (const g of galMats) {
            const op = g.from * (1 - ge);
            g.mat.opacity = op;
            if (g.mat.uniforms && g.mat.uniforms.uOpacity) g.mat.uniforms.uOpacity.value = op;
          }
          const rt = Math.max(0, (t - 0.25) / 0.75);
          const re = rt * rt * (3 - 2 * rt);
          for (const r of roomMats) r.mat.opacity = r.to * re;
          camera.position.lerpVectors(camStart, savedFpsPos, t);
          camera.quaternion.copy(camStartQuat).slerp(savedFpsQuat, t);
          bgAnim.copy(bgFrom).lerp(bgTo, t);
          if (raw < 1) requestAnimationFrame(step);
          else resolve();
        };
        step();
      });
      if (tid !== transitionId) return;
      restoreFpsImmediate();
    } catch (err) {
      console.error('[galaxy] exit failed', err);
      restoreFpsImmediate();
    }
  }

  // ── Per-frame tick & resize ─────────────────────────────
  function update(delta, time) {
    const mode = getMode();
    if (mode !== 'galaxy' && mode !== 'transition') return;
    const camera = getCamera();

    // Gentle WASD / Arrow / QE fly-pan inside Galaxy mode
    if (mode === 'galaxy' && orbitControls && camera && galKeys.size > 0) {
      const dist = Math.max(8, camera.position.distanceTo(orbitControls.target));
      const speed = dist * 0.65 * delta * (galKeys.has('ShiftLeft') || galKeys.has('ShiftRight') ? 2.2 : 1.0);
      camera.getWorldDirection(_vFwd).normalize();
      _vRight.crossVectors(_vFwd, _vUp).normalize();
      let moved = false;
      if (galKeys.has('KeyW') || galKeys.has('ArrowUp'))    { camera.position.addScaledVector(_vFwd, speed); orbitControls.target.addScaledVector(_vFwd, speed); moved = true; }
      if (galKeys.has('KeyS') || galKeys.has('ArrowDown'))  { camera.position.addScaledVector(_vFwd, -speed); orbitControls.target.addScaledVector(_vFwd, -speed); moved = true; }
      if (galKeys.has('KeyD') || galKeys.has('ArrowRight')) { camera.position.addScaledVector(_vRight, speed); orbitControls.target.addScaledVector(_vRight, speed); moved = true; }
      if (galKeys.has('KeyA') || galKeys.has('ArrowLeft'))  { camera.position.addScaledVector(_vRight, -speed); orbitControls.target.addScaledVector(_vRight, -speed); moved = true; }
      if (galKeys.has('KeyE')) { camera.position.y += speed; orbitControls.target.y += speed; moved = true; }
      if (galKeys.has('KeyQ')) { camera.position.y -= speed; orbitControls.target.y -= speed; moved = true; }
      if (moved) { flyId++; stopTour(); }
    }

    if (orbitControls && mode === 'galaxy') {
      orbitControls.autoRotate = autoOrbit;
      orbitControls.autoRotateSpeed = 0.9 * spinSpeed;
      orbitControls.update();
    }

    // Live audio-reactive pulse from inspector preview
    let targetPulse = 0;
    if (previewAnalyser && previewBins && mode === 'galaxy') {
      previewAnalyser.getByteFrequencyData(previewBins);
      let sum = 0;
      const lowBins = Math.min(14, previewBins.length);
      for (let i = 0; i < lowBins; i++) sum += previewBins[i];
      targetPulse = Math.min(1, (sum / (lowBins * 255)) * 1.45);
    }
    smoothedPulse += (targetPulse - smoothedPulse) * Math.min(1, delta * 12);

    const rotDelta = 0.00012 * spinSpeed;
    if (filePoints) {
      filePoints.rotation.y += rotDelta;
      const u = filePoints.material.uniforms;
      u.uTime.value = time;
      u.uPulse.value = smoothedPulse;
      if (morphing) {
        const k = Math.min(1, (performance.now() - morphStart) / MORPH_DURATION_MS);
        const e = k * k * (3 - 2 * k);
        u.uMorph.value = e;
        if (k >= 1) {
          morphing = false;
          morphFrom = null;
          const posAttr = filePoints.geometry.getAttribute('position');
          posAttr.array.set(activePositions);
          posAttr.needsUpdate = true;
          filePoints.geometry.computeBoundingSphere();
          u.uMorph.value = 1.0;
          if (selectedIndex >= 0 && dataset) {
            const sibs = folderIndex.get(dataset.files[selectedIndex].dir || '') || [];
            updateTethers(selectedIndex, sibs);
          }
        }
      }
    }
    if (edgeLines && filePoints) edgeLines.rotation.y = filePoints.rotation.y;
    if (tetherLines && filePoints) tetherLines.rotation.y = filePoints.rotation.y;

    if (coreGroup && mode === 'galaxy') {
      const s = 1 + smoothedPulse * 0.32 + Math.sin(time * 1.2) * 0.04;
      coreGroup.scale.set(s, s, s);
      if (coreRing && coreRing.visible) coreRing.rotation.z += delta * 0.18 * spinSpeed;
    }

    if (nebulaGroup) {
      nebulaGroup.rotation.y += rotDelta;
      if (mode === 'galaxy') {
        nebulaGroup.children.forEach((sprite, i) => {
          sprite.material.opacity = 0.09 + 0.04 * Math.sin(time * 0.3 + i) + smoothedPulse * 0.04;
        });
      }
    }
    if (bgGalaxy) bgGalaxy.rotation.y += 0.00018 * spinSpeed;

    // Selection reticle tracks star + billboards toward camera
    if (reticleMesh) {
      if (mode === 'galaxy' && selectedIndex >= 0 && camera) {
        const wp = getStarWorldPos(selectedIndex, _vStar);
        if (wp) {
          reticleMesh.visible = true;
          reticleMesh.position.copy(wp);
          reticleMesh.quaternion.copy(camera.quaternion);
          const sc = Math.max(0.28, camera.position.distanceTo(wp) * 0.032) * (1 + smoothedPulse * 0.18);
          reticleMesh.scale.set(sc, sc, sc);
          reticleMesh.children[1].rotation.z = time * 1.4;
        }
      } else {
        reticleMesh.visible = false;
      }
    }

    updateClusterLabels();
  }

  function onResize() {
    if (filePoints?.material?.uniforms?.uPixelRatio) {
      filePoints.material.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 2);
    }
  }

  function setEdgesVisible(v) {
    edgesVisible = Boolean(v);
    if (edgeLines) {
      edgeLines.visible = edgesVisible;
      edgeLines.material.opacity = edgesVisible ? (edgeLines.material.userData.__origOpacity ?? 0.16) : 0;
    }
    syncToolbarAndPills();
  }
  function bindKeyboard() {
    window.addEventListener('blur', () => galKeys.clear());
    window.addEventListener('keyup', (e) => galKeys.delete(e.code));
    window.addEventListener('keydown', (e) => {
      if (window.__artemis_consume_keys) return;
      const mode = getMode();
      const tag = (e.target && e.target.tagName) || '';
      const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || Boolean(e.target && e.target.isContentEditable);

      if (e.code === 'Escape') {
        if (mode === 'transition') { e.preventDefault(); abort(); return; }
        if (mode === 'galaxy') {
          if (inInput) { e.target.blur(); return; }
          const ins = $('galaxy-inspector');
          if (ins && ins.classList.contains('open')) { e.preventDefault(); closeInspector(); return; }
          const sb = $('galaxy-sidebar');
          if (sb && sb.classList.contains('open')) {
            e.preventDefault();
            sb.classList.remove('open');
            $('galaxy-sidebar-toggle')?.classList.remove('shifted');
            return;
          }
          e.preventDefault();
          exit();
        }
        return;
      }

      if (e.code === 'KeyF' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !inInput) {
        const loadingEl = $('loading');
        if (loadingEl && !loadingEl.classList.contains('done')) return;
        if (mode === 'fps') {
          if (isAnyModalOpen()) return;
          e.preventDefault();
          enter();
        } else if (mode === 'galaxy') {
          e.preventDefault();
          exit();
        } else if (mode === 'transition') {
          e.preventDefault();
          abort();
        }
        return;
      }

      if (mode !== 'galaxy' || inInput || isAnyModalOpen() || e.ctrlKey || e.metaKey || e.altKey) return;

      if (['KeyW','KeyA','KeyS','KeyD','KeyQ','KeyE','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','ShiftLeft','ShiftRight'].includes(e.code)) {
        galKeys.add(e.code);
        if (e.code.startsWith('Arrow')) e.preventDefault();
        return;
      }
      if (e.repeat) return;
      if (e.key >= '1' && e.key <= '5') { e.preventDefault(); setLayout(LAYOUT_ORDER[parseInt(e.key, 10) - 1]); return; }
      if (e.code === 'KeyL') { e.preventDefault(); labelsVisible = !labelsVisible; syncToolbarAndPills(); updateClusterLabels(); return; }
      if (e.code === 'KeyC') { e.preventDefault(); setEdgesVisible(!edgesVisible); return; }
      if (e.code === 'KeyO') { e.preventDefault(); autoOrbit = !autoOrbit; syncToolbarAndPills(); return; }
      if (e.code === 'KeyT') { e.preventDefault(); toggleTour(); return; }
      if (e.code === 'KeyR') { e.preventDefault(); stopTour(); setCameraPreset('overview'); return; }
      if (e.key === '/') {
        e.preventDefault();
        galKeys.clear();
        $('galaxy-sidebar')?.classList.add('open');
        $('galaxy-sidebar-toggle')?.classList.add('shifted');
        $('galaxy-search')?.focus();
      }
    });
  }

  // ── Init & public API ───────────────────────────────────
  function init() {
    if (scaffolded) return;
    scaffolded = true;
    const scene = getScene();
    const controls = getControls();
    roomGroup = new THREE.Group();
    roomGroup.name = 'roomGroup';
    galaxyGroup = new THREE.Group();
    galaxyGroup.name = 'galaxyGroup';
    galaxyGroup.visible = false;

    for (const c of [...scene.children]) {
      if (c.isCamera) continue;
      if (controls && c === controls.object) continue;
      scene.remove(c);
      roomGroup.add(c);
    }
    scene.add(roomGroup);
    scene.add(galaxyGroup);

    createBackdrop();
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('mousemove', onPointerMove);
    window.addEventListener('click', onPointerClick);
    bindDragDrop();
    bindKeyboard();

    if (controls) {
      controls.addEventListener('lock', () => {
        if (getMode() === 'fps') $('galaxy-btn')?.classList.add('visible');
      });
      controls.addEventListener('unlock', () => {
        if (getMode() === 'fps' && !isAnyModalOpen()) $('galaxy-btn')?.classList.remove('visible');
      });
    }
    syncToolbarAndPills();
  }

  // Build global HTML bindings expected by dashboard_3d.html attributes
  function bindWindowHandlers() {
    window.enterGalaxyMode = enter;
    window.exitGalaxyMode = exit;
    window.abortGalaxyMode = abort;
    window.toggleGalaxySidebar = () => {
      $('galaxy-sidebar')?.classList.toggle('open');
      $('galaxy-sidebar-toggle')?.classList.toggle('shifted');
    };
    window.setGalaxyLayout = setLayout;
    window.setGalaxyColorMode = setColorMode;
    window.setGalaxyCameraPreset = (p) => { stopTour(); setCameraPreset(p); };
    window.toggleGalaxyLabels = () => { labelsVisible = !labelsVisible; syncToolbarAndPills(); updateClusterLabels(); };
    window.toggleGalaxyEdges = () => setEdgesVisible(!edgesVisible);
    window.toggleGalaxyAutoOrbit = () => { autoOrbit = !autoOrbit; syncToolbarAndPills(); };
    window.toggleGalaxyTour = toggleTour;
    window.toggleGalaxyDupes = () => { dupesMode = !dupesMode; renderDupesList(); updateVisibility(); };
    window.toggleGalaxyTimePlay = toggleTimePlay;
    window.setAllGalaxySources = setAllSources;
    window.onGalaxyDensityChange = (v) => {
      densityPct = parseInt(v, 10) || 100;
      const el = $('gs-density-val'); if (el) el.textContent = `${densityPct}%`;
      updateVisibility();
    };
    window.onGalaxySizeChange = (v) => {
      pointSize = parseFloat(v) || 3;
      const el = $('gs-size-val'); if (el) el.textContent = String(pointSize);
      updateVisibility();
    };
    window.onGalaxySpinChange = (v) => {
      spinSpeed = parseFloat(v) || 0;
      const el = $('gs-spin-val'); if (el) el.textContent = `${spinSpeed.toFixed(1)}×`;
    };
    window.onGalaxyMinSizeChange = (v) => {
      minSizeIdx = Math.max(0, Math.min(MIN_SIZE_STOPS.length - 1, parseInt(v, 10) || 0));
      const el = $('gs-minsize-val'); if (el) el.textContent = MIN_SIZE_STOPS[minSizeIdx].label;
      updateVisibility();
    };
    window.onGalaxyTimeChange = (v) => {
      stopTimePlay();
      timeCutoffFrac = Math.max(0, Math.min(1, (parseInt(v, 10) || 0) / 1000));
      updateTimeSliceUI();
      updateVisibility();
    };
    window.onGalaxySearch = runSearch;
    window.stepGalaxySearch = stepSearch;
    window.clearGalaxySearch = () => {
      const inp = $('galaxy-search'); if (inp) inp.value = '';
      runSearch('');
    };
    window.onGalaxyFolderSelected = (e, merge = false) => {
      const inp = e && e.target;
      const list = inp && inp.files ? Array.from(inp.files) : [];
      if (inp) inp.value = '';
      if (list.length > 0) ingestFileList(list, { merge });
    };
    window.onGalaxyJsonSelected = (e) => {
      const inp = e && e.target;
      const file = inp && inp.files && inp.files[0];
      if (inp) inp.value = '';
      if (file) ingestJsonFile(file, { merge: false });
    };
    window.exportGalaxyJson = exportGalaxyJson;
    window.resetGalaxyBuiltin = async () => {
      try {
        await loadBuiltinData(undefined, { force: true });
        showToast('Reloaded built-in Neural-Sim galaxy.', 'success');
      } catch (err) {
        showToast(`Reset failed: ${err.message}`, 'error');
      }
    };
    window.closeGalaxyInspector = closeInspector;
    window.copyGalaxySelectedPath = copySelectedPath;
    window.focusGalaxySelected = () => { if (selectedIndex >= 0) flyToStar(selectedIndex, 5.5); };
    window.filterGalaxySelectedFolder = filterSelectedFolder;
    window.stepGalaxySelected = stepSelected;
  }

  bindWindowHandlers();

  return { init, enter, exit, abort, update, onResize };
}

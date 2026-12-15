// Interactive Three.js WebGL Dual-Brain Observatory Engine
// Left: Biological 1,090-neuron spiking cortex (7 anatomical lobes, sulcal folds, thalamus, cerebellum)
// Right: Artificial Transformer mind (smooth GLSL morph between Anatomical Twin <-> 3D Transformer Lattice)
// Center: Bidirectional glowing Corpus Callosum fiber tracts
// Includes live MRI cross-section slice, TMS shockwave, virtual lesion darkening, click-to-stimulate raycast,
// and an automatic Canvas2D fallback if WebGL is unavailable.

import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

const LOBE_LIST = ["frontal", "parietal", "temporal", "occipital", "limbic", "thalamus", "cerebellum"];
const LOBE_COLORS = [
  new THREE.Color(0.99, 0.56, 0.29), // frontal - warm amber-coral
  new THREE.Color(0.28, 0.84, 0.62), // parietal - emerald-mint
  new THREE.Color(0.30, 0.66, 0.98), // temporal - sky cobalt
  new THREE.Color(0.76, 0.45, 0.96), // occipital - violet
  new THREE.Color(0.98, 0.80, 0.34), // limbic - gold
  new THREE.Color(0.98, 0.45, 0.72), // thalamus - rose
  new THREE.Color(0.56, 0.86, 0.94), // cerebellum - pale teal
];

const LOBE_CENTERS = {
  frontal:    new THREE.Vector3(0.0, 0.22, 0.54),
  parietal:   new THREE.Vector3(0.0, 0.42, -0.22),
  temporal:   new THREE.Vector3(0.0, -0.10, -0.02),
  occipital:  new THREE.Vector3(0.0, 0.04, -0.68),
  limbic:     new THREE.Vector3(0.0, 0.12, 0.0),
  thalamus:   new THREE.Vector3(0.0, -0.02, -0.02),
  cerebellum: new THREE.Vector3(0.0, -0.38, -0.52),
};

const AI_LAYER_COLORS = [
  new THREE.Color(0.12, 0.68, 1.00),
  new THREE.Color(0.22, 0.90, 0.88),
  new THREE.Color(0.48, 0.44, 1.00),
  new THREE.Color(0.75, 0.34, 0.98),
  new THREE.Color(0.96, 0.48, 0.68),
  new THREE.Color(1.00, 0.70, 0.32),
];

function makeRng(seed) {
  let s = (seed >>> 0) || 0x1234abcd;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return ((s >>> 0) / 4294967296);
  };
}

function generateBrainCloud(count, seed) {
  const rand = makeRng(seed);
  const pos = new Float32Array(count * 3);
  const lattice = new Float32Array(count * 3);
  const region = new Float32Array(count); // 0..6 lobe id (bio) or 0..5 layer id (ai)
  const phase = new Float32Array(count);
  const size = new Float32Array(count);

  const nLayers = 6;
  const nHeads = 4;

  for (let i = 0; i < count; i++) {
    const rPick = rand();
    let x, y, z, lobe;

    if (rPick < 0.11) {
      // Cerebellum (bilateral foliated lobes posterior-inferior)
      const side = rand() < 0.5 ? -1 : 1;
      const u = rand() * Math.PI * 2;
      const v = rand() * 2 - 1;
      const rr = Math.pow(rand(), 0.38);
      const sr = Math.sqrt(Math.max(0, 1 - v * v));
      x = side * (0.20 + sr * Math.cos(u) * 0.24 * rr);
      y = -0.36 + v * 0.16 * rr;
      z = -0.50 + sr * Math.sin(u) * 0.22 * rr;
      const folia = 1.0 + 0.035 * Math.sin(y * 55.0);
      x *= folia; z *= folia;
      lobe = 6;
    } else if (rPick < 0.15) {
      // Thalamus (deep medial egg pair)
      const side = rand() < 0.5 ? -1 : 1;
      const u = rand() * Math.PI * 2;
      const v = rand() * 2 - 1;
      const rr = Math.pow(rand(), 0.45);
      const sr = Math.sqrt(Math.max(0, 1 - v * v));
      x = side * (0.11 + sr * Math.cos(u) * 0.09 * rr);
      y = -0.02 + v * 0.11 * rr;
      z = -0.04 + sr * Math.sin(u) * 0.18 * rr;
      lobe = 5;
    } else {
      // Main cerebral hemispheres (cortical ribbon + light interior white matter)
      const side = rand() < 0.5 ? -1 : 1;
      const u = rand() * Math.PI * 2;
      const v = rand() * 2 - 1;
      const shell = rand() < 0.80 ? (0.86 + rand() * 0.16) : Math.pow(rand(), 0.55) * 0.85;
      const sr = Math.sqrt(Math.max(0, 1 - v * v));
      let sx = sr * Math.cos(u);
      let sy = v;
      let sz = sr * Math.sin(u);

      // Push outward into paired hemispheres leaving crisp interhemispheric fissure
      sx = Math.abs(sx) * 0.58 + 0.035;
      // Elongate front-to-back & flatten inferiorly
      sz *= 0.88;
      sy *= sy < 0 ? 0.42 : 0.62;
      // Temporal lobe ventral bulge
      if (sz > -0.35 && sz < 0.30 && sy < 0.1) {
        sx += 0.11 * Math.exp(-Math.pow((sz + 0.02) / 0.22, 2));
        sy -= 0.08 * Math.exp(-Math.pow((sz + 0.02) / 0.22, 2));
      }
      // Subtle frontal pole taper
      if (sz > 0.25) sx *= 1.0 - 0.16 * ((sz - 0.25) / 0.65);

      // Multi-octave sulcal/gyral folding
      const f =
        0.045 * Math.sin(sx * 16.0 + sz * 13.0) * Math.cos(sy * 12.0)
        + 0.028 * Math.cos(sz * 24.0 - sy * 18.0 + sx * 9.0)
        + 0.016 * Math.sin(sx * 34.0 + sy * 29.0);
      const rScale = shell * (1.0 + f);
      x = side * sx * rScale;
      y = (sy * rScale) + 0.08;
      z = sz * rScale;

      // Classify anatomical lobe
      if (Math.abs(x) < 0.18 && shell < 0.82 && sz > -0.38 && sz < 0.35) lobe = 4; // limbic
      else if (z > 0.20) lobe = 0; // frontal
      else if (z < -0.44) lobe = 3; // occipital
      else if (y < 0.02 && Math.abs(x) > 0.30) lobe = 2; // temporal
      else lobe = 1; // parietal
    }

    pos[i * 3] = x;
    pos[i * 3 + 1] = y;
    pos[i * 3 + 2] = z;
    region[i] = lobe;
    phase[i] = rand() * Math.PI * 2;
    size[i] = 0.65 + rand() * 0.95;

    // ── Target 3D Transformer Architecture Lattice (for AI brain morph) ──
    const li = i % nLayers;
    const ly = -0.62 + (li / (nLayers - 1)) * 1.24;
    const part = rand();
    let lx, lz, lyo = (rand() - 0.5) * 0.045;
    if (part < 0.48) {
      // Attention-head rings arranged in a 2×2 / circular constellation per layer
      const hi = Math.floor(rand() * nHeads);
      const ha = (hi / nHeads) * Math.PI * 2 + li * 0.28;
      const hx = Math.cos(ha) * 0.34;
      const hz = Math.sin(ha) * 0.34;
      const ta = rand() * Math.PI * 2;
      const tr = 0.12 + rand() * 0.06;
      lx = hx + Math.cos(ta) * tr;
      lz = hz + Math.sin(ta) * tr;
    } else if (part < 0.78) {
      // SwiGLU MLP rectangular slab
      lx = (rand() - 0.5) * 0.92;
      lz = (rand() - 0.5) * 0.22 + (li % 2 === 0 ? 0.56 : -0.56);
    } else {
      // Central residual stream highway pillars connecting layers
      const pa = Math.floor(rand() * 8) * (Math.PI / 4);
      const pr = 0.09 + rand() * 0.04;
      lx = Math.cos(pa) * pr;
      lz = Math.sin(pa) * pr;
      lyo = (rand() - 0.5) * 0.24;
    }
    lattice[i * 3] = lx;
    lattice[i * 3 + 1] = ly + lyo;
    lattice[i * 3 + 2] = lz;
  }

  return { pos, lattice, region, phase, size };
}

const VERT_SHADER = /* glsl */ `
  attribute vec3 aLattice;
  attribute float aRegion;
  attribute float aPhase;
  attribute float aSize;
  attribute vec3 aColor;
  attribute vec3 aAiColor;

  uniform float uTime;
  uniform float uMorph;
  uniform float uIsAI;
  uniform float uPixelRatio;
  uniform float uRegionAct[7];
  uniform float uLesion[7];
  uniform int uSliceAxis;
  uniform float uSlicePos;
  uniform vec3 uStimPos;
  uniform float uStimAge;
  uniform float uStimSign;
  uniform float uRippleAge;
  uniform float uSleep;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec3 p = mix(position, aLattice, uMorph);

    // Subtle organic breathing & oscillatory pulse
    int ri = int(clamp(aRegion, 0.0, 6.0));
    float act = uRegionAct[0];
    float les = uLesion[0];
    if (ri == 1) { act = uRegionAct[1]; les = uLesion[1]; }
    else if (ri == 2) { act = uRegionAct[2]; les = uLesion[2]; }
    else if (ri == 3) { act = uRegionAct[3]; les = uLesion[3]; }
    else if (ri == 4) { act = uRegionAct[4]; les = uLesion[4]; }
    else if (ri == 5) { act = uRegionAct[5]; les = uLesion[5]; }
    else if (ri == 6) { act = uRegionAct[6]; les = uLesion[6]; }

    float wave = sin(uTime * (2.4 + act * 5.0) + aPhase + p.z * 5.0);
    p += normalize(p + vec3(0.0001)) * (wave * 0.009 * (0.4 + act) * (1.0 - les * 0.85));

    // MRI Cross-section clipping
    float coord = uSliceAxis == 1 ? p.x : (uSliceAxis == 2 ? p.y : p.z);
    if (uSliceAxis != 0 && coord > uSlicePos) {
      gl_Position = vec4(2.0, 2.0, 2.0, 0.0);
      gl_PointSize = 0.0;
      vAlpha = 0.0;
      return;
    }

    vec3 baseCol = mix(aColor, aAiColor, clamp(uMorph * 0.35 + uIsAI, 0.0, 1.0));
    float spark = pow(max(0.0, sin(uTime * (3.2 + act * 8.0) + aPhase * 3.1)), 14.0) * (0.25 + act * 1.4) * (1.0 - les);
    vec3 col = baseCol * (0.58 + act * 0.85) + vec3(1.0, 0.96, 0.88) * spark * 0.65;

    // Sleep slow-wave travelling anterior -> posterior
    if (uSleep > 0.01) {
      float sw = 0.5 + 0.5 * sin(uTime * 2.2 - p.z * 4.5);
      col = mix(col, vec3(0.32, 0.42, 0.98), uSleep * 0.45 * sw);
    }

    // TMS stimulation expanding shockwave
    if (uStimAge >= 0.0 && uStimAge < 1.8) {
      float d = length(p - uStimPos);
      float front = uStimAge * 1.35;
      float ring = exp(-pow((d - front) * 9.5, 2.0)) * (1.0 - uStimAge / 1.8);
      vec3 sCol = uStimSign >= 0.0 ? vec3(1.0, 0.92, 0.48) : vec3(0.38, 0.58, 1.0);
      col = mix(col, sCol, clamp(ring * 1.15, 0.0, 1.0));
      spark += ring * 1.3;
    }

    // Self-modification ripple (AI brain)
    if (uRippleAge >= 0.0 && uRippleAge < 2.2) {
      float rFront = -0.9 + uRippleAge * 1.1;
      float band = exp(-pow((p.y - rFront) * 6.5, 2.0)) * (1.0 - uRippleAge / 2.2);
      col = mix(col, vec3(0.84, 0.56, 1.0), clamp(band * 1.1, 0.0, 1.0));
      spark += band * 1.0;
    }

    // Slice edge highlight
    if (uSliceAxis != 0 && abs(coord - uSlicePos) < 0.035) {
      col = mix(col, vec3(1.0), 0.72);
    }

    // Virtual lesion desaturation & dimming
    if (les > 0.5) {
      float gray = dot(col, vec3(0.299, 0.587, 0.114));
      col = vec3(gray * 0.25, gray * 0.20, gray * 0.24);
    }

    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    float ptSize = aSize * (2.5 + act * 2.1 + spark * 3.0) * (1.0 - les * 0.45);
    gl_PointSize = clamp(ptSize * uPixelRatio * (3.1 / max(0.8, -mv.z)), 1.0, 18.0);
    vColor = col;
    vAlpha = clamp((0.62 + act * 0.34 + spark * 0.3) * (1.0 - les * 0.55), 0.08, 1.0);
  }
`;

const FRAG_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    vec2 c = gl_PointCoord - vec2(0.5);
    float r = length(c);
    if (r > 0.5) discard;
    float core = smoothstep(0.5, 0.04, r);
    gl_FragColor = vec4(vColor, core * vAlpha);
  }
`;

export class DualBrainStage {
  constructor(mountEl, opts = {}) {
    this.mount = mountEl;
    this.onStimulateLobe = opts.onStimulateLobe || null;
    this.pointCount = this._clampPoints(opts.pointCount || 8192);
    this.morphTarget = 0.0;
    this.morphCurrent = 0.0;
    this.sliceAxis = 0;
    this.slicePos = 1.0;
    this.autoRotate = true;
    this.useWebGL = true;
    this._raf = null;
    this._clockStart = performance.now();
    this._bioAct = [0.35, 0.35, 0.35, 0.35, 0.35, 0.4, 0.3];
    this._aiAct = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3];
    this._bioActOut = [...this._bioAct];
    this._aiActOut = [...this._aiAct];
    this._audio = null;
    this._lastAudio = null;
    this._audioMix = 0.0;
    this._lesions = [0, 0, 0, 0, 0, 0, 0];
    this._sleep = 0;
    this._a2bFlux = 0.25;
    this._b2aFlux = 0.25;
    this._coherence = 0.5;
    this._camGoal = null;
    this._targetGoal = null;
    this._stimTime = -10;
    this._stimPos = new THREE.Vector3(0, 0.2, 0.5);
    this._stimSign = 1;
    this._rippleTime = -10;
    this._sep = 1.48;
    this._disposed = false;

    try {
      this._initWebGL();
    } catch (err) {
      console.warn("[brain3d] WebGL unavailable, using Canvas2D fallback:", err);
      this.useWebGL = false;
      this._initFallback2D();
    }
    this._loop();
  }

  _clampPoints(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return 8192;
    return Math.max(2048, Math.min(32768, Math.round(v / 1024) * 1024));
  }

  _initWebGL() {
    const w = Math.max(200, this.mount.clientWidth);
    const h = Math.max(200, this.mount.clientHeight);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 60);
    this.camera.position.set(0.0, 0.95, 4.95);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.setClearColor(0x000000, 0);
    this.mount.innerHTML = "";
    this.mount.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 1.6;
    this.controls.maxDistance = 11.0;
    this.controls.autoRotate = this.autoRotate;
    this.controls.autoRotateSpeed = 0.55;

    // Subtle floor reference grid
    const grid = new THREE.GridHelper(10, 20, 0x1e3358, 0x0e1a30);
    grid.position.y = -1.08;
    grid.material.opacity = 0.35;
    grid.material.transparent = true;
    this.scene.add(grid);

    this.root = new THREE.Group();
    this.scene.add(this.root);

    this._buildBrains();
    this._buildCallosum();
    this._buildDust();
    this._bindEvents();
  }

  _buildBrains() {
    if (this.bioPoints) {
      this.root.remove(this.bioPoints, this.aiPoints, this.bioArcs, this.aiArcs);
      this.bioPoints.geometry.dispose();
      this.aiPoints.geometry.dispose();
      this.bioArcs.geometry.dispose();
      this.aiArcs.geometry.dispose();
    }

    const bioData = generateBrainCloud(this.pointCount, 1090);
    const aiData = generateBrainCloud(this.pointCount, 4800);

    const makeCloud = (data, isAI, seed) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(data.pos, 3));
      geo.setAttribute("aLattice", new THREE.BufferAttribute(data.lattice, 3));
      geo.setAttribute("aRegion", new THREE.BufferAttribute(
        isAI ? Float32Array.from({ length: this.pointCount }, (_, i) => i % 6) : data.region, 1
      ));
      geo.setAttribute("aPhase", new THREE.BufferAttribute(data.phase, 1));
      geo.setAttribute("aSize", new THREE.BufferAttribute(data.size, 1));

      const cols = new Float32Array(this.pointCount * 3);
      const aiCols = new Float32Array(this.pointCount * 3);
      for (let i = 0; i < this.pointCount; i++) {
        const c = isAI ? AI_LAYER_COLORS[i % AI_LAYER_COLORS.length] : LOBE_COLORS[data.region[i] % 7];
        cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
        const ac = AI_LAYER_COLORS[i % AI_LAYER_COLORS.length];
        aiCols[i * 3] = ac.r; aiCols[i * 3 + 1] = ac.g; aiCols[i * 3 + 2] = ac.b;
      }
      geo.setAttribute("aColor", new THREE.BufferAttribute(cols, 3));
      geo.setAttribute("aAiColor", new THREE.BufferAttribute(aiCols, 3));

      const mat = new THREE.ShaderMaterial({
        vertexShader: VERT_SHADER,
        fragmentShader: FRAG_SHADER,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uMorph: { value: 0 },
          uIsAI: { value: isAI ? 1.0 : 0.0 },
          uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
          uRegionAct: { value: [0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35] },
          uLesion: { value: [0, 0, 0, 0, 0, 0, 0] },
          uSliceAxis: { value: 0 },
          uSlicePos: { value: 1.0 },
          uStimPos: { value: new THREE.Vector3() },
          uStimAge: { value: -10.0 },
          uStimSign: { value: 1.0 },
          uRippleAge: { value: -10.0 },
          uSleep: { value: 0.0 },
        },
      });
      const pts = new THREE.Points(geo, mat);
      pts.position.x = isAI ? this._sep : -this._sep;

      // Intra-brain sparse glowing synaptic filaments
      const rand = makeRng(seed + 77);
      const nArcs = 260;
      const arcPos = new Float32Array(nArcs * 2 * 3);
      for (let a = 0; a < nArcs; a++) {
        const i1 = Math.floor(rand() * this.pointCount);
        let i2 = Math.floor(rand() * this.pointCount);
        const dx = data.pos[i1 * 3] - data.pos[i2 * 3];
        const dy = data.pos[i1 * 3 + 1] - data.pos[i2 * 3 + 1];
        const dz = data.pos[i1 * 3 + 2] - data.pos[i2 * 3 + 2];
        if (dx * dx + dy * dy + dz * dz > 0.38) {
          i2 = (i1 + 1 + Math.floor(rand() * 40)) % this.pointCount;
        }
        arcPos.set([data.pos[i1 * 3], data.pos[i1 * 3 + 1], data.pos[i1 * 3 + 2]], a * 6);
        arcPos.set([data.pos[i2 * 3], data.pos[i2 * 3 + 1], data.pos[i2 * 3 + 2]], a * 6 + 3);
      }
      const arcGeo = new THREE.BufferGeometry();
      arcGeo.setAttribute("position", new THREE.BufferAttribute(arcPos, 3));
      const arcMat = new THREE.LineBasicMaterial({
        color: isAI ? 0x38d9f5 : 0xff8b4a,
        transparent: true,
        opacity: 0.09,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const arcs = new THREE.LineSegments(arcGeo, arcMat);
      arcs.position.x = pts.position.x;
      return { pts, arcs };
    };

    const bio = makeCloud(bioData, false, 1090);
    const ai = makeCloud(aiData, true, 4800);
    this.bioPoints = bio.pts;
    this.bioArcs = bio.arcs;
    this.aiPoints = ai.pts;
    this.aiArcs = ai.arcs;
    this.root.add(this.bioPoints, this.aiPoints, this.bioArcs, this.aiArcs);

    // Invisible click hit-sphere for Bio brain TMS raycasting
    if (!this.bioHitSphere) {
      const sg = new THREE.SphereGeometry(0.9, 16, 16);
      const sm = new THREE.MeshBasicMaterial({ visible: false });
      this.bioHitSphere = new THREE.Mesh(sg, sm);
      this.bioHitSphere.position.x = -this._sep;
      this.root.add(this.bioHitSphere);
    }
  }

  _buildCallosum() {
    // 56 curved CubicBezier fibers linking Bio (-sep) <-> AI (+sep)
    const rand = makeRng(9001);
    const nFibers = 56;
    const segs = 20;
    const linePos = [];
    const lineCol = [];
    this._fibers = [];

    for (let i = 0; i < nFibers; i++) {
      const dir = i % 2 === 0 ? 1 : -1; // 1 = Bio->AI, -1 = AI->Bio
      const y0 = -0.32 + rand() * 0.72;
      const z0 = -0.52 + rand() * 1.04;
      const y1 = -0.32 + rand() * 0.72;
      const z1 = -0.52 + rand() * 1.04;
      const arch = 0.22 + rand() * 0.42;
      const p0 = new THREE.Vector3(-this._sep + 0.42, y0, z0);
      const p1 = new THREE.Vector3(-this._sep * 0.35, y0 + arch, z0 * 0.65);
      const p2 = new THREE.Vector3(this._sep * 0.35, y1 + arch, z1 * 0.65);
      const p3 = new THREE.Vector3(this._sep - 0.42, y1, z1);
      const curve = new THREE.CubicBezierCurve3(p0, p1, p2, p3);
      const pts = curve.getPoints(segs);
      this._fibers.push({ curve, dir, speed: 0.28 + rand() * 0.55, offset: rand() });
      const cA = new THREE.Color(0xff8b4a);
      const cB = new THREE.Color(0x38d9f5);
      for (let s = 0; s < segs; s++) {
        linePos.push(pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z);
        const c = cA.clone().lerp(cB, s / segs);
        lineCol.push(c.r, c.g, c.b, c.r, c.g, c.b);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(linePos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(lineCol, 3));
    this.callosumMat = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.16,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.root.add(new THREE.LineSegments(geo, this.callosumMat));

    // Travelling pulse beads along the fibers
    const pGeo = new THREE.BufferGeometry();
    this._pulsePos = new Float32Array(nFibers * 3);
    const pCol = new Float32Array(nFibers * 3);
    for (let i = 0; i < nFibers; i++) {
      const c = this._fibers[i].dir === 1 ? new THREE.Color(1.0, 0.68, 0.36) : new THREE.Color(0.32, 0.90, 1.0);
      pCol.set([c.r, c.g, c.b], i * 3);
    }
    pGeo.setAttribute("position", new THREE.BufferAttribute(this._pulsePos, 3));
    pGeo.setAttribute("color", new THREE.BufferAttribute(pCol, 3));
    this.pulseMat = new THREE.PointsMaterial({
      size: 0.068, vertexColors: true, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this._pulsePoints = new THREE.Points(pGeo, this.pulseMat);
    this.root.add(this._pulsePoints);
  }

  _buildDust() {
    const rand = makeRng(4242);
    const n = 900;
    const p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      p[i * 3] = (rand() - 0.5) * 9.5;
      p[i * 3 + 1] = (rand() - 0.5) * 4.8;
      p[i * 3 + 2] = (rand() - 0.5) * 7.5;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x7aa2d8, size: 0.022, transparent: true, opacity: 0.28, depthWrite: false,
    });
    this.dust = new THREE.Points(geo, mat);
    this.scene.add(this.dust);
  }

  _bindEvents() {
    this._onResize = () => {
      if (!this.renderer || !this.mount) return;
      const w = Math.max(120, this.mount.clientWidth);
      const h = Math.max(120, this.mount.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    };
    this._ro = new ResizeObserver(this._onResize);
    this._ro.observe(this.mount);

    const ray = new THREE.Raycaster();
    const ptr = new THREE.Vector2();
    let downPos = null;
    this.renderer.domElement.addEventListener("pointerdown", (e) => {
      downPos = { x: e.clientX, y: e.clientY };
      this._camGoal = null;
    });
    this.renderer.domElement.addEventListener("pointerup", (e) => {
      if (!downPos || Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      ptr.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      ptr.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      ray.setFromCamera(ptr, this.camera);
      const hits = ray.intersectObject(this.bioHitSphere);
      if (hits.length) {
        const local = hits[0].point.clone().sub(this.bioHitSphere.position);
        const lobe = this._nearestLobe(local);
        this.triggerStimulus(lobe, 1);
        if (this.onStimulateLobe) this.onStimulateLobe(lobe);
      }
    });
  }

  _nearestLobe(localPt) {
    let best = "frontal", bestD = Infinity;
    for (const lobe of LOBE_LIST) {
      const d = localPt.distanceTo(LOBE_CENTERS[lobe]);
      if (d < bestD) { bestD = d; best = lobe; }
    }
    return best;
  }

  // ── Public control API ──────────────────────────────────────────
  setMorph(val) { this.morphTarget = Math.max(0, Math.min(1, Number(val) || 0)); }
  setSlice(axis, pos) {
    const map = { none: 0, x: 1, y: 2, z: 3 };
    this.sliceAxis = map[axis] ?? 0;
    this.slicePos = Number(pos);
  }
  setAutoRotate(on) {
    this.autoRotate = Boolean(on);
    if (this.controls) this.controls.autoRotate = this.autoRotate;
  }
  setPointCount(n) {
    const c = this._clampPoints(n);
    if (c === this.pointCount) return;
    this.pointCount = c;
    if (this.useWebGL) this._buildBrains();
  }
  setCamera(preset) {
    const map = {
      dual: { pos: [0, 0.95, 4.95], tgt: [0, 0.0, 0] },
      bio:  { pos: [-this._sep - 0.1, 0.35, 2.35], tgt: [-this._sep, 0.02, 0] },
      ai:   { pos: [this._sep + 0.1, 0.35, 2.35], tgt: [this._sep, 0.02, 0] },
      top:  { pos: [0, 4.8, 0.25], tgt: [0, 0, 0] },
      side: { pos: [-5.2, 0.35, 0.1], tgt: [0, 0, 0] },
    };
    const cfg = map[preset] || map.dual;
    if (this.useWebGL) {
      this._camGoal = new THREE.Vector3(...cfg.pos);
      this._targetGoal = new THREE.Vector3(...cfg.tgt);
    }
  }
  triggerStimulus(lobe = "frontal", sign = 1) {
    this._stimTime = (performance.now() - this._clockStart) / 1000;
    this._stimPos.copy(LOBE_CENTERS[lobe] || LOBE_CENTERS.frontal);
    this._stimSign = sign >= 0 ? 1 : -1;
  }
  triggerSelfModifyRipple() {
    this._rippleTime = (performance.now() - this._clockStart) / 1000;
  }
  setAudioFeatures(sample) {
    if (sample && Number.isFinite(sample.energy)) {
      this._audio = sample;
      this._lastAudio = sample;
    } else {
      this._audio = null;
    }
  }
  updateMetrics(ai, bio, bridge) {
    if (bio) {
      const lr = bio.lobe_rates || {};
      this._bioAct = LOBE_LIST.map((l) => Math.max(0.12, Math.min(1.0, (Number(lr[l]) || 4) / 30)));
      const lesSet = new Set(bio.lesioned_lobes || []);
      this._lesions = LOBE_LIST.map((l) => (lesSet.has(l) ? 1.0 : 0.0));
      this._sleep = bio.brain_state === "consolidating" ? 1.0 : 0.0;
    }
    if (ai) {
      const acts = ai.layer_activation_norms || ai.gradient_norms || [];
      const mx = Math.max(...acts.map((v) => Math.abs(Number(v) || 0)), 0.1);
      for (let i = 0; i < 7; i++) {
        const v = acts.length ? Math.abs(Number(acts[i % acts.length]) || 0) / mx : 0.35;
        this._aiAct[i] = 0.22 + v * 0.78;
      }
    }
    if (bridge) {
      this._a2bFlux = bridge.ai_to_bio_active ? Math.max(0.15, bridge.ai_to_bio_flux || 0.2) : 0.0;
      this._b2aFlux = bridge.bio_to_ai_active ? Math.max(0.15, bridge.bio_to_ai_flux || 0.2) : 0.0;
      this._coherence = bridge.coherence || 0.4;
    }
  }

  _initFallback2D() {
    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    this.mount.innerHTML = "";
    this.mount.appendChild(canvas);
    this._fbCanvas = canvas;
    this._fbBio = generateBrainCloud(1200, 1090).pos;
    this._fbAi = generateBrainCloud(1200, 4800).pos;
  }

  _drawFallback2D(t) {
    const c = this._fbCanvas;
    if (!c) return;
    const w = c.clientWidth || 640, h = c.clientHeight || 360;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    const ang = t * 0.35;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const s = Math.min(w, h) * 0.32;
    const drawCloud = (arr, cx, col) => {
      ctx.fillStyle = col;
      for (let i = 0; i < arr.length; i += 3) {
        const x = arr[i], y = arr[i + 1], z = arr[i + 2];
        const rx = x * ca - z * sa;
        const rz = x * sa + z * ca;
        const f = 1.6 / (2.6 - rz);
        ctx.fillRect(cx + rx * s * f, h * 0.52 - y * s * f, 2, 2);
      }
    };
    drawCloud(this._fbBio, w * 0.31, "rgba(255, 139, 74, 0.72)");
    drawCloud(this._fbAi, w * 0.69, "rgba(56, 217, 245, 0.72)");
  }

  _loop() {
    if (this._disposed) return;
    this._raf = requestAnimationFrame(() => this._loop());
    const t = (performance.now() - this._clockStart) / 1000;
    if (!this.useWebGL) {
      this._drawFallback2D(t);
      return;
    }

    this.morphCurrent += (this.morphTarget - this.morphCurrent) * 0.08;

    const targetMix = this._audio ? 1.0 : 0.0;
    this._audioMix += (targetMix - this._audioMix) * (this._audio ? 0.22 : 0.07);
    const activeAudio = this._audio || this._lastAudio;
    if (this._audioMix > 0.004 && activeAudio) {
      const s = activeAudio;
      const m = this._audioMix;
      const clamp01 = (v) => Math.max(0.08, Math.min(1.0, v));
      // Same 7-lobe feature drive mapping as Audio Dream Lab
      const drives = [
        clamp01(0.08 + s.flux * 0.46 + s.high * 0.34 + s.activation * 0.22), // frontal
        clamp01(0.08 + s.mid * 0.46 + s.energy * 0.28 + s.activation * 0.22), // parietal
        clamp01(0.08 + s.low * 0.50 + s.activation * 0.36),                   // temporal
        clamp01(0.08 + s.high * 0.54 + s.flux * 0.28),                        // occipital
        clamp01(0.08 + s.activation * 0.76 + s.low * 0.16),                   // limbic
        clamp01(0.08 + s.energy * 0.56 + s.low * 0.16),                       // thalamus
        clamp01(0.08 + s.low * 0.52 + s.activation * 0.20),                   // cerebellum
      ];
      for (let i = 0; i < 7; i++) {
        this._bioActOut[i] = this._bioAct[i] * (1 - m * 0.65) + drives[i] * (m * 0.65) + m * drives[i] * 0.28;
        this._bioActOut[i] = Math.min(1.0, this._bioActOut[i]);
        const aiDrive = drives[(i + 2) % 7];
        this._aiActOut[i] = Math.min(1.0, this._aiAct[i] * (1 - m * 0.5) + aiDrive * (m * 0.65));
      }
    } else {
      for (let i = 0; i < 7; i++) {
        this._bioActOut[i] = this._bioAct[i];
        this._aiActOut[i] = this._aiAct[i];
      }
    }

    const bu = this.bioPoints.material.uniforms;
    bu.uTime.value = t;
    bu.uRegionAct.value = this._bioActOut;
    bu.uLesion.value = this._lesions;
    bu.uSliceAxis.value = this.sliceAxis;
    bu.uSlicePos.value = this.slicePos;
    bu.uStimPos.value.copy(this._stimPos);
    bu.uStimAge.value = t - this._stimTime;
    bu.uStimSign.value = this._stimSign;
    bu.uSleep.value = this._sleep;

    const au = this.aiPoints.material.uniforms;
    au.uTime.value = t;
    au.uMorph.value = this.morphCurrent;
    au.uRegionAct.value = this._aiActOut;
    au.uSliceAxis.value = this.sliceAxis;
    au.uSlicePos.value = this.slicePos;
    au.uRippleAge.value = t - this._rippleTime;

    const audioBoost = activeAudio ? this._audioMix * activeAudio.activation : 0;
    this.bioArcs.material.opacity = 0.06 + (this._bioActOut[0] || 0.3) * 0.14 + audioBoost * 0.08;
    this.aiArcs.material.opacity = (0.06 + (this._aiActOut[0] || 0.3) * 0.16 + audioBoost * 0.08) * (1.0 - this.morphCurrent * 0.8);

    // Update corpus callosum pulse beads
    const hasBridge = this._a2bFlux + this._b2aFlux + audioBoost > 0.02;
    this.callosumMat.opacity = hasBridge ? Math.min(0.6, 0.08 + this._coherence * 0.22 + audioBoost * 0.18) : 0.03;
    this.pulseMat.opacity = hasBridge ? Math.min(1.0, 0.45 + Math.min(0.55, (this._a2bFlux + this._b2aFlux + audioBoost) * 0.6)) : 0.0;
    if (hasBridge) {
      for (let i = 0; i < this._fibers.length; i++) {
        const f = this._fibers[i];
        const flux = f.dir === 1 ? this._b2aFlux : this._a2bFlux;
        let u = (t * f.speed * (0.5 + flux * 1.8) + f.offset) % 1.0;
        if (f.dir === -1) u = 1.0 - u;
        const pt = f.curve.getPoint(u);
        this._pulsePos[i * 3] = pt.x;
        this._pulsePos[i * 3 + 1] = pt.y;
        this._pulsePos[i * 3 + 2] = pt.z;
      }
      this.pulseMat.size = 0.055 + this._coherence * 0.035;
      this._pulsePoints.geometry.attributes.position.needsUpdate = true;
    }

    if (this.dust) this.dust.rotation.y = t * 0.015;

    if (this._camGoal && this._targetGoal) {
      this.camera.position.lerp(this._camGoal, 0.08);
      this.controls.target.lerp(this._targetGoal, 0.08);
      if (this.camera.position.distanceTo(this._camGoal) < 0.02) {
        this._camGoal = null;
        this._targetGoal = null;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

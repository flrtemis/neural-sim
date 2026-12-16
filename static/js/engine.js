// Dedicated hybrid GPU star-field engine for File Galaxy (ARTEMIS / Neural-Sim).
// Standalone ES module — zero external URLs, zero hardcoded UI dependencies.
//
// Backends:
//   - 'webgpu': Native WebGPU instanced camera-facing billboard quads backed by a
//               16-byte-aligned storage buffer (64 bytes/star) with partial DMA
//               uploads via a reusable 1 MB staging buffer, GPU morphing, birth
//               bloom animation, analytical glow + 4-point diffraction spikes,
//               and automatic validation/OOM/device-lost fallback to WebGL2.
//   - 'webgl2': Three.js Points with pre-allocated geometric capacity growth,
//               setDrawRange(), BufferAttribute.addUpdateRange() partial uploads,
//               and matching GLSL shader (safe against ANGLE/D3D11 pow() NaNs).
//
// Both backends render directly on the user's actual local hardware GPU
// (requested via powerPreference: 'high-performance') and share one canonical
// CPU-side Structure-of-Arrays (SoA) buffer set so switching backends or
// falling back at runtime preserves every star cleanly.

export const STAR_STRIDE_FLOATS = 16; // 4 x vec4<f32> = 64 bytes per star in WebGPU
export const STAR_STRIDE_BYTES = STAR_STRIDE_FLOATS * 4;
export const UNIFORM_BUFFER_BYTES = 192; // 2 x mat4x4 (128 B) + 4 x vec4 (64 B)
export const ABSOLUTE_MAX_STARS = 1_500_000;
export const STAGING_STARS = 16_384; // 16,384 * 64 B = 1 MiB reusable staging buffer
export const BIRTH_DURATION_SEC = 0.36;

export const DIRTY_POS = 1 << 0;
export const DIRTY_TGT = 1 << 1;
export const DIRTY_COL = 1 << 2;
export const DIRTY_ALPHA = 1 << 3;
export const DIRTY_SIZE = 1 << 4;
export const DIRTY_PHASE = 1 << 5;
export const DIRTY_FLAG = 1 << 6;
export const DIRTY_BIRTH = 1 << 7;
export const DIRTY_ALL = 0xff;

const CAPACITY_STEPS = [
  4_096,
  16_384,
  32_768,
  65_536,
  131_072,
  262_144,
  393_216,
  524_288,
  786_432,
  1_048_576,
  1_572_864,
];

const MAX_DIRTY_RANGES = 64;

export const STAR_SHADER_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj : mat4x4<f32>,
  viewMat  : mat4x4<f32>,
  params0  : vec4<f32>,
  params1  : vec4<f32>,
  params2  : vec4<f32>,
  params3  : vec4<f32>,
};

struct Star {
  posFlag  : vec4<f32>,
  tgtSize  : vec4<f32>,
  colAlpha : vec4<f32>,
  meta     : vec4<f32>,
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var<storage, read> stars : array<Star>;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv        : vec2<f32>,
  @location(1) color     : vec3<f32>,
  @location(2) alpha     : f32,
  @location(3) flag      : f32,
  @location(4) spike     : f32,
};

fn culledVertex() -> VSOut {
  var out : VSOut;
  out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  out.uv = vec2<f32>(0.0, 0.0);
  out.color = vec3<f32>(0.0, 0.0, 0.0);
  out.alpha = 0.0;
  out.flag = 0.0;
  out.spike = 0.0;
  return out;
}

@vertex
fn vs_main(
  @builtin(vertex_index) vid : u32,
  @builtin(instance_index) iid : u32,
) -> VSOut {
  let opacity = u.params0.y;
  if (opacity <= 0.002) {
    return culledVertex();
  }

  let lodStride = max(1u, u32(u.params2.y));
  let idx = iid * lodStride;
  let activeCount = u32(u.params3.x);
  let bufLen = arrayLength(&stars);
  if (idx >= activeCount || idx >= bufLen) {
    return culledVertex();
  }

  let s = stars[idx];
  let baseAlpha = s.colAlpha.w;
  if (baseAlpha <= 0.005 || s.tgtSize.w <= 0.005) {
    return culledVertex();
  }

  let time = u.params0.x;
  let morph = u.params0.z;
  let pixelRatio = u.params0.w;
  let pulse = u.params1.x;
  let vp = vec2<f32>(max(1.0, u.params1.y), max(1.0, u.params1.z));
  let cosY = u.params1.w;
  let sinY = u.params2.x;
  let birthDur = max(0.05, u.params3.y);

  let flag = s.posFlag.w;
  let phase = s.meta.x;
  let birth = s.meta.y;

  var born = 1.0;
  if (birth > 0.0) {
    let rawBorn = clamp((time - birth) / birthDur, 0.0, 1.0);
    born = rawBorn * rawBorn * (3.0 - 2.0 * rawBorn);
  }
  let birthPop = 1.0 + (1.0 - born) * 2.2;

  let twinkle = 0.86 + 0.14 * sin(time * 1.7 + phase * 6.2831853);
  var flagBoost = 1.0;
  if (flag > 2.5) {
    flagBoost = 1.85;
  } else if (flag > 1.5) {
    flagBoost = 1.35;
  } else if (flag > 0.5) {
    flagBoost = 1.15;
  }
  let pulseScale = 1.0 + pulse * (0.28 + 0.45 * sin(phase * 12.56637 + time * 6.0));

  var localPos = mix(s.posFlag.xyz, s.tgtSize.xyz, morph);
  if (pulse > 0.005) {
    let plen = length(localPos);
    var pdir = vec3<f32>(0.0, 1.0, 0.0);
    if (plen > 0.001) {
      pdir = localPos / plen;
    }
    localPos = localPos + pdir * (pulse * (0.4 + phase * 1.1));
  }

  let worldPos = vec3<f32>(
    localPos.x * cosY + localPos.z * sinY,
    localPos.y,
    -localPos.x * sinY + localPos.z * cosY,
  );

  let viewPos = u.viewMat * vec4<f32>(worldPos, 1.0);
  if (viewPos.z >= -0.05) {
    return culledVertex();
  }

  var clip = u.viewProj * vec4<f32>(worldPos, 1.0);
  clip.z = clip.z * 0.5 + clip.w * 0.5;
  if (clip.w <= 0.0001 || clip.z < 0.0 || clip.z > clip.w) {
    return culledVertex();
  }
  let margin = clip.w * 1.18;
  if (abs(clip.x) > margin || abs(clip.y) > margin) {
    return culledVertex();
  }

  let dist = max(1.0, -viewPos.z);
  let lodBoost = sqrt(f32(lodStride));
  let rawPt = s.tgtSize.w * flagBoost * pulseScale * birthPop * pixelRatio * (220.0 / dist);
  let pt = clamp(rawPt, 1.4 * pixelRatio, 72.0 * pixelRatio);

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-0.5, -0.5),
    vec2<f32>(0.5, -0.5),
    vec2<f32>(-0.5, 0.5),
    vec2<f32>(-0.5, 0.5),
    vec2<f32>(0.5, -0.5),
    vec2<f32>(0.5, 0.5),
  );
  let corner = corners[min(vid, 5u)];
  let ndcOff = vec2<f32>(corner.x * 2.0 * pt / vp.x, corner.y * 2.0 * pt / vp.y);

  var out : VSOut;
  out.pos = vec4<f32>(clip.xy + ndcOff * clip.w, clip.z, clip.w);
  out.uv = corner;
  out.color = s.colAlpha.rgb;
  out.alpha = min(1.0, baseAlpha * twinkle * born * min(1.8, lodBoost));
  out.flag = flag;
  out.spike = clamp((s.tgtSize.w - 5.5) / 8.0, 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let opacity = u.params0.y;
  let time = u.params0.x;
  if (in.alpha <= 0.005 || opacity <= 0.005) {
    discard;
  }
  let r = length(in.uv);
  if (r > 0.5) {
    discard;
  }

  let core = exp(-(r * r) * 52.0);
  let halo = exp(-r * 6.8) * (1.0 - r * 2.0) * 0.72;
  let glow = clamp(core * 0.94 + halo, 0.0, 1.25);

  let spikeAmt = max(in.spike * 0.65, select(0.0, 0.9, in.flag > 0.5));
  var spike = 0.0;
  if (spikeAmt > 0.02) {
    let sx = exp(-abs(in.uv.y) * 34.0) * exp(-abs(in.uv.x) * 6.5);
    let sy = exp(-abs(in.uv.x) * 34.0) * exp(-abs(in.uv.y) * 6.5);
    spike = (sx + sy) * spikeAmt * 0.55;
  }

  var ring = 0.0;
  if (in.flag > 2.5) {
    let targetR = 0.36 + 0.04 * sin(time * 5.0);
    let dr = (r - targetR) * 28.0;
    ring = exp(-(dr * dr)) * 0.9;
  }

  let intensity = clamp(glow + spike + ring, 0.0, 1.5);
  if (intensity < 0.01) {
    discard;
  }
  let white = vec3<f32>(1.0, 0.97, 0.90);
  let col = mix(in.color, white, clamp(glow * glow * 0.65 + ring, 0.0, 0.85));
  let outAlpha = clamp(in.alpha * intensity * opacity, 0.0, 1.0);
  return vec4<f32>(col * intensity, outAlpha);
}
`;

export const STAR_VERTEX_GLSL = /* glsl */ `
  attribute vec3 aTarget;
  attribute float alpha;
  attribute float aSize;
  attribute float phase;
  attribute float aFlag;
  attribute float aBirth;
  uniform float uTime;
  uniform float uMorph;
  uniform float uPixelRatio;
  uniform float uPulse;
  uniform float uBirthDur;
  varying vec3 vColor;
  varying float vAlpha;
  varying float vFlag;
  varying float vSpike;
  void main() {
    vColor = color;
    vFlag = aFlag;
    float born = 1.0;
    if (aBirth > 0.0) {
      float rb = clamp((uTime - aBirth) / max(0.05, uBirthDur), 0.0, 1.0);
      born = rb * rb * (3.0 - 2.0 * rb);
    }
    float birthPop = 1.0 + (1.0 - born) * 2.2;
    float twinkle = 0.86 + 0.14 * sin(uTime * 1.7 + phase * 6.28318);
    float flagBoost = aFlag > 2.5 ? 1.85 : (aFlag > 1.5 ? 1.35 : (aFlag > 0.5 ? 1.15 : 1.0));
    float pulseScale = 1.0 + uPulse * (0.28 + 0.45 * sin(phase * 12.56 + uTime * 6.0));
    vAlpha = alpha * twinkle * born;
    vSpike = clamp((aSize - 5.5) / 8.0, 0.0, 1.0);
    vec3 pos = mix(position, aTarget, uMorph);
    if (uPulse > 0.005) {
      float plen = length(pos);
      vec3 pdir = plen > 0.001 ? (pos / plen) : vec3(0.0, 1.0, 0.0);
      pos += pdir * (uPulse * (0.4 + phase * 1.1));
    }
    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    float dist = max(1.0, -mvPosition.z);
    float pt = aSize * flagBoost * pulseScale * birthPop * uPixelRatio * (220.0 / dist);
    gl_PointSize = clamp(pt, vAlpha > 0.01 ? 1.4 * uPixelRatio : 0.0, 72.0 * uPixelRatio);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

export const STAR_FRAGMENT_GLSL = /* glsl */ `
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

    float spikeAmt = max(vSpike * 0.65, vFlag > 0.5 ? 0.9 : 0.0);
    float spike = 0.0;
    if (spikeAmt > 0.02) {
      float sx = exp(-abs(uv.y) * 34.0) * exp(-abs(uv.x) * 6.5);
      float sy = exp(-abs(uv.x) * 34.0) * exp(-abs(uv.y) * 6.5);
      spike = (sx + sy) * spikeAmt * 0.55;
    }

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
`;

export function chooseCapacity(needed, maxCap = ABSOLUTE_MAX_STARS) {
  const clamped = Math.max(0, Math.min(maxCap, Math.ceil(needed)));
  if (clamped === 0) return 0;
  for (let i = 0; i < CAPACITY_STEPS.length; i++) {
    if (CAPACITY_STEPS[i] >= clamped) return Math.min(maxCap, CAPACITY_STEPS[i]);
  }
  return maxCap;
}

export function cleanGpuName(raw) {
  const s = String(raw || '').trim();
  if (!s) return '';
  // Trim verbose ANGLE wrapper: "ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 (0x00002684) Direct3D11 vs_5_0 ps_5_0)"
  const m = s.match(/^ANGLE\s*\((.+)\)\s*$/i);
  if (m) {
    const parts = m[1].split(',').map((p) => p.trim()).filter(Boolean);
    const picked = parts.length >= 2 ? parts[1] : parts[0];
    if (picked) {
      return picked.replace(/\s*\(0x[0-9a-f]+\)/ig, '').replace(/\s+Direct3D\d+.*$/i, '').replace(/\s+vs_\d+.*$/i, '').trim();
    }
  }
  return s.replace(/\s*\(0x[0-9a-f]+\)/ig, '').slice(0, 72);
}

export function readWebglGpuInfo(webglRenderer) {
  let rendererName = '';
  let vendor = '';
  try {
    const gl = webglRenderer && typeof webglRenderer.getContext === 'function'
      ? webglRenderer.getContext()
      : null;
    if (gl) {
      const dbg = typeof gl.getExtension === 'function' ? gl.getExtension('WEBGL_debug_renderer_info') : null;
      if (dbg) {
        rendererName = cleanGpuName(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL));
        vendor = String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) || '').trim();
      }
      if (!rendererName) rendererName = cleanGpuName(gl.getParameter(gl.RENDERER));
      if (!vendor) vendor = String(gl.getParameter(gl.VENDOR) || '').trim();
    }
  } catch { /* privacy-restricted WebGL debug info */ }
  return { rendererName, vendor };
}

export function mergeDirtySpans(spans, start, count) {
  if (count <= 0) return;
  const end = start + count;
  if (spans.length === 0) {
    spans.push({ start, end });
    return;
  }
  const last = spans[spans.length - 1];
  if (start <= last.end + 16 && end >= last.start) {
    if (start < last.start) last.start = start;
    if (end > last.end) last.end = end;
    return;
  }
  if (spans.length >= MAX_DIRTY_RANGES) {
    let minS = start;
    let maxE = end;
    for (let i = 0; i < spans.length; i++) {
      if (spans[i].start < minS) minS = spans[i].start;
      if (spans[i].end > maxE) maxE = spans[i].end;
    }
    spans.length = 0;
    spans.push({ start: minS, end: maxE });
    return;
  }
  spans.push({ start, end });
}

function makeStarTex(THREE, size = 128) {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  const h = size / 2;
  const g = ctx.createRadialGradient(h, h, 0, h, h, h);
  g.addColorStop(0.0, 'rgba(255,255,255,1.0)');
  g.addColorStop(0.14, 'rgba(255,252,240,0.92)');
  g.addColorStop(0.35, 'rgba(255,236,200,0.42)');
  g.addColorStop(0.68, 'rgba(210,190,155,0.09)');
  g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

export async function probeWebGpu(nav = (typeof navigator !== 'undefined' ? navigator : null)) {
  if (!nav || !nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return { supported: false, reason: 'Browser has no WebGPU API (using WebGL2).' };
  }
  try {
    let adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, reason: 'No WebGPU hardware adapter found (using WebGL2).' };
    }
    const limits = adapter.limits || {};
    const maxStorage = Number(limits.maxStorageBufferBindingSize || (128 * 1024 * 1024));
    const maxBuf = Number(limits.maxBufferSize || (256 * 1024 * 1024));
    const maxVertStorage = limits.maxStorageBuffersInVertexStage !== undefined
      ? Number(limits.maxStorageBuffersInVertexStage)
      : Number(limits.maxStorageBuffersPerShaderStage ?? 8);
    if (maxVertStorage < 1) {
      return { supported: false, reason: 'Adapter lacks vertex storage buffers (using WebGL2).' };
    }
    let info = adapter.info || null;
    if ((!info || (!info.description && !info.vendor && !info.device)) && typeof adapter.requestAdapterInfo === 'function') {
      try { info = await adapter.requestAdapterInfo(); } catch { /* ignore */ }
    }
    const maxStars = Math.max(
      16_384,
      Math.min(ABSOLUTE_MAX_STARS, Math.floor(Math.min(maxStorage, maxBuf) / STAR_STRIDE_BYTES)),
    );
    const name = cleanGpuName(info?.description || info?.device || [info?.vendor, info?.architecture].filter(Boolean).join(' '));
    return {
      supported: true,
      adapter,
      gpuName: name,
      vendor: String(info?.vendor || ''),
      architecture: String(info?.architecture || ''),
      maxStars,
      maxTextureDimension2D: Number(limits.maxTextureDimension2D || 8192),
    };
  } catch (err) {
    return { supported: false, reason: `WebGPU probe failed: ${err?.message || err}` };
  }
}

export function createGalaxyEngine(opts = {}) {
  const {
    THREE,
    parentGroup = null,
    webglRenderer = null,
    canvasParent = (typeof document !== 'undefined' ? document.body : null),
    initialBackend = 'auto',
    onBackendChange = () => {},
    onError = () => {},
    navigatorObj = (typeof navigator !== 'undefined' ? navigator : null),
  } = opts;

  let preferred = initialBackend; // 'auto' | 'webgpu' | 'webgl2'
  let activeBackend = 'webgl2';
  let webgpuSupported = false;
  let webgpuReason = 'Not probed yet';
  let webgpuFailedPermanently = false;
  let gpuName = '';
  let gpuVendor = '';
  let maxStars = ABSOLUTE_MAX_STARS;
  let maxDim2D = 8192;

  // Canonical CPU-side Structure-of-Arrays (single source of truth across backends)
  let capacity = 0;
  let activeCount = 0;
  let arrays = allocSoA(0);

  // Dirty tracking
  let dirtyMask = 0;
  const dirtySpans = [];
  let webglNeedsFullBuild = false;
  let webgpuNeedsFullUpload = false;

  // Shared transform / uniform state
  let rotationY = 0;
  let opacity = 1.0;
  let visible = false;
  let morph = 1.0;
  let uTime = 0;
  let uPulse = 0;
  let pixelRatio = 1;
  let cssWidth = typeof window !== 'undefined' ? window.innerWidth : 1280;
  let cssHeight = typeof window !== 'undefined' ? window.innerHeight : 720;

  // Adaptive LOD & telemetry
  let autoLod = true;
  let lodStride = 1;
  let smoothedMs = 16.7;
  let lowFpsAccum = 0;
  let highFpsAccum = 0;
  let chunkUploads = 0;
  let totalBytesUploaded = 0;

  // WebGL2 objects
  let pointsMesh = null;
  let starTexture = null;
  let glGeometry = null;
  let glMaterial = null;

  // WebGPU objects
  let gpuDevice = null;
  let gpuCanvas = null;
  let gpuCtx = null;
  let gpuFormat = 'bgra8unorm';
  let gpuPipeline = null;
  let gpuBindGroupLayout = null;
  let gpuBindGroup = null;
  let gpuUniformBuf = null;
  let gpuStarBuf = null;
  let gpuStarBufCapacity = 0;
  const uniformData = new Float32Array(UNIFORM_BUFFER_BYTES / 4);
  let stagingBuf = null;
  const viewProjScratch = new Float32Array(16);

  let disposed = false;

  function allocSoA(cap) {
    return {
      capacity: cap,
      pos: new Float32Array(cap * 3),
      tgt: new Float32Array(cap * 3),
      col: new Float32Array(cap * 3),
      alpha: new Float32Array(cap),
      size: new Float32Array(cap),
      phase: new Float32Array(cap),
      flag: new Float32Array(cap),
      birth: new Float32Array(cap),
    };
  }

  function updateCanvasSize() {
    if (!gpuCanvas) return;
    const pw = Math.max(1, Math.min(maxDim2D, Math.floor(cssWidth * pixelRatio)));
    const ph = Math.max(1, Math.min(maxDim2D, Math.floor(cssHeight * pixelRatio)));
    if (gpuCanvas.width !== pw || gpuCanvas.height !== ph) {
      gpuCanvas.width = pw;
      gpuCanvas.height = ph;
    }
  }

  function syncVisibility() {
    const show = Boolean(visible && activeCount > 0 && opacity > 0.002);
    if (gpuCanvas) {
      gpuCanvas.style.display = (activeBackend === 'webgpu' && show) ? 'block' : 'none';
    }
    if (pointsMesh) {
      pointsMesh.visible = (activeBackend === 'webgl2' && visible && activeCount > 0);
    }
  }

  function disposeWebGlMesh() {
    if (pointsMesh && parentGroup) parentGroup.remove(pointsMesh);
    if (glGeometry) { glGeometry.dispose(); glGeometry = null; }
    if (glMaterial) { glMaterial.dispose(); glMaterial = null; }
    if (starTexture) { starTexture.dispose(); starTexture = null; }
    pointsMesh = null;
    webglNeedsFullBuild = false;
  }

  function buildWebGlMesh() {
    disposeWebGlMesh();
    if (!THREE || !parentGroup || capacity <= 0) return;
    const geom = new THREE.BufferGeometry();
    const dyn = THREE.DynamicDrawUsage !== undefined ? THREE.DynamicDrawUsage : 35048;
    const mk = (arr, itemSize) => {
      const a = new THREE.BufferAttribute(arr, itemSize);
      if (typeof a.setUsage === 'function') a.setUsage(dyn);
      return a;
    };
    geom.setAttribute('position', mk(arrays.pos, 3));
    geom.setAttribute('aTarget', mk(arrays.tgt, 3));
    geom.setAttribute('color', mk(arrays.col, 3));
    geom.setAttribute('alpha', mk(arrays.alpha, 1));
    geom.setAttribute('aSize', mk(arrays.size, 1));
    geom.setAttribute('phase', mk(arrays.phase, 1));
    geom.setAttribute('aFlag', mk(arrays.flag, 1));
    geom.setAttribute('aBirth', mk(arrays.birth, 1));
    if (typeof geom.setDrawRange === 'function') geom.setDrawRange(0, activeCount);

    starTexture = makeStarTex(THREE, 128);
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: uTime },
        uOpacity: { value: opacity },
        uMorph: { value: morph },
        uPixelRatio: { value: pixelRatio },
        uPulse: { value: uPulse },
        uBirthDur: { value: BIRTH_DURATION_SEC },
        uStarTex: { value: starTexture },
      },
      vertexShader: STAR_VERTEX_GLSL,
      fragmentShader: STAR_FRAGMENT_GLSL,
      transparent: true,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const pts = new THREE.Points(geom, mat);
    mat.userData = { ...(mat.userData || {}), __engineManaged: true, __origOpacity: 1, __origTransparent: true };
    pts.frustumCulled = false;
    pts.rotation.y = rotationY;
    pts.visible = Boolean(visible && activeCount > 0);
    parentGroup.add(pts);
    glGeometry = geom;
    glMaterial = mat;
    pointsMesh = pts;
    webglNeedsFullBuild = false;
  }

  function disposeWebGpuResources({ removeCanvas = true } = {}) {
    if (gpuStarBuf) { try { gpuStarBuf.destroy(); } catch { /* ignore */ } gpuStarBuf = null; }
    if (gpuUniformBuf) { try { gpuUniformBuf.destroy(); } catch { /* ignore */ } gpuUniformBuf = null; }
    gpuStarBufCapacity = 0;
    gpuBindGroup = null;
    gpuPipeline = null;
    gpuBindGroupLayout = null;
    if (gpuCtx && typeof gpuCtx.unconfigure === 'function') {
      try { gpuCtx.unconfigure(); } catch { /* ignore */ }
    }
    gpuCtx = null;
    if (gpuDevice && typeof gpuDevice.destroy === 'function') {
      try { gpuDevice.destroy(); } catch { /* ignore */ }
    }
    gpuDevice = null;
    if (removeCanvas && gpuCanvas) {
      try { gpuCanvas.remove(); } catch { /* ignore */ }
      gpuCanvas = null;
    } else if (gpuCanvas) {
      gpuCanvas.style.display = 'none';
    }
  }

  function fallbackToWebGl(reason) {
    webgpuFailedPermanently = true;
    webgpuSupported = false;
    webgpuReason = reason || 'WebGPU fell back to WebGL2.';
    disposeWebGpuResources({ removeCanvas: true });
    activeBackend = 'webgl2';
    lodStride = 1;
    maxStars = ABSOLUTE_MAX_STARS;
    const glInfo = readWebglGpuInfo(webglRenderer);
    if (glInfo.rendererName && !gpuName) gpuName = glInfo.rendererName;
    if (capacity > 0) buildWebGlMesh();
    dirtySpans.length = 0;
    dirtyMask = 0;
    syncVisibility();
    onError(webgpuReason);
    onBackendChange(getInfo());
  }

  function ensureWebGpuStarBuffer(cap) {
    if (!gpuDevice) return false;
    const targetCap = Math.max(1, cap);
    if (gpuStarBuf && gpuStarBufCapacity >= targetCap) return true;
    if (gpuStarBuf) { try { gpuStarBuf.destroy(); } catch { /* ignore */ } gpuStarBuf = null; }
    const bufUsage = (typeof GPUBufferUsage !== 'undefined')
      ? (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
      : (0x80 | 0x08);
    try {
      gpuStarBuf = gpuDevice.createBuffer({
        label: 'file-galaxy-stars',
        size: targetCap * STAR_STRIDE_BYTES,
        usage: bufUsage,
      });
      gpuStarBufCapacity = targetCap;
      gpuBindGroup = gpuDevice.createBindGroup({
        label: 'file-galaxy-bg',
        layout: gpuBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: gpuUniformBuf } },
          { binding: 1, resource: { buffer: gpuStarBuf } },
        ],
      });
      webgpuNeedsFullUpload = true;
      return true;
    } catch (err) {
      fallbackToWebGl(`WebGPU buffer allocation failed: ${err?.message || err}`);
      return false;
    }
  }

  async function initWebGpuBackend() {
    if (webgpuFailedPermanently) return false;
    const probe = await probeWebGpu(navigatorObj);
    if (!probe.supported) {
      webgpuSupported = false;
      webgpuReason = probe.reason;
      return false;
    }
    webgpuSupported = true;
    maxStars = probe.maxStars;
    maxDim2D = probe.maxTextureDimension2D;
    if (probe.gpuName) gpuName = probe.gpuName;
    if (probe.vendor) gpuVendor = probe.vendor;

    try {
      const adapterLimits = probe.adapter.limits || {};
      const wantStorage = Math.min(
        ABSOLUTE_MAX_STARS * STAR_STRIDE_BYTES,
        Number(adapterLimits.maxStorageBufferBindingSize || (128 * 1024 * 1024)),
      );
      const wantBuf = Math.min(
        ABSOLUTE_MAX_STARS * STAR_STRIDE_BYTES,
        Number(adapterLimits.maxBufferSize || (256 * 1024 * 1024)),
      );
      const requiredLimits = {};
      if (wantStorage > 128 * 1024 * 1024) requiredLimits.maxStorageBufferBindingSize = wantStorage;
      if (wantBuf > 256 * 1024 * 1024) requiredLimits.maxBufferSize = wantBuf;

      const device = await probe.adapter.requestDevice(
        Object.keys(requiredLimits).length > 0 ? { requiredLimits } : {},
      );
      if (disposed) {
        if (typeof device.destroy === 'function') device.destroy();
        return false;
      }

      const hasScopes = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
      if (hasScopes) {
        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');
      }

      if (!gpuCanvas && typeof document !== 'undefined') {
        const c = document.createElement('canvas');
        c.id = 'galaxy-webgpu-canvas';
        c.setAttribute('aria-hidden', 'true');
        c.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;pointer-events:none;z-index:1;mix-blend-mode:screen;display:none;';
        if (canvasParent) canvasParent.appendChild(c);
        gpuCanvas = c;
      }
      if (!gpuCanvas) {
        if (typeof device.destroy === 'function') device.destroy();
        webgpuReason = 'No DOM canvas available for WebGPU.';
        return false;
      }
      const ctx = gpuCanvas.getContext('webgpu');
      if (!ctx) {
        if (typeof device.destroy === 'function') device.destroy();
        webgpuReason = 'Could not create WebGPU canvas context.';
        return false;
      }
      const format = (navigatorObj?.gpu && typeof navigatorObj.gpu.getPreferredCanvasFormat === 'function')
        ? navigatorObj.gpu.getPreferredCanvasFormat()
        : 'bgra8unorm';
      updateCanvasSize();
      ctx.configure({ device, format, alphaMode: 'opaque' });

      const shaderStage = typeof GPUShaderStage !== 'undefined'
        ? GPUShaderStage
        : { VERTEX: 1, FRAGMENT: 2 };
      const bufUsage = typeof GPUBufferUsage !== 'undefined'
        ? GPUBufferUsage
        : { UNIFORM: 0x40, COPY_DST: 0x08 };

      const module = device.createShaderModule({ label: 'file-galaxy-wgsl', code: STAR_SHADER_WGSL });
      if (typeof module.getCompilationInfo === 'function') {
        const ci = await module.getCompilationInfo();
        const errs = (ci?.messages || []).filter((m) => m.type === 'error');
        if (errs.length > 0) {
          throw new Error(`WGSL compile error: ${errs.map((e) => e.message).join('; ')}`);
        }
      }

      const bgl = device.createBindGroupLayout({
        label: 'file-galaxy-bgl',
        entries: [
          { binding: 0, visibility: shaderStage.VERTEX | shaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: shaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        ],
      });
      const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      const pipeDesc = {
        label: 'file-galaxy-pipeline',
        layout: pl,
        vertex: { module, entryPoint: 'vs_main' },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      };
      const pipeline = typeof device.createRenderPipelineAsync === 'function'
        ? await device.createRenderPipelineAsync(pipeDesc)
        : device.createRenderPipeline(pipeDesc);

      const uBuf = device.createBuffer({
        label: 'file-galaxy-uniforms',
        size: UNIFORM_BUFFER_BYTES,
        usage: bufUsage.UNIFORM | bufUsage.COPY_DST,
      });

      if (hasScopes) {
        const valErr = await device.popErrorScope();
        const oomErr = await device.popErrorScope();
        if (valErr || oomErr) {
          throw new Error((valErr || oomErr).message || 'WebGPU pipeline error');
        }
      }

      if (disposed) {
        if (typeof device.destroy === 'function') device.destroy();
        return false;
      }

      gpuDevice = device;
      gpuCtx = ctx;
      gpuFormat = format;
      gpuPipeline = pipeline;
      gpuBindGroupLayout = bgl;
      gpuUniformBuf = uBuf;
      if (!stagingBuf) stagingBuf = new Float32Array(STAGING_STARS * STAR_STRIDE_FLOATS);
      webgpuReason = 'Active (hardware GPU)';

      if (device.lost && typeof device.lost.then === 'function') {
        device.lost.then((info) => {
          if (disposed || gpuDevice !== device) return;
          if (info && info.reason === 'destroyed') return;
          fallbackToWebGl(`WebGPU device lost (${info?.message || 'unknown'}) — switched to WebGL2.`);
        }).catch(() => {});
      }
      if (typeof device.addEventListener === 'function') {
        device.addEventListener('uncapturederror', (ev) => {
          if (disposed || gpuDevice !== device || activeBackend !== 'webgpu') return;
          fallbackToWebGl(`WebGPU runtime error (${ev?.error?.message || 'validation'}) — switched to WebGL2.`);
        });
      }

      if (!ensureWebGpuStarBuffer(Math.max(1, capacity))) return false;
      webgpuNeedsFullUpload = activeCount > 0;
      disposeWebGlMesh();
      activeBackend = 'webgpu';
      return true;
    } catch (err) {
      webgpuReason = `WebGPU init failed (${err?.message || err}) — using WebGL2.`;
      disposeWebGpuResources({ removeCanvas: true });
      return false;
    }
  }

  function packAndUploadWebGpuSpan(start, end) {
    if (!gpuDevice || !gpuStarBuf || !stagingBuf) return;
    const clampedStart = Math.max(0, start);
    const clampedEnd = Math.min(gpuStarBufCapacity, Math.min(capacity, end));
    if (clampedEnd <= clampedStart) return;

    const { pos, tgt, col, alpha, size, phase, flag, birth } = arrays;
    let cursor = clampedStart;
    while (cursor < clampedEnd) {
      const count = Math.min(STAGING_STARS, clampedEnd - cursor);
      for (let k = 0; k < count; k++) {
        const i = cursor + k;
        const i3 = i * 3;
        const o = k * STAR_STRIDE_FLOATS;
        stagingBuf[o] = pos[i3];
        stagingBuf[o + 1] = pos[i3 + 1];
        stagingBuf[o + 2] = pos[i3 + 2];
        stagingBuf[o + 3] = flag[i];
        stagingBuf[o + 4] = tgt[i3];
        stagingBuf[o + 5] = tgt[i3 + 1];
        stagingBuf[o + 6] = tgt[i3 + 2];
        stagingBuf[o + 7] = size[i];
        stagingBuf[o + 8] = col[i3];
        stagingBuf[o + 9] = col[i3 + 1];
        stagingBuf[o + 10] = col[i3 + 2];
        stagingBuf[o + 11] = alpha[i];
        stagingBuf[o + 12] = phase[i];
        stagingBuf[o + 13] = birth[i];
        stagingBuf[o + 14] = 0;
        stagingBuf[o + 15] = 0;
      }
      const byteOffset = cursor * STAR_STRIDE_BYTES;
      const byteLength = count * STAR_STRIDE_BYTES;
      // Pass ArrayBuffer so dataOffset (0) and size (byteLength) are strictly in bytes.
      gpuDevice.queue.writeBuffer(gpuStarBuf, byteOffset, stagingBuf.buffer, 0, byteLength);
      chunkUploads++;
      totalBytesUploaded += byteLength;
      cursor += count;
    }
  }

  function flushUploads() {
    if (disposed) return;
    if (activeBackend === 'webgpu') {
      if (!gpuDevice) return;
      if (capacity > gpuStarBufCapacity) {
        if (!ensureWebGpuStarBuffer(capacity)) return;
      }
      if (webgpuNeedsFullUpload) {
        if (activeCount > 0) packAndUploadWebGpuSpan(0, activeCount);
        webgpuNeedsFullUpload = false;
        dirtySpans.length = 0;
        dirtyMask = 0;
        return;
      }
      if (dirtySpans.length === 0 || dirtyMask === 0) return;
      for (let i = 0; i < dirtySpans.length; i++) {
        packAndUploadWebGpuSpan(dirtySpans[i].start, dirtySpans[i].end);
      }
      dirtySpans.length = 0;
      dirtyMask = 0;
      return;
    }

    // WebGL2 backend
    if (webglNeedsFullBuild || (!glGeometry && capacity > 0)) {
      buildWebGlMesh();
      if (glGeometry) {
        chunkUploads++;
        totalBytesUploaded += activeCount * 56;
      }
      dirtySpans.length = 0;
      dirtyMask = 0;
      return;
    }
    if (!glGeometry || dirtySpans.length === 0 || dirtyMask === 0) return;

    const attrs = [
      [DIRTY_POS, 'position', 3],
      [DIRTY_TGT, 'aTarget', 3],
      [DIRTY_COL, 'color', 3],
      [DIRTY_ALPHA, 'alpha', 1],
      [DIRTY_SIZE, 'aSize', 1],
      [DIRTY_PHASE, 'phase', 1],
      [DIRTY_FLAG, 'aFlag', 1],
      [DIRTY_BIRTH, 'aBirth', 1],
    ];
    for (let a = 0; a < attrs.length; a++) {
      const [bit, name, itemSize] = attrs[a];
      if ((dirtyMask & bit) === 0) continue;
      const attr = glGeometry.getAttribute(name);
      if (!attr) continue;
      if (typeof attr.clearUpdateRanges === 'function') attr.clearUpdateRanges();
      for (let s = 0; s < dirtySpans.length; s++) {
        const start = Math.max(0, dirtySpans[s].start);
        const end = Math.min(capacity, dirtySpans[s].end);
        const count = end - start;
        if (count <= 0) continue;
        if (typeof attr.addUpdateRange === 'function') {
          attr.addUpdateRange(start * itemSize, count * itemSize);
        }
        totalBytesUploaded += count * itemSize * 4;
      }
      attr.needsUpdate = true;
    }
    chunkUploads++;
    dirtySpans.length = 0;
    dirtyMask = 0;
  }

  function multiplyMat4(a, b, out) {
    // Column-major 4x4 matrix multiply: out = a * b
    for (let col = 0; col < 4; col++) {
      const c = col * 4;
      const b0 = b[c], b1 = b[c + 1], b2 = b[c + 2], b3 = b[c + 3];
      out[c]     = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[c + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[c + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[c + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function updateAdaptiveLod(deltaSec) {
    if (!Number.isFinite(deltaSec) || deltaSec <= 0) return;
    const ms = Math.min(200, deltaSec * 1000);
    smoothedMs = smoothedMs * 0.9 + ms * 0.1;
    if (!autoLod || activeBackend !== 'webgpu' || activeCount < 180_000) {
      lodStride = 1;
      lowFpsAccum = 0;
      highFpsAccum = 0;
      return;
    }
    if (smoothedMs > 38) {
      lowFpsAccum += deltaSec;
      highFpsAccum = 0;
      if (lowFpsAccum > 0.8 && lodStride < 4) {
        lodStride++;
        lowFpsAccum = 0;
      }
    } else if (smoothedMs < 22) {
      highFpsAccum += deltaSec;
      lowFpsAccum = 0;
      if (highFpsAccum > 1.2 && lodStride > 1) {
        lodStride--;
        highFpsAccum = 0;
      }
    }
  }

  async function init() {
    pixelRatio = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const glInfo = readWebglGpuInfo(webglRenderer);
    if (glInfo.rendererName) gpuName = glInfo.rendererName;
    if (glInfo.vendor) gpuVendor = glInfo.vendor;

    if (preferred === 'auto' || preferred === 'webgpu') {
      const ok = await initWebGpuBackend();
      if (!ok) {
        activeBackend = 'webgl2';
        if (capacity > 0) buildWebGlMesh();
      }
    } else {
      // Still probe WebGPU availability silently so UI knows whether the button works
      const probe = await probeWebGpu(navigatorObj);
      webgpuSupported = probe.supported;
      webgpuReason = probe.supported ? 'Available (paused — WebGL2 selected)' : probe.reason;
      activeBackend = 'webgl2';
      if (capacity > 0) buildWebGlMesh();
    }
    syncVisibility();
    onBackendChange(getInfo());
    return getInfo();
  }

  async function setBackend(mode) {
    if (mode !== 'auto' && mode !== 'webgpu' && mode !== 'webgl2') return getInfo();
    preferred = mode;
    if (mode === 'webgl2') {
      disposeWebGpuResources({ removeCanvas: true });
      activeBackend = 'webgl2';
      lodStride = 1;
      maxStars = ABSOLUTE_MAX_STARS;
      if (capacity > 0) buildWebGlMesh();
      dirtySpans.length = 0;
      dirtyMask = 0;
      if (webgpuSupported) webgpuReason = 'Available (paused — WebGL2 selected)';
      syncVisibility();
      onBackendChange(getInfo());
      return getInfo();
    }
    if (activeBackend === 'webgpu' && gpuDevice) {
      onBackendChange(getInfo());
      return getInfo();
    }
    if (webgpuFailedPermanently && mode === 'webgpu') {
      // Allow an explicit retry when user clicks WebGPU directly
      webgpuFailedPermanently = false;
    }
    const ok = await initWebGpuBackend();
    if (!ok) {
      activeBackend = 'webgl2';
      if (capacity > 0) buildWebGlMesh();
      onError(webgpuReason);
    } else {
      flushUploads();
    }
    syncVisibility();
    onBackendChange(getInfo());
    return getInfo();
  }

  function ensureCapacity(needed, { preserve = true } = {}) {
    const target = chooseCapacity(needed, ABSOLUTE_MAX_STARS);
    if (target <= capacity) return arrays;
    const next = allocSoA(target);
    if (preserve && activeCount > 0) {
      const copyN = Math.min(activeCount, target);
      next.pos.set(arrays.pos.subarray(0, copyN * 3));
      next.tgt.set(arrays.tgt.subarray(0, copyN * 3));
      next.col.set(arrays.col.subarray(0, copyN * 3));
      next.alpha.set(arrays.alpha.subarray(0, copyN));
      next.size.set(arrays.size.subarray(0, copyN));
      next.phase.set(arrays.phase.subarray(0, copyN));
      next.flag.set(arrays.flag.subarray(0, copyN));
      next.birth.set(arrays.birth.subarray(0, copyN));
    }
    arrays = next;
    capacity = target;
    dirtySpans.length = 0;
    dirtyMask = 0;
    if (activeBackend === 'webgpu') {
      webgpuNeedsFullUpload = true;
    } else {
      webglNeedsFullBuild = true;
    }
    return arrays;
  }

  function setCount(count) {
    activeCount = Math.max(0, Math.min(capacity, Math.floor(count)));
    if (glGeometry && typeof glGeometry.setDrawRange === 'function') {
      glGeometry.setDrawRange(0, activeCount);
    }
    syncVisibility();
  }

  function clear() {
    activeCount = 0;
    dirtySpans.length = 0;
    dirtyMask = 0;
    if (glGeometry && typeof glGeometry.setDrawRange === 'function') {
      glGeometry.setDrawRange(0, 0);
    }
    syncVisibility();
  }

  function markDirty(startIdx, count, mask = DIRTY_ALL) {
    if (count <= 0 || mask === 0) return;
    dirtyMask |= mask;
    mergeDirtySpans(dirtySpans, Math.max(0, startIdx), count);
  }

  function render(camera, deltaSec = 0.0167) {
    if (disposed) return;
    updateAdaptiveLod(deltaSec);
    if (glMaterial) {
      glMaterial.uniforms.uTime.value = uTime;
      glMaterial.uniforms.uOpacity.value = opacity;
      glMaterial.uniforms.uMorph.value = morph;
      glMaterial.uniforms.uPulse.value = uPulse;
      glMaterial.uniforms.uPixelRatio.value = pixelRatio;
    }
    if (pointsMesh) pointsMesh.rotation.y = rotationY;

    flushUploads();
    syncVisibility();

    if (activeBackend !== 'webgpu' || !gpuDevice || !gpuCtx || !gpuPipeline || !gpuBindGroup) return;
    if (!visible || activeCount <= 0 || opacity <= 0.002 || !camera) return;

    updateCanvasSize();
    if (typeof camera.updateMatrixWorld === 'function') camera.updateMatrixWorld();
    const viewEls = camera.matrixWorldInverse?.elements;
    const projEls = camera.projectionMatrix?.elements;
    if (!viewEls || !projEls) return;

    multiplyMat4(projEls, viewEls, viewProjScratch);
    uniformData.set(viewProjScratch, 0);
    uniformData.set(viewEls, 16);
    uniformData[32] = uTime;
    uniformData[33] = opacity;
    uniformData[34] = morph;
    uniformData[35] = pixelRatio;
    uniformData[36] = uPulse;
    uniformData[37] = gpuCanvas.width;
    uniformData[38] = gpuCanvas.height;
    uniformData[39] = Math.cos(rotationY);
    uniformData[40] = Math.sin(rotationY);
    uniformData[41] = lodStride;
    uniformData[42] = 1.0;
    uniformData[43] = 0.0;
    uniformData[44] = activeCount;
    uniformData[45] = BIRTH_DURATION_SEC;
    uniformData[46] = 0.0;
    uniformData[47] = 0.0;

    try {
      gpuDevice.queue.writeBuffer(gpuUniformBuf, 0, uniformData.buffer, 0, UNIFORM_BUFFER_BYTES);
      const tex = gpuCtx.getCurrentTexture();
      const view = tex.createView();
      const encoder = gpuDevice.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(gpuPipeline);
      pass.setBindGroup(0, gpuBindGroup);
      const instanceCount = Math.ceil(activeCount / Math.max(1, lodStride));
      if (instanceCount > 0) pass.draw(6, instanceCount, 0, 0);
      pass.end();
      gpuDevice.queue.submit([encoder.finish()]);
    } catch (err) {
      fallbackToWebGl(`WebGPU render error (${err?.message || err}) — switched to WebGL2.`);
    }
  }

  function pickStar(clientX, clientY, width, height, camera, thresholdPx = 15) {
    if (!camera || activeCount <= 0 || width <= 0 || height <= 0) return -1;
    if (typeof camera.updateMatrixWorld === 'function') camera.updateMatrixWorld();
    const viewEls = camera.matrixWorldInverse?.elements;
    const projEls = camera.projectionMatrix?.elements;
    if (!viewEls || !projEls) return -1;

    multiplyMat4(projEls, viewEls, viewProjScratch);
    const m0 = viewProjScratch[0], m1 = viewProjScratch[1], m2 = viewProjScratch[2], m3 = viewProjScratch[3];
    const m4 = viewProjScratch[4], m5 = viewProjScratch[5], m6 = viewProjScratch[6], m7 = viewProjScratch[7];
    const m8 = viewProjScratch[8], m9 = viewProjScratch[9], m10 = viewProjScratch[10], m11 = viewProjScratch[11];
    const m12 = viewProjScratch[12], m13 = viewProjScratch[13], m14 = viewProjScratch[14], m15 = viewProjScratch[15];

    const cosY = Math.cos(rotationY);
    const sinY = Math.sin(rotationY);
    const halfW = width * 0.5;
    const halfH = height * 0.5;
    const threshSq = thresholdPx * thresholdPx;
    const pos = arrays.pos;
    const alpha = arrays.alpha;

    let bestIdx = -1;
    let bestScore = Infinity;
    for (let i = 0; i < activeCount; i++) {
      if (alpha[i] <= 0.05) continue;
      const i3 = i * 3;
      const lx = pos[i3], ly = pos[i3 + 1], lz = pos[i3 + 2];
      const wx = lx * cosY + lz * sinY;
      const wz = -lx * sinY + lz * cosY;
      const cw = m3 * wx + m7 * ly + m11 * wz + m15;
      if (cw <= 0.05) continue;
      const cz = m2 * wx + m6 * ly + m10 * wz + m14;
      if (cz < -cw || cz > cw) continue;
      const invW = 1 / cw;
      const sx = (m0 * wx + m4 * ly + m8 * wz + m12) * invW * halfW + halfW;
      const dx = sx - clientX;
      if (dx * dx > threshSq) continue;
      const sy = -(m1 * wx + m5 * ly + m9 * wz + m13) * invW * halfH + halfH;
      const dy = sy - clientY;
      const dSq = dx * dx + dy * dy;
      if (dSq > threshSq) continue;
      // Prefer stars closest to cursor, breaking ties by nearer depth
      const score = dSq + (cz * invW + 1) * 4.0;
      if (score < bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function getStarWorldPos(idx, out, morphFrom = null, morphT = 1.0, targetPositions = null) {
    if (idx < 0 || idx >= activeCount) return null;
    const i3 = idx * 3;
    let lx, ly, lz;
    if (morphFrom && targetPositions && morphT < 1.0) {
      lx = morphFrom[i3] + (targetPositions[i3] - morphFrom[i3]) * morphT;
      ly = morphFrom[i3 + 1] + (targetPositions[i3 + 1] - morphFrom[i3 + 1]) * morphT;
      lz = morphFrom[i3 + 2] + (targetPositions[i3 + 2] - morphFrom[i3 + 2]) * morphT;
    } else {
      lx = arrays.pos[i3];
      ly = arrays.pos[i3 + 1];
      lz = arrays.pos[i3 + 2];
    }
    const cosY = Math.cos(rotationY);
    const sinY = Math.sin(rotationY);
    out.set(lx * cosY + lz * sinY, ly, -lx * sinY + lz * cosY);
    return out;
  }

  function onResize(width, height, dpr) {
    cssWidth = Math.max(1, width || 1);
    cssHeight = Math.max(1, height || 1);
    pixelRatio = Math.max(1, Math.min(dpr || 1, 2));
    if (glMaterial?.uniforms?.uPixelRatio) {
      glMaterial.uniforms.uPixelRatio.value = pixelRatio;
    }
    updateCanvasSize();
  }

  function getInfo() {
    return {
      backend: activeBackend,
      preferred,
      webgpuSupported,
      webgpuReason,
      gpuName: gpuName || (activeBackend === 'webgpu' ? 'Hardware GPU (WebGPU)' : 'Hardware GPU (WebGL2)'),
      vendor: gpuVendor,
      maxStars: activeBackend === 'webgpu' ? maxStars : ABSOLUTE_MAX_STARS,
      recommendedBudget: activeBackend === 'webgpu' ? 750_000 : 350_000,
      capacity,
      activeCount,
      fps: Math.max(1, Math.round(1000 / Math.max(1, smoothedMs))),
      lodStride,
      autoLod,
      chunkUploads,
      totalBytesUploaded,
      format: activeBackend === 'webgpu' ? gpuFormat : 'webgl2',
    };
  }

  function dispose() {
    disposed = true;
    disposeWebGlMesh();
    disposeWebGpuResources({ removeCanvas: true });
    arrays = allocSoA(0);
    stagingBuf = null;
    capacity = 0;
    activeCount = 0;
  }

  return {
    init,
    setBackend,
    getInfo,
    setAutoLod: (v) => { autoLod = Boolean(v); if (!autoLod) lodStride = 1; },
    ensureCapacity,
    setCount,
    getCount: () => activeCount,
    getCapacity: () => capacity,
    clear,
    getArrays: () => arrays,
    markDirty,
    setRotationY: (r) => { rotationY = Number(r) || 0; if (pointsMesh) pointsMesh.rotation.y = rotationY; },
    getRotationY: () => rotationY,
    setOpacity: (op) => {
      opacity = Math.max(0, Math.min(1, Number(op) || 0));
      if (glMaterial?.uniforms?.uOpacity) glMaterial.uniforms.uOpacity.value = opacity;
      syncVisibility();
    },
    getOpacity: () => opacity,
    setVisible: (v) => { visible = Boolean(v); syncVisibility(); },
    setMorph: (v) => {
      morph = Math.max(0, Math.min(1, Number(v) || 0));
      if (glMaterial?.uniforms?.uMorph) glMaterial.uniforms.uMorph.value = morph;
    },
    setUniforms: ({ time, pulse } = {}) => {
      if (time !== undefined) uTime = Number(time) || 0;
      if (pulse !== undefined) uPulse = Number(pulse) || 0;
    },
    flushUploads,
    render,
    onResize,
    pickStar,
    getStarWorldPos,
    dispose,
  };
}

/**
 * world_manager.js — Single-cell streaming engine for ARTEMIS Tower v3.
 *
 * Guarantees strictly ONE WorldCell is resident in WebGL VRAM at a time:
 *   - Explicitly disposes every non-shared geometry, material, and texture map
 *     when leaving a cell (zero GPU memory leak).
 *   - Supports drop-in Sketchfab / Blender `.glb` / `.gltf` worlds from
 *     `worlds/<cell-id>/` with lazy-loaded GLTFLoader + Draco WASM +
 *     KTX2/Basis Universal WASM + Meshopt + RGBE HDR (PMREMGenerator).
 *   - Calls `renderer.compileAsync()` before revealing the next room to avoid
 *     first-frame shader-compilation stutter.
 *   - Implements 4 disguised-loading transitions:
 *       A. Door-Threshold Cut (Skyrim-style warm vignette / preview card + FOV ease)
 *       B. Diegetic Elevator Ride (Cell 00 sliding doors + sweeping brass floor dial)
 *       C. Close-Focus Push (God of War-style camera pull-in for mood/altitude swaps)
 *       D. Fast-Travel Blueprint Card (hotkeys 1–7 / Facility Directory jump)
 */

import * as THREE from 'three';
import {
  DEFAULT_CELL_ID, CELL_ORDER, CELL_CATALOG, ELEVATOR_FLOORS, EYE_H,
  validateCellId, mergeCellManifest, resolveCellMovement, yawToFace,
  rotatedRectAabb, formatBytesCompact,
} from '/static/js/world_manifests.js';
import { createSharedMaterials, paintDynamicScreen } from '/static/js/world_textures.js';
import {
  buildElevatorCab, buildProceduralCell, buildPortalDoor,
  buildToolMonitor, buildSageAnchor,
} from '/static/js/world_builders.js';

const TEXTURE_SLOTS = [
  'map', 'lightMap', 'bumpMap', 'normalMap', 'specularMap', 'envMap',
  'alphaMap', 'aoMap', 'roughnessMap', 'metalnessMap', 'emissiveMap',
  'gradientMap', 'clearcoatMap', 'clearcoatNormalMap', 'clearcoatRoughnessMap',
  'sheenColorMap', 'sheenRoughnessMap', 'transmissionMap', 'thicknessMap',
  'iridescenceMap', 'iridescenceThicknessMap', 'anisotropyMap',
];

const _sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const _easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function _isShared(obj) {
  return Boolean(obj && obj.userData && obj.userData.__shared);
}

/**
 * Recursively dispose every non-shared GPU resource beneath `root`.
 * Returns exact disposal counts for the live Ops Vault / Worlds audit HUD.
 */
export function disposeSubtree(root) {
  const geos = new Set();
  const mats = new Set();
  const texs = new Set();
  if (!root) return { geometries: 0, materials: 0, textures: 0 };

  root.traverse((obj) => {
    if (obj.geometry && !_isShared(obj.geometry)) geos.add(obj.geometry);
    if (obj.material) {
      const list = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of list) {
        if (!m || _isShared(m)) continue;
        mats.add(m);
        for (const slot of TEXTURE_SLOTS) {
          const t = m[slot];
          if (t && typeof t.dispose === 'function' && !_isShared(t)) texs.add(t);
        }
      }
    }
  });

  for (const t of texs) { try { t.dispose(); } catch {} }
  for (const m of mats) { try { m.dispose(); } catch {} }
  for (const g of geos) { try { g.dispose(); } catch {} }
  return { geometries: geos.size, materials: mats.size, textures: texs.size };
}

function _countTriangles(root) {
  let tris = 0;
  if (!root) return 0;
  root.traverse((obj) => {
    if (obj.isMesh && obj.geometry) {
      const g = obj.geometry;
      const mult = obj.isInstancedMesh ? (obj.count || 1) : 1;
      if (g.index) tris += (g.index.count / 3) * mult;
      else if (g.attributes?.position) tris += (g.attributes.position.count / 3) * mult;
    }
  });
  return Math.round(tris);
}

function _setCameraPose(camera, pos, yaw, pitch = 0) {
  camera.position.set(pos[0], pos[1], pos[2]);
  camera.rotation.order = 'YXZ';
  camera.rotation.set(pitch, yaw, 0, 'YXZ');
  camera.updateMatrixWorld(true);
}

export function createWorldManager(deps) {
  const {
    apiBase = '',
    getScene,
    getRenderer,
    getCamera,
    getControls,
    getBloomPass,
    getSageBrowser,
    getBrainRig,
    getTools,
    getRunningTools,
    getState,
    getAudio,
    interactiveObjects,
    worldRoot,
    closeAllModals,
    showToast,
    onCellChanged,
    onAfterElevator,
    getTransitionPref,
    getBaseFov,
    getMasterVolume,
  } = deps;

  const renderer = getRenderer();
  const aniso = renderer?.capabilities ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 4;
  const shared = createSharedMaterials(aniso);

  // Persistent scene-graph mounts inside `worldRoot` (so File Galaxy fades all cleanly)
  const cellMount = new THREE.Group();
  cellMount.name = 'WorldCellMount';
  worldRoot.add(cellMount);

  const elevator = buildElevatorCab(shared);
  worldRoot.add(elevator.group);

  // Persistent single global fill lights (re-tuned per cell; 0 wasted lights)
  const hemiLight = new THREE.HemisphereLight(0xfff5e4, 0x3f3b34, 0.9);
  hemiLight.userData.__shared = true;
  worldRoot.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xfff2dc, 0.35);
  dirLight.position.set(6, 14, 8);
  dirLight.userData.__shared = true;
  worldRoot.add(dirLight);

  // Runtime state
  let worldsIndex = new Map();
  let installedModels = 0;
  let activeCellId = null;
  let activeManifest = null;
  let activeBuild = null;
  let activeMood = 'default';
  let activeEnvRT = null;
  let transitioning = false;
  let inElevator = false;
  let elevatorMoving = false;
  let baseFov = 70;
  let currentFloorY = 0;
  let ambientNodes = null;
  let bgmAudio = null;
  let bgmUrl = null;
  let bgmBaseVol = 0.45;
  let bgmFade = 0;
  let bgmTargetFade = 0;
  let bgmFadeTimer = null;
  let bgmPendingGesture = false;
  let bgmGestureBound = false;
  const eventLog = [];
  let stats = {
    cellId: null,
    source: 'procedural',
    tris: 0,
    loadMs: 0,
    lastDisposed: { geometries: 0, materials: 0, textures: 0 },
    swaps: 0,
  };

  // Lazy GLTF/Draco/KTX2/RGBE pipeline (only constructed when a `.glb` / `.hdr` exists!)
  let gltfLoaderPromise = null;
  let rgbeLoaderPromise = null;
  let pmremGen = null;

  function _log(msg) {
    const ts = new Date().toTimeString().slice(0, 8);
    eventLog.push(`[${ts}] ${msg}`);
    if (eventLog.length > 48) eventLog.shift();
  }

  async function _getGLTFLoader() {
    if (gltfLoaderPromise) return gltfLoaderPromise;
    gltfLoaderPromise = (async () => {
      const [
        { GLTFLoader },
        { DRACOLoader },
        { KTX2Loader },
        meshoptMod,
      ] = await Promise.all([
        import('three/addons/loaders/GLTFLoader.js'),
        import('three/addons/loaders/DRACOLoader.js'),
        import('three/addons/loaders/KTX2Loader.js'),
        import('three/addons/libs/meshopt_decoder.module.js').catch(() => null),
      ]);
      const loader = new GLTFLoader();
      const draco = new DRACOLoader();
      draco.setDecoderPath('/static/vendor/addons/libs/draco/gltf/');
      loader.setDRACOLoader(draco);
      const ktx2 = new KTX2Loader();
      ktx2.setTranscoderPath('/static/vendor/addons/libs/basis/');
      if (renderer) ktx2.detectSupport(renderer);
      loader.setKTX2Loader(ktx2);
      if (meshoptMod?.MeshoptDecoder) loader.setMeshoptDecoder(meshoptMod.MeshoptDecoder);
      return loader;
    })();
    return gltfLoaderPromise;
  }

  async function _loadHdrEnv(url) {
    if (!url || !renderer) return null;
    try {
      if (!rgbeLoaderPromise) {
        rgbeLoaderPromise = import('three/addons/loaders/RGBELoader.js').then((m) => new m.RGBELoader());
      }
      const rgbe = await rgbeLoaderPromise;
      const tex = await rgbe.loadAsync(url);
      if (!pmremGen) pmremGen = new THREE.PMREMGenerator(renderer);
      pmremGen.compileEquirectangularShader();
      const rt = pmremGen.fromEquirectangular(tex);
      tex.dispose();
      return rt;
    } catch (err) {
      _log(`warn: HDR env failed (${err?.message || err})`);
      return null;
    }
  }

  async function refreshWorldsIndex() {
    try {
      const r = await fetch(`${apiBase}/api/worlds`, { cache: 'no-store' });
      if (!r.ok) return;
      const data = await r.json();
      worldsIndex.clear();
      for (const rec of (data.cells || [])) worldsIndex.set(rec.id, rec);
      installedModels = Number(data.installed_models) || 0;
      _log(`worlds scan: ${installedModels}/${worldsIndex.size} custom GLB packs`);
    } catch {
      // Offline / static context — stay cleanly on procedural shells
    }
  }

  // ── Room-specific procedural Web Audio ambience ────────────────────────
  function _tuneAmbientAudio(profile) {
    const a = typeof getAudio === 'function' ? getAudio() : null;
    if (!a || !a.audioCtx || !a.masterGain) return;
    const ctx = a.audioCtx;
    if (ctx.state === 'suspended') return;
    const profiles = {
      atrium: { freq: 115, gain: 0.008, drone: 0 },
      neural: { freq: 95,  gain: 0.009, drone: 65.4 },
      city:   { freq: 340, gain: 0.014, drone: 0 },
      garage: { freq: 165, gain: 0.011, drone: 0 },
      studio: { freq: 80,  gain: 0.004, drone: 0 },
      vault:  { freq: 135, gain: 0.012, drone: 55.0 },
      dome:   { freq: 210, gain: 0.006, drone: 73.4 },
    };
    const p = profiles[profile] || profiles.atrium;
    try {
      if (!ambientNodes) {
        const len = ctx.sampleRate * 2;
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const d = buf.getChannelData(0);
        for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.loop = true;
        const filter = ctx.createBiquadFilter();
        filter.type = 'lowpass';
        filter.frequency.value = p.freq;
        const nGain = ctx.createGain();
        nGain.gain.value = 0.0001;
        src.connect(filter);
        filter.connect(nGain);
        nGain.connect(a.masterGain);
        src.start();

        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = 65.4;
        const dGain = ctx.createGain();
        dGain.gain.value = 0.0001;
        osc.connect(dGain);
        dGain.connect(a.masterGain);
        osc.start();
        ambientNodes = { filter, nGain, osc, dGain };
      }
      const now = ctx.currentTime;
      ambientNodes.filter.frequency.setTargetAtTime(p.freq, now, 0.35);
      ambientNodes.nGain.gain.setTargetAtTime(p.gain, now, 0.35);
      if (p.drone > 0) {
        ambientNodes.osc.frequency.setTargetAtTime(p.drone, now, 0.4);
        ambientNodes.dGain.gain.setTargetAtTime(0.005, now, 0.45);
      } else {
        ambientNodes.dGain.gain.setTargetAtTime(0.0001, now, 0.45);
      }
    } catch {}
  }

  // ── Optional per-cell looping background track (isolated HTMLAudioElement) ──
  function _getMasterVol() {
    try {
      if (typeof getMasterVolume === 'function') {
        const v = Number(getMasterVolume());
        if (Number.isFinite(v)) return Math.max(0, Math.min(1, v));
      }
      if (typeof window !== 'undefined' && window.__artemis_master_gain) {
        const v = Number(window.__artemis_master_gain.gain?.value);
        if (Number.isFinite(v)) return Math.max(0, Math.min(1, v));
      }
      const raw = typeof localStorage !== 'undefined' && localStorage.getItem('artemis.settings.v1');
      if (raw) {
        const s = JSON.parse(raw);
        if (s.mute) return 0;
        if (typeof s.master === 'number' && Number.isFinite(s.master)) {
          return Math.max(0, Math.min(1, s.master));
        }
      }
    } catch {}
    return 1.0;
  }

  function _applyBgmVolume() {
    if (!bgmAudio) return;
    try {
      bgmAudio.volume = Math.max(0, Math.min(1, bgmFade * bgmBaseVol * _getMasterVol()));
    } catch {}
  }

  function _stopBgmFade() {
    if (bgmFadeTimer !== null) {
      clearInterval(bgmFadeTimer);
      bgmFadeTimer = null;
    }
  }

  function _startBgmFade(target, durationMs = 700, pauseAtZero = false) {
    bgmTargetFade = target;
    _stopBgmFade();
    if (!bgmAudio) { bgmFade = target; return; }
    const stepMs = 40;
    const step = durationMs > 0 ? stepMs / durationMs : 1;
    _applyBgmVolume();
    bgmFadeTimer = setInterval(() => {
      if (!bgmAudio) { _stopBgmFade(); return; }
      if (bgmFade < bgmTargetFade) bgmFade = Math.min(bgmTargetFade, bgmFade + step);
      else if (bgmFade > bgmTargetFade) bgmFade = Math.max(bgmTargetFade, bgmFade - step);
      _applyBgmVolume();
      if (bgmFade === bgmTargetFade) {
        _stopBgmFade();
        if (pauseAtZero && bgmTargetFade === 0 && !bgmUrl) {
          try { bgmAudio.pause(); bgmAudio.currentTime = 0; } catch {}
        }
      }
    }, stepMs);
  }

  function _onBgmGesture() {
    if (!bgmPendingGesture || !bgmUrl || !bgmAudio) {
      _unbindBgmGestureRetry();
      return;
    }
    _attemptBgmPlay(true);
  }

  function _bindBgmGestureRetry() {
    if (bgmGestureBound || typeof window === 'undefined') return;
    bgmGestureBound = true;
    window.addEventListener('pointerdown', _onBgmGesture, { passive: true, capture: true });
    window.addEventListener('keydown', _onBgmGesture, { passive: true, capture: true });
  }

  function _unbindBgmGestureRetry() {
    if (!bgmGestureBound || typeof window === 'undefined') return;
    bgmGestureBound = false;
    window.removeEventListener('pointerdown', _onBgmGesture, { capture: true });
    window.removeEventListener('keydown', _onBgmGesture, { capture: true });
  }

  function _attemptBgmPlay(allowRetry) {
    if (!bgmAudio || !bgmUrl) return;
    try {
      const p = bgmAudio.play();
      if (p && typeof p.then === 'function') {
        p.then(() => {
          bgmPendingGesture = false;
          _unbindBgmGestureRetry();
        }).catch((err) => {
          if (err && err.name === 'NotAllowedError' && bgmUrl && allowRetry) {
            bgmPendingGesture = true;
            _bindBgmGestureRetry();
            _log('bgm awaiting user gesture');
          } else if (err && err.name !== 'AbortError') {
            bgmPendingGesture = false;
            _unbindBgmGestureRetry();
            _log(`warn: bgm play skipped (${err.name || err.message || 'error'})`);
          }
        });
      }
    } catch {}
  }

  function _syncCellBgm(bgm) {
    const nextUrl = (bgm && typeof bgm.url === 'string' && bgm.url) ? bgm.url : null;
    if (!nextUrl) {
      bgmPendingGesture = false;
      _unbindBgmGestureRetry();
      if (!bgmUrl && (!bgmAudio || bgmAudio.paused)) return;
      bgmUrl = null;
      _startBgmFade(0, 650, true);
      return;
    }

    bgmBaseVol = (typeof bgm.volume === 'number' && Number.isFinite(bgm.volume))
      ? Math.max(0, Math.min(1, bgm.volume))
      : 0.45;

    if (bgmUrl === nextUrl && bgmAudio && !bgmAudio.error) {
      bgmAudio.loop = bgm.loop !== false;
      _startBgmFade(1, 500, false);
      if (bgmAudio.paused) _attemptBgmPlay(true);
      return;
    }

    if (typeof Audio !== 'function') return;
    bgmUrl = nextUrl;
    if (!bgmAudio) {
      try {
        // Detached HTMLAudioElement (no crossOrigin, no Web Audio routing):
        // plays cross-origin MP3s even without CORS headers and stays fully
        // isolated from AudioContext, Sage's monitor, and WebGL rendering.
        bgmAudio = new Audio();
        bgmAudio.preload = 'none';
        bgmAudio.loop = true;
        bgmAudio.playsInline = true;
        try { bgmAudio.referrerPolicy = 'no-referrer'; } catch {}
        bgmAudio.addEventListener('error', () => {
          const hadUrl = bgmUrl;
          bgmPendingGesture = false;
          _unbindBgmGestureRetry();
          _stopBgmFade();
          if (hadUrl) _log('warn: cell bgm unavailable (offline or blocked)');
        });
      } catch {
        bgmAudio = null;
        return;
      }
    }

    try {
      const sameSrc = bgmAudio.getAttribute && bgmAudio.getAttribute('src') === nextUrl;
      bgmAudio.loop = bgm.loop !== false;
      if (!sameSrc || bgmAudio.error) {
        bgmAudio.pause();
        bgmAudio.src = nextUrl;
        bgmFade = 0;
        try { bgmAudio.currentTime = 0; } catch {}
      } else if (bgmAudio.paused) {
        bgmFade = 0;
        try { bgmAudio.currentTime = 0; } catch {}
      }
      _applyBgmVolume();
      _startBgmFade(1, 800, false);
      _attemptBgmPlay(true);
    } catch {}
  }

  function syncAudioVolume() {
    _applyBgmVolume();
  }

  function _playChime(freq = 660, dur = 0.45, vol = 0.06) {
    const a = typeof getAudio === 'function' ? getAudio() : null;
    if (!a || !a.audioCtx || !a.masterGain || a.audioCtx.state === 'suspended') return;
    try {
      const ctx = a.audioCtx;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.005, now + dur);
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(vol, now + 0.015);
      g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(g);
      g.connect(a.masterGain);
      osc.start(now);
      osc.stop(now + dur + 0.04);
    } catch {}
  }

  function _playDoorLatch() {
    _playChime(190, 0.14, 0.05);
    setTimeout(() => _playChime(320, 0.12, 0.03), 90);
  }

  // ── Transition overlay helpers (DOM) ───────────────────────────────────
  const _el = (id) => document.getElementById(id);

  function _showVeil(mode, manifest, statusText = '', previewUrl = null) {
    const veil = _el('cell-transition-veil');
    if (!veil) return;
    veil.dataset.mode = mode;
    const card = _el('ctv-card');
    const title = _el('ctv-title');
    const sub = _el('ctv-sub');
    const floor = _el('ctv-floor');
    const st = _el('ctv-status');
    const prev = _el('ctv-preview');
    const accentBar = _el('ctv-accent');
    if (floor) floor.textContent = manifest?.floor || 'L0';
    if (title) title.textContent = manifest?.name || '';
    if (sub) sub.textContent = manifest?.tagline || '';
    if (st) st.textContent = statusText;
    if (accentBar) accentBar.style.background = manifest?.accent || '#d4c5a9';
    if (prev) {
      if (previewUrl) {
        prev.style.backgroundImage = `url("${previewUrl.replace(/"/g, '')}")`;
        prev.classList.add('has-img');
      } else {
        prev.style.backgroundImage = '';
        prev.classList.remove('has-img');
      }
    }
    if (card) card.style.display = (mode === 'focus') ? 'none' : '';
    veil.classList.add('visible');
  }

  function _setVeilStatus(text) {
    const st = _el('ctv-status');
    if (st) st.textContent = text;
  }

  function _hideVeil() {
    _el('cell-transition-veil')?.classList.remove('visible');
  }

  async function _animateFov(from, to, ms) {
    const camera = getCamera();
    if (!camera || ms <= 0) {
      if (camera) { camera.fov = to; camera.updateProjectionMatrix(); }
      return;
    }
    const t0 = performance.now();
    await new Promise((resolve) => {
      const step = () => {
        const f = Math.min(1, (performance.now() - t0) / ms);
        camera.fov = from + (to - from) * _easeInOut(f);
        camera.updateProjectionMatrix();
        if (f < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  async function _animateFocusToward(targetVec, targetFov, ms) {
    const camera = getCamera();
    if (!camera || !targetVec) return _animateFov(camera?.fov || baseFov, targetFov, ms);
    const fromFov = camera.fov;
    const fromQuat = camera.quaternion.clone();
    const lookMat = new THREE.Matrix4().lookAt(camera.position, targetVec, new THREE.Vector3(0, 1, 0));
    const toQuat = new THREE.Quaternion().setFromRotationMatrix(lookMat);
    const t0 = performance.now();
    await new Promise((resolve) => {
      const step = () => {
        const f = Math.min(1, (performance.now() - t0) / ms);
        const e = _easeInOut(f);
        camera.fov = fromFov + (targetFov - fromFov) * e;
        camera.quaternion.copy(fromQuat).slerp(toQuat, e * 0.72);
        camera.updateProjectionMatrix();
        if (f < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  function _applyEnv(env) {
    const scene = getScene();
    const camera = getCamera();
    const bloom = typeof getBloomPass === 'function' ? getBloomPass() : null;
    if (!scene || !env) return;
    scene.background = new THREE.Color(env.bg ?? 0x1a1a1a);
    scene.fog = new THREE.Fog(env.fogColor ?? 0x1a1a1a, env.fogNear ?? 18, env.fogFar ?? 55);
    if (camera && env.farClip) {
      camera.far = env.farClip;
      camera.updateProjectionMatrix();
    }
    hemiLight.color.setHex(env.hemiSky ?? 0xfff4e0);
    hemiLight.groundColor.setHex(env.hemiGround ?? 0x3a3832);
    hemiLight.intensity = env.hemiInt ?? 0.85;
    if (bloom && typeof env.bloomStrength === 'number') {
      bloom.strength = env.bloomStrength;
    }
  }

  function _syncPersistentCoreRigs(manifest) {
    const sb = typeof getSageBrowser === 'function' ? getSageBrowser() : null;
    if (sb) {
      if (manifest.hasSageMonitor) {
        sb.setAnchor({
          x: 8.78, y: 2.25, z: -1.8, rotY: -Math.PI / 2,
          scale: 1.84, focusDist: 2.45, interactDist: 7.0, visible: true,
        });
      } else {
        sb.setVisible(false);
      }
    }
    const brainRig = typeof getBrainRig === 'function' ? getBrainRig() : null;
    if (brainRig) {
      brainRig.visible = Boolean(manifest.hasBrains);
    }
  }

  function _rebuildInteractiveList(cellBuild, manifest) {
    interactiveObjects.length = 0;
    const sb = typeof getSageBrowser === 'function' ? getSageBrowser() : null;
    const sbMesh = sb && sb.getScreenMesh ? sb.getScreenMesh() : null;
    if (manifest.hasSageMonitor && sbMesh) interactiveObjects.push(sbMesh);
    if (cellBuild && Array.isArray(cellBuild.interactables)) {
      for (const obj of cellBuild.interactables) interactiveObjects.push(obj);
    }
  }

  function _unloadCurrentCell() {
    const scene = getScene();
    let disposed = { geometries: 0, materials: 0, textures: 0 };
    if (activeBuild?.group) {
      cellMount.remove(activeBuild.group);
      disposed = disposeSubtree(activeBuild.group);
    }
    if (activeEnvRT) {
      if (scene && scene.environment === activeEnvRT.texture) scene.environment = null;
      try { activeEnvRT.dispose(); } catch {}
      activeEnvRT = null;
    }
    activeBuild = null;
    stats.lastDisposed = disposed;
    if (disposed.geometries || disposed.textures || disposed.materials) {
      _log(`dispose ${activeCellId}: ${disposed.geometries} geo · ${disposed.materials} mat · ${disposed.textures} tex`);
    }
  }

  /**
   * Build either a drop-in Sketchfab GLB cell (with optional `cell.json`
   * portals/screens/bounds & HDR IBL) or the built-in procedural PBR shell.
   */
  async function _constructCell(cellId, mood) {
    const t0 = performance.now();
    const rec = worldsIndex.get(cellId);
    const base = CELL_CATALOG[cellId] || null;
    let override = null;
    if (rec?.has_manifest && rec.manifest_url) {
      try {
        const r = await fetch(rec.manifest_url, { cache: 'no-store' });
        if (r.ok) override = await r.json();
      } catch (err) {
        _log(`warn: cell.json parse failed for ${cellId}`);
      }
    }
    const manifest = mergeCellManifest(base, override);
    const resolvedMood = mood || manifest.defaultMood || 'default';
    const tools = getTools();
    const runningTools = getRunningTools();

    let build = null;
    let source = 'procedural';

    if (rec?.has_model && rec.model_url) {
      try {
        _setVeilStatus(`Streaming ${formatBytesCompact(rec.model_bytes)} GLB…`);
        const loader = await _getGLTFLoader();
        const gltf = await loader.loadAsync(rec.model_url);
        const model = gltf.scene || gltf.scenes?.[0];
        if (!model) throw new Error('Empty glTF scene');
        const mt = manifest.modelTransform;
        model.scale.setScalar(mt.scale);
        model.position.set(mt.offset[0], mt.offset[1], mt.offset[2]);
        model.rotation.y = mt.rotY;

        const group = new THREE.Group();
        group.name = `CellGLB_${cellId}`;
        const obstacles = [];
        const interactables = [];
        const dynamicScreens = [];
        const toolScreens = [];

        // Extract optional COLLISION_* meshes as invisible player blockers
        const box = new THREE.Box3();
        model.updateMatrixWorld(true);
        model.traverse((obj) => {
          if (obj.isMesh && /^COLLISION_/i.test(obj.name || '')) {
            obj.visible = false;
            box.setFromObject(obj);
            if (!box.isEmpty()) {
              obstacles.push({ x1: box.min.x, z1: box.min.z, x2: box.max.x, z2: box.max.z, yMin: box.min.y, yMax: box.max.y });
            }
          }
        });
        group.add(model);

        if (manifest.keepProceduralFallback && base) {
          const fb = buildProceduralCell(cellId, { shared, tools, runningTools, aniso, manifest, mood: resolvedMood });
          group.add(fb.group);
          obstacles.push(...fb.obstacles);
          interactables.push(...fb.interactables);
          dynamicScreens.push(...fb.dynamicScreens);
          toolScreens.push(...fb.toolScreens);
        } else {
          // Overlay declared portals & live tool screens on top of the Sketchfab GLB
          const portals = manifest.customPortals.length
            ? manifest.customPortals
            : [{ id: 'return', label: 'Central Atrium', target: DEFAULT_CELL_ID, transition: 'door', pos: [manifest.spawn.pos[0], 0, manifest.spawn.pos[2] - 2.2], rotY: 0 }];
          for (const p of portals) {
            if (p.target === cellId) continue;
            buildPortalDoor(group, shared, interactables, {
              id: p.id, label: p.label, target: p.target, transition: p.transition,
              accent: manifest.accent, x: p.pos[0], y: p.pos[1], z: p.pos[2], rotY: p.rotY,
            });
          }
          for (const sc of manifest.customScreens) {
            toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
              toolId: sc.toolId, x: sc.pos[0], y: sc.pos[1], z: sc.pos[2], rotY: sc.rotY,
              w: sc.size[0], h: sc.size[1], accent: manifest.accent,
            }));
          }
        }

        const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);
        build = {
          group,
          bounds: manifest.bounds || { type: 'circle', cx: 0, cz: 0, r: 40 },
          obstacles,
          floorZones: [],
          interactables,
          dynamicScreens,
          toolScreens,
          sageAnchor,
          env: {
            bg: 0x1a1a1a, fogColor: 0x1a1a1a, fogNear: manifest.farClip * 0.45,
            fogFar: manifest.farClip, farClip: manifest.farClip,
            hemiSky: 0xfff4e0, hemiGround: 0x3a3832, hemiInt: 0.95, bloomStrength: 0.14,
          },
          update(_dt, t) { if (sageAnchor) sageAnchor.update(t); },
        };
        source = 'glb';
      } catch (err) {
        _log(`warn: GLB load failed for ${cellId} (${err?.message || err}); using built-in shell`);
        if (showToast) showToast(`Custom GLB for ${manifest.name} failed — using built-in cell.`, 'error');
      }
    }

    if (!build) {
      build = buildProceduralCell(cellId, { shared, tools, runningTools, aniso, manifest, mood: resolvedMood });
      if (manifest.bounds) build.bounds = manifest.bounds;
      source = 'procedural';
    }

    // Optional HDR IBL environment map
    const envRT = rec?.has_env ? await _loadHdrEnv(rec.env_url) : null;
    const loadMs = Math.round(performance.now() - t0);
    return { manifest, build, source, envRT, resolvedMood, loadMs };
  }

  async function _precompile(group) {
    const scene = getScene();
    const camera = getCamera();
    if (!renderer || !scene || !camera) return;
    try {
      if (typeof renderer.compileAsync === 'function') {
        await renderer.compileAsync(group, camera, scene);
      } else if (typeof renderer.compile === 'function') {
        renderer.compile(scene, camera);
      }
    } catch {
      // Safe on software/headless WebGL
    }
  }

  function _resolveTransition(requested) {
    const pref = typeof getTransitionPref === 'function' ? getTransitionPref() : 'auto';
    if (pref === 'instant' || requested === 'instant') return 'instant';
    if (requested === 'elevator') return 'elevator';
    if (requested === 'focus') return 'focus';
    if (pref && pref !== 'auto') return pref;
    return requested || 'door';
  }

  async function goTo(cellId, opts = {}) {
    if (!validateCellId(cellId)) return false;
    if (!CELL_CATALOG[cellId] && !worldsIndex.has(cellId)) return false;
    if (transitioning) return false;
    const targetManifestPreview = CELL_CATALOG[cellId] || { id: cellId, name: cellId, floor: 'EXT', tagline: 'Custom WorldCell', accent: '#d4c5a9' };
    if (cellId === activeCellId && !opts.force && (!opts.mood || opts.mood === activeMood)) {
      return true;
    }

    transitioning = true;
    if (typeof closeAllModals === 'function') closeAllModals();
    const controls = getControls();
    const wasLocked = Boolean(controls && controls.isLocked);
    baseFov = (typeof getBaseFov === 'function' && Number(getBaseFov())) || 70;
    const mode = _resolveTransition(opts.transition || targetManifestPreview.defaultTransition);
    const previewUrl = worldsIndex.get(cellId)?.preview_url || null;

    try {
      if (mode === 'door') {
        _playDoorLatch();
        _animateFov(baseFov, Math.max(48, baseFov - 16), 240);
        _showVeil('door', targetManifestPreview, 'Entering…', previewUrl);
        await _sleep(260);
      } else if (mode === 'focus') {
        _playDoorLatch();
        const focusPt = activeBuild?.sageAnchor?.worldFocus || null;
        await _animateFocusToward(focusPt, Math.max(46, baseFov - 22), 280);
        _showVeil('focus', targetManifestPreview, 'Transitioning…', previewUrl);
        await _sleep(200);
      } else if (mode === 'fast-travel') {
        _playChime(520, 0.22, 0.045);
        _showVeil('fast-travel', targetManifestPreview, 'Streaming cell…', previewUrl);
        await _sleep(220);
      }

      // 1. Hard-dispose previous cell (frees GPU VRAM before allocating the next!)
      if (bgmUrl && CELL_CATALOG[cellId]?.bgm?.url !== bgmUrl) _syncCellBgm(null);
      _unloadCurrentCell();

      // 2. Construct & decode next cell (GLB or procedural)
      const { manifest, build, source, envRT, resolvedMood, loadMs } = await _constructCell(cellId, opts.mood);
      const scene = getScene();
      cellMount.add(build.group);
      if (envRT && scene) {
        scene.environment = envRT.texture;
        activeEnvRT = envRT;
      }

      // 3. Pre-warm shaders before revealing
      _setVeilStatus('Compiling shaders…');
      await _precompile(build.group);

      // 4. Commit active state & sync persistent CoreShell rigs (Sage monitor & brains)
      activeCellId = cellId;
      activeManifest = manifest;
      activeBuild = build;
      activeMood = resolvedMood;
      currentFloorY = 0;

      _applyEnv(build.env);
      _syncPersistentCoreRigs(manifest);
      _rebuildInteractiveList(build, manifest);

      const spawnPos = Array.isArray(opts.spawnPos) ? opts.spawnPos : manifest.spawn.pos;
      const spawnYaw = (typeof opts.spawnYaw === 'number') ? opts.spawnYaw : manifest.spawn.yaw;
      _setCameraPose(getCamera(), spawnPos, spawnYaw, 0);

      // Prime all dynamic screens immediately so frame 1 is never blank
      const state = _buildPaintState();
      for (const ds of build.dynamicScreens) paintDynamicScreen(ds, performance.now() * 0.001, state);

      stats = {
        cellId,
        source,
        tris: _countTriangles(build.group),
        loadMs,
        lastDisposed: stats.lastDisposed,
        swaps: stats.swaps + 1,
      };
      _log(`loaded ${cellId} (${source}, ${Math.round(stats.tris / 1000)}k tris, ${loadMs} ms)`);
      _tuneAmbientAudio(manifest.audioProfile);
      _syncCellBgm(manifest.bgm || null);

      if (typeof onCellChanged === 'function') onCellChanged(manifest, stats, resolvedMood);

      // 5. Reveal
      if (mode !== 'instant' && mode !== 'elevator') {
        await _sleep(mode === 'fast-travel' ? 160 : 120);
        _hideVeil();
        const revealFov = (cellId === 'common-ground' || cellId === 'observatory-deck') ? Math.min(82, baseFov + 4) : baseFov;
        await _animateFov(Math.max(48, baseFov - 16), revealFov, 300);
        if (revealFov !== baseFov) _animateFov(revealFov, baseFov, 450);
      } else {
        const cam = getCamera();
        if (cam) { cam.fov = baseFov; cam.updateProjectionMatrix(); }
      }
      if (wasLocked && controls && !controls.isLocked && mode !== 'elevator') {
        try { controls.lock(); } catch {}
      }
      return true;
    } finally {
      transitioning = false;
    }
  }

  /**
   * Pattern B — Diegetic Elevator Ride (Cell 00 sliding doors + sweeping brass dial).
   */
  function openElevatorPicker() {
    if (transitioning) return;
    if (typeof closeAllModals === 'function') closeAllModals();
    const controls = getControls();
    if (controls && controls.isLocked) controls.unlock();
    _el('lock-screen')?.classList.add('hidden');
    const modal = _el('elevator-modal');
    if (!modal) return;
    const curFloor = ELEVATOR_FLOORS.find((f) => f.cellId === activeCellId && (f.mood === activeMood || f.cellId !== 'observatory-deck'));
    modal.querySelectorAll('[data-elev-floor]').forEach((btn) => {
      btn.classList.toggle('current', curFloor && btn.dataset.elevFloor === curFloor.id);
    });
    modal.classList.add('open');
    document.body.style.cursor = 'default';
  }

  function closeElevatorPicker() {
    _el('elevator-modal')?.classList.remove('open');
  }

  async function rideElevatorTo(floorId) {
    const floor = ELEVATOR_FLOORS.find((f) => f.id === floorId);
    if (!floor || transitioning) return;
    closeElevatorPicker();

    transitioning = true;
    inElevator = true;
    elevatorMoving = false;
    const scene = getScene();
    const camera = getCamera();
    const controls = getControls();
    if (controls && controls.isLocked) controls.unlock();
    _el('lock-screen')?.classList.add('hidden');

    try {
      const startFloor = ELEVATOR_FLOORS.find((f) => f.cellId === activeCellId && (f.mood === activeMood || f.cellId !== 'observatory-deck')) || ELEVATOR_FLOORS[2];
      elevator.setDial(startFloor.angle, startFloor.label, false);
      elevator.setDoors(0.95);
      elevator.group.visible = true;
      cellMount.visible = false;
      const sb = typeof getSageBrowser === 'function' ? getSageBrowser() : null;
      if (sb) sb.setVisible(false);
      const brainRig = typeof getBrainRig === 'function' ? getBrainRig() : null;
      if (brainRig) brainRig.visible = false;

      if (scene) {
        scene.background = new THREE.Color(0x161412);
        scene.fog = new THREE.Fog(0x161412, 4, 14);
      }
      _setCameraPose(camera, [0, EYE_H, -0.45], Math.PI, 0.04);

      // Slide brass doors shut
      _playDoorLatch();
      const closeStart = performance.now();
      await new Promise((resolve) => {
        const step = () => {
          const f = Math.min(1, (performance.now() - closeStart) / 380);
          elevator.setDoors(1 - _easeInOut(f));
          if (f < 1) requestAnimationFrame(step); else resolve();
        };
        requestAnimationFrame(step);
      });

      // Sweep dial & swap cell behind closed doors
      elevatorMoving = true;
      const dialStart = startFloor.angle;
      const dialEnd = floor.angle;
      const rideDur = 1150;
      const rideT0 = performance.now();
      const dialPromise = new Promise((resolve) => {
        const step = () => {
          const f = Math.min(1, (performance.now() - rideT0) / rideDur);
          const ang = dialStart + (dialEnd - dialStart) * _easeInOut(f);
          elevator.setDial(ang, f > 0.85 ? floor.label : startFloor.label, f < 1);
          if (f < 1) requestAnimationFrame(step); else resolve();
        };
        requestAnimationFrame(step);
      });

      if (bgmUrl && CELL_CATALOG[floor.cellId]?.bgm?.url !== bgmUrl) _syncCellBgm(null);
      _unloadCurrentCell();
      const { manifest, build, source, envRT, resolvedMood, loadMs } = await _constructCell(floor.cellId, floor.mood);
      cellMount.add(build.group);
      if (envRT && scene) {
        scene.environment = envRT.texture;
        activeEnvRT = envRT;
      }
      await _precompile(build.group);
      await dialPromise;

      // Commit target floor & chime
      elevatorMoving = false;
      elevator.setDial(floor.angle, floor.label, false);
      _playChime(784, 0.55, 0.075);
      setTimeout(() => _playChime(1046.5, 0.65, 0.055), 110);
      await _sleep(260);

      // Slide doors open
      const openStart = performance.now();
      await new Promise((resolve) => {
        const step = () => {
          const f = Math.min(1, (performance.now() - openStart) / 420);
          elevator.setDoors(_easeInOut(f));
          if (f < 1) requestAnimationFrame(step); else resolve();
        };
        requestAnimationFrame(step);
      });

      // Reveal target cell facing straight out from elevator landing
      elevator.group.visible = false;
      cellMount.visible = true;
      inElevator = false;

      activeCellId = floor.cellId;
      activeManifest = manifest;
      activeBuild = build;
      activeMood = resolvedMood;
      currentFloorY = 0;

      _applyEnv(build.env);
      _syncPersistentCoreRigs(manifest);
      _rebuildInteractiveList(build, manifest);

      const exitPose = floor.cellId === 'central-atrium'
        ? { pos: [2.9, EYE_H, 7.1], yaw: 0 }
        : manifest.spawn;
      _setCameraPose(camera, exitPose.pos, exitPose.yaw, 0);

      const state = _buildPaintState();
      for (const ds of build.dynamicScreens) paintDynamicScreen(ds, performance.now() * 0.001, state);

      stats = {
        cellId: floor.cellId,
        source,
        tris: _countTriangles(build.group),
        loadMs,
        lastDisposed: stats.lastDisposed,
        swaps: stats.swaps + 1,
      };
      _log(`elevator -> ${floor.label} ${manifest.name} (${source}, ${loadMs} ms)`);
      _tuneAmbientAudio(manifest.audioProfile);
      _syncCellBgm(manifest.bgm || null);
      if (typeof onCellChanged === 'function') onCellChanged(manifest, stats, resolvedMood);
    } finally {
      inElevator = false;
      elevatorMoving = false;
      elevator.group.visible = false;
      cellMount.visible = true;
      transitioning = false;
      if (typeof onAfterElevator === 'function') onAfterElevator();
      else _el('lock-screen')?.classList.remove('hidden');
    }
  }

  /**
   * Pattern C — Close-Focus Push for seamless skyline mood / altitude swaps.
   */
  async function setMood(nextMood) {
    if (!activeBuild || typeof activeBuild.setMood !== 'function' || transitioning) return;
    if (nextMood === activeMood) return;
    transitioning = true;
    const camera = getCamera();
    baseFov = (typeof getBaseFov === 'function' && Number(getBaseFov())) || 70;
    const savedQuat = camera ? camera.quaternion.clone() : null;
    try {
      const focusPt = activeBuild.sageAnchor?.worldFocus || null;
      _playChime(440, 0.3, 0.04);
      await _animateFocusToward(focusPt, Math.max(46, baseFov - 22), 260);
      _showVeil('focus', activeManifest, '', null);
      await _sleep(150);

      activeMood = nextMood;
      const nextEnv = activeBuild.setMood(nextMood);
      if (nextEnv) _applyEnv(nextEnv);
      if (activeCellId === 'observatory-deck') {
        _tuneAmbientAudio(nextMood === 'rooftop' ? 'city' : 'dome');
      }
      if (typeof onCellChanged === 'function') onCellChanged(activeManifest, stats, activeMood);
      _log(`mood -> ${activeCellId}:${nextMood}`);

      await _sleep(100);
      _hideVeil();
      if (camera && savedQuat) {
        const fromQ = camera.quaternion.clone();
        const fromF = camera.fov;
        const t0 = performance.now();
        await new Promise((resolve) => {
          const step = () => {
            const f = Math.min(1, (performance.now() - t0) / 300);
            const e = _easeInOut(f);
            camera.fov = fromF + (baseFov - fromF) * e;
            camera.quaternion.copy(fromQ).slerp(savedQuat, e);
            camera.updateProjectionMatrix();
            if (f < 1) requestAnimationFrame(step); else resolve();
          };
          requestAnimationFrame(step);
        });
      }
      const moodLabel = activeManifest?.moods?.find((m) => m.id === nextMood)?.label || nextMood;
      if (showToast) showToast(`${activeManifest.name} · ${moodLabel}`, 'info');
    } finally {
      transitioning = false;
    }
  }

  function cycleMood(dir = 1) {
    const moods = activeManifest?.moods || [];
    if (!moods.length) return;
    const idx = Math.max(0, moods.findIndex((m) => m.id === activeMood));
    const next = moods[(idx + (dir >= 0 ? 1 : -1) + moods.length) % moods.length];
    if (next) setMood(next.id);
  }

  function _buildPaintState() {
    const ext = typeof getState === 'function' ? getState() : {};
    const sb = typeof getSageBrowser === 'function' ? getSageBrowser() : null;
    return {
      ...ext,
      cell: activeManifest,
      mood: activeMood,
      stats,
      worldsInstalled: installedModels,
      sageStatus: sb && sb.getStatus ? sb.getStatus() : {},
      eventLog,
    };
  }

  function resolveMove(camera, dx, dz, radius, dt, eyeOffset = 0) {
    if (!activeBuild) return 0;
    const res = resolveCellMovement(
      camera.position.x, camera.position.z, dx, dz, radius,
      activeBuild.bounds, activeBuild.obstacles, activeBuild.floorZones
    );
    camera.position.x = res.x;
    camera.position.z = res.z;
    currentFloorY += (res.floorY - currentFloorY) * Math.min(1, (dt || 0.016) * 10);
    camera.position.y = currentFloorY + EYE_H + (Number.isFinite(eyeOffset) ? eyeOffset : 0);
    return currentFloorY;
  }

  function refreshToolScreens() {
    if (!activeBuild?.toolScreens) return;
    for (const ts of activeBuild.toolScreens) ts.refresh();
  }

  function notifyEvent(ev) {
    _log(`event: ${ev}`);
    if (activeBuild && typeof activeBuild.onEvent === 'function') activeBuild.onEvent(ev);
  }

  function update(dt, t, aimedObject) {
    if (inElevator) {
      elevator.update(t, elevatorMoving);
      return;
    }
    if (!activeBuild) return;
    const state = _buildPaintState();
    if (typeof activeBuild.update === 'function') activeBuild.update(dt, t, state);

    // Adaptive refresh cadence: boost the screen the user is aiming at, throttle the rest
    for (const ds of activeBuild.dynamicScreens) {
      ds.elapsed = (ds.elapsed || 0) + dt;
      const aimed = aimedObject && aimedObject === ds.mesh;
      const interval = aimed ? Math.min(ds.updateInterval, 0.08) : ds.updateInterval;
      if (ds.elapsed >= interval) {
        ds.elapsed = 0;
        paintDynamicScreen(ds, t, state);
      }
    }
  }

  function onAudioReady() {
    if (activeManifest) _tuneAmbientAudio(activeManifest.audioProfile);
    if (bgmPendingGesture && bgmUrl) _attemptBgmPlay(true);
    _applyBgmVolume();
  }

  function restoreEnvForFps() {
    if (activeBuild?.env) _applyEnv(activeBuild.env);
  }

  function getWorldsList() {
    return CELL_ORDER.map((cid) => ({
      manifest: CELL_CATALOG[cid],
      installed: worldsIndex.get(cid) || null,
    }));
  }

  return {
    refreshWorldsIndex,
    goTo,
    openElevatorPicker,
    closeElevatorPicker,
    rideElevatorTo,
    setMood,
    cycleMood,
    resolveMove,
    refreshToolScreens,
    notifyEvent,
    update,
    onAudioReady,
    syncAudioVolume,
    restoreEnvForFps,
    isTransitioning: () => transitioning,
    isElevatorOpen: () => Boolean(_el('elevator-modal')?.classList.contains('open')),
    getActiveCellId: () => activeCellId,
    getActiveManifest: () => activeManifest,
    getActiveMood: () => activeMood,
    getStats: () => ({ ...stats }),
    getWorldsList,
    getEventLog: () => [...eventLog],
  };
}

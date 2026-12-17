/**
 * sage_browser_monitor.js — Multi-input 3D wall monitor for Sage in /3d.
 *
 * Mounted on the Central Hub wall (x=2.90, y=1.68, z=-4.385, 16:9). Treats the
 * screen like a real standalone monitor with three switchable inputs instead of
 * spinning up a full browser engine for everything:
 *
 *   1. MEDIA  — Smooth 60 fps THREE.VideoTexture + synced Web Audio 3D spatial
 *               sound (HRTF PannerNode anchored to the wall mesh) for YouTube
 *               (via yt-dlp), direct video/audio URLs, local files (zero-upload
 *               Pick File / drag-and-drop or loopback path), plus a built-in
 *               offline procedural Test Signal & audio visualizer.
 *   2. READER — Lightweight lynx / built-in stdlib HTML-to-text browser (<1 MB
 *               RAM) rendered onto a crisp Lumen-dark terminal canvas with
 *               clickable [N] links, digit-jump + Enter, scrolling, and history.
 *   3. WEB    — Full isolated headless Chromium/Edge CDP browser (lazy-started,
 *               0 idle RAM until woken) with direct 3D raycast UV input, paste,
 *               and live DOM semantic view.
 */

import * as THREE from 'three';
import { escapeHtml } from '/static/js/file_galaxy_core.js';

const MONITOR = {
  x: 2.90,
  y: 1.68,
  z: -4.385,
  rotY: 0,
  screenW: 2.08,
  screenH: 1.17,
  bezelPadX: 0.045,
  bezelPadTop: 0.045,
  bezelPadBottom: 0.068,
  bezelD: 0.042,
  focusDist: 1.245,
  interactDist: 4.0,
  defaultW: 1280,
  defaultH: 720,
};

const MEDIA_EXT_RE = /\.(mp4|m4v|webm|ogv|ogg|opus|mov|mkv|avi|ts|m2ts|flv|wmv|wma|m4b|alac|aiff|mpg|mpeg|3gp|vob|rmvb|mp3|wav|m4a|flac|aac|m3u8|mpd)(?:[?#]|$)/i;
const MEDIA_HOST_RE = /^(?:https?:\/\/)?(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be|youtube-nocookie\.com|vimeo\.com|twitch\.tv|soundcloud\.com|dailymotion\.com|bilibili\.com|bandcamp\.com|rumble\.com|odysee\.com|kick\.com|mixcloud\.com|tiktok\.com)(?:\/|$)/i;
const LOCAL_PATH_RE = /^(?:[a-zA-Z]:[\\/]|\/|~\/)/;
const MEDIA_ENGINE_CYCLE = ['auto', 'ffmpeg', 'mpv', 'stream'];

const CHANNEL_ACCENT = {
  media: 0xe8ae54,
  reader: 0x5cd0e8,
  web: 0x7aa2f7,
};

const READER_OFFLINE_HOME = {
  url: 'sage://home',
  title: 'Sage Reader Home',
  engine: 'reader',
  text: [
    '# SAGE MONITOR — READER CHANNEL',
    '',
    'Lightweight terminal/text browser built straight into the 3D Command Center.',
    'Zero browser processes, <1 MB RAM, and instant numbered links for Sage.',
    '',
    '## Local-Only Session',
    '',
    '  • Remote HTML fetching activates automatically when running Artemis.exe',
    '    or launch.py on 127.0.0.1 (or python sage_browser.py locally).',
    '  • Right now, switch to MEDIA to play the live Test Signal (with 3D spatial',
    '    sound) or open/drop any local video or audio file straight onto the wall.',
    '',
    '## Controls',
    '',
    '  • Ctrl+L — Address bar (try sage://signal or paste a YouTube URL locally)',
    '  • Wheel / ↑ ↓ / PgUp / PgDn — Scroll page',
    '  • Click any [N] link (or type its number + Enter) — Follow link',
    '  • ESC — Step back from monitor',
  ].join('\n'),
  links: [],
  elements: [],
};

function _easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

function _fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
  return `${m}:${String(r).padStart(2, '0')}`;
}

function _isMediaInput(raw) {
  const s = String(raw || '').trim();
  if (!s) return false;
  if (/^(?:ytsearch1?:|scsearch:|sage:\/\/signal$)/i.test(s)) return true;
  if (MEDIA_HOST_RE.test(s)) return true;
  if (MEDIA_EXT_RE.test(s)) return true;
  if (LOCAL_PATH_RE.test(s) && MEDIA_EXT_RE.test(s.replace(/^"|"$/g, ''))) return true;
  return false;
}

function _cdpModifiers(e) {
  let m = 0;
  if (e.altKey) m |= 1;
  if (e.ctrlKey) m |= 2;
  if (e.metaKey) m |= 4;
  if (e.shiftKey) m |= 8;
  return m;
}

function _mouseButtonName(btn) {
  if (btn === 0) return 'left';
  if (btn === 1) return 'middle';
  if (btn === 2) return 'right';
  return 'none';
}

function _drawRoundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

export function createSageBrowserMonitor(deps) {
  const {
    apiBase,
    getScene,
    getParent,
    getCamera,
    getRenderer,
    getControls,
    interactiveObjects,
    moveState,
    getMode,
    showToast,
    playInteractSound,
    onClosed,
  } = deps;

  let vpW = MONITOR.defaultW;
  let vpH = MONITOR.defaultH;

  // Offscreen backing canvas mirrored to CanvasTexture & optional 1:1 stage
  const texCanvas = document.createElement('canvas');
  texCanvas.width = vpW;
  texCanvas.height = vpH;
  const texCtx = texCanvas.getContext('2d', { alpha: false });

  // 3D objects
  let monitorGroup = null;
  let screenMesh = null;
  let screenMat = null;
  let screenTex = null;
  let videoTex = null;
  let ledMat = null;
  let bounceLight = null;
  const pointerRay = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const _fwdVec = new THREE.Vector3();
  const _upVec = new THREE.Vector3();

  // DOM elements
  let elBar = null;
  let elUrl = null;
  let elBack = null;
  let elFwd = null;
  let elReload = null;
  let elHome = null;
  let elDot = null;
  let elStatus = null;
  let elTextBtn = null;
  let elExpandBtn = null;
  let elPowerBtn = null;
  let elCloseBtn = null;
  let elHint = null;
  let elWake = null;
  let elWakeTitle = null;
  let elWakeSub = null;
  let elWakeBtn = null;
  let elWakeAltBtn = null;
  let elStage = null;
  let elStageCanvas = null;
  let stageCtx = null;
  let elDrawer = null;
  let elDrawerMeta = null;
  let elDrawerText = null;
  let elDrawerElements = null;
  let elDrawerRefresh = null;
  let elDrawerClose = null;
  let elChBtns = {};
  let elMediaFile = null;
  let elMediaBar = null;
  let elMPlay = null;
  let elMTime = null;
  let elMScrub = null;
  let elMDur = null;
  let elMMute = null;
  let elMVol = null;
  let elMEngine = null;
  let elMSpatial = null;
  let elMSnap = null;
  let elMFile = null;
  let elMStop = null;

  // Core UI state
  let initialized = false;
  let opened = false;
  let expanded = false;
  let drawerOpen = false;
  let channel = 'media'; // 'media' | 'reader' | 'web'

  // Channel 3: WEB state
  let waking = false;
  let hasLiveFrame = false;
  let lastState = {
    enabled: false,
    available: false,
    mode: 'embedded',
    engine: 'none',
    engine_name: 'Checking…',
    running: false,
    loading: false,
    url: 'sage://home',
    title: 'Sage Monitor',
    can_go_back: false,
    can_go_forward: false,
    width: vpW,
    height: vpH,
    last_error: null,
    reason: 'Checking monitor service…',
    tools: { ytdlp: false, mpv: false, ffmpeg: false, lynx: false },
  };
  let ws = null;
  let wsReconnectTimer = null;
  let wsBackoffMs = 1000;
  let decoding = false;
  let pendingBlob = null;
  let lastMoveSent = 0;

  // Channel 2: READER state
  let readerPage = null;
  let readerLoading = false;
  let readerError = null;
  let readerLines = [];
  let readerScroll = 0; // line index
  let readerHitboxes = []; // [{ x, y, w, h, id, url }]
  let readerHistory = [];
  let readerHistIdx = -1;
  let readerDigitBuf = '';
  let readerDigitTimer = null;

  // Channel 1: MEDIA state
  let mediaMode = 'idle'; // 'idle' | 'video' | 'signal'
  let mediaLoading = false;
  let mediaError = null;
  let mediaFailedUrl = null;
  let mediaAllowWebFallback = false;
  let mediaEnginePref = 'auto'; // 'auto' | 'ffmpeg' | 'mpv' | 'stream'
  let mediaSeekOffset = 0;
  let mediaFallbackAttempt = 0;
  let mediaLoadSeq = 0;
  let mediaItem = null; // { title, uploader, source_url, is_audio_only, engine, is_local_blob, has_transcript, chapters }
  let mediaAudioOnly = false;
  let mediaPlaying = false;
  let mediaMuted = false;
  let mediaVolume = 0.72;
  let mediaSpatial = true;
  let mediaScrubbing = false;
  let mediaObjectUrl = null;
  let videoEl = null;
  let videoReady = false;
  let mediaStatePushTs = 0;
  let animAccum = 0;
  let signalElapsed = 0;
  let signalPulseTimer = 0;
  let signalStep = 0;

  // Web Audio spatial graph (lazy on user interaction)
  let audioCtx = null;
  let masterGain = null;
  let pannerNode = null;
  let pannerGain = null;
  let stereoGain = null;
  let analyser = null;
  let freqData = null;
  let timeData = null;
  let videoAudioAttached = false;
  let signalNodes = null; // { oscs, gain, lfo }

  // Camera glide animation state
  const focusPos = new THREE.Vector3(MONITOR.x, MONITOR.y, MONITOR.z + MONITOR.focusDist);
  const focusQuat = new THREE.Quaternion();
  let savedPos = null;
  let savedQuat = null;
  let glide = null;

  // ── 3D texture & geometry ──────────────────────────────────────────────

  function _createScreenTexture() {
    const tex = new THREE.CanvasTexture(texCanvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    const renderer = getRenderer();
    if (renderer && renderer.capabilities) {
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    }
    return tex;
  }

  function _syncScreenSurface() {
    if (!screenMat) return;
    const useVideo = channel === 'media' && mediaMode === 'video' && !mediaAudioOnly && videoReady && videoTex;
    const targetMap = useVideo ? videoTex : screenTex;
    if (screenMat.map !== targetMap) {
      screenMat.map = targetMap;
      screenMat.needsUpdate = true;
    }
  }

  function _flushCanvas() {
    if (screenTex) screenTex.needsUpdate = true;
    if (expanded && stageCtx && screenMat && screenMat.map === screenTex) {
      stageCtx.drawImage(texCanvas, 0, 0, vpW, vpH);
    }
  }

  function _resizeBacking(w, h) {
    const nw = Math.max(640, Math.min(1920, Number(w) || MONITOR.defaultW));
    const nh = Math.max(360, Math.min(1080, Number(h) || MONITOR.defaultH));
    if (nw === vpW && nh === vpH) return;
    vpW = nw;
    vpH = nh;
    texCanvas.width = vpW;
    texCanvas.height = vpH;
    if (elStageCanvas) {
      elStageCanvas.width = vpW;
      elStageCanvas.height = vpH;
    }
    if (screenTex && screenMat) {
      const wasUsingScreen = screenMat.map === screenTex;
      screenTex.dispose();
      screenTex = _createScreenTexture();
      if (wasUsingScreen) {
        screenMat.map = screenTex;
        screenMat.needsUpdate = true;
      }
    }
    _redrawActiveCanvas();
  }

  function _makeNameplateTexture() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 56;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#181a20';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = 'rgba(212, 197, 169, 0.35)';
    ctx.lineWidth = 2;
    ctx.strokeRect(2, 2, c.width - 4, c.height - 4);
    ctx.fillStyle = '#d4c5a9';
    ctx.font = '600 19px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('SAGE  ·  MULTI-INPUT MONITOR', c.width / 2, c.height / 2 + 1);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  function _buildMonitor() {
    const scene = getScene();
    if (!scene) return;

    monitorGroup = new THREE.Group();
    monitorGroup.name = 'SageBrowserMonitor';
    monitorGroup.position.set(MONITOR.x, MONITOR.y, MONITOR.z);
    monitorGroup.rotation.y = MONITOR.rotY;

    const outerW = MONITOR.screenW + MONITOR.bezelPadX * 2;
    const outerH = MONITOR.screenH + MONITOR.bezelPadTop + MONITOR.bezelPadBottom;
    const bezelOffsetY = (MONITOR.bezelPadTop - MONITOR.bezelPadBottom) / 2;

    const bezel = new THREE.Mesh(
      new THREE.BoxGeometry(outerW, outerH, MONITOR.bezelD),
      new THREE.MeshStandardMaterial({ color: 0x13151b, roughness: 0.34, metalness: 0.62 })
    );
    bezel.position.set(0, bezelOffsetY, 0);
    bezel.castShadow = true;
    bezel.receiveShadow = true;
    monitorGroup.add(bezel);

    const rim = new THREE.Mesh(
      new THREE.BoxGeometry(outerW + 0.012, outerH + 0.012, MONITOR.bezelD - 0.012),
      new THREE.MeshStandardMaterial({ color: 0x4b4438, roughness: 0.4, metalness: 0.72 })
    );
    rim.position.set(0, bezelOffsetY, -0.006);
    monitorGroup.add(rim);

    const bracket = new THREE.Mesh(
      new THREE.BoxGeometry(0.62, 0.32, 0.04),
      new THREE.MeshStandardMaterial({ color: 0x262932, roughness: 0.45, metalness: 0.7 })
    );
    bracket.position.set(0, bezelOffsetY, -MONITOR.bezelD / 2 - 0.018);
    monitorGroup.add(bracket);

    // toneMapped: false + soft 0xd4d8e2 caps luminance below UnrealBloomPass threshold (0.85)
    screenTex = _createScreenTexture();
    screenMat = new THREE.MeshBasicMaterial({
      map: screenTex,
      color: 0xd4d8e2,
      toneMapped: false,
    });
    screenMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(MONITOR.screenW, MONITOR.screenH),
      screenMat
    );
    screenMesh.position.set(0, 0, MONITOR.bezelD / 2 + 0.002);
    screenMesh.name = 'SageBrowserScreen';
    screenMesh.userData = {
      type: 'sage-browser',
      label: "Sage's Wall Monitor",
      interactDist: MONITOR.interactDist,
    };
    monitorGroup.add(screenMesh);
    interactiveObjects.push(screenMesh);

    ledMat = new THREE.MeshBasicMaterial({ color: CHANNEL_ACCENT.media, toneMapped: false });
    const led = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.010, 0.006), ledMat);
    led.position.set(0, -MONITOR.screenH / 2 - MONITOR.bezelPadBottom / 2, MONITOR.bezelD / 2 + 0.003);
    monitorGroup.add(led);

    const npTex = _makeNameplateTexture();
    const nameplate = new THREE.Mesh(
      new THREE.PlaneGeometry(0.96, 0.105),
      new THREE.MeshStandardMaterial({
        map: npTex,
        emissive: 0xffffff,
        emissiveMap: npTex,
        emissiveIntensity: 0.16,
        roughness: 0.7,
        metalness: 0.2,
      })
    );
    nameplate.position.set(0, outerH / 2 + bezelOffsetY + 0.095, -0.008);
    monitorGroup.add(nameplate);

    bounceLight = new THREE.PointLight(0xe8ae54, 0.09, 4.0, 2);
    bounceLight.position.set(0, 0, 0.30);
    monitorGroup.add(bounceLight);

    const parent = (typeof getParent === 'function' && getParent()) || scene;
    parent.add(monitorGroup);
    _redrawActiveCanvas();
  }

  // ── Web Audio 3D spatial sound graph ───────────────────────────────────

  function _ensureAudioGraph() {
    if (audioCtx) {
      if (audioCtx.state === 'suspended') {
        audioCtx.resume().catch(() => {});
      }
      return true;
    }
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return false;
    try {
      audioCtx = new Ctor();
      masterGain = audioCtx.createGain();
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.8;
      freqData = new Uint8Array(analyser.frequencyBinCount);
      timeData = new Uint8Array(analyser.fftSize);

      pannerGain = audioCtx.createGain();
      stereoGain = audioCtx.createGain();

      masterGain.connect(analyser);
      analyser.connect(stereoGain);
      stereoGain.connect(audioCtx.destination);

      if (typeof audioCtx.createPanner === 'function') {
        pannerNode = audioCtx.createPanner();
        pannerNode.panningModel = 'HRTF';
        pannerNode.distanceModel = 'inverse';
        pannerNode.refDistance = 2.1;
        pannerNode.maxDistance = 18.0;
        pannerNode.rolloffFactor = 1.2;
        if (pannerNode.positionX) {
          pannerNode.positionX.value = MONITOR.x;
          pannerNode.positionY.value = MONITOR.y;
          pannerNode.positionZ.value = MONITOR.z;
        } else if (typeof pannerNode.setPosition === 'function') {
          pannerNode.setPosition(MONITOR.x, MONITOR.y, MONITOR.z);
        }
        analyser.connect(pannerGain);
        pannerGain.connect(pannerNode);
        pannerNode.connect(audioCtx.destination);
      }
      _applyAudioGainAndRouting();
      return true;
    } catch {
      audioCtx = null;
      return false;
    }
  }

  function _applyAudioGainAndRouting() {
    const vol = mediaMuted ? 0 : Math.max(0, Math.min(1, mediaVolume));
    if (audioCtx && masterGain && pannerGain && stereoGain) {
      const now = audioCtx.currentTime;
      masterGain.gain.setTargetAtTime(vol, now, 0.02);
      const use3d = Boolean(mediaSpatial && pannerNode);
      pannerGain.gain.setTargetAtTime(use3d ? 1 : 0, now, 0.03);
      stereoGain.gain.setTargetAtTime(use3d ? 0 : 1, now, 0.03);
    }
    if (videoEl) {
      if (videoAudioAttached) {
        videoEl.muted = false;
        videoEl.volume = 1;
      } else {
        videoEl.muted = mediaMuted;
        videoEl.volume = vol;
      }
    }
  }

  function _updateAudioListener() {
    if (!audioCtx || audioCtx.state !== 'running') return;
    const camera = getCamera();
    if (!camera) return;
    const l = audioCtx.listener;
    if (!l) return;
    _fwdVec.set(0, 0, -1).applyQuaternion(camera.quaternion);
    _upVec.set(0, 1, 0).applyQuaternion(camera.quaternion);
    if (l.positionX) {
      l.positionX.value = camera.position.x;
      l.positionY.value = camera.position.y;
      l.positionZ.value = camera.position.z;
      l.forwardX.value = _fwdVec.x;
      l.forwardY.value = _fwdVec.y;
      l.forwardZ.value = _fwdVec.z;
      l.upX.value = _upVec.x;
      l.upY.value = _upVec.y;
      l.upZ.value = _upVec.z;
    } else if (typeof l.setPosition === 'function') {
      l.setPosition(camera.position.x, camera.position.y, camera.position.z);
      l.setOrientation(_fwdVec.x, _fwdVec.y, _fwdVec.z, _upVec.x, _upVec.y, _upVec.z);
    }
  }

  // ── Channel 1: MEDIA (VideoTexture + offline Test Signal) ──────────────

  function _ensureVideoElement() {
    if (videoEl) return videoEl;
    videoEl = document.createElement('video');
    videoEl.crossOrigin = 'anonymous';
    videoEl.playsInline = true;
    videoEl.preload = 'auto';
    videoEl.style.display = 'none';
    document.body.appendChild(videoEl);

    videoTex = new THREE.VideoTexture(videoEl);
    videoTex.colorSpace = THREE.SRGBColorSpace;
    videoTex.minFilter = THREE.LinearFilter;
    videoTex.magFilter = THREE.LinearFilter;
    videoTex.generateMipmaps = false;

    videoEl.addEventListener('loadedmetadata', () => {
      if (videoEl.videoWidth === 0 && videoEl.videoHeight === 0 && mediaItem) {
        mediaAudioOnly = true;
      }
      _updateMediaBar();
    });
    videoEl.addEventListener('canplay', () => {
      videoReady = true;
      mediaLoading = false;
      _syncScreenSurface();
      _updateHardwareAndChrome();
      // Sync active engine badge in case the server auto-fell back (e.g. ffmpeg -> mpv)
      // before emitting the first chunk.
      const tok = mediaItem && !mediaItem.is_local_blob ? mediaItem.token : null;
      const seq = mediaLoadSeq;
      if (tok && lastState.enabled) {
        _api('/api/browser/media/status').then((st) => {
          if (seq !== mediaLoadSeq || !mediaItem || mediaItem.token !== tok) return;
          if (st?.active) {
            mediaItem = { ...mediaItem, ...st.active, is_local_blob: false };
            _updateHardwareAndChrome();
          }
        }).catch(() => {});
      }
    });
    videoEl.addEventListener('play', () => {
      mediaPlaying = true;
      mediaLoading = false;
      _updateHardwareAndChrome();
    });
    videoEl.addEventListener('pause', () => {
      mediaPlaying = false;
      _updateHardwareAndChrome();
    });
    videoEl.addEventListener('ended', () => {
      mediaPlaying = false;
      _updateHardwareAndChrome();
    });
    videoEl.addEventListener('error', () => {
      if (mediaMode !== 'video' || !videoEl || !videoEl.getAttribute('src')) return;
      _handleVideoError(mediaLoadSeq);
    });
    return videoEl;
  }

  function _attachVideoToAudioGraph() {
    if (videoAudioAttached || !videoEl) return;
    if (!_ensureAudioGraph()) return;
    try {
      const src = audioCtx.createMediaElementSource(videoEl);
      src.connect(masterGain);
      videoAudioAttached = true;
      _applyAudioGainAndRouting();
    } catch {
      videoAudioAttached = false;
      _applyAudioGainAndRouting();
    }
  }

  function _stopSignalAudio() {
    if (!signalNodes) return;
    const nodes = signalNodes;
    signalNodes = null;
    try {
      if (audioCtx && nodes.gain) {
        nodes.gain.gain.setTargetAtTime(0.0001, audioCtx.currentTime, 0.04);
      }
      setTimeout(() => {
        for (const o of nodes.oscs || []) {
          try { o.stop(); o.disconnect(); } catch {}
        }
        try { nodes.lfo?.stop(); nodes.lfo?.disconnect(); } catch {}
        try { nodes.gain?.disconnect(); } catch {}
      }, 160);
    } catch {}
  }

  function _startSignalAudio() {
    _stopSignalAudio();
    if (!_ensureAudioGraph()) return;
    try {
      const now = audioCtx.currentTime;
      const g = audioCtx.createGain();
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.22, now + 0.6);

      const filter = audioCtx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 620;
      filter.Q.value = 1.2;

      const lfo = audioCtx.createOscillator();
      const lfoGain = audioCtx.createGain();
      lfo.frequency.value = 0.14;
      lfoGain.gain.value = 190;
      lfo.connect(lfoGain);
      lfoGain.connect(filter.frequency);
      lfo.start(now);

      // Warm D minor 9th ambient pad (D2, A2, F3, E4)
      const freqs = [73.42, 110.0, 174.61, 329.63];
      const oscs = freqs.map((f, i) => {
        const o = audioCtx.createOscillator();
        const og = audioCtx.createGain();
        o.type = i < 2 ? 'triangle' : 'sine';
        o.frequency.value = f;
        o.detune.value = (i - 1.5) * 3.5;
        og.gain.value = i < 2 ? 0.34 : 0.14;
        o.connect(og);
        og.connect(filter);
        o.start(now);
        return o;
      });

      filter.connect(g);
      g.connect(masterGain);
      signalNodes = { oscs, gain: g, lfo, filter };
    } catch {
      signalNodes = null;
    }
  }

  function _triggerSignalChime() {
    if (!audioCtx || audioCtx.state !== 'running' || !signalNodes || !masterGain) return;
    const scale = [293.66, 349.23, 440.0, 523.25, 659.25, 587.33]; // D minor pentatonic/9
    const freq = scale[signalStep % scale.length];
    signalStep += 1;
    try {
      const now = audioCtx.currentTime;
      const o = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(freq, now);
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.065, now + 0.04);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 1.45);
      o.connect(g);
      g.connect(masterGain);
      o.start(now);
      o.stop(now + 1.5);
    } catch {}
  }

  function _stopMedia({ notifyServer = false } = {}) {
    _stopSignalAudio();
    const wasServerItem = Boolean(mediaItem && !mediaItem.is_local_blob && mediaMode === 'video');
    mediaLoadSeq += 1;
    mediaMode = 'idle';
    mediaLoading = false;
    mediaError = null;
    mediaFailedUrl = null;
    mediaAllowWebFallback = false;
    mediaSeekOffset = 0;
    mediaFallbackAttempt = 0;
    mediaItem = null;
    mediaAudioOnly = false;
    mediaPlaying = false;
    videoReady = false;
    if (videoEl) {
      try {
        videoEl.pause();
        videoEl.removeAttribute('src');
        videoEl.load();
      } catch {}
    }
    if (mediaObjectUrl) {
      URL.revokeObjectURL(mediaObjectUrl);
      mediaObjectUrl = null;
    }
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    if (notifyServer && wasServerItem && lastState.enabled) {
      _api('/api/browser/media/stop', { method: 'POST', body: '{}' }).catch(() => {});
    }
  }

  function _startSignal() {
    _stopMedia();
    channel = 'media';
    mediaMode = 'signal';
    mediaPlaying = true;
    mediaAudioOnly = false;
    mediaError = null;
    mediaItem = {
      title: 'ARTEMIS Live Test Signal',
      uploader: 'Built-in offline broadcast',
      source_url: 'sage://signal',
      engine: 'signal',
      is_audio_only: false,
      is_local_blob: true,
      has_transcript: false,
      chapters: [],
    };
    signalElapsed = 0;
    signalPulseTimer = 0;
    _startSignalAudio();
    _syncStreamQuality();
    _syncScreenSurface();
    _drawMediaVisualizer(0.016);
    _updateHardwareAndChrome();
  }

  function _playLocalFile(file) {
    if (!file) return;
    _stopMedia();
    channel = 'media';
    const v = _ensureVideoElement();
    _attachVideoToAudioGraph();
    mediaObjectUrl = URL.createObjectURL(file);
    const isAudio = Boolean((file.type && file.type.startsWith('audio/')) || /\.(mp3|wav|ogg|opus|m4a|flac|aac)$/i.test(file.name));
    mediaMode = 'video';
    mediaAudioOnly = isAudio;
    mediaLoading = true;
    mediaError = null;
    mediaItem = {
      title: file.name.replace(/\.[^.]+$/, ''),
      uploader: 'Local file (browser direct · 0 upload)',
      source_url: file.name,
      engine: 'local-file',
      is_audio_only: isAudio,
      is_local_blob: true,
      has_transcript: false,
      chapters: [],
    };
    v.src = mediaObjectUrl;
    v.load();
    _applyAudioGainAndRouting();
    v.play().catch((err) => {
      if (err && err.name === 'NotAllowedError') {
        mediaPlaying = false;
        _updateHardwareAndChrome();
      }
    });
    _syncStreamQuality();
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
  }

  function _mediaDurationSec() {
    if (videoEl && Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
      return videoEl.duration + mediaSeekOffset;
    }
    if (mediaItem && Number.isFinite(Number(mediaItem.duration)) && Number(mediaItem.duration) > 0) {
      return Number(mediaItem.duration);
    }
    return 0;
  }

  function _mediaCurrentSec() {
    const cur = videoEl && Number.isFinite(videoEl.currentTime) ? videoEl.currentTime : 0;
    return Math.max(0, cur + mediaSeekOffset);
  }

  function _seekMedia(sec) {
    if (mediaMode !== 'video' || !videoEl || !Number.isFinite(sec)) return;
    const target = Math.max(0, sec);
    if (!mediaItem || mediaItem.is_local_blob || mediaItem.seekable !== false) {
      mediaSeekOffset = 0;
      videoEl.currentTime = target;
      return;
    }
    // Live-muxed ffmpeg / mpv fragmented MP4 streams seek via server-side ?t=
    mediaSeekOffset = target;
    mediaLoading = true;
    videoReady = false;
    const sep = mediaItem.stream_url.includes('?') ? '&' : '?';
    videoEl.src = `${apiBase}${mediaItem.stream_url}${sep}t=${target.toFixed(1)}&mode=${encodeURIComponent(mediaItem.kind || '')}&attempt=${mediaFallbackAttempt}`;
    videoEl.load();
    videoEl.play().catch(() => {});
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
  }

  function _tryOpenInWebFallback(url, reason) {
    if (!lastState.enabled || !lastState.available || !/^https?:\/\//i.test(String(url || ''))) return false;
    const shortReason = String(reason || 'stream error').slice(0, 110);
    _stopMedia({ notifyServer: true });
    channel = 'web';
    _syncStreamQuality();
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    if (showToast) showToast(`Media fallback (${shortReason}) — opening in Web.`, 'info');
    _navigateWeb(url);
    return true;
  }

  async function _handleVideoError(seq) {
    if (seq !== mediaLoadSeq || mediaMode !== 'video') return;
    const curItem = mediaItem;
    window.artemisReportDiagnostic?.('ERROR', 'media-playback', 'HTML5 media element failed', JSON.stringify({
      engine: curItem?.engine || 'unknown', mode: curItem?.kind || 'unknown',
      network_state: videoEl?.networkState, ready_state: videoEl?.readyState,
      media_error_code: videoEl?.error?.code || null,
      media_error_message: videoEl?.error?.message || '',
      source: curItem?.source_url || '',
    }));
    const canFallback = Boolean(curItem && !curItem.is_local_blob && curItem.token && lastState.enabled);
    if (canFallback && mediaFallbackAttempt < 4) {
      mediaFallbackAttempt += 1;
      mediaLoading = true;
      mediaPlaying = false;
      videoReady = false;
      _updateHardwareAndChrome();
      try {
        const resp = await fetch(`${apiBase}/api/browser/media/fallback`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token: curItem.token, reason: 'browser media decode/stream error' }),
        });
        if (seq !== mediaLoadSeq || mediaMode !== 'video') return;
        const data = await resp.json().catch(() => ({}));
        if (resp.ok && data?.ok && data?.item) {
          mediaItem = { ...mediaItem, ...data.item, is_local_blob: false };
          mediaAudioOnly = Boolean(mediaItem.is_audio_only);
          const sep = mediaItem.stream_url.includes('?') ? '&' : '?';
          const tPart = mediaSeekOffset > 0 ? `&t=${mediaSeekOffset.toFixed(1)}` : '';
          videoEl.src = `${apiBase}${mediaItem.stream_url}${sep}mode=${encodeURIComponent(mediaItem.kind)}&attempt=${mediaFallbackAttempt}${tPart}`;
          videoEl.load();
          videoEl.play().catch(() => {});
          if (showToast) showToast(`Retrying with ${mediaItem.engine}…`, 'info');
          _syncScreenSurface();
          _redrawActiveCanvas();
          _updateHardwareAndChrome();
          return;
        }
        const detail = data?.detail || data?.item?.last_error || 'Browser could not decode this media stream or codec.';
        const allowWeb = mediaAllowWebFallback;
        const srcUrl = curItem.source_url;
        mediaAllowWebFallback = false;
        if (allowWeb && _tryOpenInWebFallback(srcUrl, detail)) return;
        _showMediaFailure(detail, srcUrl);
        return;
      } catch {
        if (seq !== mediaLoadSeq || mediaMode !== 'video') return;
      }
    }
    const fallbackMsg = 'Browser could not decode this media stream or codec.';
    const allowWeb = mediaAllowWebFallback;
    const srcUrl = curItem?.source_url || null;
    mediaAllowWebFallback = false;
    if (allowWeb && _tryOpenInWebFallback(srcUrl, fallbackMsg)) return;
    _showMediaFailure(fallbackMsg, srcUrl);
  }

  function _showMediaFailure(message, failedUrl) {
    mediaLoadSeq += 1;
    if (videoEl) {
      try {
        videoEl.pause();
        videoEl.removeAttribute('src');
        videoEl.load();
      } catch {}
    }
    mediaMode = 'idle';
    mediaLoading = false;
    mediaPlaying = false;
    videoReady = false;
    mediaItem = null;
    mediaError = String(message || 'Could not play media.');
    mediaFailedUrl = /^https?:\/\//i.test(String(failedUrl || '')) ? String(failedUrl) : null;
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    if (showToast) showToast(mediaError, 'error');
  }

  function _applyServerMediaItem(item, { allowWebFallback = false } = {}) {
    if (!item || !item.stream_url) return;
    _stopMedia();
    mediaLoadSeq += 1;
    channel = 'media';
    const v = _ensureVideoElement();
    _attachVideoToAudioGraph();
    mediaMode = 'video';
    mediaAudioOnly = Boolean(item.is_audio_only);
    mediaLoading = true;
    mediaError = null;
    mediaFailedUrl = null;
    mediaAllowWebFallback = Boolean(allowWebFallback);
    mediaSeekOffset = 0;
    mediaFallbackAttempt = 0;
    mediaItem = { ...item, is_local_blob: false };
    v.src = `${apiBase}${item.stream_url}`;
    v.load();
    _applyAudioGainAndRouting();
    v.play().catch((err) => {
      if (err && err.name === 'NotAllowedError') {
        mediaPlaying = false;
        _updateHardwareAndChrome();
        if (showToast) showToast('Click Play (or Space) to start media with audio.', 'info');
      }
    });
    _syncStreamQuality();
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
  }

  async function _loadMediaUrl(rawUrl, { allowWebFallback = false, allowNonMediaFallback = false } = {}) {
    const target = String(rawUrl || '').trim();
    if (!target) return;
    if (target.toLowerCase() === 'sage://signal') {
      _startSignal();
      return;
    }
    channel = 'media';
    if (!lastState.enabled) {
      mediaError = 'YouTube & server media streaming activates on local loopback (127.0.0.1). Use Pick File or Test Signal here.';
      mediaFailedUrl = null;
      _redrawActiveCanvas();
      _updateHardwareAndChrome();
      if (showToast) showToast(mediaError, 'info');
      return;
    }
    mediaLoading = true;
    mediaError = null;
    mediaFailedUrl = null;
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    try {
      const res = await _api('/api/browser/media/load', {
        method: 'POST',
        body: JSON.stringify({ url: target, broadcast: false, engine: mediaEnginePref }),
      });
      _applyServerMediaItem(res.item, { allowWebFallback });
    } catch (err) {
      mediaLoading = false;
      if (err?.status === 415 && allowNonMediaFallback) {
        channel = 'reader';
        _syncStreamQuality();
        _syncScreenSurface();
        _loadReader(target);
        return;
      }
      const normalizedHttp = /^https?:\/\//i.test(target)
        ? target
        : (MEDIA_HOST_RE.test(target) ? `https://${target}` : '');
      if (allowWebFallback && normalizedHttp && _tryOpenInWebFallback(normalizedHttp, err?.message)) {
        return;
      }
      mediaError = err.message;
      mediaFailedUrl = normalizedHttp || null;
      _redrawActiveCanvas();
      _updateHardwareAndChrome();
      if (showToast) showToast(err.message, 'error');
    }
  }

  function _toggleMediaPlay() {
    if (mediaMode === 'signal') {
      mediaPlaying = !mediaPlaying;
      if (mediaPlaying) _startSignalAudio();
      else _stopSignalAudio();
      _updateHardwareAndChrome();
      return;
    }
    if (mediaMode === 'video' && videoEl) {
      if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      if (videoEl.paused) {
        videoEl.play().catch(() => {});
      } else {
        videoEl.pause();
      }
      _updateHardwareAndChrome();
    }
  }

  function _applyMediaControl(msg) {
    const act = msg.action;
    if (act === 'stop') return _stopMedia();
    if (act === 'play') {
      if (mediaMode === 'signal' && !mediaPlaying) _toggleMediaPlay();
      else if (mediaMode === 'video' && videoEl && videoEl.paused) _toggleMediaPlay();
    } else if (act === 'pause') {
      if (mediaMode === 'signal' && mediaPlaying) _toggleMediaPlay();
      else if (mediaMode === 'video' && videoEl && !videoEl.paused) _toggleMediaPlay();
    } else if (act === 'toggle') {
      _toggleMediaPlay();
    } else if (act === 'seek' && mediaMode === 'video' && videoEl && Number.isFinite(Number(msg.value))) {
      _seekMedia(Math.max(0, Number(msg.value)));
    } else if (act === 'mute') {
      mediaMuted = true;
      _applyAudioGainAndRouting();
    } else if (act === 'unmute') {
      mediaMuted = false;
      _applyAudioGainAndRouting();
    } else if (act === 'volume' && Number.isFinite(Number(msg.value))) {
      mediaVolume = Math.max(0, Math.min(1, Number(msg.value)));
      _applyAudioGainAndRouting();
    }
    _updateMediaBar();
  }

  async function _captureMediaSnapshot() {
    if (!lastState.enabled || mediaMode === 'idle') {
      if (showToast) showToast(mediaMode === 'idle' ? 'Nothing playing to capture.' : 'Snapshots upload only on local loopback.', 'info');
      return;
    }
    try {
      const snapCanvas = document.createElement('canvas');
      snapCanvas.width = 960;
      snapCanvas.height = 540;
      const sctx = snapCanvas.getContext('2d');
      sctx.fillStyle = '#0e1017';
      sctx.fillRect(0, 0, 960, 540);
      if (mediaMode === 'video' && !mediaAudioOnly && videoEl && videoEl.readyState >= 2) {
        _drawLetterboxed(sctx, videoEl, 960, 540);
      } else {
        sctx.drawImage(texCanvas, 0, 0, 960, 540);
      }
      const blob = await new Promise((resolve) => snapCanvas.toBlob(resolve, 'image/jpeg', 0.84));
      if (!blob) return;
      const resp = await fetch(`${apiBase}/api/browser/media/snapshot`, {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      if (showToast) showToast('Captured still frame for Sage (/api/browser/media/snapshot).', 'success');
    } catch (err) {
      if (showToast) showToast(`Snapshot failed: ${err.message}`, 'error');
    }
  }

  function _drawLetterboxed(ctx, src, dw, dh) {
    const sw = src.videoWidth || src.width || dw;
    const sh = src.videoHeight || src.height || dh;
    const scale = Math.min(dw / sw, dh / sh);
    const rw = sw * scale;
    const rh = sh * scale;
    ctx.drawImage(src, (dw - rw) / 2, (dh - rh) / 2, rw, rh);
  }

  function _drawMediaVisualizer(dt) {
    if (!texCtx) return;
    const w = vpW;
    const h = vpH;
    const ctx = texCtx;

    if (mediaPlaying) {
      signalElapsed += dt;
      if (mediaMode === 'signal') {
        signalPulseTimer += dt;
        if (signalPulseTimer >= 1.65) {
          signalPulseTimer -= 1.65;
          _triggerSignalChime();
        }
      }
    }

    let bass = 0;
    const hasAudioData = Boolean(analyser && freqData && timeData && audioCtx && audioCtx.state === 'running');
    if (hasAudioData) {
      analyser.getByteFrequencyData(freqData);
      analyser.getByteTimeDomainData(timeData);
      for (let i = 0; i < 8; i++) bass += freqData[i];
      bass /= (8 * 255);
    } else if (mediaPlaying) {
      bass = 0.25 + 0.15 * Math.sin(signalElapsed * 2.1);
    }

    // Background obsidian gradient
    ctx.fillStyle = '#0d0f16';
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h * 0.42;
    const rad = Math.min(w, h) * (0.28 + bass * 0.12);
    const glow = ctx.createRadialGradient(cx, cy, 12, cx, cy, rad * 2.1);
    glow.addColorStop(0, `rgba(232,174,84,${(0.18 + bass * 0.16).toFixed(3)})`);
    glow.addColorStop(0.5, 'rgba(92,208,232,0.06)');
    glow.addColorStop(1, 'rgba(13,15,22,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);

    // Orbital ring
    ctx.save();
    ctx.translate(cx, cy);
    const t = signalElapsed;
    ctx.strokeStyle = 'rgba(212,197,169,0.22)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(0, 0, 128 + bass * 18, 0, Math.PI * 2);
    ctx.stroke();

    // Waveform ring
    ctx.beginPath();
    const pts = 96;
    for (let i = 0; i <= pts; i++) {
      const ang = (i / pts) * Math.PI * 2 - Math.PI / 2;
      let amp = 0;
      if (hasAudioData) {
        amp = (timeData[(i * 2) % timeData.length] - 128) / 128;
      } else if (mediaPlaying) {
        amp = Math.sin(ang * 5 + t * 2.4) * 0.18 + Math.cos(ang * 9 - t * 3.1) * 0.1;
      }
      const r = 104 + amp * 52 + bass * 16;
      const x = Math.cos(ang) * r;
      const y = Math.sin(ang) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    const ringGrad = ctx.createLinearGradient(-140, -140, 140, 140);
    ringGrad.addColorStop(0, '#e8ae54');
    ringGrad.addColorStop(0.5, '#5cd0e8');
    ringGrad.addColorStop(1, '#42d392');
    ctx.strokeStyle = ringGrad;
    ctx.lineWidth = 2.6;
    ctx.stroke();

    // Inner drifting Lissajous ribbon
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const u = (i / 120) * Math.PI * 2;
      const x = Math.sin(u * 2 + t * 0.7) * 48;
      const y = Math.sin(u * 3 + t * 1.05) * 48;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = 'rgba(242,237,225,0.42)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();

    // 48-bar spectrum
    const bars = 48;
    const barAreaW = w * 0.72;
    const barX0 = (w - barAreaW) / 2;
    const barGap = 5;
    const barW = (barAreaW - barGap * (bars - 1)) / bars;
    const baseY = h - 108;
    for (let i = 0; i < bars; i++) {
      let val = 0.04;
      if (hasAudioData) {
        val = Math.max(0.04, freqData[i + 1] / 255);
      } else if (mediaPlaying) {
        val = 0.08 + 0.34 * Math.abs(Math.sin(t * 2.0 + i * 0.28)) * (1 - i / (bars * 1.4));
      }
      const bh = val * 116;
      const mix = i / (bars - 1);
      ctx.fillStyle = mix < 0.5 ? 'rgba(232,174,84,0.78)' : (mix < 0.8 ? 'rgba(92,208,232,0.78)' : 'rgba(66,211,146,0.78)');
      ctx.fillRect(barX0 + i * (barW + barGap), baseY - bh, barW, bh);
    }

    // Subtle scanlines
    ctx.fillStyle = 'rgba(0,0,0,0.14)';
    for (let y = 0; y < h; y += 4) ctx.fillRect(0, y, w, 1);

    // Header overlay
    ctx.strokeStyle = 'rgba(232,174,84,0.22)';
    ctx.lineWidth = 2;
    ctx.strokeRect(20, 20, w - 40, h - 40);

    const badgeText = mediaPlaying ? '● ON AIR  ·  CH-1 MEDIA' : '❚❚ PAUSED  ·  CH-1 MEDIA';
    ctx.font = '600 16px "Cascadia Code", "Consolas", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = mediaPlaying ? '#e8ae54' : '#9aa3b8';
    ctx.fillText(badgeText, 44, 52);

    const audioLabel = mediaMuted ? 'AUDIO MUTED' : (mediaSpatial && pannerNode ? '3D SPATIAL · HRTF' : 'STEREO');
    const tc = mediaMode === 'signal'
      ? `${_fmtTime(signalElapsed)}.${Math.floor((signalElapsed % 1) * 10)}`
      : `${_fmtTime(_mediaCurrentSec())} / ${_mediaDurationSec() > 0 ? _fmtTime(_mediaDurationSec()) : 'LIVE'}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = 'rgba(218,224,236,0.75)';
    ctx.fillText(`${audioLabel}   ·   ${tc}`, w - 44, 52);

    // Title & subtitle
    ctx.textAlign = 'center';
    ctx.fillStyle = '#f2ede1';
    ctx.font = '600 32px "Segoe UI", system-ui, sans-serif';
    ctx.fillText(String(mediaItem?.title || 'Media').slice(0, 62), cx, h - 72);

    ctx.fillStyle = 'rgba(205,212,226,0.62)';
    ctx.font = '400 16px "Segoe UI", system-ui, sans-serif';
    const sub = mediaMode === 'signal'
      ? 'Step back & walk around the room to hear 3D positional sound  ·  Paste a YouTube URL or drop any video file'
      : `${mediaItem?.uploader || mediaItem?.engine || 'Audio'}  ·  Press M to mute  ·  Space to pause`;
    ctx.fillText(sub, cx, h - 42);

    if (bounceLight) {
      bounceLight.color.setHex(CHANNEL_ACCENT.media);
      bounceLight.intensity = 0.14 + bass * 0.22;
    }

    _flushCanvas();
  }

  // ── Channel 2: READER (lynx / stdlib HTML text canvas) ─────────────────

  function _wrapReaderText(text) {
    const rawLines = String(text || '').replace(/\r\n/g, '\n').split('\n');
    const out = [];
    const maxCols = 86;
    for (const raw of rawLines) {
      if (!raw.trim()) {
        out.push({ kind: 'blank', text: '' });
        continue;
      }
      let kind = 'body';
      let line = raw;
      let prefix = '';
      let cols = maxCols;
      if (raw.startsWith('# ')) {
        kind = 'h1'; line = raw.slice(2).trim(); cols = 58;
      } else if (raw.startsWith('## ')) {
        kind = 'h2'; line = raw.slice(3).trim(); cols = 68;
      } else if (/^#{3,6}\s+/.test(raw)) {
        kind = 'h3'; line = raw.replace(/^#{3,6}\s+/, '').trim(); cols = 78;
      } else if (raw.startsWith('────')) {
        out.push({ kind: 'hr', text: '' });
        continue;
      } else if (raw.startsWith('  • ')) {
        kind = 'bullet'; prefix = '  • '; line = raw.slice(4); cols = maxCols - 4;
      } else if (raw.startsWith('    ')) {
        kind = 'code'; prefix = '    '; line = raw.slice(4); cols = maxCols - 4;
      }

      if (line.length <= cols) {
        out.push({ kind, text: prefix + line });
        continue;
      }
      const words = line.split(/(\s+)/);
      let cur = '';
      let first = true;
      for (const tok of words) {
        if ((cur + tok).length > cols && cur.trim()) {
          out.push({ kind, text: (first ? prefix : (prefix ? '    ' : '')) + cur.trimEnd() });
          cur = tok.trimStart();
          first = false;
        } else {
          cur += tok;
        }
      }
      if (cur.trim()) {
        out.push({ kind, text: (first ? prefix : (prefix ? '    ' : '')) + cur.trimEnd() });
      }
    }
    return out;
  }

  function _readerVisibleLines() {
    return Math.max(10, Math.floor((vpH - 122) / 27));
  }

  function _drawReaderCanvas() {
    if (!texCtx) return;
    const w = vpW;
    const h = vpH;
    const ctx = texCtx;
    readerHitboxes = [];

    ctx.fillStyle = '#0f1219';
    ctx.fillRect(0, 0, w, h);

    // Top chrome strip
    ctx.fillStyle = '#151923';
    ctx.fillRect(0, 0, w, 60);
    ctx.fillStyle = 'rgba(92,208,232,0.32)';
    ctx.fillRect(0, 59, w, 2);

    const eng = (readerPage?.engine || 'reader').toUpperCase();
    ctx.font = '700 14px "Cascadia Code", "Consolas", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    _drawRoundRect(ctx, 28, 17, eng.length * 10 + 26, 26, 6);
    ctx.fillStyle = 'rgba(92,208,232,0.16)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(92,208,232,0.6)';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#7de3f7';
    ctx.fillText(eng, 41, 30);

    const title = readerLoading
      ? 'Fetching page…'
      : (readerError ? 'Reader Error' : String(readerPage?.title || 'Sage Reader'));
    ctx.fillStyle = '#f2ede1';
    ctx.font = '600 20px "Segoe UI", system-ui, sans-serif';
    ctx.fillText(title.slice(0, 62), 140, 30);

    const linkCount = Array.isArray(readerPage?.links) ? readerPage.links.length : 0;
    ctx.textAlign = 'right';
    ctx.fillStyle = 'rgba(186,198,218,0.66)';
    ctx.font = '400 14px "Cascadia Code", "Consolas", monospace';
    ctx.fillText(
      readerDigitBuf ? `JUMP LINK: [${readerDigitBuf}_] (Enter)` : `${linkCount} links  ·  <1 MB RAM`,
      w - 30,
      30
    );

    if (readerLoading) {
      ctx.textAlign = 'center';
      ctx.fillStyle = '#7de3f7';
      ctx.font = '500 26px "Segoe UI", system-ui, sans-serif';
      ctx.fillText('Loading lightweight text view…', w / 2, h / 2);
      _flushCanvas();
      return;
    }

    if (readerError) {
      ctx.textAlign = 'center';
      ctx.fillStyle = '#e86868';
      ctx.font = '600 24px "Segoe UI", system-ui, sans-serif';
      ctx.fillText(String(readerError).slice(0, 96), w / 2, h / 2 - 14);
      ctx.fillStyle = 'rgba(210,218,232,0.68)';
      ctx.font = '400 17px "Segoe UI", system-ui, sans-serif';
      ctx.fillText('Switch to WEB for JS-heavy pages, or press ⌂ for Sage Reader Home.', w / 2, h / 2 + 24);
      _flushCanvas();
      return;
    }

    const linkMap = new Map();
    for (const l of readerPage?.links || []) linkMap.set(Number(l.id), l.url);

    const vis = _readerVisibleLines();
    const maxScroll = Math.max(0, readerLines.length - vis);
    readerScroll = Math.max(0, Math.min(maxScroll, readerScroll));

    const padX = 56;
    const lineH = 27;
    let y = 84;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';

    for (let i = readerScroll; i < Math.min(readerLines.length, readerScroll + vis); i++) {
      const row = readerLines[i];
      if (row.kind === 'hr') {
        ctx.fillStyle = 'rgba(212,197,169,0.22)';
        ctx.fillRect(padX, y + 12, w - padX * 2 - 20, 1);
      } else if (row.kind === 'h1') {
        ctx.font = '700 24px "Segoe UI", system-ui, sans-serif';
        ctx.fillStyle = '#7de3f7';
        ctx.fillText(row.text, padX, y);
      } else if (row.kind === 'h2') {
        ctx.font = '600 20px "Segoe UI", system-ui, sans-serif';
        ctx.fillStyle = '#e8d8b8';
        ctx.fillText(row.text, padX, y + 2);
      } else if (row.kind === 'h3') {
        ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
        ctx.fillStyle = '#b9d6f8';
        ctx.fillText(row.text, padX, y + 3);
      } else if (row.kind === 'code') {
        ctx.fillStyle = 'rgba(255,255,255,0.04)';
        ctx.fillRect(padX + 18, y + 1, w - padX * 2 - 44, lineH - 2);
        ctx.font = '400 16px "Cascadia Code", "Consolas", monospace';
        ctx.fillStyle = '#a8e6cf';
        ctx.fillText(row.text, padX, y + 4);
      } else if (row.text) {
        ctx.font = '400 17px "Cascadia Code", "Consolas", monospace';
        // Draw text with inline highlighted clickable [N] tokens
        const parts = row.text.split(/(\[\d+\])/g);
        let x = padX;
        for (const part of parts) {
          if (!part) continue;
          const m = /^\[(\d+)\]$/.exec(part);
          if (m && linkMap.has(Number(m[1]))) {
            const lid = Number(m[1]);
            const pw = ctx.measureText(part).width;
            _drawRoundRect(ctx, x - 3, y + 2, pw + 6, 22, 4);
            ctx.fillStyle = 'rgba(92,208,232,0.16)';
            ctx.fill();
            ctx.fillStyle = '#7de3f7';
            ctx.fillText(part, x, y + 4);
            readerHitboxes.push({ x: x - 4, y: y, w: pw + 8, h: lineH, id: lid, url: linkMap.get(lid) });
            x += pw + 2;
          } else {
            ctx.fillStyle = row.kind === 'bullet' ? '#dce2ee' : '#cfd6e4';
            ctx.fillText(part, x, y + 4);
            x += ctx.measureText(part).width;
          }
        }
      }
      y += lineH;
    }

    // Scrollbar
    if (maxScroll > 0) {
      const trackX = w - 22;
      const trackY = 76;
      const trackH = h - 122;
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      ctx.fillRect(trackX, trackY, 6, trackH);
      const thumbH = Math.max(28, trackH * (vis / readerLines.length));
      const thumbY = trackY + (trackH - thumbH) * (readerScroll / maxScroll);
      ctx.fillStyle = 'rgba(92,208,232,0.62)';
      ctx.fillRect(trackX, thumbY, 6, thumbH);
    }

    // Footer status strip
    ctx.fillStyle = '#131720';
    ctx.fillRect(0, h - 38, w, 38);
    ctx.fillStyle = 'rgba(255,255,255,0.08)';
    ctx.fillRect(0, h - 38, w, 1);
    ctx.font = '400 14px "Cascadia Code", "Consolas", monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(192,202,220,0.64)';
    ctx.fillText(String(readerPage?.url || 'sage://home').slice(0, 82), 28, h - 19);
    const pct = maxScroll > 0 ? Math.round((readerScroll / maxScroll) * 100) : 100;
    ctx.textAlign = 'right';
    ctx.fillText(`${pct}%  ·  Line ${readerScroll + 1}/${Math.max(1, readerLines.length)}`, w - 28, h - 19);

    _flushCanvas();
  }

  function _applyReaderPage(page, { pushHistory = true } = {}) {
    readerPage = page;
    readerLoading = false;
    readerError = null;
    readerLines = _wrapReaderText(page.text || '');
    readerScroll = 0;
    if (pushHistory && page.url) {
      if (readerHistIdx < readerHistory.length - 1) {
        readerHistory = readerHistory.slice(0, readerHistIdx + 1);
      }
      if (readerHistory[readerHistIdx] !== page.url) {
        readerHistory.push(page.url);
        readerHistIdx = readerHistory.length - 1;
      }
    }
    _syncScreenSurface();
    if (channel === 'reader') _drawReaderCanvas();
    _updateHardwareAndChrome();
    if (drawerOpen && channel === 'reader') _refreshSageView();
  }

  async function _loadReader(rawUrl, { pushHistory = true } = {}) {
    const target = String(rawUrl || 'sage://home').trim() || 'sage://home';
    channel = 'reader';
    if (!lastState.enabled) {
      _applyReaderPage(READER_OFFLINE_HOME, { pushHistory });
      if (target !== 'sage://home' && showToast) {
        showToast('Reader remote fetch requires local loopback (127.0.0.1).', 'info');
      }
      return;
    }
    readerLoading = true;
    readerError = null;
    _syncStreamQuality();
    _syncScreenSurface();
    _drawReaderCanvas();
    _updateHardwareAndChrome();
    try {
      const pg = await _api('/api/browser/reader', {
        method: 'POST',
        body: JSON.stringify({ url: target, broadcast: false }),
      });
      _applyReaderPage(pg, { pushHistory });
    } catch (err) {
      readerLoading = false;
      readerError = err.message;
      _drawReaderCanvas();
      _updateHardwareAndChrome();
      if (showToast) showToast(err.message, 'error');
    }
  }

  function _followReaderLink(url) {
    if (!url) return;
    if (_isMediaInput(url)) {
      _loadMediaUrl(url, { allowWebFallback: true });
    } else {
      _loadReader(url);
    }
  }

  // ── Standby / status canvas ────────────────────────────────────────────

  function _drawStatusScreen() {
    if (!texCtx) return;
    const w = vpW;
    const h = vpH;
    const ctx = texCtx;

    ctx.fillStyle = '#12141a';
    ctx.fillRect(0, 0, w, h);

    const accent = channel === 'media' ? '232,174,84' : (channel === 'reader' ? '92,208,232' : '122,162,247');
    const g1 = ctx.createRadialGradient(w * 0.5, h * 0.34, 10, w * 0.5, h * 0.34, w * 0.44);
    g1.addColorStop(0, `rgba(${accent},0.16)`);
    g1.addColorStop(1, 'rgba(18,20,26,0)');
    ctx.fillStyle = g1;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(212,197,169,0.12)';
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, w - 48, h - 48);

    // Top-left channel strip
    ctx.font = '600 14px "Cascadia Code", "Consolas", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const labels = [
      { id: 'media', txt: 'CH-1 MEDIA', col: '#e8ae54' },
      { id: 'reader', txt: 'CH-2 READER', col: '#5cd0e8' },
      { id: 'web', txt: 'CH-3 WEB', col: '#7aa2f7' },
    ];
    let lx = 48;
    for (const lb of labels) {
      const on = lb.id === channel;
      const bw = ctx.measureText(lb.txt).width + 24;
      _drawRoundRect(ctx, lx, 42, bw, 28, 7);
      ctx.fillStyle = on ? 'rgba(255,255,255,0.09)' : 'rgba(255,255,255,0.02)';
      ctx.fill();
      ctx.strokeStyle = on ? lb.col : 'rgba(255,255,255,0.1)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = on ? lb.col : 'rgba(190,198,214,0.45)';
      ctx.fillText(lb.txt, lx + 12, 56);
      lx += bw + 10;
    }

    // Center emblem
    const cx = w / 2;
    const cy = h * 0.34;
    ctx.beginPath();
    ctx.arc(cx, cy, 42, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(212,197,169,0.48)';
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, Math.PI * 2);
    ctx.fillStyle = `rgb(${accent})`;
    ctx.fill();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#f2ede1';
    ctx.font = '500 42px "Segoe UI", system-ui, sans-serif';
    ctx.fillText('S A G E   M O N I T O R', cx, h * 0.49);

    let sub = '';
    let pill = '';
    let pillColor = `rgb(${accent})`;

    if (channel === 'media') {
      if (mediaLoading) {
        sub = `Loading ${mediaItem?.title || 'media stream'}…`;
        pill = 'RESOLVING STREAM…';
      } else if (mediaError) {
        sub = String(mediaError);
        pill = (mediaFailedUrl && lastState.available) ? 'OPEN IN WEB OR PICK FILE' : 'TRY PICK FILE OR TEST SIGNAL';
        pillColor = '#e86868';
      } else {
        const t = lastState.tools || {};
        const activeTools = ['ytdlp', 'ffmpeg', 'mpv'].filter((k) => t[k]).map((k) => (k === 'ytdlp' ? 'yt-dlp' : k));
        const ytNote = activeTools.length
          ? `${activeTools.join(' + ')} ready`
          : (lastState.enabled ? (lastState.available ? 'install yt-dlp/ffmpeg/mpv (or Web tab)' : 'install yt-dlp/ffmpeg/mpv for YouTube') : 'local files & signal ready');
        sub = `Smooth 60 fps VideoTexture · 3D spatial sound · ${ytNote}`;
        pill = 'PRESS E OR B  ·  PLAY SIGNAL OR DROP VIDEO';
      }
    } else if (channel === 'web') {
      if (!lastState.enabled) {
        sub = 'Full browser activates on local loopback (127.0.0.1) — try MEDIA right now!';
        pill = 'LOCAL-ONLY SESSION';
        pillColor = '#8f96a8';
      } else if (!lastState.available) {
        sub = 'No Edge or Chromium browser detected on this host';
        pill = 'ENGINE UNAVAILABLE';
        pillColor = '#e08b6c';
      } else if (waking || (lastState.running && !hasLiveFrame)) {
        sub = `Starting ${lastState.engine_name}…`;
        pill = 'WAKING UP…';
      } else if (lastState.last_error) {
        sub = String(lastState.last_error).slice(0, 96);
        pill = 'PRESS WAKE TO RETRY';
        pillColor = '#e86868';
      } else {
        sub = `${lastState.engine_name} · Isolated profile · 0 idle RAM until woken`;
        pill = 'STANDBY  ·  CLICK WAKE WHEN JS IS NEEDED';
        pillColor = '#42d392';
      }
    }

    ctx.fillStyle = 'rgba(218,222,232,0.74)';
    ctx.font = '400 20px "Segoe UI", system-ui, sans-serif';
    const maxSubW = w - 160;
    const words = String(sub || '').split(/\s+/).filter(Boolean);
    const subLines = [];
    let curLine = '';
    for (const wd of words) {
      const test = curLine ? `${curLine} ${wd}` : wd;
      if (ctx.measureText(test).width <= maxSubW || !curLine) {
        curLine = test;
      } else if (subLines.length < 2) {
        subLines.push(curLine);
        curLine = wd;
      } else {
        curLine = `${curLine}…`;
        break;
      }
    }
    if (curLine && subLines.length < 3) subLines.push(curLine);
    if (subLines.length === 0) subLines.push('');
    const lineH = 26;
    const subStartY = h * 0.575 - ((subLines.length - 1) * lineH) / 2;
    subLines.forEach((ln, i) => ctx.fillText(ln, cx, subStartY + i * lineH, maxSubW));

    const pillY = Math.max(h * 0.665, subStartY + subLines.length * lineH + 28);
    ctx.font = '600 16px "Segoe UI", system-ui, sans-serif';
    const pw = ctx.measureText(pill).width + 52;
    const ph = 40;
    _drawRoundRect(ctx, cx - pw / 2, pillY - ph / 2, pw, ph, 20);
    ctx.fillStyle = 'rgba(255,255,255,0.05)';
    ctx.fill();
    ctx.strokeStyle = pillColor;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.fillStyle = pillColor;
    ctx.fillText(pill, cx, pillY + 1);

    const t = lastState.tools || {};
    const toolLine = `TOOLS: yt-dlp ${t.ytdlp ? '✓' : '—'}  ·  mpv ${t.mpv ? '✓' : '—'}  ·  ffmpeg ${t.ffmpeg ? '✓' : '—'}  ·  lynx ${t.lynx ? '✓' : 'reader'}  ·  web ${lastState.available ? '✓' : '—'}`;
    ctx.fillStyle = 'rgba(190,196,210,0.44)';
    ctx.font = '400 14px "Cascadia Code", "Consolas", monospace';
    ctx.fillText(toolLine, cx, h - 46);

    _flushCanvas();
  }

  function _redrawActiveCanvas() {
    _syncScreenSurface();
    if (channel === 'media') {
      if (mediaMode === 'signal' || (mediaMode === 'video' && mediaAudioOnly)) {
        _drawMediaVisualizer(0);
      } else if (mediaMode === 'video' && videoReady) {
        return;
      } else {
        _drawStatusScreen();
      }
    } else if (channel === 'reader') {
      if (!readerPage && !readerLoading && !readerError) {
        readerPage = READER_OFFLINE_HOME;
        readerLines = _wrapReaderText(readerPage.text);
      }
      _drawReaderCanvas();
    } else if (!hasLiveFrame || !lastState.running) {
      _drawStatusScreen();
    }
  }

  // ── Chrome / hardware sync ─────────────────────────────────────────────

  function _updateMediaBar() {
    if (!elMediaBar) return;
    const show = opened && channel === 'media' && mediaMode !== 'idle';
    elMediaBar.classList.toggle('visible', show);
    if (!show) return;

    if (elMPlay) elMPlay.textContent = mediaPlaying ? '❚❚' : '▶';
    if (elMMute) elMMute.textContent = mediaMuted ? '🔇' : (mediaVolume < 0.35 ? '🔉' : '🔊');
    if (elMVol && document.activeElement !== elMVol) elMVol.value = String(mediaVolume);
    if (elMEngine) {
      elMEngine.textContent = mediaEnginePref.toUpperCase();
      elMEngine.classList.toggle('active', mediaEnginePref !== 'auto');
      elMEngine.disabled = !lastState.enabled || mediaMode === 'signal';
      elMEngine.title = `Playback engine: ${mediaEnginePref} (click to cycle Auto → FFmpeg → mpv → Stream)`;
    }
    if (elMSpatial) {
      elMSpatial.classList.toggle('active', mediaSpatial && Boolean(pannerNode || !audioCtx));
      elMSpatial.textContent = mediaSpatial ? '3D' : '2D';
    }
    if (elMSnap) elMSnap.disabled = !lastState.enabled;

    if (mediaMode === 'signal') {
      if (elMTime) elMTime.textContent = _fmtTime(signalElapsed);
      if (elMDur) elMDur.textContent = 'LIVE';
      if (elMScrub) { elMScrub.disabled = true; elMScrub.value = '100'; }
    } else if (videoEl) {
      const dur = _mediaDurationSec();
      const cur = _mediaCurrentSec();
      if (elMTime) elMTime.textContent = _fmtTime(cur);
      if (elMDur) elMDur.textContent = dur > 0 ? _fmtTime(dur) : 'LIVE';
      if (elMScrub) {
        elMScrub.disabled = !(dur > 0);
        if (dur > 0 && !mediaScrubbing) {
          elMScrub.max = String(dur);
          elMScrub.value = String(Math.min(dur, cur));
        }
      }
    }
  }

  function _updateHardwareAndChrome() {
    let ledColor = CHANNEL_ACCENT[channel] || 0xd4a24c;
    if (channel === 'web') {
      if (!lastState.enabled || !lastState.available) ledColor = 0x565c6b;
      else if (lastState.last_error && !lastState.running) ledColor = 0xe86868;
      else if (lastState.loading || waking) ledColor = 0x6ea8fe;
      else if (lastState.running) ledColor = 0x42d392;
      else ledColor = 0xd4a24c;
    } else if (channel === 'media' && mediaPlaying) {
      ledColor = 0x42d392;
    }

    if (ledMat) ledMat.color.setHex(ledColor);
    if (bounceLight && !(channel === 'media' && (mediaMode === 'signal' || mediaAudioOnly))) {
      bounceLight.color.setHex(CHANNEL_ACCENT[channel] || 0x88aad8);
      bounceLight.intensity = (channel === 'media' && mediaPlaying) || (channel === 'web' && lastState.running) ? 0.24 : 0.10;
    }

    if (!elBar) return;

    for (const [id, btn] of Object.entries(elChBtns)) {
      const on = id === channel;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    }

    const hexCss = '#' + ledColor.toString(16).padStart(6, '0');
    elDot.style.background = hexCss;
    elDot.style.boxShadow = `0 0 8px ${hexCss}`;

    if (channel === 'media') {
      if (document.activeElement !== elUrl) {
        elUrl.value = mediaItem?.source_url || '';
      }
      elUrl.placeholder = 'Paste YouTube URL, ytsearch:query, media URL, or local file path (Ctrl+L)…';
      elBack.disabled = true;
      elFwd.disabled = true;
      elReload.disabled = mediaMode === 'idle';
      elHome.disabled = false;
      elTextBtn.disabled = mediaMode === 'idle';
      elPowerBtn.disabled = false;
      elPowerBtn.textContent = mediaMode === 'idle' ? '▶' : '■';
      elPowerBtn.title = mediaMode === 'idle' ? 'Play live Test Signal' : 'Stop media';
      elPowerBtn.classList.toggle('is-on', mediaMode !== 'idle');
      if (mediaLoading) elStatus.textContent = mediaItem?.engine ? `${mediaItem.engine} · Loading…` : 'Loading…';
      else if (mediaMode === 'signal') elStatus.textContent = mediaPlaying ? 'Signal · Live' : 'Signal · Paused';
      else if (mediaMode === 'video') elStatus.textContent = `${mediaItem?.engine || 'Media'} · ${mediaPlaying ? 'Playing' : 'Paused'}`;
      else {
        const t = lastState.tools || {};
        if (t.ytdlp && t.ffmpeg) elStatus.textContent = 'Media · yt-dlp+ffmpeg';
        else if (t.mpv) elStatus.textContent = 'Media · mpv';
        else if (t.ytdlp) elStatus.textContent = 'Media · yt-dlp';
        else if (t.ffmpeg) elStatus.textContent = 'Media · ffmpeg';
        else elStatus.textContent = 'Media · Ready';
      }
    } else if (channel === 'reader') {
      if (document.activeElement !== elUrl) {
        elUrl.value = readerPage?.url || 'sage://home';
      }
      elUrl.placeholder = 'Enter URL or search query — loads in lynx/text reader (Ctrl+L)…';
      elBack.disabled = readerHistIdx <= 0;
      elFwd.disabled = readerHistIdx < 0 || readerHistIdx >= readerHistory.length - 1;
      elReload.disabled = !readerPage;
      elHome.disabled = false;
      elTextBtn.disabled = !readerPage;
      elPowerBtn.disabled = !lastState.enabled || !lastState.available;
      elPowerBtn.textContent = '↗';
      elPowerBtn.title = 'Open this page in full Web browser (Edge/Chromium)';
      elPowerBtn.classList.remove('is-on');
      if (readerLoading) elStatus.textContent = 'Reading…';
      else elStatus.textContent = readerPage?.engine === 'lynx' ? 'Lynx · Text' : 'Reader · Text';
    } else {
      const active = Boolean(lastState.enabled && lastState.available);
      const running = Boolean(lastState.running);
      if (document.activeElement !== elUrl) {
        elUrl.value = lastState.url || 'sage://home';
      }
      elUrl.placeholder = 'Search or enter URL for full Web browser (Ctrl+L)…';
      elBack.disabled = !running || !lastState.can_go_back;
      elFwd.disabled = !running || !lastState.can_go_forward;
      elReload.disabled = !running;
      elHome.disabled = !active;
      elTextBtn.disabled = !running;
      elPowerBtn.disabled = !active || waking;
      elPowerBtn.textContent = '⏻';
      elPowerBtn.title = running ? 'Put browser to sleep (0 idle RAM)' : 'Wake browser';
      elPowerBtn.classList.toggle('is-on', running);

      if (!lastState.enabled) elStatus.textContent = 'Local only';
      else if (!lastState.available) elStatus.textContent = 'Offline';
      else if (waking) elStatus.textContent = 'Waking…';
      else if (lastState.loading) elStatus.textContent = 'Loading…';
      else if (running) elStatus.textContent = `${lastState.engine === 'msedge' ? 'Edge' : lastState.engine} · Live`;
      else elStatus.textContent = 'Standby';
    }

    // Wake / quick-action pill
    let showWake = false;
    elWakeAltBtn.style.display = 'none';
    if (opened && channel === 'media' && mediaMode === 'idle' && !mediaLoading) {
      showWake = true;
      elWakeTitle.textContent = 'CH-1 · Media Player (Zero Browser Bloat)';
      const t = lastState.tools || {};
      const hasMediaTools = Boolean(t.ytdlp || t.mpv || t.ffmpeg);
      elWakeSub.textContent = mediaError
        ? mediaError
        : (hasMediaTools
            ? 'Paste any YouTube URL, HLS/DASH link, or website above — Sage picks the right engine (yt-dlp / ffmpeg / mpv / stream / Reader / Web) automatically.'
            : (lastState.enabled
                ? 'Drop or open any local media file, or paste a URL above (falls back to Web tab when available). For direct wall YouTube playback, install yt-dlp + ffmpeg or mpv (or drop their .exe files next to Artemis.exe).'
                : 'Open or drop any local video/audio file (0 upload), or play the built-in 3D spatial audio signal.'));
      elWakeBtn.style.display = '';
      elWakeBtn.disabled = false;
      if (mediaError && mediaFailedUrl && lastState.available) {
        elWakeBtn.textContent = '↗ Open in Web';
      } else {
        elWakeBtn.textContent = '▶ Test Signal (3D Audio)';
      }
      elWakeAltBtn.style.display = '';
      elWakeAltBtn.textContent = '📂 Open Local File';
    } else if (opened && channel === 'web' && !lastState.running) {
      showWake = true;
      if (!lastState.enabled) {
        elWakeTitle.textContent = 'Local-Only Full Browser';
        elWakeSub.textContent = 'Run Artemis.exe on 127.0.0.1 to wake Edge/Chromium. Meanwhile, CH-1 Media works right here!';
        elWakeBtn.style.display = '';
        elWakeBtn.disabled = false;
        elWakeBtn.textContent = 'Switch to CH-1 Media';
      } else if (!lastState.available) {
        elWakeTitle.textContent = 'Browser Engine Not Found';
        elWakeSub.textContent = lastState.reason || 'Install Microsoft Edge or Chromium, or set SAGE_BROWSER_BIN.';
        elWakeBtn.style.display = 'none';
      } else {
        elWakeTitle.textContent = waking ? 'Starting Sage’s Browser…' : 'CH-3 · Full Web (Standby)';
        elWakeSub.textContent = waking
          ? `Launching isolated ${lastState.engine_name} with its own profile…`
          : (lastState.last_error || `${lastState.engine_name} · separate from Lumen.exe · 0 idle RAM.`);
        elWakeBtn.style.display = '';
        elWakeBtn.disabled = waking;
        elWakeBtn.textContent = waking ? 'Waking…' : '⏻ Wake Browser';
      }
    }
    elWake.classList.toggle('visible', showWake);

    if (elHint) {
      if (channel === 'media') {
        elHint.textContent = 'Drop video/audio file anywhere · Space play/pause · M mute · Walk around to hear 3D sound · ESC step back';
      } else if (channel === 'reader') {
        elHint.textContent = 'Wheel/↑↓ scroll · Click [N] link (or type number + Enter) · ↗ open in Web · ESC step back';
      } else {
        elHint.textContent = 'Click, scroll & type directly on the 3D monitor · Ctrl+L address · ESC step back';
      }
    }

    _updateMediaBar();
  }

  function _setChannel(next) {
    if (next !== 'media' && next !== 'reader' && next !== 'web') return;
    if (channel === next) return;
    channel = next;
    if (channel === 'reader' && !readerPage && !readerLoading) {
      if (lastState.enabled) {
        _loadReader('sage://home');
        return;
      }
      readerPage = READER_OFFLINE_HOME;
      readerLines = _wrapReaderText(readerPage.text);
    }
    _syncStreamQuality();
    _syncScreenSurface();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    if (drawerOpen) _refreshSageView();
  }

  function _applyState(next) {
    if (!next || typeof next !== 'object') return;
    const wasRunning = lastState.running;
    lastState = { ...lastState, ...next };
    if (next.running) waking = false;
    if (next.last_error && !next.running) waking = false;
    if (next.width && next.height) _resizeBacking(next.width, next.height);
    if (next.running && !wasRunning && channel !== 'web') {
      // Automatically display WEB when Sage (or API) wakes the headless browser
      channel = 'web';
      _syncStreamQuality();
    }
    if (!lastState.running) hasLiveFrame = false;
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
  }

  // ── WebSocket stream & REST helpers ────────────────────────────────────

  async function _api(path, opts = {}) {
    const resp = await fetch(`${apiBase}${path}`, {
      headers: opts.body ? { 'Content-Type': 'application/json' } : undefined,
      ...opts,
    });
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
    if (!resp.ok) {
      const err = new Error(data.detail || `HTTP ${resp.status}`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  async function _refreshStatus() {
    try {
      const data = await _api('/api/browser/status', { signal: AbortSignal.timeout(4000) });
      _applyState(data);
      if (data.enabled && !ws) _connectWs();
    } catch {
      _applyState({
        enabled: false,
        available: false,
        running: false,
        reason: 'Could not reach Neural-Sim browser status endpoint.',
      });
    }
  }

  function _sendWs(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  function _syncStreamQuality() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const inFps = typeof getMode === 'function' ? getMode() === 'fps' : true;
    if (channel !== 'web' || document.hidden || (!inFps && !opened)) {
      _sendWs({ type: 'quality', paused: true });
    } else if (opened) {
      _sendWs({ type: 'quality', quality: 84, every_nth_frame: 1, paused: false });
    } else {
      _sendWs({ type: 'quality', quality: 62, every_nth_frame: 4, paused: false });
    }
  }

  async function _drainFrameQueue() {
    if (decoding || !pendingBlob) return;
    decoding = true;
    const blob = pendingBlob;
    pendingBlob = null;
    try {
      const bmp = await createImageBitmap(blob);
      if (bmp.width !== vpW || bmp.height !== vpH) {
        _resizeBacking(bmp.width, bmp.height);
      }
      if (channel === 'web') {
        texCtx.drawImage(bmp, 0, 0, vpW, vpH);
        hasLiveFrame = true;
        _syncScreenSurface();
        _flushCanvas();
      }
      bmp.close();
    } catch {
      // Ignore transient frame errors
    } finally {
      decoding = false;
      if (pendingBlob) _drainFrameQueue();
    }
  }

  function _connectWs() {
    if (!lastState.enabled || ws) return;
    clearTimeout(wsReconnectTimer);
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    let sock;
    try {
      sock = new WebSocket(`${proto}//${location.host}/ws/browser`);
    } catch {
      return;
    }
    sock.binaryType = 'blob';
    ws = sock;

    sock.addEventListener('open', () => {
      wsBackoffMs = 1000;
      _syncStreamQuality();
    });

    sock.addEventListener('message', (ev) => {
      if (ev.data instanceof Blob) {
        pendingBlob = ev.data;
        _drainFrameQueue();
        return;
      }
      if (typeof ev.data === 'string') {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'state') {
            _applyState(msg);
          } else if (msg.type === 'media_load' && msg.item) {
            _applyServerMediaItem(msg.item);
          } else if (msg.type === 'media_control') {
            _applyMediaControl(msg);
          } else if (msg.type === 'reader_page' && msg.page) {
            channel = 'reader';
            _syncStreamQuality();
            _applyReaderPage(msg.page);
          } else if (msg.type === 'error' && msg.message) {
            if (showToast) showToast(`Monitor: ${msg.message}`, 'error');
            waking = false;
            _updateHardwareAndChrome();
          }
        } catch {}
      }
    });

    sock.addEventListener('close', (ev) => {
      if (ws === sock) ws = null;
      if (ev.code === 1008 || !lastState.enabled) return;
      wsReconnectTimer = setTimeout(() => {
        wsBackoffMs = Math.min(12000, wsBackoffMs * 1.6);
        _connectWs();
      }, wsBackoffMs);
    });
  }

  // ── Channel 3: WEB actions & unified navigation ────────────────────────

  async function _wakeBrowser(initialUrl) {
    channel = 'web';
    if (!lastState.enabled || !lastState.available || waking) return;
    waking = true;
    lastState.last_error = null;
    _syncStreamQuality();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    try {
      const payload = initialUrl ? { url: initialUrl } : {};
      const st = await _api('/api/browser/start', { method: 'POST', body: JSON.stringify(payload) });
      waking = false;
      _applyState(st);
      if (!ws) _connectWs();
      else _syncStreamQuality();
    } catch (err) {
      waking = false;
      _applyState({ running: false, last_error: err.message });
      if (showToast) showToast(`Could not start browser: ${err.message}`, 'error');
    }
  }

  async function _stopBrowser() {
    try {
      const st = await _api('/api/browser/stop', { method: 'POST', body: '{}' });
      hasLiveFrame = false;
      _applyState(st);
      if (drawerOpen && channel === 'web') _setDrawer(false);
    } catch (err) {
      if (showToast) showToast(`Stop failed: ${err.message}`, 'error');
    }
  }

  async function _navigateWeb(rawUrl) {
    const target = String(rawUrl || '').trim();
    if (!target || !lastState.enabled || !lastState.available) {
      if (showToast) showToast('Full Web browser requires local loopback (127.0.0.1).', 'info');
      return;
    }
    if (!lastState.running) return _wakeBrowser(target);
    try {
      const st = await _api('/api/browser/navigate', {
        method: 'POST',
        body: JSON.stringify({ url: target }),
      });
      _applyState(st);
    } catch (err) {
      if (showToast) showToast(err.message, 'error');
    }
  }

  function _navigateSmart(rawUrl) {
    const target = String(rawUrl || '').trim();
    if (!target) return;
    if (target.toLowerCase() === 'sage://signal') return _startSignal();
    if (target.toLowerCase() === 'sage://home' || target.toLowerCase() === 'sage://help') {
      if (channel === 'web' && lastState.running) return _navigateWeb('sage://home');
      return _loadReader('sage://home');
    }
    // Respect the user's explicit WEB channel choice (never hijack YouTube away from Edge).
    if (channel === 'web') {
      return _navigateWeb(target);
    }
    if (_isMediaInput(target)) {
      return _loadMediaUrl(target, { allowWebFallback: true });
    }
    if (channel === 'media' && /^https?:\/\//i.test(target)) {
      return _loadMediaUrl(target, { allowNonMediaFallback: true, allowWebFallback: true });
    }
    return _loadReader(target);
  }

  async function _navAction(name) {
    if (channel === 'media') {
      if (name === 'reload' && mediaItem) {
        if (mediaMode === 'signal') _startSignal();
        else if (mediaItem.source_url && !mediaItem.is_local_blob) _loadMediaUrl(mediaItem.source_url, { allowWebFallback: true });
      } else if (name === 'home') {
        _stopMedia({ notifyServer: true });
      }
      return;
    }
    if (channel === 'reader') {
      if (name === 'back' && readerHistIdx > 0) {
        readerHistIdx -= 1;
        _loadReader(readerHistory[readerHistIdx], { pushHistory: false });
      } else if (name === 'forward' && readerHistIdx < readerHistory.length - 1) {
        readerHistIdx += 1;
        _loadReader(readerHistory[readerHistIdx], { pushHistory: false });
      } else if (name === 'reload' && readerPage) {
        _loadReader(readerPage.url, { pushHistory: false });
      } else if (name === 'home') {
        _loadReader('sage://home');
      }
      return;
    }
    if (!lastState.enabled || !lastState.available) return;
    if (name === 'home' && !lastState.running) return _wakeBrowser('sage://home');
    if (!_sendWs({ type: 'action', action: name })) {
      try {
        const st = await _api(`/api/browser/${name}`, { method: 'POST', body: '{}' });
        _applyState(st);
      } catch (err) {
        if (showToast) showToast(err.message, 'error');
      }
    }
  }

  // ── Sage View drawer (all 3 channels) ──────────────────────────────────

  function _setDrawer(flag) {
    drawerOpen = Boolean(flag);
    if (elDrawer) elDrawer.classList.toggle('open', drawerOpen);
    if (elTextBtn) elTextBtn.classList.toggle('active', drawerOpen);
    if (drawerOpen) _refreshSageView();
  }

  function _renderDrawerData(data) {
    const els = Array.isArray(data.elements) ? data.elements : [];
    const txt = String(data.text || '');
    elDrawerMeta.textContent = `${(data.engine || channel).toUpperCase()} · ${els.length} items · ${txt.length.toLocaleString()} chars${data.truncated ? ' (truncated)' : ''}`;
    elDrawerText.textContent = txt || '(No visible text)';
    if (!els.length) {
      elDrawerElements.innerHTML = '<div class="sb-empty">No interactive items or chapters.</div>';
    } else {
      elDrawerElements.innerHTML = els.slice(0, 100).map((el) => {
        const id = Number(el.id) || 0;
        const role = escapeHtml(String(el.role || el.tag || 'item'));
        const label = escapeHtml(String(el.label || ''));
        const urlAttr = el.url ? ` data-sage-url="${escapeHtml(String(el.url))}"` : '';
        const seekAttr = Number.isFinite(Number(el.seek)) ? ` data-sage-seek="${Number(el.seek)}"` : '';
        return `<button type="button" class="sb-el-item" data-sage-el="${id}"${urlAttr}${seekAttr} title="${label}">
          <span class="sb-el-id">[${id}]</span>
          <span class="sb-el-role">${role}</span>
          <span class="sb-el-lbl">${label}</span>
        </button>`;
      }).join('');
    }
  }

  async function _refreshSageView() {
    if (!elDrawerMeta) return;
    if (channel === 'reader') {
      _renderDrawerData(readerPage || READER_OFFLINE_HOME);
      return;
    }
    if (channel === 'media') {
      if (mediaMode === 'idle') {
        _renderDrawerData({ engine: 'media', text: 'No media loaded.', elements: [] });
        return;
      }
      if (!mediaItem?.is_local_blob && lastState.enabled) {
        elDrawerMeta.textContent = 'Reading media metadata & transcript…';
        try {
          _renderDrawerData(await _api('/api/browser/media/text'));
        } catch (err) {
          elDrawerMeta.textContent = `Error: ${err.message}`;
        }
      } else {
        _renderDrawerData({
          engine: mediaItem?.engine || 'media',
          text: `# ${mediaItem?.title || 'Media'}\n${mediaItem?.uploader || ''}\n\n(Local/signal playback — no remote transcript.)`,
          elements: [],
        });
      }
      return;
    }
    if (!lastState.running) {
      _renderDrawerData({ engine: 'web', text: 'Browser is in standby.', elements: [] });
      return;
    }
    elDrawerMeta.textContent = 'Reading DOM…';
    try {
      _renderDrawerData(await _api('/api/browser/text'));
    } catch (err) {
      elDrawerMeta.textContent = `Error: ${err.message}`;
    }
  }

  function _setExpanded(flag) {
    expanded = Boolean(flag);
    if (elStage) elStage.classList.toggle('visible', expanded);
    if (elExpandBtn) {
      elExpandBtn.classList.toggle('active', expanded);
      elExpandBtn.textContent = expanded ? '⤡' : '⤢';
      elExpandBtn.title = expanded ? 'Return to 3D wall view' : 'Expand crisp 1:1 view';
    }
    if (expanded && stageCtx) {
      stageCtx.fillStyle = '#0d0f16';
      stageCtx.fillRect(0, 0, vpW, vpH);
      if (channel === 'media' && mediaMode === 'video' && !mediaAudioOnly && videoEl && videoEl.readyState >= 2) {
        _drawLetterboxed(stageCtx, videoEl, vpW, vpH);
      } else {
        stageCtx.drawImage(texCanvas, 0, 0, vpW, vpH);
      }
    }
  }

  // ── Input handling (raycast UV + 1:1 stage + keyboard + drop) ──────────

  function _clientToViewport(clientX, clientY) {
    if (expanded && elStageCanvas) {
      const rect = elStageCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) return null;
      return {
        x: Math.max(0, Math.min(vpW - 1, Math.round(((clientX - rect.left) / rect.width) * vpW))),
        y: Math.max(0, Math.min(vpH - 1, Math.round(((clientY - rect.top) / rect.height) * vpH))),
      };
    }
    const renderer = getRenderer();
    const camera = getCamera();
    if (!renderer || !camera || !screenMesh) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    pointerRay.setFromCamera(pointerNdc, camera);
    const hits = pointerRay.intersectObject(screenMesh, false);
    if (!hits.length || !hits[0].uv) return null;
    const uv = hits[0].uv;
    return {
      x: Math.max(0, Math.min(vpW - 1, Math.round(uv.x * vpW))),
      y: Math.max(0, Math.min(vpH - 1, Math.round((1 - uv.y) * vpH))),
    };
  }

  function _isSurfaceTarget(target) {
    const renderer = getRenderer();
    if (expanded) return target === elStageCanvas;
    return Boolean(renderer && target === renderer.domElement);
  }

  function _onPointerMove(e) {
    if (!opened || !_isSurfaceTarget(e.target)) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!expanded) {
      const renderer = getRenderer();
      if (renderer) renderer.domElement.style.cursor = pt ? 'pointer' : 'default';
    }
    if (!pt || channel !== 'web' || !lastState.running) return;
    const now = performance.now();
    if (now - lastMoveSent < 16) return;
    lastMoveSent = now;
    _sendWs({
      type: 'mouse', event: 'move', x: pt.x, y: pt.y,
      button: 'none', buttons: e.buttons & 15, modifiers: _cdpModifiers(e),
    });
  }

  function _onPointerDown(e) {
    if (!opened || !_isSurfaceTarget(e.target)) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    if (document.activeElement === elUrl) elUrl.blur();

    if (channel === 'media') {
      if (e.button === 0) {
        if (mediaMode === 'idle') _startSignal();
        else _toggleMediaPlay();
      }
      return;
    }

    if (channel === 'reader') {
      if (e.button === 0) {
        const hit = readerHitboxes.find((b) => pt.x >= b.x && pt.x <= b.x + b.w && pt.y >= b.y && pt.y <= b.y + b.h);
        if (hit) _followReaderLink(hit.url);
      }
      return;
    }

    if (!lastState.running) {
      if (lastState.enabled && lastState.available && e.button === 0) _wakeBrowser();
      return;
    }
    e.preventDefault();
    _sendWs({
      type: 'mouse', event: 'down', x: pt.x, y: pt.y,
      button: _mouseButtonName(e.button), buttons: e.buttons & 15,
      click_count: Math.max(1, Math.min(3, e.detail || 1)), modifiers: _cdpModifiers(e),
    });
  }

  function _onPointerUp(e) {
    if (!opened || channel !== 'web' || !_isSurfaceTarget(e.target) || !lastState.running) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    e.preventDefault();
    _sendWs({
      type: 'mouse', event: 'up', x: pt.x, y: pt.y,
      button: _mouseButtonName(e.button), buttons: e.buttons & 15,
      click_count: Math.max(1, Math.min(3, e.detail || 1)), modifiers: _cdpModifiers(e),
    });
  }

  function _onWheel(e) {
    if (!opened || !_isSurfaceTarget(e.target)) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    if (channel === 'reader') {
      e.preventDefault();
      readerScroll += e.deltaY > 0 ? 3 : -3;
      _drawReaderCanvas();
      return;
    }
    if (channel === 'web' && lastState.running) {
      e.preventDefault();
      _sendWs({
        type: 'mouse', event: 'wheel', x: pt.x, y: pt.y,
        delta_x: e.deltaX, delta_y: e.deltaY, modifiers: _cdpModifiers(e),
      });
    }
  }

  function _onContextMenu(e) {
    if (!opened || !_isSurfaceTarget(e.target)) return;
    if (_clientToViewport(e.clientX, e.clientY)) e.preventDefault();
  }

  function _onKeyDown(e) {
    if (!opened) return;
    const inUrl = document.activeElement === elUrl;

    if (e.code === 'Escape') {
      e.preventDefault();
      e.stopImmediatePropagation();
      if (inUrl) elUrl.blur();
      else if (drawerOpen) _setDrawer(false);
      else if (expanded) _setExpanded(false);
      else close();
      return;
    }

    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyL') {
      e.preventDefault(); e.stopImmediatePropagation();
      elUrl.focus(); elUrl.select();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyR') {
      e.preventDefault(); e.stopImmediatePropagation();
      _navAction('reload');
      return;
    }
    if (e.altKey && e.code === 'ArrowLeft') {
      e.preventDefault(); e.stopImmediatePropagation();
      _navAction('back');
      return;
    }
    if (e.altKey && e.code === 'ArrowRight') {
      e.preventDefault(); e.stopImmediatePropagation();
      _navAction('forward');
      return;
    }

    if (inUrl) { e.stopPropagation(); return; }
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyV' && channel === 'web') {
      e.stopPropagation();
      return;
    }

    e.preventDefault();
    e.stopImmediatePropagation();

    if (channel === 'media') {
      if (e.code === 'Space') _toggleMediaPlay();
      else if (e.code === 'KeyM') { mediaMuted = !mediaMuted; _applyAudioGainAndRouting(); _updateMediaBar(); }
      else if (e.code === 'ArrowRight' && mediaMode === 'video' && videoEl) videoEl.currentTime += 5;
      else if (e.code === 'ArrowLeft' && mediaMode === 'video' && videoEl) videoEl.currentTime = Math.max(0, videoEl.currentTime - 5);
      return;
    }

    if (channel === 'reader') {
      const vis = _readerVisibleLines();
      if (e.code === 'ArrowDown' || e.code === 'KeyJ') { readerScroll += 2; _drawReaderCanvas(); }
      else if (e.code === 'ArrowUp' || e.code === 'KeyK') { readerScroll -= 2; _drawReaderCanvas(); }
      else if (e.code === 'PageDown' || e.code === 'Space') { readerScroll += vis - 2; _drawReaderCanvas(); }
      else if (e.code === 'PageUp') { readerScroll -= vis - 2; _drawReaderCanvas(); }
      else if (e.code === 'Home') { readerScroll = 0; _drawReaderCanvas(); }
      else if (e.code === 'End') { readerScroll = readerLines.length; _drawReaderCanvas(); }
      else if (/^[0-9]$/.test(e.key)) {
        readerDigitBuf = (readerDigitBuf + e.key).slice(-3);
        clearTimeout(readerDigitTimer);
        readerDigitTimer = setTimeout(() => { readerDigitBuf = ''; if (channel === 'reader') _drawReaderCanvas(); }, 1800);
        _drawReaderCanvas();
      } else if (e.code === 'Enter' && readerDigitBuf) {
        const lid = Number(readerDigitBuf);
        readerDigitBuf = '';
        const match = (readerPage?.links || []).find((l) => Number(l.id) === lid);
        if (match) _followReaderLink(match.url);
        else _drawReaderCanvas();
      }
      return;
    }

    if (!lastState.running) return;
    if (e.key === 'Shift' || e.key === 'Control' || e.key === 'Alt' || e.key === 'Meta') return;
    const mods = _cdpModifiers(e);
    const printable = e.key.length === 1 && !(mods & (1 | 2 | 4));
    _sendWs({
      type: 'key', event: 'down', key: e.key, code: e.code,
      text: printable ? e.key : '', modifiers: mods, windowsVirtualKeyCode: e.keyCode || 0,
    });
  }

  function _onKeyUp(e) {
    if (!opened) return;
    if (document.activeElement === elUrl) { e.stopPropagation(); return; }
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyV' && channel === 'web') { e.stopPropagation(); return; }
    e.preventDefault();
    e.stopImmediatePropagation();
    if (channel !== 'web' || !lastState.running) return;
    if (e.key === 'Shift' || e.key === 'Control' || e.key === 'Alt' || e.key === 'Meta') return;
    _sendWs({
      type: 'key', event: 'up', key: e.key, code: e.code,
      modifiers: _cdpModifiers(e), windowsVirtualKeyCode: e.keyCode || 0,
    });
  }

  function _onPaste(e) {
    if (!opened || channel !== 'web' || !lastState.running) return;
    if (document.activeElement === elUrl) return;
    const text = e.clipboardData ? e.clipboardData.getData('text/plain') : '';
    if (!text) return;
    e.preventDefault();
    _sendWs({ type: 'insert_text', text });
  }

  function _onDragOver(e) {
    if (!opened) return;
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
    }
  }

  function _onDrop(e) {
    if (!opened) return;
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!file) return;
    if ((file.type && (file.type.startsWith('video/') || file.type.startsWith('audio/'))) || MEDIA_EXT_RE.test(file.name)) {
      e.preventDefault();
      _playLocalFile(file);
    }
  }

  function _attachInputListeners() {
    window.addEventListener('pointermove', _onPointerMove);
    window.addEventListener('pointerdown', _onPointerDown);
    window.addEventListener('pointerup', _onPointerUp);
    window.addEventListener('wheel', _onWheel, { passive: false });
    window.addEventListener('contextmenu', _onContextMenu);
    window.addEventListener('keydown', _onKeyDown, true);
    window.addEventListener('keyup', _onKeyUp, true);
    window.addEventListener('paste', _onPaste);
    window.addEventListener('dragover', _onDragOver);
    window.addEventListener('drop', _onDrop);
  }

  function _detachInputListeners() {
    window.removeEventListener('pointermove', _onPointerMove);
    window.removeEventListener('pointerdown', _onPointerDown);
    window.removeEventListener('pointerup', _onPointerUp);
    window.removeEventListener('wheel', _onWheel);
    window.removeEventListener('contextmenu', _onContextMenu);
    window.removeEventListener('keydown', _onKeyDown, true);
    window.removeEventListener('keyup', _onKeyUp, true);
    window.removeEventListener('paste', _onPaste);
    window.removeEventListener('dragover', _onDragOver);
    window.removeEventListener('drop', _onDrop);
    const renderer = getRenderer();
    if (renderer) renderer.domElement.style.cursor = 'default';
  }

  // ── Open / close & per-frame update ────────────────────────────────────

  function open() {
    if (!initialized || opened) return;
    if (typeof getMode === 'function' && getMode() !== 'fps') return;
    const camera = getCamera();
    const controls = getControls();
    if (!camera) return;

    if (playInteractSound) playInteractSound();
    if (moveState) {
      moveState.forward = false; moveState.backward = false;
      moveState.left = false; moveState.right = false; moveState.sprint = false;
    }

    opened = true;
    window.__artemis_consume_keys = true;
    document.body.classList.add('sage-browser-open');
    document.getElementById('lock-screen')?.classList.add('hidden');
    document.getElementById('interact-prompt')?.classList.remove('visible');
    if (controls && controls.isLocked) controls.unlock();

    if (!savedPos) {
      savedPos = camera.position.clone();
      savedQuat = camera.quaternion.clone();
    }

    const dist = camera.position.distanceTo(focusPos);
    if (dist > 6.5) {
      camera.position.copy(focusPos);
      camera.quaternion.copy(focusQuat);
      glide = null;
    } else {
      glide = {
        fromPos: camera.position.clone(), toPos: focusPos.clone(),
        fromQuat: camera.quaternion.clone(), toQuat: focusQuat.clone(),
        elapsed: 0, duration: 0.34, onDone: null,
      };
    }

    elBar?.classList.add('visible');
    elHint?.classList.add('visible');
    _attachInputListeners();
    _redrawActiveCanvas();
    _updateHardwareAndChrome();
    _refreshStatus();
    _syncStreamQuality();
  }

  function close(opts = {}) {
    if (!opened) return;
    const immediate = Boolean(opts && opts.immediate);

    opened = false;
    window.__artemis_consume_keys = false;
    _setExpanded(false);
    _setDrawer(false);
    _detachInputListeners();

    document.body.classList.remove('sage-browser-open');
    elBar?.classList.remove('visible');
    elHint?.classList.remove('visible');
    elWake?.classList.remove('visible');
    elMediaBar?.classList.remove('visible');
    document.body.style.cursor = 'default';

    const camera = getCamera();
    const targetPos = savedPos ? savedPos.clone() : null;
    const targetQuat = savedQuat ? savedQuat.clone() : null;
    savedPos = null;
    savedQuat = null;
    const finish = () => { if (typeof onClosed === 'function') onClosed(); };

    if (camera && targetPos && targetQuat) {
      const dist = camera.position.distanceTo(targetPos);
      if (immediate || dist > 6.5) {
        camera.position.copy(targetPos);
        camera.quaternion.copy(targetQuat);
        glide = null;
        if (!immediate) finish();
      } else {
        glide = {
          fromPos: camera.position.clone(), toPos: targetPos,
          fromQuat: camera.quaternion.clone(), toQuat: targetQuat,
          elapsed: 0, duration: 0.26, onDone: finish,
        };
      }
    } else if (!immediate) {
      finish();
    }

    _syncStreamQuality();
  }

  function update(delta) {
    const dt = Math.min(delta || 0, 0.05);

    if (glide) {
      const camera = getCamera();
      if (!camera) {
        glide = null;
      } else {
        glide.elapsed += dt;
        const t = Math.min(1, glide.elapsed / glide.duration);
        const k = _easeOutCubic(t);
        camera.position.lerpVectors(glide.fromPos, glide.toPos, k);
        camera.quaternion.slerpQuaternions(glide.fromQuat, glide.toQuat, k);
        if (t >= 1) {
          const done = glide.onDone;
          glide = null;
          if (done) done();
        }
      }
    }

    if (mediaMode !== 'idle') {
      _updateAudioListener();
      if (channel === 'media') {
        if (mediaMode === 'signal' || (mediaMode === 'video' && mediaAudioOnly)) {
          animAccum += dt;
          const step = (opened || expanded) ? 0.016 : 0.033;
          if (animAccum >= step) {
            const d = animAccum;
            animAccum = 0;
            _drawMediaVisualizer(d);
          }
        } else if (expanded && stageCtx && mediaMode === 'video' && videoEl && videoEl.readyState >= 2) {
          stageCtx.fillStyle = '#0d0f16';
          stageCtx.fillRect(0, 0, vpW, vpH);
          _drawLetterboxed(stageCtx, videoEl, vpW, vpH);
        }
        if (opened) _updateMediaBar();
      }

      // Periodically report server-backed media playback position so Sage can read it
      if (lastState.enabled && mediaMode === 'video' && mediaItem && !mediaItem.is_local_blob && videoEl) {
        const now = performance.now();
        if (now - mediaStatePushTs > 2000) {
          mediaStatePushTs = now;
          fetch(`${apiBase}/api/browser/media/state`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              playing: !videoEl.paused,
              current_time: Number.isFinite(videoEl.currentTime) ? videoEl.currentTime : 0,
              duration: Number.isFinite(videoEl.duration) ? videoEl.duration : 0,
              muted: mediaMuted,
              volume: mediaVolume,
              spatial: mediaSpatial,
            }),
          }).catch(() => {});
        }
      }
    }
  }

  // ── DOM wiring & init ──────────────────────────────────────────────────

  function _bindDom() {
    const $ = (id) => document.getElementById(id);
    elBar = $('sage-browser-bar');
    elUrl = $('sb-url');
    elBack = $('sb-back');
    elFwd = $('sb-fwd');
    elReload = $('sb-reload');
    elHome = $('sb-home');
    elDot = $('sb-dot');
    elStatus = $('sb-status');
    elTextBtn = $('sb-text-btn');
    elExpandBtn = $('sb-expand-btn');
    elPowerBtn = $('sb-power-btn');
    elCloseBtn = $('sb-close-btn');
    elHint = $('sage-browser-hint');
    elWake = $('sage-browser-wake');
    elWakeTitle = $('sb-wake-title');
    elWakeSub = $('sb-wake-sub');
    elWakeBtn = $('sb-wake-btn');
    elWakeAltBtn = $('sb-wake-alt-btn');
    elStage = $('sage-browser-stage');
    elStageCanvas = $('sage-browser-canvas');
    if (elStageCanvas) {
      elStageCanvas.width = vpW;
      elStageCanvas.height = vpH;
      stageCtx = elStageCanvas.getContext('2d', { alpha: false });
    }
    elDrawer = $('sage-browser-drawer');
    elDrawerMeta = $('sb-drawer-meta');
    elDrawerText = $('sb-drawer-text');
    elDrawerElements = $('sb-drawer-elements');
    elDrawerRefresh = $('sb-drawer-refresh');
    elDrawerClose = $('sb-drawer-close');

    elChBtns = {
      media: $('sb-ch-media'),
      reader: $('sb-ch-reader'),
      web: $('sb-ch-web'),
    };
    elMediaFile = $('sb-media-file');
    elMediaBar = $('sage-browser-media-bar');
    elMPlay = $('sb-m-play');
    elMTime = $('sb-m-time');
    elMScrub = $('sb-m-scrub');
    elMDur = $('sb-m-dur');
    elMMute = $('sb-m-mute');
    elMVol = $('sb-m-vol');
    elMEngine = $('sb-m-engine');
    elMSpatial = $('sb-m-spatial');
    elMSnap = $('sb-m-snap');
    elMFile = $('sb-m-file');
    elMStop = $('sb-m-stop');

    for (const [id, btn] of Object.entries(elChBtns)) {
      btn?.addEventListener('click', () => _setChannel(id));
    }

    elBack?.addEventListener('click', () => _navAction('back'));
    elFwd?.addEventListener('click', () => _navAction('forward'));
    elReload?.addEventListener('click', () => _navAction('reload'));
    elHome?.addEventListener('click', () => _navAction('home'));
    elTextBtn?.addEventListener('click', () => _setDrawer(!drawerOpen));
    elExpandBtn?.addEventListener('click', () => _setExpanded(!expanded));
    elPowerBtn?.addEventListener('click', () => {
      if (channel === 'media') {
        if (mediaMode === 'idle') _startSignal();
        else _stopMedia({ notifyServer: true });
      } else if (channel === 'reader') {
        const u = readerPage?.url || 'sage://home';
        _setChannel('web');
        _navigateWeb(u);
      } else {
        if (lastState.running) _stopBrowser();
        else _wakeBrowser();
      }
    });
    elCloseBtn?.addEventListener('click', () => close());

    elWakeBtn?.addEventListener('click', () => {
      if (channel === 'media') {
        if (mediaError && mediaFailedUrl && lastState.available) {
          const url = mediaFailedUrl;
          _stopMedia({ notifyServer: true });
          _setChannel('web');
          _navigateWeb(url);
        } else {
          _startSignal();
        }
      } else if (!lastState.enabled) _setChannel('media');
      else _wakeBrowser();
    });
    elWakeAltBtn?.addEventListener('click', () => elMediaFile?.click());

    elMediaFile?.addEventListener('change', () => {
      const f = elMediaFile.files && elMediaFile.files[0];
      elMediaFile.value = '';
      if (f) _playLocalFile(f);
    });

    elMPlay?.addEventListener('click', () => _toggleMediaPlay());
    elMMute?.addEventListener('click', () => {
      mediaMuted = !mediaMuted;
      _applyAudioGainAndRouting();
      _updateMediaBar();
    });
    elMVol?.addEventListener('input', () => {
      mediaVolume = Number(elMVol.value);
      if (mediaVolume > 0 && mediaMuted) mediaMuted = false;
      _applyAudioGainAndRouting();
      _updateMediaBar();
    });
    elMEngine?.addEventListener('click', () => {
      const idx = MEDIA_ENGINE_CYCLE.indexOf(mediaEnginePref);
      mediaEnginePref = MEDIA_ENGINE_CYCLE[(idx + 1) % MEDIA_ENGINE_CYCLE.length];
      _updateMediaBar();
      if (showToast) showToast(`Media engine: ${mediaEnginePref.toUpperCase()}`, 'info');
      if (mediaMode === 'video' && mediaItem && !mediaItem.is_local_blob && mediaItem.source_url) {
        _loadMediaUrl(mediaItem.source_url, { allowWebFallback: false });
      }
    });
    elMSpatial?.addEventListener('click', () => {
      mediaSpatial = !mediaSpatial;
      _applyAudioGainAndRouting();
      _updateMediaBar();
    });
    elMSnap?.addEventListener('click', () => _captureMediaSnapshot());
    elMFile?.addEventListener('click', () => elMediaFile?.click());
    elMStop?.addEventListener('click', () => _stopMedia({ notifyServer: true }));
    elMScrub?.addEventListener('pointerdown', () => { mediaScrubbing = true; });
    elMScrub?.addEventListener('pointerup', () => { mediaScrubbing = false; });
    elMScrub?.addEventListener('change', () => {
      mediaScrubbing = false;
      if (mediaMode === 'video' && videoEl && Number.isFinite(Number(elMScrub.value))) {
        _seekMedia(Number(elMScrub.value));
      }
    });

    elDrawerRefresh?.addEventListener('click', () => _refreshSageView());
    elDrawerClose?.addEventListener('click', () => _setDrawer(false));

    const form = $('sb-url-form');
    form?.addEventListener('submit', (e) => {
      e.preventDefault();
      if (!elUrl) return;
      const val = elUrl.value;
      elUrl.blur();
      _navigateSmart(val);
    });
    elUrl?.addEventListener('focus', () => elUrl.select());

    elDrawerElements?.addEventListener('click', async (e) => {
      const btn = e.target && e.target.closest ? e.target.closest('.sb-el-item') : null;
      if (!btn) return;
      const url = btn.getAttribute('data-sage-url');
      const seek = btn.getAttribute('data-sage-seek');
      if (url && channel === 'reader') {
        _followReaderLink(url);
        return;
      }
      if (seek !== null && channel === 'media' && mediaMode === 'video' && videoEl) {
        _seekMedia(Number(seek) || 0);
        return;
      }
      if (channel === 'web' && lastState.running) {
        const id = Number(btn.getAttribute('data-sage-el'));
        if (!id) return;
        try {
          await _api('/api/browser/click', { method: 'POST', body: JSON.stringify({ element_id: id }) });
          setTimeout(() => { if (drawerOpen && lastState.running) _refreshSageView(); }, 450);
        } catch (err) {
          if (showToast) showToast(err.message, 'error');
        }
      }
    });

    document.addEventListener('visibilitychange', _syncStreamQuality);
  }

  function init() {
    if (initialized) return;
    initialized = true;
    _bindDom();
    _buildMonitor();
    _updateHardwareAndChrome();
    _refreshStatus();
  }

  function setAnchor(opts = {}) {
    if (typeof opts.x === 'number') MONITOR.x = opts.x;
    if (typeof opts.y === 'number') MONITOR.y = opts.y;
    if (typeof opts.z === 'number') MONITOR.z = opts.z;
    if (typeof opts.rotY === 'number') MONITOR.rotY = opts.rotY;
    if (typeof opts.focusDist === 'number') MONITOR.focusDist = opts.focusDist;
    if (typeof opts.interactDist === 'number') MONITOR.interactDist = opts.interactDist;
    const scale = (typeof opts.scale === 'number' && opts.scale > 0.1) ? opts.scale : 1.0;

    if (monitorGroup) {
      monitorGroup.position.set(MONITOR.x, MONITOR.y, MONITOR.z);
      monitorGroup.rotation.set(0, MONITOR.rotY, 0);
      monitorGroup.scale.setScalar(scale);
    }
    if (screenMesh && screenMesh.userData) {
      screenMesh.userData.interactDist = MONITOR.interactDist;
    }
    // Recompute focus camera straight out along the monitor's outward normal (+Z rotated by rotY)
    const nx = Math.sin(MONITOR.rotY);
    const nz = Math.cos(MONITOR.rotY);
    focusPos.set(MONITOR.x + nx * MONITOR.focusDist, MONITOR.y, MONITOR.z + nz * MONITOR.focusDist);
    const lookMat = new THREE.Matrix4().lookAt(
      focusPos,
      new THREE.Vector3(MONITOR.x, MONITOR.y, MONITOR.z),
      new THREE.Vector3(0, 1, 0)
    );
    focusQuat.setFromRotationMatrix(lookMat);
    if (pannerNode) {
      if (pannerNode.positionX) {
        pannerNode.positionX.value = MONITOR.x;
        pannerNode.positionY.value = MONITOR.y;
        pannerNode.positionZ.value = MONITOR.z;
      } else if (typeof pannerNode.setPosition === 'function') {
        pannerNode.setPosition(MONITOR.x, MONITOR.y, MONITOR.z);
      }
    }
    if (typeof opts.visible === 'boolean') setVisible(opts.visible);
  }

  function setVisible(vis) {
    const show = Boolean(vis);
    if (monitorGroup) monitorGroup.visible = show;
    if (bounceLight) bounceLight.visible = show;
    if (screenMesh) screenMesh.visible = show;
    _syncStreamQuality();
  }

  function seekMediaBy(deltaSec) {
    if (mediaMode !== 'video' || !videoEl || !Number.isFinite(videoEl.duration) || videoEl.duration <= 0) return;
    const next = Math.max(0, Math.min(videoEl.duration, (videoEl.currentTime || 0) + Number(deltaSec || 0)));
    videoEl.currentTime = next;
    _updateHardwareAndChrome();
  }

  return {
    init,
    open,
    close,
    update,
    setAnchor,
    setVisible,
    togglePlay: _toggleMediaPlay,
    seekMediaBy,
    getGroup: () => monitorGroup,
    getScreenMesh: () => screenMesh,
    setChannel: _setChannel,
    startSignal: _startSignal,
    isOpen: () => opened,
    isAnimatingCamera: () => Boolean(glide),
    syncQuality: _syncStreamQuality,
    getStatus: () => ({ ...lastState, channel, mediaMode, mediaPlaying }),
  };
}

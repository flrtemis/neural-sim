/**
 * sage_browser_monitor.js — Interactive 3D wall monitor for Sage's standalone browser.
 *
 * Renders an isolated, windowless Chromium/Edge session (streamed via /ws/browser)
 * directly onto a 16:9 widescreen monitor mounted on the Central Hub wall in /3d.
 * Supports:
 *   - Live ambient viewing from across the room (even when Sage browses via API/MCP)
 *   - Smooth camera glide to stand straight in front of the wall monitor (E / B)
 *   - Direct 3D raycast UV mouse/wheel/keyboard/paste interaction on the wall mesh
 *   - Optional 1:1 expanded crisp canvas view and "Sage View" semantic text/DOM drawer
 *   - Graceful 0-idle-RAM standby and clean offline/local-only messaging
 */

import * as THREE from 'three';
import { escapeHtml } from '/static/js/file_galaxy_core.js';

const MONITOR = {
  // Front-right wall segment of Central Hub (x in [1.4, 4.425], z = -4.5, facing +Z).
  x: 2.90,
  y: 1.68,
  z: -4.385,
  rotY: 0,
  screenW: 2.08,
  screenH: 1.17, // Exact 16:9
  bezelPadX: 0.045,
  bezelPadTop: 0.045,
  bezelPadBottom: 0.068,
  bezelD: 0.042,
  focusDist: 1.245,
  interactDist: 4.0,
  defaultW: 1280,
  defaultH: 720,
};

function _easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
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

function _ledColorForState(st, connecting) {
  if (!st || !st.enabled || !st.available) return 0x565c6b;
  if (st.last_error && !st.running) return 0xe86868;
  if (st.loading || connecting) return 0x6ea8fe;
  if (st.running) return 0x42d392;
  return 0xd4a24c; // Standby
}

export function createSageBrowserMonitor(deps) {
  const {
    apiBase,
    getScene,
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

  // Offscreen backing canvas mirrored to the 3D CanvasTexture (and optional 1:1 stage)
  const texCanvas = document.createElement('canvas');
  texCanvas.width = vpW;
  texCanvas.height = vpH;
  const texCtx = texCanvas.getContext('2d', { alpha: false });

  let monitorGroup = null;
  let screenMesh = null;
  let screenMat = null;
  let screenTex = null;
  let ledMat = null;
  let bounceLight = null;
  const pointerRay = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();

  // DOM elements (populated in init())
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
  let elStage = null;
  let elStageCanvas = null;
  let stageCtx = null;
  let elDrawer = null;
  let elDrawerMeta = null;
  let elDrawerText = null;
  let elDrawerElements = null;
  let elDrawerRefresh = null;
  let elDrawerClose = null;

  // Runtime state
  let initialized = false;
  let opened = false;
  let expanded = false;
  let drawerOpen = false;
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
    title: 'Sage Browser',
    can_go_back: false,
    can_go_forward: false,
    width: vpW,
    height: vpH,
    last_error: null,
    reason: 'Checking browser service…',
  };

  // WebSocket stream state
  let ws = null;
  let wsReconnectTimer = null;
  let wsBackoffMs = 1000;
  let decoding = false;
  let pendingBlob = null;
  let lastMoveSent = 0;

  // Camera glide animation state
  const focusPos = new THREE.Vector3(MONITOR.x, MONITOR.y, MONITOR.z + MONITOR.focusDist);
  const focusQuat = new THREE.Quaternion(); // Facing -Z (rotY = 0)
  let savedPos = null;
  let savedQuat = null;
  let glide = null; // { fromPos, toPos, fromQuat, toQuat, elapsed, duration, onDone }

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
      screenTex.dispose();
      screenTex = _createScreenTexture();
      screenMat.map = screenTex;
      screenMat.needsUpdate = true;
    }
    if (!hasLiveFrame) _drawStatusScreen();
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
    ctx.font = '600 20px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('SAGE  ·  STANDALONE BROWSER', c.width / 2, c.height / 2 + 1);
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

    // Outer anodized dark bezel
    const bezelMat = new THREE.MeshStandardMaterial({
      color: 0x13151b,
      roughness: 0.34,
      metalness: 0.62,
    });
    const bezel = new THREE.Mesh(
      new THREE.BoxGeometry(outerW, outerH, MONITOR.bezelD),
      bezelMat
    );
    bezel.position.set(0, bezelOffsetY, 0);
    bezel.castShadow = true;
    bezel.receiveShadow = true;
    monitorGroup.add(bezel);

    // Thin metallic rim accent
    const rimMat = new THREE.MeshStandardMaterial({
      color: 0x4b4438,
      roughness: 0.4,
      metalness: 0.72,
    });
    const rim = new THREE.Mesh(
      new THREE.BoxGeometry(outerW + 0.012, outerH + 0.012, MONITOR.bezelD - 0.012),
      rimMat
    );
    rim.position.set(0, bezelOffsetY, -0.006);
    monitorGroup.add(rim);

    // Wall mount bracket
    const mountMat = new THREE.MeshStandardMaterial({
      color: 0x262932,
      roughness: 0.45,
      metalness: 0.7,
    });
    const bracket = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.32, 0.04), mountMat);
    bracket.position.set(0, bezelOffsetY, -MONITOR.bezelD / 2 - 0.018);
    monitorGroup.add(bracket);

    // Screen plane (toneMapped: false + soft 0xd4d8e2 prevents UnrealBloom washout)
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
      label: "Sage's Browser Monitor",
      interactDist: MONITOR.interactDist,
    };
    monitorGroup.add(screenMesh);
    interactiveObjects.push(screenMesh);

    // Chin status LED
    ledMat = new THREE.MeshBasicMaterial({ color: 0xd4a24c, toneMapped: false });
    const led = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.010, 0.006), ledMat);
    led.position.set(0, -MONITOR.screenH / 2 - MONITOR.bezelPadBottom / 2, MONITOR.bezelD / 2 + 0.003);
    monitorGroup.add(led);

    // Subtle nameplate above monitor
    const npTex = _makeNameplateTexture();
    const npMat = new THREE.MeshStandardMaterial({
      map: npTex,
      emissive: 0xffffff,
      emissiveMap: npTex,
      emissiveIntensity: 0.16,
      roughness: 0.7,
      metalness: 0.2,
    });
    const nameplate = new THREE.Mesh(new THREE.PlaneGeometry(0.92, 0.10), npMat);
    nameplate.position.set(0, outerH / 2 + bezelOffsetY + 0.095, -0.008);
    monitorGroup.add(nameplate);

    // Soft ambient screen glow onto the surrounding hub floor/wall
    bounceLight = new THREE.PointLight(0x88aad8, 0.09, 3.6, 2);
    bounceLight.position.set(0, 0, 0.25);
    monitorGroup.add(bounceLight);

    scene.add(monitorGroup);
    _drawStatusScreen();
  }

  function _drawStatusScreen() {
    if (!texCtx) return;
    const w = vpW;
    const h = vpH;
    const ctx = texCtx;

    // Lumen-inspired #14151a dark canvas with subtle dual radial glow
    ctx.fillStyle = '#14151a';
    ctx.fillRect(0, 0, w, h);

    const g1 = ctx.createRadialGradient(w * 0.5, h * 0.36, 10, w * 0.5, h * 0.36, w * 0.42);
    g1.addColorStop(0, lastState.running ? 'rgba(66,211,146,0.16)' : 'rgba(110,168,254,0.14)');
    g1.addColorStop(1, 'rgba(20,21,26,0)');
    ctx.fillStyle = g1;
    ctx.fillRect(0, 0, w, h);

    // Subtle inset border frame
    ctx.strokeStyle = 'rgba(212,197,169,0.12)';
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, w - 48, h - 48);

    // Center aperture emblem
    const cx = w / 2;
    const cy = h * 0.34;
    ctx.beginPath();
    ctx.arc(cx, cy, 42, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(212,197,169,0.48)';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, Math.PI * 2);
    const dotGrad = ctx.createLinearGradient(cx - 14, cy - 14, cx + 14, cy + 14);
    dotGrad.addColorStop(0, '#7aa2f7');
    dotGrad.addColorStop(1, '#d4c5a9');
    ctx.fillStyle = dotGrad;
    ctx.fill();

    // Title
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#f2ede1';
    ctx.font = '500 44px "Segoe UI", system-ui, sans-serif';
    ctx.fillText('S A G E   B R O W S E R', cx, h * 0.50);

    // Subtitle
    let sub = 'Checking local browser service…';
    let pill = 'STANDBY';
    let pillColor = '#d4c5a9';
    if (!lastState.enabled) {
      sub = 'Activates automatically on local loopback (127.0.0.1)';
      pill = 'LOCAL-ONLY SESSION';
      pillColor = '#8f96a8';
    } else if (!lastState.available) {
      sub = lastState.mode === 'external'
        ? `External service offline (${lastState.upstream || 'SAGE_BROWSER_URL'})`
        : 'No Edge or Chromium browser detected on this host';
      pill = 'ENGINE UNAVAILABLE';
      pillColor = '#e08b6c';
    } else if (waking || (lastState.running && !hasLiveFrame)) {
      sub = `Starting ${lastState.engine_name}…`;
      pill = 'WAKING UP…';
      pillColor = '#6ea8fe';
    } else if (lastState.last_error) {
      sub = String(lastState.last_error).slice(0, 96);
      pill = 'PRESS E TO RETRY';
      pillColor = '#e86868';
    } else {
      sub = `${lastState.engine_name} · Isolated profile · 0 idle RAM`;
      pill = 'PRESS E OR B TO WAKE & BROWSE';
      pillColor = '#42d392';
    }

    ctx.fillStyle = 'rgba(218,222,232,0.72)';
    ctx.font = '400 22px "Segoe UI", system-ui, sans-serif';
    ctx.fillText(sub, cx, h * 0.585);

    // Status pill
    ctx.font = '600 17px "Segoe UI", system-ui, sans-serif';
    const tw = ctx.measureText(pill).width;
    const pw = tw + 52;
    const ph = 42;
    const px = cx - pw / 2;
    const py = h * 0.675 - ph / 2;
    ctx.fillStyle = 'rgba(255,255,255,0.05)';
    ctx.strokeStyle = pillColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(px, py, pw, ph, 21);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = pillColor;
    ctx.fillText(pill, cx, h * 0.675 + 1);

    // Bottom metadata strip
    ctx.fillStyle = 'rgba(190,196,210,0.42)';
    ctx.font = '400 15px "Cascadia Code", "Consolas", monospace';
    ctx.fillText(
      `API: /api/browser/*   ·   WS: /ws/browser   ·   MODE: ${(lastState.mode || 'embedded').toUpperCase()}`,
      cx,
      h - 46
    );

    if (screenTex) screenTex.needsUpdate = true;
    if (expanded && stageCtx) stageCtx.drawImage(texCanvas, 0, 0);
  }

  function _updateHardwareAndChrome() {
    const color = _ledColorForState(lastState, waking);
    if (ledMat) ledMat.color.setHex(color);
    if (bounceLight) {
      bounceLight.intensity = lastState.running ? 0.22 : 0.08;
      bounceLight.color.setHex(lastState.running ? 0xa8c2e8 : 0x7084a4);
    }

    if (!elBar) return;
    const active = Boolean(lastState.enabled && lastState.available);
    const running = Boolean(lastState.running);

    if (document.activeElement !== elUrl) {
      elUrl.value = lastState.url || 'sage://home';
    }
    elUrl.disabled = !active;
    elBack.disabled = !running || !lastState.can_go_back;
    elFwd.disabled = !running || !lastState.can_go_forward;
    elReload.disabled = !running;
    elHome.disabled = !active;
    elTextBtn.disabled = !running;
    elPowerBtn.disabled = !active || waking;
    elPowerBtn.title = running ? 'Put browser to sleep (0 idle RAM)' : 'Wake browser';
    elPowerBtn.classList.toggle('is-on', running);

    const hexCss = '#' + color.toString(16).padStart(6, '0');
    elDot.style.background = hexCss;
    elDot.style.boxShadow = running ? `0 0 8px ${hexCss}` : 'none';

    if (!lastState.enabled) {
      elStatus.textContent = 'Local only';
    } else if (!lastState.available) {
      elStatus.textContent = 'Offline';
    } else if (waking) {
      elStatus.textContent = 'Waking…';
    } else if (lastState.loading) {
      elStatus.textContent = 'Loading…';
    } else if (running) {
      elStatus.textContent = `${lastState.engine === 'msedge' ? 'Edge' : lastState.engine} · Live`;
    } else {
      elStatus.textContent = 'Standby';
    }

    // Wake prompt pill (only while focused and not actively streaming)
    const showWake = opened && !running;
    elWake.classList.toggle('visible', showWake);
    if (showWake) {
      if (!lastState.enabled) {
        elWakeTitle.textContent = 'Local-Only Browser Monitor';
        elWakeSub.textContent = lastState.reason || 'Run NeuralSim.exe on 127.0.0.1 (or python sage_browser.py) to enable Sage’s browser.';
        elWakeBtn.style.display = 'none';
      } else if (!lastState.available) {
        elWakeTitle.textContent = 'Browser Engine Not Found';
        elWakeSub.textContent = lastState.reason || 'Install Microsoft Edge or Chromium, or set SAGE_BROWSER_BIN.';
        elWakeBtn.style.display = 'none';
      } else {
        elWakeTitle.textContent = waking ? 'Starting Sage’s Browser…' : 'Sage’s Browser is in Standby';
        elWakeSub.textContent = waking
          ? `Launching isolated ${lastState.engine_name} with its own profile…`
          : (lastState.last_error || `${lastState.engine_name} · separate from your own Lumen.exe profile · 0 idle RAM.`);
        elWakeBtn.style.display = '';
        elWakeBtn.disabled = waking;
        elWakeBtn.textContent = waking ? 'Waking…' : '⏻ Wake Browser';
      }
    }

    if (!running) {
      hasLiveFrame = false;
      _drawStatusScreen();
    } else if (!hasLiveFrame) {
      _drawStatusScreen();
    }
  }

  function _applyState(next) {
    if (!next || typeof next !== 'object') return;
    lastState = { ...lastState, ...next };
    if (next.running) waking = false;
    if (next.last_error && !next.running) waking = false;
    if (next.width && next.height) _resizeBacking(next.width, next.height);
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
      throw new Error(data.detail || `HTTP ${resp.status}`);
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
    if (document.hidden || (!inFps && !opened)) {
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
      texCtx.drawImage(bmp, 0, 0, vpW, vpH);
      bmp.close();
      hasLiveFrame = true;
      if (screenTex) screenTex.needsUpdate = true;
      if (expanded && stageCtx) {
        stageCtx.drawImage(texCanvas, 0, 0, vpW, vpH);
      }
    } catch {
      // Ignore transient corrupted/aborted frame
    } finally {
      decoding = false;
      if (pendingBlob) _drainFrameQueue();
    }
  }

  function _connectWs() {
    if (!lastState.enabled || ws) return;
    clearTimeout(wsReconnectTimer);
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws/browser`;
    let sock;
    try {
      sock = new WebSocket(url);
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
          } else if (msg.type === 'error' && msg.message) {
            if (showToast) showToast(`Browser: ${msg.message}`, 'error');
            waking = false;
            _updateHardwareAndChrome();
          }
        } catch {
          // Ignore malformed control frame
        }
      }
    });

    sock.addEventListener('close', (ev) => {
      if (ws === sock) ws = null;
      if (ev.code === 1008) return; // Policy/disabled — do not spam retries
      if (!lastState.enabled) return;
      wsReconnectTimer = setTimeout(() => {
        wsBackoffMs = Math.min(12000, wsBackoffMs * 1.6);
        _connectWs();
      }, wsBackoffMs);
    });
  }

  // ── Actions ────────────────────────────────────────────────────────────

  async function _wakeBrowser(initialUrl) {
    if (!lastState.enabled || !lastState.available || waking) return;
    waking = true;
    lastState.last_error = null;
    _updateHardwareAndChrome();
    _drawStatusScreen();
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
      if (drawerOpen) _setDrawer(false);
    } catch (err) {
      if (showToast) showToast(`Stop failed: ${err.message}`, 'error');
    }
  }

  async function _navigate(rawUrl) {
    const target = String(rawUrl || '').trim();
    if (!target || !lastState.enabled || !lastState.available) return;
    if (!lastState.running) {
      await _wakeBrowser(target);
      return;
    }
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

  async function _action(name) {
    if (name === 'start') return _wakeBrowser();
    if (name === 'stop') return _stopBrowser();
    if (!lastState.enabled || !lastState.available) return;
    if (!_sendWs({ type: 'action', action: name })) {
      try {
        const st = await _api(`/api/browser/${name}`, { method: 'POST', body: '{}' });
        _applyState(st);
      } catch (err) {
        if (showToast) showToast(err.message, 'error');
      }
    }
  }

  // ── Sage View (structured semantic DOM & text drawer) ──────────────────

  function _setDrawer(flag) {
    drawerOpen = Boolean(flag);
    if (elDrawer) elDrawer.classList.toggle('open', drawerOpen);
    if (elTextBtn) elTextBtn.classList.toggle('active', drawerOpen);
    if (drawerOpen && lastState.running) _refreshSageView();
  }

  async function _refreshSageView() {
    if (!elDrawerMeta || !lastState.running) return;
    elDrawerMeta.textContent = 'Reading DOM…';
    try {
      const data = await _api('/api/browser/text');
      const count = Array.isArray(data.elements) ? data.elements.length : 0;
      elDrawerMeta.textContent = `${count} interactive elements · ${(data.text || '').length.toLocaleString()} chars${data.truncated ? ' (truncated)' : ''}`;
      elDrawerText.textContent = data.text || '(No visible text on page)';

      if (!count) {
        elDrawerElements.innerHTML = '<div class="sb-empty">No interactive elements found.</div>';
      } else {
        elDrawerElements.innerHTML = data.elements.slice(0, 80).map((el) => {
          const id = Number(el.id) || 0;
          const role = escapeHtml(String(el.role || el.tag || 'el'));
          const label = escapeHtml(String(el.label || ''));
          return `<button type="button" class="sb-el-item" data-sage-el="${id}" title="Click element #${id}">
            <span class="sb-el-id">[${id}]</span>
            <span class="sb-el-role">${role}</span>
            <span class="sb-el-lbl">${label}</span>
          </button>`;
        }).join('');
      }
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
      stageCtx.drawImage(texCanvas, 0, 0, vpW, vpH);
    }
  }

  // ── Direct 3D raycast & 1:1 canvas input ───────────────────────────────

  function _clientToViewport(clientX, clientY) {
    if (expanded && elStageCanvas) {
      const rect = elStageCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) return null;
      const u = (clientX - rect.left) / rect.width;
      const v = (clientY - rect.top) / rect.height;
      return {
        x: Math.max(0, Math.min(vpW - 1, Math.round(u * vpW))),
        y: Math.max(0, Math.min(vpH - 1, Math.round(v * vpH))),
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
    if (!pt || !lastState.running) return;
    const now = performance.now();
    if (now - lastMoveSent < 16) return;
    lastMoveSent = now;
    _sendWs({
      type: 'mouse',
      event: 'move',
      x: pt.x,
      y: pt.y,
      button: 'none',
      buttons: e.buttons & 15,
      modifiers: _cdpModifiers(e),
    });
  }

  function _onPointerDown(e) {
    if (!opened || !_isSurfaceTarget(e.target)) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    if (document.activeElement === elUrl) elUrl.blur();
    if (!lastState.running) {
      if (lastState.enabled && lastState.available && e.button === 0) _wakeBrowser();
      return;
    }
    e.preventDefault();
    _sendWs({
      type: 'mouse',
      event: 'down',
      x: pt.x,
      y: pt.y,
      button: _mouseButtonName(e.button),
      buttons: e.buttons & 15,
      click_count: Math.max(1, Math.min(3, e.detail || 1)),
      modifiers: _cdpModifiers(e),
    });
  }

  function _onPointerUp(e) {
    if (!opened || !_isSurfaceTarget(e.target) || !lastState.running) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    e.preventDefault();
    _sendWs({
      type: 'mouse',
      event: 'up',
      x: pt.x,
      y: pt.y,
      button: _mouseButtonName(e.button),
      buttons: e.buttons & 15,
      click_count: Math.max(1, Math.min(3, e.detail || 1)),
      modifiers: _cdpModifiers(e),
    });
  }

  function _onWheel(e) {
    if (!opened || !_isSurfaceTarget(e.target) || !lastState.running) return;
    const pt = _clientToViewport(e.clientX, e.clientY);
    if (!pt) return;
    e.preventDefault();
    _sendWs({
      type: 'mouse',
      event: 'wheel',
      x: pt.x,
      y: pt.y,
      delta_x: e.deltaX,
      delta_y: e.deltaY,
      modifiers: _cdpModifiers(e),
    });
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
      if (inUrl) {
        elUrl.blur();
      } else if (drawerOpen) {
        _setDrawer(false);
      } else if (expanded) {
        _setExpanded(false);
      } else {
        close();
      }
      return;
    }

    // Browser shortcuts
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyL') {
      e.preventDefault();
      e.stopImmediatePropagation();
      elUrl.focus();
      elUrl.select();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyR') {
      e.preventDefault();
      e.stopImmediatePropagation();
      _action('reload');
      return;
    }
    if (e.altKey && e.code === 'ArrowLeft') {
      e.preventDefault();
      e.stopImmediatePropagation();
      _action('back');
      return;
    }
    if (e.altKey && e.code === 'ArrowRight') {
      e.preventDefault();
      e.stopImmediatePropagation();
      _action('forward');
      return;
    }

    // Allow normal editing inside the address bar while blocking game hotkeys
    if (inUrl) {
      e.stopPropagation();
      return;
    }

    // Let native paste event fire for Ctrl/Cmd+V without sending raw keyV
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyV') {
      e.stopPropagation();
      return;
    }

    e.preventDefault();
    e.stopImmediatePropagation();
    if (!lastState.running) return;
    if (e.key === 'Shift' || e.key === 'Control' || e.key === 'Alt' || e.key === 'Meta') return;

    const mods = _cdpModifiers(e);
    const printable = e.key.length === 1 && !(mods & (1 | 2 | 4));
    _sendWs({
      type: 'key',
      event: 'down',
      key: e.key,
      code: e.code,
      text: printable ? e.key : '',
      modifiers: mods,
      windowsVirtualKeyCode: e.keyCode || 0,
    });
  }

  function _onKeyUp(e) {
    if (!opened) return;
    if (document.activeElement === elUrl) {
      e.stopPropagation();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.code === 'KeyV') {
      e.stopPropagation();
      return;
    }
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!lastState.running) return;
    if (e.key === 'Shift' || e.key === 'Control' || e.key === 'Alt' || e.key === 'Meta') return;
    _sendWs({
      type: 'key',
      event: 'up',
      key: e.key,
      code: e.code,
      modifiers: _cdpModifiers(e),
      windowsVirtualKeyCode: e.keyCode || 0,
    });
  }

  function _onPaste(e) {
    if (!opened || !lastState.running) return;
    if (document.activeElement === elUrl) return;
    const text = e.clipboardData ? e.clipboardData.getData('text/plain') : '';
    if (!text) return;
    e.preventDefault();
    _sendWs({ type: 'insert_text', text });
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
    const renderer = getRenderer();
    if (renderer) renderer.domElement.style.cursor = 'default';
  }

  // ── Open / close & camera glide ────────────────────────────────────────

  function open() {
    if (!initialized || opened) return;
    if (typeof getMode === 'function' && getMode() !== 'fps') return;

    const camera = getCamera();
    const controls = getControls();
    if (!camera) return;

    if (playInteractSound) playInteractSound();

    // Stop any in-flight movement immediately
    if (moveState) {
      moveState.forward = false;
      moveState.backward = false;
      moveState.left = false;
      moveState.right = false;
      moveState.sprint = false;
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
      // Snap cleanly when summoned from a distant room so camera doesn't clip walls
      camera.position.copy(focusPos);
      camera.quaternion.copy(focusQuat);
      glide = null;
    } else {
      glide = {
        fromPos: camera.position.clone(),
        toPos: focusPos.clone(),
        fromQuat: camera.quaternion.clone(),
        toQuat: focusQuat.clone(),
        elapsed: 0,
        duration: 0.34,
        onDone: null,
      };
    }

    elBar?.classList.add('visible');
    elHint?.classList.add('visible');
    _attachInputListeners();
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
    document.body.style.cursor = 'default';

    const camera = getCamera();
    const targetPos = savedPos ? savedPos.clone() : null;
    const targetQuat = savedQuat ? savedQuat.clone() : null;
    savedPos = null;
    savedQuat = null;

    const finish = () => {
      if (typeof onClosed === 'function') onClosed();
    };

    if (camera && targetPos && targetQuat) {
      const dist = camera.position.distanceTo(targetPos);
      if (immediate || dist > 6.5) {
        camera.position.copy(targetPos);
        camera.quaternion.copy(targetQuat);
        glide = null;
        if (!immediate) finish();
      } else {
        glide = {
          fromPos: camera.position.clone(),
          toPos: targetPos,
          fromQuat: camera.quaternion.clone(),
          toQuat: targetQuat,
          elapsed: 0,
          duration: 0.26,
          onDone: finish,
        };
      }
    } else if (!immediate) {
      finish();
    }

    _syncStreamQuality();
  }

  function update(delta) {
    if (!glide) return;
    const camera = getCamera();
    if (!camera) {
      glide = null;
      return;
    }
    glide.elapsed += Math.min(delta || 0, 0.05);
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

    elBack?.addEventListener('click', () => _action('back'));
    elFwd?.addEventListener('click', () => _action('forward'));
    elReload?.addEventListener('click', () => _action('reload'));
    elHome?.addEventListener('click', () => _action('home'));
    elTextBtn?.addEventListener('click', () => _setDrawer(!drawerOpen));
    elExpandBtn?.addEventListener('click', () => _setExpanded(!expanded));
    elPowerBtn?.addEventListener('click', () => {
      if (lastState.running) _stopBrowser();
      else _wakeBrowser();
    });
    elCloseBtn?.addEventListener('click', () => close());
    elWakeBtn?.addEventListener('click', () => _wakeBrowser());
    elDrawerRefresh?.addEventListener('click', () => _refreshSageView());
    elDrawerClose?.addEventListener('click', () => _setDrawer(false));

    const form = $('sb-url-form');
    form?.addEventListener('submit', (e) => {
      e.preventDefault();
      if (!elUrl) return;
      const val = elUrl.value;
      elUrl.blur();
      _navigate(val);
    });
    elUrl?.addEventListener('focus', () => elUrl.select());

    elDrawerElements?.addEventListener('click', async (e) => {
      const btn = e.target && e.target.closest ? e.target.closest('.sb-el-item') : null;
      if (!btn || !lastState.running) return;
      const id = Number(btn.getAttribute('data-sage-el'));
      if (!id) return;
      try {
        await _api('/api/browser/click', { method: 'POST', body: JSON.stringify({ element_id: id }) });
        setTimeout(() => { if (drawerOpen && lastState.running) _refreshSageView(); }, 450);
      } catch (err) {
        if (showToast) showToast(err.message, 'error');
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

  return {
    init,
    open,
    close,
    update,
    isOpen: () => opened,
    isAnimatingCamera: () => Boolean(glide),
    syncQuality: _syncStreamQuality,
    getStatus: () => ({ ...lastState }),
  };
}

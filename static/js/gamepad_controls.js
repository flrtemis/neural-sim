/**
 * gamepad_controls.js — Runtime Microsoft Xbox One / Standard Gamepad API
 * driver for ARTEMIS Tower v3.
 *
 * Works alongside keyboard/mouse without replacing them or requiring browser
 * Pointer Lock. Routes input seamlessly across:
 *   - Entry screen (#lock-screen): A or stick enters FPS; D-Pad picks quick actions
 *   - FPS exploration: analog Left Stick move, Right Stick look, LS/RT sprint,
 *     LT precision zoom, A interact (or hop), RS crouch, B stand up / back,
 *     Y Sage Monitor, RB File Galaxy, LB 2D Observatory drawer, X World Packs,
 *     D-Pad L/R skyline mood/altitude, View Tower Map, Menu Settings
 *   - Modals & Settings: D-Pad / Left Stick spatial focus with warm brass ring,
 *     Left/Right range-slider & <select> editing, Right Stick scroll, A click, B close
 *   - File Galaxy v3: Left Stick fly/pan, Right Stick orbit, LT/RT zoom,
 *     LB/RB cycle layout, X sidebar, Y labels, B exit
 *   - Sage's Wall Monitor: LB/RB switch MEDIA/READER/WEB, A play/pause,
 *     D-Pad L/R seek ±10s, Right Stick Y scroll semantic/reader view, B step back
 */

import {
  XBOX,
  GAMEPAD_DEFAULTS,
  classifyControllerName,
  readStandardSnapshot,
  diffButtons,
  computeRepeatEvents,
  pickSpatialNeighbor,
} from '/static/js/gamepad_core.js';

const MODAL_SELECTORS = [
  '#game-menu.open',
  '#embed-drawer.open',
  '#directory-modal.open',
  '#worlds-modal.open',
  '#elevator-modal.open',
  '#output-modal.open',
  '#dataset-panel.open',
  '#analysis-summary-modal.open',
  '#tool-panel.open',
];

const SCROLLABLE_SELECTORS = [
  '#tp-body', '#dir-grid', '#wm-list', '#output-content',
  '.v3-elev-list', '.gm-body', '#sb-drawer-text',
];

const FOCUSABLE_QUERY = 'button:not([disabled]), a[href], input:not([type="hidden"]):not([disabled]), select:not([disabled])';

const SAGE_CHANNELS = ['media', 'reader', 'web'];

export function createGamepadControls(deps) {
  const {
    getSettings,
    getMode,           // () => 'fps' | 'galaxy' | 'transition'
    isLocked,          // () => boolean (PointerLockControls)
    isGamepadActive,   // () => boolean
    isTransitioning,   // () => boolean
    isSageOpen,        // () => boolean
    getSageBrowser,
    getFileGalaxy,
    isAimingInteract,  // () => boolean
    onEnterGamepadFps, // () => void
    onInteract,        // () => void
    onJump,            // () => void
    onCrouchToggle,    // () => void
    onStandUp,         // () => boolean (true if was crouched)
    onToggleDirectory, // () => void
    onToggleMenu,      // () => void
    onOpenSage,        // () => void
    onToggleGalaxy,    // () => void
    onToggleDrawer,    // () => void
    onOpenWorlds,      // () => void
    onCycleMood,       // (dir) => void
    onCloseTopModal,   // () => boolean
    onFpsInput,        // (frame, dt) => void
    onConnectionChange,// (info | null) => void
    onInputActivity,   // () => void
    onBlocked,         // (reason) => void
  } = deps;

  let activeIndex = -1;
  let connectedInfo = null;
  let blocked = false;
  let blockedNotified = false;
  let lastErrorName = '';
  let lastErrorMsg = '';
  let lastRawPads = [];
  let lastSnap = null;
  let prevPressed = new Array(XBOX.BUTTON_COUNT).fill(false);
  let sprintToggled = false;
  const navTimers = { up: -1, down: -1, left: -1, right: -1 };
  let focusedEl = null;
  let lastModalRoot = null;
  let lockScreenFocused = false;
  let warnedNonStandard = false;

  // Exposed continuous frame state for smooth camera/movement polling
  const fpsFrame = {
    moveX: 0,
    moveY: 0, // -1 forward, +1 backward
    lookX: 0,
    lookY: 0,
    sprint: 0, // 0..1
    aimZoom: 0, // 0..1 (LT)
    active: false,
  };

  function _cfg() {
    const s = typeof getSettings === 'function' ? getSettings() : {};
    return {
      lookSens: Number.isFinite(s?.gpLookSens) ? s.gpLookSens : GAMEPAD_DEFAULTS.lookSens,
      deadzone: Number.isFinite(s?.gpDeadzone) ? s.gpDeadzone : GAMEPAD_DEFAULTS.deadzone,
      invertY: Boolean(s?.gpInvertY ?? GAMEPAD_DEFAULTS.invertY),
      vibration: s?.gpVibration === undefined ? GAMEPAD_DEFAULTS.vibration : Boolean(s.gpVibration),
    };
  }

  function _isInIframe() {
    try { return typeof window !== 'undefined' && window.self !== window.top; }
    catch { return true; }
  }

  function _getGamepadsFn() {
    if (typeof navigator === 'undefined') return null;
    if (typeof navigator.getGamepads === 'function') return () => navigator.getGamepads();
    if (typeof navigator.webkitGetGamepads === 'function') return () => navigator.webkitGetGamepads();
    return null;
  }

  function _pollPads() {
    const fn = _getGamepadsFn();
    if (!fn) {
      lastRawPads = [];
      return [];
    }
    try {
      const list = fn();
      blocked = false;
      lastErrorName = '';
      lastErrorMsg = '';
      lastRawPads = list ? Array.from(list) : [];
      return lastRawPads;
    } catch (err) {
      blocked = true;
      lastErrorName = String(err?.name || 'Error');
      lastErrorMsg = String(err?.message || err || '');
      lastRawPads = [];
      if (!blockedNotified) {
        blockedNotified = true;
        const msg = _isInIframe()
          ? 'Embedded preview iframe blocks Gamepad API (Permissions-Policy). Open ARTEMIS in a new browser tab to use your Xbox controller.'
          : `Gamepad API blocked (${lastErrorName}). Make sure you are on HTTPS or localhost (127.0.0.1) and browser permissions allow controllers.`;
        if (typeof onBlocked === 'function') onBlocked(msg, err);
      }
      return [];
    }
  }

  function _hasRawActivity(pad) {
    if (!pad || !pad.connected) return false;
    const btns = pad.buttons || [];
    for (let i = 0; i < btns.length; i++) {
      const b = btns[i];
      if (typeof b === 'number' ? b > 0.35 : (b && (b.pressed || Number(b.value) > 0.35))) return true;
    }
    const axes = pad.axes || [];
    for (let i = 0; i < Math.min(axes.length, 6); i++) {
      if (Math.abs(Number(axes[i]) || 0) > 0.38) return true;
    }
    return false;
  }

  function _pickPad(pads) {
    const connected = pads.filter((p) => p && p.connected);
    if (connected.length === 0) return null;

    const current = (activeIndex >= 0 && pads[activeIndex] && pads[activeIndex].connected)
      ? pads[activeIndex]
      : null;

    // If the user presses a button/stick on a different connected slot (e.g. a
    // virtual/HID device occupies slot 0 while the real Xbox pad is on slot 1),
    // automatically switch to the pad that actually has live input.
    if (!current || !_hasRawActivity(current)) {
      const activeOther = connected.find((p) => p.index !== activeIndex && _hasRawActivity(p));
      if (activeOther) return activeOther;
    }
    if (current) return current;

    // Initial selection priority: standard Xbox -> any standard -> any Xbox -> first connected
    const isXbox = (p) => classifyControllerName(p.id).family === 'xbox';
    return (
      connected.find((p) => p.mapping === 'standard' && isXbox(p))
      || connected.find((p) => p.mapping === 'standard')
      || connected.find(isXbox)
      || connected[0]
    );
  }

  function _getRawPad() {
    if (activeIndex < 0) return null;
    const pads = _pollPads();
    return (pads[activeIndex] && pads[activeIndex].connected) ? pads[activeIndex] : null;
  }

  function rumble(durationMs = 40, weak = 0.2, strong = 0.08) {
    const cfg = _cfg();
    if (!cfg.vibration) return;
    const pad = _getRawPad();
    if (!pad) return;
    try {
      const act = pad.vibrationActuator;
      if (act && typeof act.playEffect === 'function') {
        const type = (act.type && act.type !== 'trigger-rumble') ? act.type : 'dual-rumble';
        act.playEffect(type, {
          startDelay: 0,
          duration: Math.max(10, Math.min(600, durationMs)),
          weakMagnitude: Math.max(0, Math.min(1, weak)),
          strongMagnitude: Math.max(0, Math.min(1, strong)),
        }).catch(() => {});
        return;
      }
      if (pad.hapticActuators && pad.hapticActuators[0] && typeof pad.hapticActuators[0].pulse === 'function') {
        pad.hapticActuators[0].pulse(Math.max(weak, strong), durationMs).catch(() => {});
      }
    } catch {
      // Haptics are optional
    }
  }

  function _syncConnection(pad) {
    if (pad && pad.index !== activeIndex) {
      activeIndex = pad.index;
      const meta = classifyControllerName(pad.id);
      connectedInfo = {
        index: pad.index,
        id: pad.id || '',
        mapping: pad.mapping || '',
        ...meta,
      };
      warnedNonStandard = false;
      prevPressed = new Array(XBOX.BUTTON_COUNT).fill(false);
      sprintToggled = false;
      if (typeof onConnectionChange === 'function') onConnectionChange(connectedInfo);
      // Gentle double-pulse welcome on connect
      rumble(45, 0.22, 0.06);
      setTimeout(() => rumble(55, 0.12, 0.18), 85);
    } else if (!pad && activeIndex !== -1) {
      activeIndex = -1;
      connectedInfo = null;
      sprintToggled = false;
      clearFocus();
      _zeroFpsFrame();
      if (typeof onConnectionChange === 'function') onConnectionChange(null);
    }
  }

  function _zeroFpsFrame() {
    fpsFrame.moveX = 0;
    fpsFrame.moveY = 0;
    fpsFrame.lookX = 0;
    fpsFrame.lookY = 0;
    fpsFrame.sprint = 0;
    fpsFrame.aimZoom = 0;
    fpsFrame.active = false;
  }

  function clearFocus() {
    if (focusedEl) {
      focusedEl.classList.remove('gp-focus');
      focusedEl = null;
    }
    lockScreenFocused = false;
  }

  function _getTopModalRoot() {
    if (typeof document === 'undefined') return null;
    for (const sel of MODAL_SELECTORS) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  }

  function _isVisible(el) {
    if (!el) return false;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 1 && rect.height > 1;
  }

  function _getFocusables(root) {
    if (!root) return [];
    return Array.from(root.querySelectorAll(FOCUSABLE_QUERY)).filter(_isVisible);
  }

  function _setFocus(el) {
    if (focusedEl && focusedEl !== el) focusedEl.classList.remove('gp-focus');
    focusedEl = el || null;
    if (focusedEl) {
      focusedEl.classList.add('gp-focus');
      try { focusedEl.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' }); } catch {}
    }
  }

  function _adjustRange(input, dir) {
    const min = Number(input.min || 0);
    const max = Number(input.max || 1);
    const rawStep = Number(input.step || 0.05);
    const step = Number.isFinite(rawStep) && rawStep > 0 ? Math.max(rawStep, (max - min) / 22) : (max - min) / 20;
    const cur = Number(input.value || 0);
    const next = Math.max(min, Math.min(max, cur + dir * step));
    // Snap cleanly to input.step granularity to avoid floating-point noise
    const snapped = rawStep > 0 ? Math.round((next - min) / rawStep) * rawStep + min : next;
    input.value = String(Math.max(min, Math.min(max, Number(snapped.toFixed(4)))));
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
    rumble(14, 0.07, 0);
  }

  function _cycleSelect(sel, dir) {
    if (!sel.options || sel.options.length === 0) return;
    const n = sel.options.length;
    sel.selectedIndex = (sel.selectedIndex + dir + n) % n;
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    rumble(18, 0.09, 0);
  }

  function _scrollModal(root, ry, dt) {
    if (!root || Math.abs(ry) < 0.05) return;
    for (const sel of SCROLLABLE_SELECTORS) {
      const box = root.matches(sel) ? root : root.querySelector(sel);
      if (box && box.scrollHeight > box.clientHeight + 2) {
        box.scrollTop += ry * 620 * dt;
        return;
      }
    }
  }

  function _handleModalNavigation(root, snap, jp, dt, isLockScreen = false) {
    const items = _getFocusables(root);
    if (root !== lastModalRoot) {
      lastModalRoot = root;
      lockScreenFocused = false;
      if (!isLockScreen && items.length > 0) {
        const preferred = items.find((el) => el.classList.contains('current')) || items[0];
        _setFocus(preferred);
      } else {
        clearFocus();
      }
    }

    const held = {
      up: snap.pressed[XBOX.UP] || (!isLockScreen && snap.left.y < -0.55),
      down: snap.pressed[XBOX.DOWN] || (!isLockScreen && snap.left.y > 0.55),
      left: snap.pressed[XBOX.LEFT] || (!isLockScreen && snap.left.x < -0.55),
      right: snap.pressed[XBOX.RIGHT] || (!isLockScreen && snap.left.x > 0.55),
    };
    const fired = computeRepeatEvents(held, navTimers, dt);

    // On #lock-screen, D-Pad browses the bottom quick-action buttons while A
    // (or tilting either stick) walks straight into the 3D atrium.
    if (isLockScreen) {
      if (fired.left || fired.right || fired.down || fired.up) {
        if (!lockScreenFocused && items.length > 0 && (fired.down || fired.left || fired.right)) {
          lockScreenFocused = true;
          _setFocus(items[0]);
          rumble(14, 0.07, 0);
          return;
        }
        if (lockScreenFocused && items.length > 0) {
          const curIdx = items.indexOf(focusedEl);
          const dir = fired.right ? 'right' : fired.left ? 'left' : fired.down ? 'down' : 'up';
          const nextIdx = pickSpatialNeighbor(items.map((el) => el.getBoundingClientRect()), curIdx, dir);
          if (nextIdx >= 0 && items[nextIdx]) {
            _setFocus(items[nextIdx]);
            rumble(14, 0.07, 0);
          }
          return;
        }
      }
      if (jp[XBOX.B] && lockScreenFocused) {
        clearFocus();
        rumble(14, 0.07, 0);
        return;
      }
      if (jp[XBOX.A]) {
        if (lockScreenFocused && focusedEl && _isVisible(focusedEl)) {
          rumble(26, 0.16, 0.04);
          focusedEl.click();
          clearFocus();
        } else if (typeof onEnterGamepadFps === 'function') {
          rumble(32, 0.18, 0.06);
          onEnterGamepadFps();
        }
        return;
      }
      if (jp[XBOX.VIEW] && typeof onToggleDirectory === 'function') { rumble(22, 0.12, 0); onToggleDirectory(); return; }
      if (jp[XBOX.MENU] && typeof onToggleMenu === 'function') { rumble(22, 0.12, 0); onToggleMenu(); return; }
      if (jp[XBOX.Y] && typeof onOpenSage === 'function') { rumble(24, 0.14, 0); onOpenSage(); return; }
      if (jp[XBOX.RB] && typeof onToggleGalaxy === 'function') { rumble(24, 0.14, 0); onToggleGalaxy(); return; }
      if ((snap.right.mag > 0.38 || (snap.left.mag > 0.42 && !lockScreenFocused)) && typeof onEnterGamepadFps === 'function') {
        onEnterGamepadFps();
      }
      return;
    }

    // Ensure focused element is still alive and inside the active modal
    if (items.length > 0 && (!focusedEl || !root.contains(focusedEl) || !_isVisible(focusedEl))) {
      _setFocus(items[0]);
    }

    const isRange = focusedEl && focusedEl.tagName === 'INPUT' && focusedEl.type === 'range';
    const isSelect = focusedEl && focusedEl.tagName === 'SELECT';

    if ((fired.left || fired.right) && isRange) {
      _adjustRange(focusedEl, fired.right ? 1 : -1);
    } else if ((fired.left || fired.right) && isSelect) {
      _cycleSelect(focusedEl, fired.right ? 1 : -1);
    } else if ((fired.up || fired.down || fired.left || fired.right) && items.length > 0) {
      const dir = fired.up ? 'up' : fired.down ? 'down' : fired.left ? 'left' : 'right';
      const curIdx = items.indexOf(focusedEl);
      const nextIdx = pickSpatialNeighbor(items.map((el) => el.getBoundingClientRect()), curIdx, dir);
      if (nextIdx >= 0 && items[nextIdx] && nextIdx !== curIdx) {
        _setFocus(items[nextIdx]);
        rumble(14, 0.07, 0);
      }
    }

    _scrollModal(root, snap.right.y, dt);

    if (jp[XBOX.A] && focusedEl) {
      if (isSelect) {
        _cycleSelect(focusedEl, 1);
      } else {
        rumble(26, 0.16, 0.04);
        focusedEl.click();
      }
      return;
    }
    if (jp[XBOX.B] || (jp[XBOX.MENU] && root.id === 'game-menu') || (jp[XBOX.VIEW] && root.id === 'directory-modal')) {
      rumble(20, 0.12, 0);
      clearFocus();
      lastModalRoot = null;
      if (typeof onCloseTopModal === 'function') onCloseTopModal();
    }
  }

  function _handleSageMonitor(snap, jp, dt) {
    const sb = typeof getSageBrowser === 'function' ? getSageBrowser() : null;
    if (!sb) return;
    if (jp[XBOX.B]) {
      rumble(22, 0.12, 0);
      sb.close();
      return;
    }
    if (jp[XBOX.LB] || jp[XBOX.RB]) {
      const cur = sb.getStatus?.().channel || 'media';
      const idx = Math.max(0, SAGE_CHANNELS.indexOf(cur));
      const next = SAGE_CHANNELS[(idx + (jp[XBOX.RB] ? 1 : -1) + SAGE_CHANNELS.length) % SAGE_CHANNELS.length];
      if (typeof sb.setChannel === 'function') {
        sb.setChannel(next);
        rumble(20, 0.12, 0);
      }
      return;
    }
    if (jp[XBOX.A] && typeof sb.togglePlay === 'function') {
      sb.togglePlay();
      rumble(22, 0.14, 0);
      return;
    }
    if (jp[XBOX.LEFT] && typeof sb.seekMediaBy === 'function') {
      sb.seekMediaBy(-10);
      rumble(14, 0.08, 0);
    } else if (jp[XBOX.RIGHT] && typeof sb.seekMediaBy === 'function') {
      sb.seekMediaBy(10);
      rumble(14, 0.08, 0);
    }
    if (Math.abs(snap.right.y) > 0.08) {
      const drawer = document.getElementById('sb-drawer-text');
      if (drawer) drawer.scrollTop += snap.right.y * 560 * dt;
    }
  }

  function _handleGalaxy(snap, jp, dt) {
    const fg = typeof getFileGalaxy === 'function' ? getFileGalaxy() : null;
    if (jp[XBOX.B]) {
      rumble(28, 0.16, 0.08);
      if (typeof onToggleGalaxy === 'function') onToggleGalaxy();
      return;
    }
    if (jp[XBOX.RB] || jp[XBOX.LB]) {
      if (fg && typeof fg.cycleLayout === 'function') {
        fg.cycleLayout(jp[XBOX.RB] ? 1 : -1);
        rumble(22, 0.14, 0);
      }
    }
    if (jp[XBOX.X] && typeof window.toggleGalaxySidebar === 'function') {
      window.toggleGalaxySidebar();
      rumble(18, 0.1, 0);
    }
    if (jp[XBOX.Y] && typeof window.toggleGalaxyLabels === 'function') {
      window.toggleGalaxyLabels();
      rumble(18, 0.1, 0);
    }
    if (jp[XBOX.RS] && typeof window.setGalaxyCameraPreset === 'function') {
      window.setGalaxyCameraPreset('overview');
      rumble(24, 0.14, 0.05);
    }
    const cfg = _cfg();
    if (fg && typeof fg.applyGamepad === 'function') {
      const rise = (snap.pressed[XBOX.A] ? 1 : 0) - (snap.pressed[XBOX.DOWN] ? 1 : 0);
      fg.applyGamepad({
        moveX: snap.left.x,
        moveY: snap.left.y,
        lookX: snap.right.x * cfg.lookSens,
        lookY: (cfg.invertY ? -snap.right.y : snap.right.y) * cfg.lookSens,
        zoom: snap.rt - snap.lt,
        rise,
        sprint: snap.pressed[XBOX.LS],
      }, dt);
    }
  }

  function _handleFps(snap, jp, dt) {
    const cfg = _cfg();

    // Update LS toggle sprint (auto-resets when Left Stick returns to neutral)
    if (jp[XBOX.LS]) {
      sprintToggled = !sprintToggled;
      if (sprintToggled) rumble(16, 0.1, 0);
    }
    if (snap.left.mag < 0.15) sprintToggled = false;

    const analogSprint = snap.rt > 0.25 ? snap.rt : 0;
    const sprint = sprintToggled ? 1 : analogSprint;
    const aimZoom = snap.lt > 0.2 ? snap.lt : 0;
    const zoomScale = 1 - aimZoom * 0.56; // Precision look while holding LT

    fpsFrame.moveX = snap.left.x;
    fpsFrame.moveY = snap.left.y;
    fpsFrame.lookX = snap.right.x * cfg.lookSens * zoomScale;
    fpsFrame.lookY = (cfg.invertY ? -snap.right.y : snap.right.y) * cfg.lookSens * zoomScale;
    fpsFrame.sprint = sprint;
    fpsFrame.aimZoom = aimZoom;
    fpsFrame.active = snap.left.mag > 0 || snap.right.mag > 0 || sprint > 0 || aimZoom > 0;

    if (typeof onFpsInput === 'function') onFpsInput(fpsFrame, dt);

    // Discrete FPS actions
    if (jp[XBOX.A]) {
      if (typeof isAimingInteract === 'function' && isAimingInteract()) {
        rumble(30, 0.2, 0.05);
        if (typeof onInteract === 'function') onInteract();
      } else if (typeof onJump === 'function') {
        onJump();
      }
      return;
    }
    if (jp[XBOX.RS]) {
      if (typeof onCrouchToggle === 'function') onCrouchToggle();
      rumble(18, 0.1, 0.04);
      return;
    }
    if (jp[XBOX.B]) {
      if (typeof onStandUp === 'function' && onStandUp()) {
        rumble(14, 0.08, 0);
      }
      return;
    }
    if (jp[XBOX.VIEW] && typeof onToggleDirectory === 'function') {
      rumble(22, 0.12, 0);
      onToggleDirectory();
      return;
    }
    if (jp[XBOX.MENU] && typeof onToggleMenu === 'function') {
      rumble(22, 0.12, 0);
      onToggleMenu();
      return;
    }
    if (jp[XBOX.Y] && typeof onOpenSage === 'function') {
      rumble(26, 0.14, 0.04);
      onOpenSage();
      return;
    }
    if (jp[XBOX.RB] && typeof onToggleGalaxy === 'function') {
      rumble(32, 0.18, 0.1);
      onToggleGalaxy();
      return;
    }
    if (jp[XBOX.LB] && typeof onToggleDrawer === 'function') {
      rumble(22, 0.12, 0);
      onToggleDrawer();
      return;
    }
    if ((jp[XBOX.X] || jp[XBOX.DOWN]) && typeof onOpenWorlds === 'function') {
      rumble(22, 0.12, 0);
      onOpenWorlds();
      return;
    }
    if (jp[XBOX.LEFT] && typeof onCycleMood === 'function') {
      rumble(20, 0.12, 0);
      onCycleMood(-1);
      return;
    }
    if (jp[XBOX.RIGHT] && typeof onCycleMood === 'function') {
      rumble(20, 0.12, 0);
      onCycleMood(1);
    }
  }

  function update(dt) {
    const pads = _pollPads();
    const pad = _pickPad(pads);
    _syncConnection(pad);
    if (!pad) { lastSnap = null; return; }

    if (pad.mapping && pad.mapping !== 'standard' && !warnedNonStandard) {
      warnedNonStandard = true;
      console.info(`[gamepad] Non-standard mapping "${pad.mapping}" for ${pad.id}; applying standard fallback indices.`);
    }

    const cfg = _cfg();
    const snap = readStandardSnapshot(pad, { deadzone: cfg.deadzone });
    lastSnap = snap;
    const { justPressed } = diffButtons(prevPressed, snap.pressed);
    prevPressed = snap.pressed;

    if (snap.anyActive && typeof onInputActivity === 'function') {
      onInputActivity();
    }

    if (typeof isTransitioning === 'function' && isTransitioning()) {
      _zeroFpsFrame();
      return;
    }

    // 1. Sage's standalone wall monitor focused
    if (typeof isSageOpen === 'function' && isSageOpen()) {
      _zeroFpsFrame();
      clearFocus();
      lastModalRoot = null;
      _handleSageMonitor(snap, justPressed, dt);
      return;
    }

    // 2. Top-most open modal / settings / directory / elevator / drawer
    const modalRoot = _getTopModalRoot();
    if (modalRoot) {
      _zeroFpsFrame();
      _handleModalNavigation(modalRoot, snap, justPressed, dt, false);
      return;
    }

    // 3. File Galaxy v3 orbital/fly mode
    const mode = typeof getMode === 'function' ? getMode() : 'fps';
    if (mode === 'galaxy') {
      _zeroFpsFrame();
      clearFocus();
      lastModalRoot = null;
      _handleGalaxy(snap, justPressed, dt);
      return;
    }
    if (mode !== 'fps') {
      _zeroFpsFrame();
      return;
    }

    // 4. Entry #lock-screen (not yet locked and not in gamepad-active FPS)
    const lockEl = document.getElementById('lock-screen');
    const lockVisible = Boolean(lockEl && !lockEl.classList.contains('hidden'));
    if (lockVisible && !isLocked?.() && !isGamepadActive?.()) {
      _zeroFpsFrame();
      _handleModalNavigation(lockEl, snap, justPressed, dt, true);
      return;
    }

    // 5. Active FPS exploration
    if (lastModalRoot) {
      clearFocus();
      lastModalRoot = null;
      navTimers.up = navTimers.down = navTimers.left = navTimers.right = -1;
    }
    _handleFps(snap, justPressed, dt);
  }

  function _onConnect(e) {
    if (e?.gamepad) _syncConnection(e.gamepad);
  }
  function _onDisconnect(e) {
    if (e?.gamepad && e.gamepad.index === activeIndex) {
      const pads = _pollPads().filter((p) => p && p.connected && p.index !== activeIndex);
      _syncConnection(pads[0] || null);
    }
  }
  function _onPointerDown() {
    clearFocus();
  }
  function _onFocus() {
    const pads = _pollPads();
    _syncConnection(_pickPad(pads));
  }

  function rescan() {
    blockedNotified = false;
    activeIndex = -1;
    const pads = _pollPads();
    _syncConnection(_pickPad(pads));
    return getDiagnostics();
  }

  function getDiagnostics() {
    const apiAvailable = Boolean(_getGamepadsFn());
    const secureContext = typeof window === 'undefined' ? true : (window.isSecureContext !== false);
    const inIframe = _isInIframe();
    const focused = typeof document !== 'undefined' && typeof document.hasFocus === 'function' ? document.hasFocus() : true;
    const slots = lastRawPads.map((p, i) => (p ? {
      index: p.index ?? i,
      connected: Boolean(p.connected),
      mapping: p.mapping || '(none)',
      id: p.id || '(unnamed)',
      axes: p.axes ? p.axes.length : 0,
      buttons: p.buttons ? p.buttons.length : 0,
    } : null)).filter(Boolean);
    const rawPad = (activeIndex >= 0 && lastRawPads[activeIndex]) ? lastRawPads[activeIndex] : null;
    const pressedButtons = [];
    if (rawPad && rawPad.buttons) {
      for (let i = 0; i < rawPad.buttons.length; i++) {
        const b = rawPad.buttons[i];
        if (typeof b === 'number' ? b > 0.35 : (b && (b.pressed || Number(b.value) > 0.35))) pressedButtons.push(i);
      }
    }
    const rawAxes = rawPad && rawPad.axes ? Array.from(rawPad.axes).slice(0, 6).map((v) => Number((Number(v) || 0).toFixed(2))) : [];
    return {
      apiAvailable,
      secureContext,
      inIframe,
      focused,
      blocked,
      errorName: lastErrorName,
      errorMsg: lastErrorMsg,
      slotCount: lastRawPads.length,
      connectedCount: slots.filter((s) => s.connected).length,
      slots,
      active: connectedInfo ? { ...connectedInfo } : null,
      rawAxes,
      pressedButtons,
      hasActiveSnap: Boolean(lastSnap && lastSnap.anyActive),
    };
  }

  window.addEventListener('gamepadconnected', _onConnect);
  window.addEventListener('gamepaddisconnected', _onDisconnect);
  window.addEventListener('pointerdown', _onPointerDown, { passive: true });
  window.addEventListener('focus', _onFocus, { passive: true });

  // Initial scan in case the controller was already awakened before page load
  _syncConnection(_pickPad(_pollPads()));

  return {
    update,
    rumble,
    clearFocus,
    rescan,
    getDiagnostics,
    isConnected: () => Boolean(connectedInfo),
    isBlocked: () => blocked,
    isInIframe: _isInIframe,
    getInfo: () => (connectedInfo ? { ...connectedInfo } : null),
    getFpsFrame: () => fpsFrame,
    dispose() {
      window.removeEventListener('gamepadconnected', _onConnect);
      window.removeEventListener('gamepaddisconnected', _onDisconnect);
      window.removeEventListener('pointerdown', _onPointerDown);
      window.removeEventListener('focus', _onFocus);
      clearFocus();
    },
  };
}

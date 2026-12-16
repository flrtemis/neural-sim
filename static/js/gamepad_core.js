/**
 * gamepad_core.js — Pure ES-module math & input mapping for the W3C Standard
 * Gamepad API (Microsoft Xbox One / Series controller on Windows 10/11,
 * macOS, Linux, Chrome, Edge, and Firefox).
 *
 * Zero DOM or Three.js dependencies so every function runs directly in
 * `node --test`.
 */

/**
 * Standard Gamepad button indices (W3C spec, matches Xbox One over XInput /
 * USB / Bluetooth / Xbox Wireless Adapter).
 */
export const XBOX = Object.freeze({
  A: 0,
  B: 1,
  X: 2,
  Y: 3,
  LB: 4,
  RB: 5,
  LT: 6,
  RT: 7,
  VIEW: 8,   // Back / two-squares
  MENU: 9,   // Start / three-lines
  LS: 10,    // Left stick click
  RS: 11,    // Right stick click
  UP: 12,
  DOWN: 13,
  LEFT: 14,
  RIGHT: 15,
  GUIDE: 16,
  BUTTON_COUNT: 17,
});

export const XBOX_AXIS = Object.freeze({
  LX: 0, // -1 left, +1 right
  LY: 1, // -1 up/forward, +1 down/back
  RX: 2, // -1 left, +1 right
  RY: 3, // -1 up, +1 down
});

export const GAMEPAD_DEFAULTS = Object.freeze({
  lookSens: 1.25,
  deadzone: 0.15,
  invertY: false,
  vibration: true,
});

export const VERTICAL_CFG = Object.freeze({
  crouchOffset: -0.52,  // 1.65 m standing -> 1.13 m crouched
  crouchSpeed: 8.5,     // exponential lerp rate
  jumpVelocity: 3.15,   // ~0.41 m crisp hop
  gravity: 12.0,        // m/s^2
});

function _clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Scaled radial deadzone with an optional blended power curve for smooth
 * precision around center and full authority at the outer rim.
 * Returns `{ x, y, mag }` where `mag ∈ [0, 1]`.
 */
export function applyRadialDeadzone(rawX, rawY, deadzone = 0.15, curve = 1.6) {
  const x = Number.isFinite(rawX) ? rawX : 0;
  const y = Number.isFinite(rawY) ? rawY : 0;
  const dz = _clamp(Number.isFinite(deadzone) ? deadzone : 0.15, 0.0, 0.75);
  const mag = Math.hypot(x, y);
  if (mag <= dz || mag === 0) return { x: 0, y: 0, mag: 0 };

  const norm = _clamp((mag - dz) / (1 - dz), 0, 1);
  const exp = Number.isFinite(curve) && curve > 0 ? curve : 1.0;
  // Blend 25% linear + 75% power so slight tilts remain responsive
  const shaped = 0.25 * norm + 0.75 * Math.pow(norm, exp);
  const scale = shaped / mag;
  return { x: x * scale, y: y * scale, mag: shaped };
}

/**
 * Scaled analog trigger deadzone (returns value in `[0, 1]`).
 */
export function applyTriggerDeadzone(rawVal, threshold = 0.08) {
  const v = Number.isFinite(rawVal) ? rawVal : 0;
  const t = _clamp(Number.isFinite(threshold) ? threshold : 0.08, 0, 0.8);
  if (v <= t) return 0;
  return _clamp((v - t) / (1 - t), 0, 1);
}

/**
 * Turn a raw `Gamepad.id` string into a crisp display label and family tag.
 */
export function classifyControllerName(rawId) {
  const id = String(rawId || '');
  const low = id.toLowerCase();
  if (/xinput|xbox|045e/.test(low)) {
    if (/series|0b12|0b13/.test(low)) return { family: 'xbox', badge: 'XBOX', label: 'Xbox Series Controller' };
    if (/elite|02e3|0b00|0b05|0b22/.test(low)) return { family: 'xbox', badge: 'XBOX', label: 'Xbox Elite Controller' };
    if (/360|028e|028f/.test(low)) return { family: 'xbox', badge: 'XBOX', label: 'Xbox 360 Controller' };
    return { family: 'xbox', badge: 'XBOX', label: 'Xbox One Controller' };
  }
  if (/dualsense|dualshock|playstation|054c/.test(low)) {
    return { family: 'playstation', badge: 'PAD', label: 'PlayStation Controller' };
  }
  if (/nintendo|switch|pro controller|057e/.test(low)) {
    return { family: 'nintendo', badge: 'PAD', label: 'Nintendo Controller' };
  }
  const clean = id.replace(/\s*\((?:STANDARD GAMEPAD|Vendor:[^)]*)\)\s*/gi, '').trim();
  return { family: 'generic', badge: 'PAD', label: clean.slice(0, 36) || 'Game Controller' };
}

/**
 * Normalize a browser `Gamepad` object into a plain, allocation-light snapshot.
 */
export function readStandardSnapshot(pad, opts = {}) {
  const deadzone = opts.deadzone ?? GAMEPAD_DEFAULTS.deadzone;
  const axes = Array.isArray(pad?.axes) || ArrayBuffer.isView(pad?.axes) ? pad.axes : (pad?.axes || []);
  const btns = pad?.buttons || [];

  const left = applyRadialDeadzone(axes[XBOX_AXIS.LX] || 0, axes[XBOX_AXIS.LY] || 0, deadzone, 1.35);
  const right = applyRadialDeadzone(axes[XBOX_AXIS.RX] || 0, axes[XBOX_AXIS.RY] || 0, deadzone, 1.85);

  const pressed = new Array(XBOX.BUTTON_COUNT).fill(false);
  const values = new Array(XBOX.BUTTON_COUNT).fill(0);
  const n = Math.min(btns.length, XBOX.BUTTON_COUNT);
  for (let i = 0; i < n; i++) {
    const b = btns[i];
    if (typeof b === 'number') {
      values[i] = _clamp(b, 0, 1);
      pressed[i] = values[i] > 0.5;
    } else if (b) {
      values[i] = _clamp(Number(b.value) || (b.pressed ? 1 : 0), 0, 1);
      pressed[i] = Boolean(b.pressed) || values[i] > 0.5;
    }
  }

  const lt = applyTriggerDeadzone(values[XBOX.LT], 0.08);
  const rt = applyTriggerDeadzone(values[XBOX.RT], 0.08);
  pressed[XBOX.LT] = lt > 0.3;
  pressed[XBOX.RT] = rt > 0.3;

  const anyActive = left.mag > 0 || right.mag > 0 || lt > 0 || rt > 0 || pressed.some(Boolean);
  return {
    left,
    right,
    lt,
    rt,
    pressed,
    values,
    anyActive,
    mapping: pad?.mapping || '',
  };
}

/**
 * Edge-detect newly pressed and newly released buttons between frames.
 */
export function diffButtons(prevPressed, nextPressed) {
  const justPressed = new Array(XBOX.BUTTON_COUNT).fill(false);
  const justReleased = new Array(XBOX.BUTTON_COUNT).fill(false);
  for (let i = 0; i < XBOX.BUTTON_COUNT; i++) {
    const p = Boolean(prevPressed && prevPressed[i]);
    const n = Boolean(nextPressed && nextPressed[i]);
    justPressed[i] = !p && n;
    justReleased[i] = p && !n;
  }
  return { justPressed, justReleased };
}

/**
 * Key-repeat timer for directional UI navigation (`up`/`down`/`left`/`right`).
 * Fires immediately on press, again after `initialDelay`, then every `repeatInterval`.
 */
export function computeRepeatEvents(held, timers, dt, initialDelay = 0.34, repeatInterval = 0.115) {
  const fired = { up: false, down: false, left: false, right: false };
  const step = Math.max(0, Math.min(0.1, Number.isFinite(dt) ? dt : 0));
  for (const dir of ['up', 'down', 'left', 'right']) {
    if (!held[dir]) {
      timers[dir] = -1;
      continue;
    }
    if (timers[dir] < 0) {
      fired[dir] = true;
      timers[dir] = initialDelay;
    } else {
      timers[dir] -= step;
      if (timers[dir] <= 0) {
        fired[dir] = true;
        timers[dir] += repeatInterval;
      }
    }
  }
  return fired;
}

/**
 * Smooth vertical eye-offset state machine (crouch + jump).
 * Kept cleanly separate from XZ collision so future physical mobile
 * crouch/jump sensors can write to the same `eyeOffset` channel.
 */
export function createVerticalState() {
  return {
    crouched: false,
    crouchBlend: 0, // 0 standing .. 1 crouched
    jumpY: 0,
    jumpVel: 0,
    grounded: true,
    eyeOffset: 0,
  };
}

export function stepVerticalMotion(state, dt, input = {}) {
  const step = Math.max(0, Math.min(0.05, Number.isFinite(dt) ? dt : 0));
  let jumped = false;
  let landed = false;

  if (input.standPressed && state.crouched) {
    state.crouched = false;
  } else if (input.crouchToggled) {
    state.crouched = !state.crouched;
  }

  if (input.jumpPressed && state.grounded) {
    if (state.crouched) {
      // Pressing A/Space while crouched stands cleanly first
      state.crouched = false;
    } else {
      state.jumpVel = VERTICAL_CFG.jumpVelocity;
      state.grounded = false;
      jumped = true;
    }
  }

  if (!state.grounded) {
    state.jumpVel -= VERTICAL_CFG.gravity * step;
    state.jumpY += state.jumpVel * step;
    if (state.jumpY <= 0) {
      state.jumpY = 0;
      state.jumpVel = 0;
      state.grounded = true;
      landed = true;
    }
  }

  const targetBlend = (state.crouched && state.grounded) ? 1 : 0;
  state.crouchBlend += (targetBlend - state.crouchBlend) * Math.min(1, step * VERTICAL_CFG.crouchSpeed);
  if (Math.abs(targetBlend - state.crouchBlend) < 0.001) state.crouchBlend = targetBlend;

  state.eyeOffset = state.jumpY + state.crouchBlend * VERTICAL_CFG.crouchOffset;
  return { eyeOffset: state.eyeOffset, jumped, landed };
}

/**
 * Pick the best next focusable rectangle in a cardinal direction (`up`, `down`,
 * `left`, `right`) for 2D modal/grid D-pad navigation.
 */
export function pickSpatialNeighbor(rects, currentIndex, dir) {
  if (!Array.isArray(rects) || rects.length === 0) return -1;
  if (currentIndex < 0 || currentIndex >= rects.length) return 0;
  if (rects.length === 1) return 0;

  const cur = rects[currentIndex];
  const cx = cur.left + cur.width * 0.5;
  const cy = cur.top + cur.height * 0.5;

  let bestIdx = -1;
  let bestScore = Infinity;

  for (let i = 0; i < rects.length; i++) {
    if (i === currentIndex) continue;
    const r = rects[i];
    const rx = r.left + r.width * 0.5;
    const ry = r.top + r.height * 0.5;
    const dx = rx - cx;
    const dy = ry - cy;

    let primary = 0;
    let ortho = 0;
    if (dir === 'right') { primary = dx; ortho = Math.abs(dy); }
    else if (dir === 'left') { primary = -dx; ortho = Math.abs(dy); }
    else if (dir === 'down') { primary = dy; ortho = Math.abs(dx); }
    else if (dir === 'up') { primary = -dy; ortho = Math.abs(dx); }
    else continue;

    if (primary <= 4) continue;
    // Strongly favor aligned items in the same row/column before diagonal jumps
    const score = primary + ortho * 2.4;
    if (score < bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  if (bestIdx !== -1) return bestIdx;
  // Linear wrap fallback for crisp single-column / end-of-row navigation
  if (dir === 'down' || dir === 'right') return (currentIndex + 1) % rects.length;
  if (dir === 'up' || dir === 'left') return (currentIndex - 1 + rects.length) % rects.length;
  return currentIndex;
}

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  XBOX,
  XBOX_AXIS,
  GAMEPAD_DEFAULTS,
  VERTICAL_CFG,
  applyRadialDeadzone,
  applyTriggerDeadzone,
  classifyControllerName,
  readStandardSnapshot,
  diffButtons,
  computeRepeatEvents,
  createVerticalState,
  stepVerticalMotion,
  pickSpatialNeighbor,
} from '../static/js/gamepad_core.js';

const approx = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('applyRadialDeadzone zeroes inside deadzone and preserves direction outside', () => {
  const inside = applyRadialDeadzone(0.08, -0.09, 0.15, 1.5);
  assert.deepEqual(inside, { x: 0, y: 0, mag: 0 });

  const full = applyRadialDeadzone(1, 0, 0.15, 1.8);
  approx(full.x, 1);
  approx(full.y, 0);
  approx(full.mag, 1);

  const diag = applyRadialDeadzone(1, 1, 0.15, 1.6);
  approx(diag.mag, 1);
  approx(Math.hypot(diag.x, diag.y), 1);

  const mid = applyRadialDeadzone(0.575, 0, 0.15, 1.0);
  approx(mid.x, 0.5);
  approx(mid.mag, 0.5);

  const nan = applyRadialDeadzone(NaN, Infinity, 0.15, 1.6);
  assert.equal(nan.mag, 0);
});

test('applyTriggerDeadzone scales and clamps triggers', () => {
  assert.equal(applyTriggerDeadzone(0.05, 0.08), 0);
  assert.equal(applyTriggerDeadzone(1.0, 0.08), 1);
  assert.equal(applyTriggerDeadzone(1.5, 0.08), 1);
  approx(applyTriggerDeadzone(0.54, 0.08), 0.5);
});

test('classifyControllerName identifies Xbox One and other standard pads', () => {
  assert.equal(classifyControllerName('Xbox 360 Controller (XInput STANDARD GAMEPAD)').family, 'xbox');
  assert.equal(classifyControllerName('Xbox Wireless Controller (STANDARD GAMEPAD Vendor: 045e Product: 02ea)').label, 'Xbox One Controller');
  assert.equal(classifyControllerName('Microsoft Controller (STANDARD GAMEPAD Vendor: 045e Product: 0b12)').label, 'Xbox Series Controller');
  assert.equal(classifyControllerName('Xbox Elite Wireless Controller (Vendor: 045e Product: 0b05)').label, 'Xbox Elite Controller');
  assert.equal(classifyControllerName('DualSense Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)').family, 'playstation');
  assert.equal(classifyControllerName('Unknown USB Pad').family, 'generic');
});

test('readStandardSnapshot reads axes, buttons, and analog triggers cleanly', () => {
  const buttons = Array.from({ length: 17 }, () => ({ pressed: false, value: 0 }));
  buttons[XBOX.A] = { pressed: true, value: 1 };
  buttons[XBOX.RT] = { pressed: false, value: 0.8 };
  buttons[XBOX.LT] = { pressed: false, value: 0.04 };
  const axes = [0, -1, 0.05, 0.02];

  const snap = readStandardSnapshot({ axes, buttons, mapping: 'standard' }, { deadzone: GAMEPAD_DEFAULTS.deadzone });
  approx(snap.left.y, -1);
  assert.equal(snap.right.mag, 0);
  assert.equal(snap.pressed[XBOX.A], true);
  assert.equal(snap.pressed[XBOX.RT], true);
  assert.equal(snap.pressed[XBOX.LT], false);
  assert.equal(snap.lt, 0);
  assert.ok(snap.rt > 0.7);
  assert.equal(snap.anyActive, true);
});

test('diffButtons detects single-frame press and release edges', () => {
  const a = new Array(XBOX.BUTTON_COUNT).fill(false);
  const b = new Array(XBOX.BUTTON_COUNT).fill(false);
  a[XBOX.B] = true;
  b[XBOX.A] = true;
  b[XBOX.B] = true;
  const d = diffButtons(a, b);
  assert.equal(d.justPressed[XBOX.A], true);
  assert.equal(d.justPressed[XBOX.B], false);
  assert.equal(d.justReleased[XBOX.B], false);

  const c = new Array(XBOX.BUTTON_COUNT).fill(false);
  const d2 = diffButtons(b, c);
  assert.equal(d2.justReleased[XBOX.A], true);
  assert.equal(d2.justReleased[XBOX.B], true);
});

test('computeRepeatEvents fires immediately, waits delay, then repeats', () => {
  const timers = { up: -1, down: -1, left: -1, right: -1 };
  const held = { up: false, down: true, left: false, right: false };

  const f1 = computeRepeatEvents(held, timers, 0.016, 0.3, 0.1);
  assert.equal(f1.down, true);

  // Within initial delay
  let fires = 0;
  for (let i = 0; i < 4; i++) {
    if (computeRepeatEvents(held, timers, 0.05, 0.3, 0.1).down) fires++;
  }
  assert.equal(fires, 0);

  // Cross initial delay
  for (let i = 0; i < 3; i++) {
    if (computeRepeatEvents(held, timers, 0.05, 0.3, 0.1).down) fires++;
  }
  assert.equal(fires, 1);

  // Release resets timer
  held.down = false;
  computeRepeatEvents(held, timers, 0.016, 0.3, 0.1);
  assert.equal(timers.down, -1);
});

test('stepVerticalMotion handles crouch toggle, stand-up, jump arc, and landing', () => {
  const st = createVerticalState();
  stepVerticalMotion(st, 0.016, { crouchToggled: true });
  assert.equal(st.crouched, true);
  for (let i = 0; i < 60; i++) stepVerticalMotion(st, 0.016);
  approx(st.eyeOffset, VERTICAL_CFG.crouchOffset, 0.02);

  // Pressing jump while crouched stands up first instead of launching
  const standRes = stepVerticalMotion(st, 0.016, { jumpPressed: true });
  assert.equal(st.crouched, false);
  assert.equal(standRes.jumped, false);

  // Pressing jump while standing launches into an arc and lands cleanly
  const jRes = stepVerticalMotion(st, 0.016, { jumpPressed: true });
  assert.equal(jRes.jumped, true);
  assert.equal(st.grounded, false);

  let maxH = 0;
  let landed = false;
  for (let i = 0; i < 120; i++) {
    const r = stepVerticalMotion(st, 0.016);
    if (st.jumpY > maxH) maxH = st.jumpY;
    if (r.landed) { landed = true; break; }
  }
  assert.ok(maxH > 0.25 && maxH < 0.65, `unexpected hop height ${maxH}`);
  assert.equal(landed, true);
  assert.equal(st.grounded, true);
  assert.equal(st.jumpY, 0);
});

test('pickSpatialNeighbor selects aligned 2D grid neighbor with wrap fallback', () => {
  const grid = [
    { left: 0, top: 0, width: 100, height: 40 },    // 0: (0,0)
    { left: 120, top: 0, width: 100, height: 40 },  // 1: (1,0)
    { left: 0, top: 60, width: 100, height: 40 },   // 2: (0,1)
    { left: 120, top: 60, width: 100, height: 40 }, // 3: (1,1)
  ];
  assert.equal(pickSpatialNeighbor(grid, 0, 'right'), 1);
  assert.equal(pickSpatialNeighbor(grid, 0, 'down'), 2);
  assert.equal(pickSpatialNeighbor(grid, 3, 'left'), 2);
  assert.equal(pickSpatialNeighbor(grid, 3, 'up'), 1);
  // Wrap when nothing exists further right
  assert.equal(pickSpatialNeighbor(grid, 3, 'right'), 0);
  assert.equal(pickSpatialNeighbor(grid, 0, 'left'), 3);
});

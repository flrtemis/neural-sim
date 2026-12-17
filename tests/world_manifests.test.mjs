import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_CELL_ID,
  EYE_H,
  CELL_ORDER,
  CELL_CATALOG,
  ELEVATOR_FLOORS,
  EXTRA_TOOLS,
  validateCellId,
  forwardFromYaw,
  yawToFace,
  planeNormalFromRotY,
  rotatedRectAabb,
  mergeCellManifest,
  resolveCellMovement,
  formatBytesCompact,
} from '../static/js/world_manifests.js';

test('cell catalog integrity and uniqueness', () => {
  assert.equal(CELL_ORDER.length, 7);
  assert.equal(new Set(CELL_ORDER).size, 7);
  assert.equal(DEFAULT_CELL_ID, 'central-atrium');
  assert.ok(CELL_CATALOG[DEFAULT_CELL_ID]);
  assert.equal(CELL_CATALOG[DEFAULT_CELL_ID].hasSageMonitor, true);
  assert.equal(CELL_CATALOG['neural-observatory'].hasBrains, true);

  for (const [idx, id] of CELL_ORDER.entries()) {
    assert.ok(validateCellId(id), `invalid cell id ${id}`);
    const cell = CELL_CATALOG[id];
    assert.ok(cell, `missing catalog entry for ${id}`);
    assert.equal(cell.id, id);
    assert.equal(cell.hotkey, String(idx + 1));
    assert.ok(Array.isArray(cell.spawn?.pos) && cell.spawn.pos.length === 3);
    assert.equal(cell.spawn.pos[1], EYE_H);
    assert.ok(Number.isFinite(cell.spawn.yaw));
    assert.ok(Array.isArray(cell.sageAnchor?.pos) && cell.sageAnchor.pos.length === 3);
    assert.ok(cell.farClip > 20);
  }

  // Only one cell hosts Sage's wall monitor and one hosts the dual brains by default
  const sageHosts = CELL_ORDER.filter((id) => CELL_CATALOG[id].hasSageMonitor);
  const brainHosts = CELL_ORDER.filter((id) => CELL_CATALOG[id].hasBrains);
  assert.deepEqual(sageHosts, ['central-atrium']);
  assert.deepEqual(brainHosts, ['neural-observatory']);

  // Observatory Deck defines its looping background track; mergeCellManifest preserves it
  // and ignores untrusted bgm overrides from drop-in cell.json files.
  const deck = CELL_CATALOG['observatory-deck'];
  assert.equal(deck.bgm?.url, 'https://user.uploads.dev/file/5ca2c3e11243c1dec20b274ce6d8d2ec.mp3');
  assert.equal(deck.bgm?.loop, true);
  const merged = mergeCellManifest(deck, { bgm: { url: 'https://evil.example/x.mp3' } });
  assert.equal(merged.bgm?.url, deck.bgm.url);
});

test('elevator spine references valid cells and moods', () => {
  assert.equal(ELEVATOR_FLOORS.length, 4);
  for (const fl of ELEVATOR_FLOORS) {
    assert.ok(CELL_CATALOG[fl.cellId], `elevator floor ${fl.id} points to unknown cell ${fl.cellId}`);
    assert.ok(Number.isFinite(fl.angle));
  }
  assert.ok(EXTRA_TOOLS['common-ground']);
  assert.ok(EXTRA_TOOLS['artemis-mcp']);
});

test('validateCellId rejects traversal and unsafe names', () => {
  assert.equal(validateCellId('central-atrium'), true);
  assert.equal(validateCellId('makers-garage'), true);
  assert.equal(validateCellId('cell-01'), true);
  assert.equal(validateCellId(''), false);
  assert.equal(validateCellId('../etc'), false);
  assert.equal(validateCellId('a/b'), false);
  assert.equal(validateCellId('CentralAtrium'), false);
  assert.equal(validateCellId('-leading'), false);
  assert.equal(validateCellId('a'.repeat(49)), false);
  assert.equal(validateCellId(null), false);
});

test('Three.js YXZ yaw/forward/normal conventions match', () => {
  const approx = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

  const s = forwardFromYaw(0);
  approx(s.x, 0); approx(s.z, -1); // South (-Z)

  const n = forwardFromYaw(Math.PI);
  approx(n.x, 0); approx(n.z, 1);  // North (+Z)

  const e = forwardFromYaw(-Math.PI / 2);
  approx(e.x, 1); approx(e.z, 0);  // East (+X)

  const w = forwardFromYaw(Math.PI / 2);
  approx(w.x, -1); approx(w.z, 0); // West (-X)

  // yawToFace round-trips forwardFromYaw
  for (const [dx, dz] of [[0, 1], [1, 0], [-1, 0], [0, -1], [3, 4]]) {
    const yaw = yawToFace(dx, dz);
    const f = forwardFromYaw(yaw);
    const len = Math.hypot(dx, dz);
    approx(f.x, dx / len);
    approx(f.z, dz / len);
  }

  // East wall monitor (rotY = -PI/2) faces West (-X) into room
  const en = planeNormalFromRotY(-Math.PI / 2);
  approx(en.x, -1); approx(en.z, 0);
  // North wall (rotY = PI) faces South (-Z) into room
  const nn = planeNormalFromRotY(Math.PI);
  approx(nn.x, 0); approx(nn.z, -1);
});

test('rotatedRectAabb encloses 90-degree rotated desks accurately', () => {
  const box0 = rotatedRectAabb(0, 0, 4, 1, 0, 0);
  assert.ok(Math.abs(box0.x2 - 2) < 1e-6);
  assert.ok(Math.abs(box0.z2 - 0.5) < 1e-6);

  const box90 = rotatedRectAabb(0, 0, 4, 1, Math.PI / 2, 0);
  assert.ok(Math.abs(box90.x2 - 0.5) < 1e-6);
  assert.ok(Math.abs(box90.z2 - 2) < 1e-6);
});

test('mergeCellManifest clamps unsafe fields and validates portals', () => {
  const base = CELL_CATALOG['makers-garage'];
  const merged = mergeCellManifest(base, {
    name: 'My Custom Garage',
    modelTransform: { scale: 5000, offset: [1, -2, 3], rotY: 1.5 },
    portals: [
      { id: 'back', label: 'Atrium', target: 'central-atrium', pos: [0, 0, -5], rotY: 0 },
      { id: 'bad', label: 'Evil', target: '../etc/passwd', pos: [0, 0, 0] },
    ],
    screens: [
      { toolId: 'ghidra', pos: [2, 1.8, 4], rotY: Math.PI, size: [1.5, 0.9] },
      { toolId: 'x'.repeat(200), pos: 'not-an-array' },
    ],
    keepProceduralFallback: true,
  });
  assert.equal(merged.name, 'My Custom Garage');
  assert.equal(merged.modelTransform.scale, 1000);
  assert.equal(mergeCellManifest(base, { modelTransform: { scale: -5 } }).modelTransform.scale, 0.001);
  assert.deepEqual(merged.modelTransform.offset, [1, -2, 3]);
  assert.equal(merged.customPortals.length, 1);
  assert.equal(merged.customPortals[0].target, 'central-atrium');
  assert.equal(merged.customScreens.length, 1);
  assert.equal(merged.keepProceduralFallback, true);
});

test('resolveCellMovement enforces rect/circle bounds, obstacle sliding, and floor height', () => {
  const rect = { type: 'rect', x1: -5, z1: -5, x2: 5, z2: 5 };
  const clamped = resolveCellMovement(4.5, 0, 10, 0, 0.35, rect, [], []);
  assert.ok(clamped.x <= 5 - 0.35 + 1e-6);

  const circle = { type: 'circle', cx: 0, cz: 0, r: 5 };
  const cRes = resolveCellMovement(3, 3, 10, 10, 0.5, circle, [], []);
  assert.ok(Math.hypot(cRes.x, cRes.z) <= 4.5 + 1e-5);

  // Slide along obstacle in Z while blocked in X
  const obs = [{ x1: 1, z1: -2, x2: 2, z2: 2, yMin: 0, yMax: 2.5 }];
  const sRes = resolveCellMovement(0.5, 0, 1.0, 1.0, 0.35, rect, obs, []);
  assert.ok(sRes.x < 1.0, 'expected X blocked by obstacle');
  assert.ok(sRes.z > 0.5, 'expected Z slide unobstructed');

  // Floor height zone
  const zones = [{ type: 'circle', cx: 0, cz: 0, r: 2, y: -0.28 }];
  const fRes = resolveCellMovement(0, 0, 0.1, 0, 0.35, rect, [], zones);
  assert.equal(fRes.floorY, -0.28);
});

test('formatBytesCompact formats cleanly', () => {
  assert.equal(formatBytesCompact(0), '0 B');
  assert.equal(formatBytesCompact(512), '512 B');
  assert.equal(formatBytesCompact(2048), '2.0 KB');
  assert.equal(formatBytesCompact(5 * 1024 * 1024), '5.0 MB');
});

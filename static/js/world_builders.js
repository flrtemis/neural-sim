/**
 * world_builders.js — Architectural procedural PBR builders for ARTEMIS Tower v3:
 *   - Cell 00: Always-resident brass & walnut Elevator Cab (zero-stutter bridge)
 *   - Cells 01–07: Seven distinct, themed, single-cell-streamed 3D realms
 *
 * Every cell maintains the warm mid-century architectural DNA of v1/v2
 * (#e8e0d4 plaster, #5a4a38 walnut, #3a3832 charcoal floor, #d4c5a9 brass,
 * #fff4e0 warm tungsten, #0c0e10 obsidian glass) while giving each tool group
 * an unmistakable, photoreal-leaning setting, reactive animation hook, and
 * clean collision geometry.
 */

import * as THREE from 'three';
import {
  DOOR_W, DOOR_H, THEME, ELEVATOR_FLOORS, CELL_CATALOG,
  rotatedRectAabb,
} from '/static/js/world_manifests.js';
import {
  makeCanvas,
  makeAtriumCompassTexture,
  makeTiledFloorTexture,
  makeGarageFloorTexture,
  makeBrickTexture,
  makePegboardTexture,
  makeButcherBlockTexture,
  makeGarageDoorTexture,
  makeSkyscraperTexture,
  makeServerRackTexture,
  makeSkyDomeTexture,
  makeTransomSignTexture,
  makePlaqueTexture,
  paintToolScreen,
  paintElevatorDial,
} from '/static/js/world_textures.js';

// ── Shared builder helpers ─────────────────────────────────────────────────

function _box(group, w, h, d, x, y, z, mat, opts = {}) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  mesh.position.set(x, y, z);
  if (opts.rotY) mesh.rotation.y = opts.rotY;
  if (opts.rotX) mesh.rotation.x = opts.rotX;
  if (opts.rotZ) mesh.rotation.z = opts.rotZ;
  if (opts.name) mesh.name = opts.name;
  group.add(mesh);
  return mesh;
}

function _addObs(obstacles, cx, cz, w, d, rotY = 0, pad = 0.06) {
  obstacles.push(rotatedRectAabb(cx, cz, w, d, rotY, pad));
}

function _buildPlanter(group, shared, obstacles, x, z, scale = 1.0) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.scale.setScalar(scale);
  const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.34, 0.62, 12), shared.concreteLight);
  pot.position.y = 0.31;
  g.add(pot);
  const rim = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.02, 8, 18), shared.brassDark);
  rim.rotation.x = Math.PI / 2;
  rim.position.y = 0.62;
  g.add(rim);
  const soil = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.04, 12), shared.doorFrame);
  soil.position.y = 0.61;
  g.add(soil);
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.085, 1.35, 8), shared.walnut);
  trunk.position.y = 1.25;
  g.add(trunk);
  const blobs = [
    [0, 2.05, 0, 0.52, shared.foliage],
    [-0.3, 1.85, 0.22, 0.34, shared.foliageDark],
    [0.32, 1.88, -0.18, 0.36, shared.foliage],
    [0.18, 2.25, 0.24, 0.30, shared.foliageDark],
    [-0.24, 2.18, -0.22, 0.32, shared.foliage],
  ];
  for (const [bx, by, bz, r, m] of blobs) {
    const s = new THREE.Mesh(new THREE.DodecahedronGeometry(r, 1), m);
    s.position.set(bx, by, bz);
    g.add(s);
  }
  group.add(g);
  if (obstacles) _addObs(obstacles, x, z, 0.9 * scale, 0.9 * scale, 0, 0.04);
  return g;
}

/**
 * Shared walnut-and-brass ARTEMIS portal frame (flush on any interior wall).
 * `rotY` aligns local +Z to face INTO the room.
 */
export function buildPortalDoor(group, shared, interactables, cfg) {
  const {
    id, label, subtitle = '', accent = '#d4c5a9',
    target, transition = 'door', isElevator = false, isGarage = false,
    x, z, rotY = 0, y = 0, spawnPos = null, spawnYaw = null, mood = null,
  } = cfg;
  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = rotY;
  g.name = `portal:${id}`;

  const W = DOOR_W;
  const H = DOOR_H;
  const fThick = 0.14;
  const fDepth = 0.18;

  // Outer espresso/steel jambs & header
  const frameMat = isGarage ? shared.steelDark : shared.doorFrame;
  _box(g, fThick, H + fThick, fDepth, -W / 2 - fThick / 2, (H + fThick) / 2, fDepth / 2 - 0.02, frameMat);
  _box(g, fThick, H + fThick, fDepth,  W / 2 + fThick / 2, (H + fThick) / 2, fDepth / 2 - 0.02, frameMat);
  _box(g, W + fThick * 2, fThick, fDepth, 0, H + fThick / 2, fDepth / 2 - 0.02, frameMat);

  // Brass threshold sill & thin hairline inlay
  _box(g, W + 0.1, 0.018, 0.22, 0, 0.009, 0.06, shared.brass);
  _box(g, 0.022, H, 0.02, -W / 2 + 0.01, H / 2, 0.14, shared.brass);
  _box(g, 0.022, H, 0.02,  W / 2 - 0.01, H / 2, 0.14, shared.brass);

  // Double door leaves
  const leafMat = isElevator ? shared.brassDark : isGarage ? shared.steel : shared.doorLeaf;
  const leafW = W / 2 - 0.018;
  const leftLeaf = _box(g, leafW, H - 0.02, 0.06, -leafW / 2 - 0.008, H / 2, 0.04, leafMat);
  const rightLeaf = _box(g, leafW, H - 0.02, 0.06,  leafW / 2 + 0.008, H / 2, 0.04, leafMat);

  if (isElevator) {
    // Sleek recessed vertical satin brass panels + call button plate
    _box(g, leafW - 0.16, H - 0.34, 0.015, -leafW / 2 - 0.008, H / 2, 0.075, shared.walnut);
    _box(g, leafW - 0.16, H - 0.34, 0.015,  leafW / 2 + 0.008, H / 2, 0.075, shared.walnut);
    _box(g, 0.14, 0.32, 0.025, W / 2 + 0.28, 1.28, 0.02, shared.brass);
    _box(g, 0.04, 0.04, 0.012, W / 2 + 0.28, 1.33, 0.036, shared.tungstenSoft);
    _box(g, 0.04, 0.04, 0.012, W / 2 + 0.28, 1.23, 0.036, shared.tungstenSoft);
  } else {
    // Vertical brass pull bars & narrow frosted sidelight slits
    _box(g, 0.026, 0.62, 0.05, -0.14, 1.12, 0.095, shared.brass);
    _box(g, 0.026, 0.62, 0.05,  0.14, 1.12, 0.095, shared.brass);
    _box(g, 0.14, H - 0.72, 0.014, -0.34, H / 2 + 0.16, 0.072, shared.glass);
    _box(g, 0.14, H - 0.72, 0.014,  0.34, H / 2 + 0.16, 0.072, shared.glass);
  }

  // Subtle floor accent threshold bar
  const accentMat = new THREE.MeshBasicMaterial({ color: accent, toneMapped: false });
  _box(g, W - 0.24, 0.012, 0.025, 0, H + 0.01, 0.15, accentMat);

  // Flush illuminated transom sign (above doorway, never floating mid-opening)
  const signTex = makeTransomSignTexture(label, subtitle, accent);
  const signMat = new THREE.MeshBasicMaterial({ map: signTex, color: THEME.screenTint, toneMapped: false, side: THREE.DoubleSide });
  _box(g, W + 0.04, 0.56, 0.05, 0, H + 0.44, 0.04, shared.bezel);
  const signMesh = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.04, 0.50), signMat);
  signMesh.position.set(0, H + 0.44, 0.068);
  g.add(signMesh);

  // Tag both leaves for raycast interaction
  const ud = {
    type: isElevator ? 'elevator' : 'portal',
    portalId: id,
    label: isElevator ? 'Elevator Core (Choose Floor)' : label,
    target,
    transition,
    spawnPos,
    spawnYaw,
    mood,
    interactDist: 4.2,
  };
  leftLeaf.userData = ud;
  rightLeaf.userData = ud;
  signMesh.userData = { ...ud, interactDist: 4.8 };
  interactables.push(leftLeaf, rightLeaf, signMesh);

  group.add(g);
  return { group: g, leftLeaf, rightLeaf };
}

/**
 * Flush wall-mounted tool monitor with gunmetal bezel, brass hairline trim,
 * and dynamic CanvasTexture (refreshed only on status change).
 */
export function buildToolMonitor(group, shared, interactables, toolMap, runningTools, cfg) {
  const {
    toolId, x, y, z, rotY = 0, w = 1.18, h = 0.76, accent = '#a0c0d0',
    portrait = false, labelOverride = null, action = null,
  } = cfg;
  const sw = portrait ? Math.min(w, h) : w;
  const sh = portrait ? Math.max(w, h) : h;
  const cw = portrait ? 384 : 600;
  const ch = portrait ? 640 : 380;

  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = rotY;

  const bezelD = 0.045;
  _box(g, sw + 0.06, sh + 0.06, bezelD, 0, 0, bezelD / 2, shared.bezel);
  _box(g, sw + 0.072, sh + 0.072, bezelD - 0.015, 0, 0, bezelD / 2 - 0.008, shared.brassDark);

  const { canvas, ctx } = makeCanvas(cw, ch);
  const tool = toolMap[toolId] || { name: labelOverride || toolId, desc: '', tags: [] };
  paintToolScreen(ctx, cw, ch, tool, Boolean(runningTools[toolId]), accent);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.MeshBasicMaterial({ map: tex, color: THEME.screenTint, toneMapped: false });
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(sw, sh), mat);
  screen.position.z = bezelD + 0.003;
  screen.userData = {
    type: action ? action.type : 'terminal',
    ...(action || {}),
    toolId,
    label: labelOverride || tool.name,
    interactDist: 3.8,
  };
  g.add(screen);
  interactables.push(screen);
  group.add(g);

  return {
    mesh: screen,
    toolId,
    refresh() {
      paintToolScreen(ctx, cw, ch, toolMap[toolId] || tool, Boolean(runningTools[toolId]), accent);
      tex.needsUpdate = true;
    },
  };
}

/**
 * Large architectural live telemetry / feature screen (registered in dynamicScreens).
 */
export function buildFeatureScreen(group, shared, interactables, dynamicScreens, cfg) {
  const {
    id, kind, x, y, z, rotY = 0, w = 2.4, h = 1.4, cw = 960, ch = 540,
    action = null, label = '', updateInterval = 0.5, walnutFrame = false,
  } = cfg;
  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = rotY;

  const d = 0.055;
  if (walnutFrame) {
    _box(g, w + 0.18, h + 0.18, d - 0.01, 0, 0, d / 2 - 0.006, shared.walnut);
  }
  _box(g, w + 0.07, h + 0.07, d, 0, 0, d / 2, shared.bezel);
  _box(g, w + 0.085, h + 0.085, d - 0.02, 0, 0, d / 2 - 0.01, shared.brassDark);

  const { canvas, ctx } = makeCanvas(cw, ch);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.MeshBasicMaterial({ map: tex, color: THEME.screenTint, toneMapped: false });
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  screen.position.z = d + 0.004;
  if (action) {
    screen.userData = { ...action, label: label || action.label || id, interactDist: 5.5 };
    interactables.push(screen);
  }
  g.add(screen);
  group.add(g);

  const entry = { id, kind, canvas, ctx, texture: tex, mesh: screen, updateInterval, elapsed: 999 };
  dynamicScreens.push(entry);
  return entry;
}

/**
 * Tactile walnut-and-brass angled pedestal console for in-world triggers.
 */
function buildPedestal(group, shared, interactables, obstacles, cfg) {
  const { x, z, rotY = 0, title, subtitle = '', accent = '#d4c5a9', action, label } = cfg;
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.rotation.y = rotY;

  _box(g, 0.72, 0.06, 0.56, 0, 0.03, 0, shared.brassDark);
  _box(g, 0.56, 0.92, 0.42, 0, 0.52, 0, shared.walnut);
  _box(g, 0.68, 0.05, 0.50, 0, 1.00, 0.02, shared.bezel, { rotX: 0.42 });

  const tex = makePlaqueTexture(title, subtitle, accent);
  const mat = new THREE.MeshBasicMaterial({ map: tex, color: THEME.screenTint, toneMapped: false });
  const plate = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.40), mat);
  plate.position.set(0, 1.032, 0.034);
  plate.rotation.x = -Math.PI / 2 + 0.42;
  plate.userData = { ...action, label: label || title, interactDist: 3.4 };
  g.add(plate);
  interactables.push(plate);

  group.add(g);
  _addObs(obstacles, x, z, 0.76, 0.60, rotY, 0.05);
  return { group: g, plate, mat };
}

/**
 * Calm, architectural companion anchor beacon for Sage in each cell
 * (placeholder ready to be replaced by Sage's rigged VRM/GLB avatar).
 */
export function buildSageAnchor(group, shared, interactables, anchor) {
  if (!anchor || !Array.isArray(anchor.pos)) return null;
  const [x, y, z] = anchor.pos;
  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = anchor.yaw || 0;
  g.name = 'SageAnchor';

  const baseRing = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.018, 10, 32), shared.brass);
  baseRing.rotation.x = Math.PI / 2;
  baseRing.position.y = 0.025;
  g.add(baseRing);

  const innerDisc = new THREE.Mesh(
    new THREE.CircleGeometry(0.38, 28),
    new THREE.MeshBasicMaterial({ color: 0xd4c5a9, transparent: true, opacity: 0.14, depthWrite: false })
  );
  innerDisc.rotation.x = -Math.PI / 2;
  innerDisc.position.y = 0.015;
  g.add(innerDisc);

  const orb = new THREE.Mesh(new THREE.OctahedronGeometry(0.16, 2), shared.sageCore);
  orb.position.y = 1.48;
  g.add(orb);

  const haloA = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.01, 8, 32), shared.brass);
  haloA.position.y = 1.48;
  g.add(haloA);

  const haloB = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.008, 8, 32), shared.brassDark);
  haloB.position.y = 1.48;
  haloB.rotation.x = Math.PI / 3;
  g.add(haloB);

  const plaqueTex = makePlaqueTexture(anchor.label || 'SAGE', 'PRESS E TO OPEN MONITOR', '#d4c5a9');
  const plaque = new THREE.Mesh(
    new THREE.PlaneGeometry(0.76, 0.19),
    new THREE.MeshBasicMaterial({ map: plaqueTex, color: THEME.screenTint, toneMapped: false, transparent: true, opacity: 0.9, side: THREE.DoubleSide })
  );
  plaque.position.y = 0.92;
  plaque.userData = { type: 'sage-browser', label: anchor.label || 'Sage · Open Monitor', interactDist: 3.6 };
  orb.userData = plaque.userData;
  g.add(plaque);
  interactables.push(plaque, orb);

  group.add(g);
  return {
    group: g,
    worldFocus: new THREE.Vector3(x, y + 1.48, z),
    update(t) {
      orb.position.y = 1.48 + Math.sin(t * 1.6) * 0.06;
      orb.rotation.y = t * 0.55;
      haloA.position.y = orb.position.y;
      haloA.rotation.x = t * 0.4;
      haloA.rotation.y = t * 0.7;
      haloB.position.y = orb.position.y;
      haloB.rotation.z = -t * 0.35;
      plaque.lookAt(x + Math.sin(anchor.yaw || 0), y + 0.92, z + Math.cos(anchor.yaw || 0));
    },
  };
}

/**
 * Instanced ring of illuminated skyscrapers (2 draw calls total) used by
 * Common Ground (East terrace) and Observatory Deck (L+2 Rooftop mood).
 */
function buildCitySkyline(parent, { innerR = 30, outerR = 230, count = 64, baseY = -88, minH = 55, maxH = 155, seed = 55 }) {
  const g = new THREE.Group();
  let s = seed >>> 0;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };

  const texA = makeSkyscraperTexture(seed + 1);
  const texB = makeSkyscraperTexture(seed + 2);
  const matA = new THREE.MeshStandardMaterial({ map: texA, emissive: 0xffe4be, emissiveMap: texA, emissiveIntensity: 0.55, roughness: 0.6, metalness: 0.25 });
  const matB = new THREE.MeshStandardMaterial({ map: texB, emissive: 0xdbe6f0, emissiveMap: texB, emissiveIntensity: 0.42, roughness: 0.65, metalness: 0.25 });
  const geo = new THREE.BoxGeometry(1, 1, 1);

  const half = Math.floor(count / 2);
  const instA = new THREE.InstancedMesh(geo, matA, half);
  const instB = new THREE.InstancedMesh(geo, matB, count - half);
  const dummy = new THREE.Object3D();

  for (let i = 0; i < count; i++) {
    const angle = (i / count) * Math.PI * 2 + (rnd() - 0.5) * 0.14;
    const dist = innerR + Math.pow(rnd(), 0.78) * (outerR - innerR);
    const bw = 9 + rnd() * 18;
    const bd = 9 + rnd() * 18;
    const bh = minH + Math.pow(rnd(), 1.1) * (maxH - minH);
    dummy.position.set(Math.cos(angle) * dist, baseY + bh / 2, Math.sin(angle) * dist);
    dummy.scale.set(bw, bh, bd);
    dummy.rotation.y = (Math.floor(rnd() * 4) * Math.PI) / 4;
    dummy.updateMatrix();
    if (i < half) instA.setMatrixAt(i, dummy.matrix);
    else instB.setMatrixAt(i - half, dummy.matrix);
  }
  instA.instanceMatrix.needsUpdate = true;
  instB.instanceMatrix.needsUpdate = true;
  g.add(instA, instB);

  // Ground haze disc far below so looking down never shows a void
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(outerR + 80, 32),
    new THREE.MeshBasicMaterial({ color: 0x16161a })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = baseY;
  g.add(ground);

  parent.add(g);
  return { group: g, matA, matB };
}

function buildSkyDome(parent, preset = 'warm-dusk', radius = 1200) {
  let tex = makeSkyDomeTexture(preset);
  const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.BackSide, depthWrite: false, fog: false });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 36, 20), mat);
  parent.add(mesh);
  return {
    mesh,
    setPreset(next) {
      const nextTex = makeSkyDomeTexture(next);
      mat.map = nextTex;
      mat.needsUpdate = true;
      if (tex) tex.dispose();
      tex = nextTex;
    },
  };
}

function buildBench(group, shared, obstacles, x, z, w, d, rotY = 0) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.rotation.y = rotY;
  _box(g, w, 0.08, d, 0, 0.44, 0, shared.walnut);
  _box(g, 0.08, 0.42, d - 0.1, -w / 2 + 0.18, 0.21, 0, shared.steelDark);
  _box(g, 0.08, 0.42, d - 0.1,  w / 2 - 0.18, 0.21, 0, shared.steelDark);
  group.add(g);
  if (obstacles) _addObs(obstacles, x, z, w, d, rotY, 0.05);
}

// ── CELL 00: PERSISTENT ELEVATOR CAB ───────────────────────────────────────

export function buildElevatorCab(shared) {
  const group = new THREE.Group();
  group.name = 'Cell00_ElevatorCab';
  group.visible = false;

  const W = 2.7, D = 2.7, H = 2.85;
  const hw = W / 2, hd = D / 2;

  // Floor & warm frosted ceiling
  _box(group, W, 0.06, D, 0, -0.03, 0, shared.concreteDark);
  const brassInlay = new THREE.Mesh(new THREE.RingGeometry(0.55, 0.62, 32), shared.brass);
  brassInlay.rotation.x = -Math.PI / 2;
  brassInlay.position.y = 0.004;
  group.add(brassInlay);

  _box(group, W, 0.08, D, 0, H + 0.04, 0, shared.doorFrame);
  _box(group, W - 0.46, 0.03, D - 0.46, 0, H - 0.01, 0, shared.tungsten);

  // Walnut slat interior walls (West, East, South)
  _box(group, 0.08, H, D, -hw - 0.04, H / 2, 0, shared.walnutSlats);
  _box(group, 0.08, H, D,  hw + 0.04, H / 2, 0, shared.walnutSlats);
  _box(group, W, H, 0.08, 0, H / 2, -hd - 0.04, shared.walnutSlats);

  // Brass handrails
  _box(group, 0.04, 0.04, D - 0.4, -hw + 0.09, 0.96, 0, shared.brass);
  _box(group, 0.04, 0.04, D - 0.4,  hw - 0.09, 0.96, 0, shared.brass);
  _box(group, W - 0.4, 0.04, 0.04, 0, 0.96, -hd + 0.09, shared.brass);

  // Corner brass pilasters
  for (const [cx, cz] of [[-hw, -hd], [hw, -hd], [-hw, hd], [hw, hd]]) {
    _box(group, 0.1, H, 0.1, cx, H / 2, cz, shared.brassDark);
  }

  // North front header & sliding double doors (camera stands at z=-0.45 facing +Z)
  _box(group, W + 0.16, 0.56, 0.1, 0, H - 0.28, hd + 0.02, shared.doorFrame);
  _box(group, 0.42, H, 0.1, -hw + 0.21, H / 2, hd + 0.02, shared.walnut);
  _box(group, 0.42, H, 0.1,  hw - 0.21, H / 2, hd + 0.02, shared.walnut);

  const doorW = (W - 0.84) / 2;
  const doorH = H - 0.54;
  const doorLeft = _box(group, doorW, doorH, 0.05, -doorW / 2, doorH / 2, hd + 0.04, shared.brassDark);
  const doorRight = _box(group, doorW, doorH, 0.05,  doorW / 2, doorH / 2, hd + 0.04, shared.brassDark);
  _box(doorLeft, doorW - 0.14, doorH - 0.24, 0.012, 0, 0, -0.03, shared.walnut);
  _box(doorRight, doorW - 0.14, doorH - 0.24, 0.012, 0, 0, -0.03, shared.walnut);

  // Outer occlusion backplate behind open doors? Only shown when closed/moving.
  const shaftMask = new THREE.Mesh(
    new THREE.PlaneGeometry(W, H),
    new THREE.MeshBasicMaterial({ color: 0x161412, side: THREE.DoubleSide })
  );
  shaftMask.position.set(0, H / 2, hd + 0.18);
  group.add(shaftMask);

  // Sweeping brass floor indicator dial above the doors
  const { canvas: dCanvas, ctx: dCtx } = makeCanvas(512, 200);
  const dTex = new THREE.CanvasTexture(dCanvas);
  dTex.colorSpace = THREE.SRGBColorSpace;
  dTex.generateMipmaps = false;
  dTex.minFilter = THREE.LinearFilter;
  paintElevatorDial(dCtx, 512, 200, 0.38, 'L0', false);
  const dialMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.18, 0.44),
    new THREE.MeshBasicMaterial({ map: dTex, color: THEME.screenTint, toneMapped: false })
  );
  dialMesh.position.set(0, H - 0.28, hd - 0.035);
  dialMesh.rotation.y = Math.PI; // face -Z toward rider
  group.add(dialMesh);

  // Subtle brass companion orb standing quietly inside cab on left
  const sageOrb = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 2), shared.sageCore);
  sageOrb.position.set(-0.68, 1.42, 0.28);
  group.add(sageOrb);
  const sageRing = new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.008, 8, 24), shared.brass);
  sageRing.position.copy(sageOrb.position);
  group.add(sageRing);

  // Warm button panel on right front jamb
  _box(group, 0.22, 0.72, 0.03, hw - 0.22, 1.28, hd - 0.03, shared.brass);
  const buttonMats = {};
  ELEVATOR_FLOORS.forEach((fl, idx) => {
    const bm = new THREE.MeshBasicMaterial({ color: fl.id === 'L0' ? '#fff4e0' : '#4a4338', toneMapped: false });
    buttonMats[fl.id] = bm;
    _box(group, 0.075, 0.075, 0.015, hw - 0.22, 1.48 - idx * 0.13, hd - 0.048, bm);
  });

  // Soft interior point light (active only while riding)
  const cabLight = new THREE.PointLight(0xfff0d4, 2.2, 6, 1.4);
  cabLight.position.set(0, H - 0.25, 0);
  group.add(cabLight);

  let currentAngle = 0.38;

  return {
    group,
    setDoors(openFrac) {
      const f = Math.max(0, Math.min(1, openFrac));
      doorLeft.position.x = -doorW / 2 - f * (doorW - 0.06);
      doorRight.position.x = doorW / 2 + f * (doorW - 0.06);
      shaftMask.visible = f < 0.08;
    },
    setDial(angle, label, moving) {
      currentAngle = angle;
      paintElevatorDial(dCtx, 512, 200, angle, label, moving);
      dTex.needsUpdate = true;
      for (const fl of ELEVATOR_FLOORS) {
        buttonMats[fl.id].color.set(fl.id === label ? '#fff4e0' : '#4a4338');
      }
    },
    getAngle() { return currentAngle; },
    update(t, moving) {
      const bob = moving ? Math.sin(t * 7.5) * 0.006 : 0;
      group.position.y = bob;
      sageOrb.position.y = 1.42 + Math.sin(t * 1.8) * 0.035;
      sageOrb.rotation.y = t * 0.6;
      sageRing.position.y = sageOrb.position.y;
      sageRing.rotation.x = t * 0.5;
    },
  };
}

// ── CELL 01: CENTRAL ATRIUM ────────────────────────────────────────────────

function buildCentralAtrium(ctx) {
  const { shared, tools, runningTools, aniso, manifest } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const W = 18, D = 18, H = 7.5;
  const hw = W / 2, hd = D / 2;

  // Floor with inlaid brass compass rose
  const floorTex = makeAtriumCompassTexture(aniso);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.72, metalness: 0.14 })
  );
  floor.rotation.x = -Math.PI / 2;
  group.add(floor);

  // Walls (warm cream plaster, clean single faces)
  const wallT = 0.16;
  _box(group, W, H, wallT, 0, H / 2,  hd, shared.plaster); // North
  _box(group, W, H, wallT, 0, H / 2, -hd, shared.plaster); // South
  _box(group, wallT, H, D,  hw, H / 2, 0, shared.plaster); // East
  _box(group, wallT, H, D, -hw, H / 2, 0, shared.plaster); // West

  // Flush walnut baseboards (placed cleanly IN FRONT of inner wall face ±8.92)
  const inner = hw - wallT / 2; // 8.92
  _box(group, W, 0.16, 0.03, 0, 0.08,  inner - 0.015, shared.walnut);
  _box(group, W, 0.16, 0.03, 0, 0.08, -inner + 0.015, shared.walnut);
  _box(group, 0.03, 0.16, D,  inner - 0.015, 0.08, 0, shared.walnut);
  _box(group, 0.03, 0.16, D, -inner + 0.015, 0.08, 0, shared.walnut);

  // Mid-height architectural brass datum line & walnut upper cornice
  for (const y of [3.95, H - 0.28]) {
    _box(group, W, 0.04, 0.025, 0, y,  inner - 0.012, shared.brass);
    _box(group, W, 0.04, 0.025, 0, y, -inner + 0.012, shared.brass);
    _box(group, 0.025, 0.04, D,  inner - 0.012, y, 0, shared.brass);
    _box(group, 0.025, 0.04, D, -inner + 0.012, y, 0, shared.brass);
  }

  // Coffered ceiling + grand recessed warm skylight
  const ceil = new THREE.Mesh(new THREE.PlaneGeometry(W, D), shared.ceiling);
  ceil.rotation.x = Math.PI / 2;
  ceil.position.y = H;
  group.add(ceil);
  const skylightMat = new THREE.MeshStandardMaterial({
    color: 0xfff8ee, emissive: 0xfff1d6, emissiveIntensity: 0.78, roughness: 0.9,
  });
  _box(group, 9.4, 0.08, 9.4, 0, H - 0.04, 0, skylightMat);
  // Walnut coffer cross-beams
  for (const p of [-4.7, 0, 4.7]) {
    _box(group, W, 0.36, 0.34, 0, H - 0.18, p, shared.walnut);
    _box(group, 0.34, 0.36, D, p, H - 0.18, 0, shared.walnut);
  }

  // North focal wall: soaring walnut-slat piers + Neural Observatory [D1] + Elevator [EL]
  for (const px of [-7.1, 0, 7.1]) {
    _box(group, px === 0 ? 2.1 : 1.7, H - 0.4, 0.14, px, (H - 0.4) / 2, inner - 0.07, shared.walnutSlats);
  }
  // Real ticking analog wall clock on center pier
  const clockEntry = buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'atrium-clock', kind: 'clock', x: 0, y: 4.95, z: inner - 0.15, rotY: Math.PI,
    w: 1.05, h: 1.05, cw: 256, ch: 256, updateInterval: 0.25,
  });
  clockEntry.mesh.material.transparent = true;
  // Crisp brass emblem plaque below clock
  const crestTex = makePlaqueTexture('ARTEMIS  ·  TOWER', 'LEVEL L0 · CENTRAL CONCOURSE', '#d4c5a9');
  const crest = new THREE.Mesh(
    new THREE.PlaneGeometry(1.75, 0.42),
    new THREE.MeshBasicMaterial({ map: crestTex, color: THEME.screenTint, toneMapped: false })
  );
  crest.position.set(0, 6.15, inner - 0.15);
  crest.rotation.y = Math.PI;
  group.add(crest);

  buildPortalDoor(group, shared, interactables, {
    id: 'd1-neural', label: 'Neural Observatory', subtitle: 'L0 North · Dual Brains [2]',
    accent: '#8aaab8', target: 'neural-observatory', transition: 'door',
    x: -2.9, z: inner, rotY: Math.PI,
  });
  buildPortalDoor(group, shared, interactables, {
    id: 'el-north', label: 'Elevator Core', subtitle: 'B1 Vault · L+2 Rooftop · L+3 Orbit',
    accent: '#d4c5a9', isElevator: true, target: 'elevator',
    x: 2.9, z: inner, rotY: Math.PI,
  });

  // East wall: Sage's Lounge & 3.84 m Cinema Monitor alcove (centered z = -1.8)
  _box(group, 0.12, 4.7, 5.8, inner - 0.06, 2.35, -1.8, shared.walnutSlats);
  // Warm vertical bias sconces flanking Sage's monitor
  _box(group, 0.06, 2.4, 0.06, inner - 0.14, 2.25, -4.3, shared.tungstenSoft);
  _box(group, 0.06, 2.4, 0.06, inner - 0.14, 2.25,  0.7, shared.tungstenSoft);
  // Low walnut credenza under monitor
  _box(group, 0.56, 0.58, 4.4, inner - 0.36, 0.29, -1.8, shared.walnut);
  _box(group, 0.58, 0.04, 4.44, inner - 0.36, 0.60, -1.8, shared.brassDark);
  _addObs(obstacles, inner - 0.36, -1.8, 0.60, 4.44);
  // Mid-century leather sofa facing East toward Sage's monitor (x = 4.4)
  _box(group, 0.92, 0.38, 3.1, 4.35, 0.24, -1.8, shared.leather);
  _box(group, 0.24, 0.48, 3.1, 4.00, 0.64, -1.8, shared.leather);
  _box(group, 0.92, 0.32, 0.22, 4.35, 0.52, -3.24, shared.leather);
  _box(group, 0.92, 0.32, 0.22, 4.35, 0.52, -0.36, shared.leather);
  _addObs(obstacles, 4.35, -1.8, 0.96, 3.14);
  // Low coffee table + warm charcoal rug
  _box(group, 0.72, 0.06, 1.55, 5.75, 0.36, -1.8, shared.walnut);
  _box(group, 0.66, 0.32, 0.06, 5.75, 0.17, -2.4, shared.steelDark);
  _box(group, 0.66, 0.32, 0.06, 5.75, 0.17, -1.2, shared.steelDark);
  _addObs(obstacles, 5.75, -1.8, 0.74, 1.56);
  const rug = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 5.2), shared.fabricDark);
  rug.rotation.x = -Math.PI / 2;
  rug.position.set(5.6, 0.008, -1.8);
  group.add(rug);

  // East-North portal -> Common Ground (City Overlook)
  buildPortalDoor(group, shared, interactables, {
    id: 'd2-city', label: 'Common Ground', subtitle: 'L0 East · City Overlook [3]',
    accent: '#c4a070', target: 'common-ground', transition: 'door',
    x: inner, z: 5.4, rotY: -Math.PI / 2,
  });

  // West wall: Operations Status Triptych (3 live screens, centered z = -1.6)
  _box(group, 0.08, 3.2, 8.2, -inner + 0.04, 2.05, -1.6, shared.walnutSlats);
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'atrium-pulse', kind: 'atrium-pulse', x: -inner + 0.08, y: 2.05, z: -4.25, rotY: Math.PI / 2,
    w: 2.35, h: 1.42, cw: 840, ch: 508, updateInterval: 0.75, walnutFrame: true,
    action: { type: 'open-observatory', tab: 'observatory' }, label: 'System Pulse · Open 2D Observatory',
  });
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'atrium-directory', kind: 'atrium-directory', x: -inner + 0.08, y: 2.05, z: -1.6, rotY: Math.PI / 2,
    w: 2.35, h: 1.42, cw: 840, ch: 508, updateInterval: 1.5, walnutFrame: true,
    action: { type: 'open-directory' }, label: 'Facility Directory · Fast-Travel (G)',
  });
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'atrium-sage', kind: 'atrium-sage', x: -inner + 0.08, y: 2.05, z: 1.05, rotY: Math.PI / 2,
    w: 2.35, h: 1.42, cw: 840, ch: 508, updateInterval: 0.4, walnutFrame: true,
    action: { type: 'sage-browser' }, label: 'Sage Core · Focus Wall Monitor (B)',
  });

  // West-North portal -> Maker's Garage
  buildPortalDoor(group, shared, interactables, {
    id: 'd4-garage', label: 'The Maker’s Garage', subtitle: 'L0 West · Build & RE [4]',
    accent: '#88a888', target: 'makers-garage', transition: 'door', isGarage: true,
    x: -inner, z: 5.4, rotY: Math.PI / 2,
  });

  // South wall (behind spawn): Acoustic Sanctuary [D3] + 2D Observatory & Worlds consoles
  buildPortalDoor(group, shared, interactables, {
    id: 'd3-studio', label: 'Acoustic Sanctuary', subtitle: 'L0 SW · Sound Studio [5]',
    accent: '#b89878', target: 'acoustic-sanctuary', transition: 'door',
    x: -4.6, z: -inner, rotY: 0,
  });
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'neural-sim', x: 2.3, y: 1.85, z: -inner, rotY: 0, w: 1.85, h: 1.1,
    accent: '#8aaab8', labelOverride: 'Classic 2D Observatory (/observatory)',
    action: { type: 'open-observatory', tab: 'observatory' },
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'lumen', x: 5.1, y: 1.85, z: -inner, rotY: 0, w: 1.85, h: 1.1,
    accent: '#d4c5a9', labelOverride: 'WorldCell Packs (Sketchfab GLB)',
    action: { type: 'open-worlds' },
  }));

  // 4 corner architectural trees + heritage water cooler & fire extinguisher (properly placed!)
  for (const [px, pz] of [[-7.9, -7.9], [7.9, -7.9], [-7.9, 7.9], [7.9, 7.9]]) {
    _buildPlanter(group, shared, obstacles, px, pz, 1.05);
  }
  // Heritage water cooler (SW corner alcove)
  const wc = new THREE.Group();
  wc.position.set(-8.1, 0, -6.2);
  _box(wc, 0.34, 0.96, 0.34, 0, 0.48, 0, shared.plasterWarm);
  const jug = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11, 0.13, 0.38, 12),
    new THREE.MeshStandardMaterial({ color: 0x8cb8d4, transparent: true, opacity: 0.65, roughness: 0.12 })
  );
  jug.position.y = 1.15;
  wc.add(jug);
  group.add(wc);
  _addObs(obstacles, -8.1, -6.2, 0.4, 0.4);
  // Heritage wall-mounted fire extinguisher
  const fe = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 0.42, 10), shared.redAccent);
  fe.position.set(-6.9, 0.95, -inner + 0.11);
  group.add(fe);

  // Sage anchor
  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  // Subtle single warm overhead fill light (keeps GPU usage tiny!)
  const sunFill = new THREE.PointLight(0xfff1d4, 16, 26, 1.35);
  sunFill.position.set(0, 6.2, 0);
  group.add(sunFill);

  const loungeGlow = new THREE.PointLight(0xffdfb4, 4.5, 10, 1.6);
  loungeGlow.position.set(7.2, 3.0, -1.8);
  group.add(loungeGlow);

  return {
    group,
    bounds: { type: 'rect', x1: -inner, z1: -inner, x2: inner, z2: inner },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: {
      bg: 0x22201c, fogColor: 0x26231e, fogNear: 20, fogFar: 56, farClip: manifest.farClip,
      hemiSky: 0xfff5e4, hemiGround: 0x3f3b34, hemiInt: 0.95, bloomStrength: 0.14,
    },
    update(_dt, t) {
      if (sageAnchor) sageAnchor.update(t);
    },
    onEvent(ev) {
      if (ev === 'sage_speak') {
        skylightMat.emissiveIntensity = 0.92;
        setTimeout(() => { skylightMat.emissiveIntensity = 0.78; }, 600);
      }
    },
  };
}

// ── CELL 02: NEURAL OBSERVATORY ────────────────────────────────────────────

function buildNeuralObservatory(ctx) {
  const { shared, interactables: _unused, aniso, manifest } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const R = 8.0, H = 8.0, segs = 24;

  // Outer rotunda wall (smoked walnut lower wainscot + matte dark-cream plaster upper)
  const lowerWall = new THREE.Mesh(
    new THREE.CylinderGeometry(R, R, 3.8, segs, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x2c2722, roughness: 0.72, metalness: 0.08, side: THREE.BackSide })
  );
  lowerWall.position.y = 1.9;
  group.add(lowerWall);

  const upperWall = new THREE.Mesh(
    new THREE.CylinderGeometry(R, R, H - 3.8, segs, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x3b3730, roughness: 0.86, side: THREE.BackSide })
  );
  upperWall.position.y = 3.8 + (H - 3.8) / 2;
  group.add(upperWall);

  // Domed ceiling + dimmable overhead halo ring
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(R, segs, 12, 0, Math.PI * 2, 0, Math.PI * 0.42),
    new THREE.MeshStandardMaterial({ color: 0x24221f, roughness: 0.9, side: THREE.BackSide })
  );
  dome.position.y = H - 2.0;
  group.add(dome);

  const haloMat = new THREE.MeshBasicMaterial({ color: 0xfff0d6, toneMapped: false });
  const halo = new THREE.Mesh(new THREE.TorusGeometry(4.2, 0.075, 10, 48), haloMat);
  halo.rotation.x = Math.PI / 2;
  halo.position.y = H - 0.7;
  group.add(halo);

  // Brass vertical architectural ribs
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    _box(group, 0.14, H - 0.6, 0.18, Math.sin(a) * (R - 0.09), (H - 0.6) / 2, Math.cos(a) * (R - 0.09), shared.walnut, { rotY: a });
  }
  const datum = new THREE.Mesh(new THREE.TorusGeometry(R - 0.08, 0.03, 8, 48), shared.brass);
  datum.rotation.x = Math.PI / 2;
  datum.position.y = 3.8;
  group.add(datum);

  // Stepped circular amphitheater floor
  const floorTex = makeTiledFloorTexture('#2c2a26', 64, [6, 6], aniso);
  const outerFloor = new THREE.Mesh(
    new THREE.CircleGeometry(R, segs),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.76, metalness: 0.12 })
  );
  outerFloor.rotation.x = -Math.PI / 2;
  group.add(outerFloor);

  // Subtle brass concentric rings around the dual floating brains
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xd4c5a9, transparent: true, opacity: 0.55, toneMapped: false });
  for (const rr of [4.3, 3.1, 2.25]) {
    const rMesh = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.025, 8, 48), ringMat);
    rMesh.rotation.x = Math.PI / 2;
    rMesh.position.y = 0.015;
    group.add(rMesh);
  }
  // Low central walnut plinth beneath dual brains (y = 2.25)
  const plinth = new THREE.Mesh(new THREE.CylinderGeometry(2.15, 2.3, 0.22, 32), shared.walnut);
  plinth.position.y = 0.11;
  group.add(plinth);
  _addObs(obstacles, 0, 0, 3.2, 2.2, 0, 0.12);

  // Expandable TMS / Self-Modify reactive pulse ring
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0x8aaab8, transparent: true, opacity: 0, toneMapped: false });
  const pulseRing = new THREE.Mesh(new THREE.RingGeometry(0.8, 0.96, 48), pulseMat);
  pulseRing.rotation.x = -Math.PI / 2;
  pulseRing.position.y = 0.04;
  group.add(pulseRing);
  let pulseAge = 99;

  // Return door [D1] at South (z = -7.75, facing North +Z)
  buildPortalDoor(group, shared, interactables, {
    id: 'd1-return', label: 'Central Atrium', subtitle: 'L0 Main Concourse [1]',
    accent: '#d4c5a9', target: 'central-atrium', transition: 'door',
    x: 0, z: -7.72, rotY: 0, spawnPos: [-2.9, 1.65, 7.2], spawnYaw: 0,
  });

  // 4 sweeping panoramic live telemetry walls (~34 m² total!)
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'neural-obs', kind: 'neural-obs', x: 0, y: 2.15, z: 7.45, rotY: Math.PI,
    w: 4.4, h: 2.35, cw: 1024, ch: 548, updateInterval: 0.35, walnutFrame: true,
    action: { type: 'open-observatory', tab: 'diagnostics' }, label: 'Observatory & Diagnostics Wall',
  });
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'neural-transformer', kind: 'neural-transformer', x: -7.45, y: 2.15, z: 0, rotY: Math.PI / 2,
    w: 4.0, h: 2.15, cw: 960, ch: 516, updateInterval: 0.45, walnutFrame: true,
    action: { type: 'open-observatory', tab: 'transformer' }, label: 'Transformer Lab Wall',
  });
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'neural-bio', kind: 'neural-bio', x: 7.45, y: 2.15, z: 0, rotY: -Math.PI / 2,
    w: 4.0, h: 2.15, cw: 960, ch: 516, updateInterval: 0.25, walnutFrame: true,
    action: { type: 'open-observatory', tab: 'bio' }, label: 'Bio Cortex & Pharm Wall',
  });
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'neural-selfmod', kind: 'neural-selfmod', x: 5.1, y: 2.05, z: -5.25, rotY: -0.78,
    w: 3.1, h: 1.75, cw: 820, ch: 462, updateInterval: 0.8, walnutFrame: true,
    action: { type: 'open-observatory', tab: 'selfmod' }, label: 'Self-Modify & Evolution Wall',
  });

  // Tactile floor pedestals (TMS pulse, Quick Train, Dataset Upload)
  buildPedestal(group, shared, interactables, obstacles, {
    x: 2.75, z: -3.6, rotY: -0.45, title: 'TMS PULSE', subtitle: 'STIMULATE FRONTAL LOBE',
    accent: '#c4a070', action: { type: 'tms-pulse' }, label: 'Fire TMS Frontal Pulse',
  });
  buildPedestal(group, shared, interactables, obstacles, {
    x: -2.75, z: -3.2, rotY: 0.45, title: 'TRAIN / STEP', subtitle: 'TOGGLE LIVE TRAINING',
    accent: '#8aaab8', action: { type: 'toggle-train' }, label: 'Toggle Neural-Sim Training',
  });
  buildPedestal(group, shared, interactables, obstacles, {
    x: -5.1, z: -5.1, rotY: 0.78, title: 'DATASET LAB', subtitle: 'UPLOAD & ANALYZE DUAL-BRAIN',
    accent: '#6a9a6a', action: { type: 'open-dataset' }, label: 'Open Dataset Analysis Panel',
  });

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const domeLight = new THREE.PointLight(0xdfe8f2, 10, 22, 1.4);
  domeLight.position.set(0, 6.2, 0);
  group.add(domeLight);

  return {
    group,
    bounds: { type: 'circle', cx: 0, cz: 0, r: 7.45 },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: {
      bg: 0x16171a, fogColor: 0x18191c, fogNear: 14, fogFar: 38, farClip: manifest.farClip,
      hemiSky: 0xdce4ee, hemiGround: 0x262420, hemiInt: 0.58, bloomStrength: 0.22,
    },
    update(dt, t, state) {
      if (sageAnchor) sageAnchor.update(t);
      const targetInt = state.trainingActive ? 5.5 : 10.0;
      domeLight.intensity += (targetInt - domeLight.intensity) * Math.min(1, dt * 3);
      if (pulseAge < 1.6) {
        pulseAge += dt;
        const f = pulseAge / 1.6;
        pulseRing.scale.setScalar(1 + f * 7.2);
        pulseMat.opacity = (1 - f) * 0.75;
      } else {
        pulseMat.opacity = 0;
      }
    },
    onEvent(ev) {
      if (ev === 'tms' || ev === 'self_mod_accept' || ev === 'self_mod_rollback') {
        pulseAge = 0;
        pulseRing.scale.setScalar(1);
        pulseMat.color.set(ev === 'self_mod_accept' ? 0xd4c5a9 : ev === 'self_mod_rollback' ? 0x6c8ea4 : 0xe0a462);
      }
    },
  };
}

// ── CELL 03: COMMON GROUND (CITY OVERLOOK & PLAZA) ─────────────────────────

function buildCommonGround(ctx) {
  const { shared, tools, runningTools, aniso, manifest, mood } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const W = 20, D = 13;
  const x1 = -10, x2 = 10, z1 = -6.5, z2 = 6.5;

  // Elevated terrace slab
  const deckTex = makeTiledFloorTexture('#3e3b35', 64, [8, 5], aniso);
  const deck = new THREE.Mesh(
    new THREE.BoxGeometry(W, 0.35, D),
    new THREE.MeshStandardMaterial({ map: deckTex, roughness: 0.8, metalness: 0.08 })
  );
  deck.position.y = -0.175;
  group.add(deck);

  // Covered West entry vestibule (x ∈ [-10, -4.0], H = 4.2)
  const vH = 4.2;
  _box(group, 0.16, vH, D, x1, vH / 2, 0, shared.plaster);
  _box(group, 6.0, vH, 0.16, -7.0, vH / 2, z2, shared.plaster);
  _box(group, 6.0, vH, 0.16, -7.0, vH / 2, z1, shared.plaster);
  _box(group, 6.2, 0.24, D + 0.2, -7.0, vH + 0.12, 0, shared.walnut);
  _box(group, 3.6, 0.04, 6.2, -7.0, vH - 0.02, 0, shared.tungstenSoft);

  // Return door [D2] -> Central Atrium
  buildPortalDoor(group, shared, interactables, {
    id: 'd2-return', label: 'Central Atrium', subtitle: 'L0 Main Concourse [1]',
    accent: '#d4c5a9', target: 'central-atrium', transition: 'door',
    x: x1 + 0.08, z: 0, rotY: Math.PI / 2, spawnPos: [7.2, 1.65, 5.4], spawnYaw: Math.PI / 2,
  });

  // Overhead walnut pergola beams over middle terrace (x ∈ [-4.0, 2.4])
  for (const bx of [-4.0, -2.7, -1.4, -0.1, 1.2, 2.4]) {
    _box(group, 0.22, 0.28, D - 0.4, bx, vH, 0, shared.walnut);
  }
  for (const pz of [z1 + 0.35, z2 - 0.35]) {
    _box(group, 0.24, vH, 0.24, -4.0, vH / 2, pz, shared.steelDark);
    _box(group, 0.24, vH, 0.24,  2.4, vH / 2, pz, shared.steelDark);
    _box(group, 6.8, 0.26, 0.28, -0.8, vH + 0.1, pz, shared.steelDark);
  }

  // Glass-and-brass perimeter balustrades around open-air deck
  const railH = 1.15;
  const addRail = (rw, rx, rz, rotY = 0) => {
    const rg = new THREE.Group();
    rg.position.set(rx, 0, rz);
    rg.rotation.y = rotY;
    _box(rg, rw, railH, 0.04, 0, railH / 2, 0, shared.glass);
    _box(rg, rw, 0.06, 0.08, 0, railH, 0, shared.brass);
    _box(rg, rw, 0.14, 0.12, 0, 0.07, 0, shared.concreteDark);
    group.add(rg);
  };
  addRail(D, x2 - 0.08, 0, Math.PI / 2); // East overlook
  addRail(14.0, 3.0, z2 - 0.08, 0);      // North
  addRail(14.0, 3.0, z1 + 0.08, 0);      // South

  // Warm brass terrace bollards
  const bollardMat = new THREE.MeshBasicMaterial({ color: 0xffd79e, toneMapped: false });
  for (const [bx, bz] of [[9.4, -5.8], [9.4, -2.0], [9.4, 2.0], [9.4, 5.8], [3.5, -5.8], [3.5, 5.8], [-2.5, -5.8], [-2.5, 5.8]]) {
    _box(group, 0.14, 0.72, 0.14, bx, 0.36, bz, shared.steelDark);
    _box(group, 0.10, 0.14, 0.10, bx, 0.76, bz, bollardMat);
  }

  // Main Common Ground focal wall (vestibule North interior wall)
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'cg-wall', kind: 'common-ground-wall', x: -6.9, y: 2.15, z: z2 - 0.10, rotY: Math.PI,
    w: 4.8, h: 2.25, cw: 1024, ch: 480, updateInterval: 0.4, walnutFrame: true,
    action: { type: 'cycle-mood' }, label: 'Common Ground · Cycle Skyline Mood',
  });

  // Companion kiosks along vestibule South wall & terrace pillars
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'comms', x: -8.1, y: 1.85, z: z1 + 0.10, rotY: 0, w: 1.45, h: 0.92, accent: '#c4a070',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'edge-chat-relay', x: -5.8, y: 1.85, z: z1 + 0.10, rotY: 0, w: 1.45, h: 0.92, accent: '#8aaab8',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'universe', x: -9.88, y: 1.85, z: 3.6, rotY: Math.PI / 2, w: 1.55, h: 0.96, accent: '#d4c5a9',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'eotr', x: -9.88, y: 1.85, z: -3.6, rotY: Math.PI / 2, w: 1.55, h: 0.96, accent: '#9a88b8',
  }));

  // Atmosphere Mood Switch pedestal (Pattern C Close-Focus Push!)
  buildPedestal(group, shared, interactables, obstacles, {
    x: 2.8, z: 0, rotY: -Math.PI / 2, title: 'SKYLINE MOOD', subtitle: 'MORNING · DUSK · RAIN',
    accent: '#c4a070', action: { type: 'cycle-mood' }, label: 'Shift City Atmosphere (Close-Focus)',
  });

  // Bistro table & chairs + benches + planters
  const tbl = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.62, 0.05, 20), shared.walnut);
  tbl.position.set(6.4, 0.76, 2.3);
  group.add(tbl);
  const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.28, 0.74, 12), shared.steelDark);
  leg.position.set(6.4, 0.37, 2.3);
  group.add(leg);
  _addObs(obstacles, 6.4, 2.3, 1.3, 1.3);
  buildBench(group, shared, obstacles, 0.2, 5.2, 2.4, 0.56, 0);
  buildBench(group, shared, obstacles, 0.2, -5.2, 2.4, 0.56, 0);
  _buildPlanter(group, shared, obstacles, 8.6, 5.1, 0.95);
  _buildPlanter(group, shared, obstacles, 8.6, -5.1, 0.95);
  _buildPlanter(group, shared, obstacles, -3.2, 5.2, 0.9);
  _buildPlanter(group, shared, obstacles, -3.2, -5.2, 0.9);

  // 360° Living City Skyline & Sky Dome
  const activeMood = mood || manifest.defaultMood || 'warm-dusk';
  const sky = buildSkyDome(group, activeMood, 1400);
  const skyline = buildCitySkyline(group, { innerR: 28, outerR: 220, count: 68, baseY: -92, minH: 58, maxH: 165, seed: 303 });

  // Subtle falling rain streaks (only visible in rainy-night mood)
  const rainCount = 450;
  const rainPos = new Float32Array(rainCount * 6);
  for (let i = 0; i < rainCount; i++) {
    const rx = -3 + Math.random() * 16;
    const ry = Math.random() * 10;
    const rz = -8 + Math.random() * 16;
    rainPos[i * 6 + 0] = rx; rainPos[i * 6 + 1] = ry; rainPos[i * 6 + 2] = rz;
    rainPos[i * 6 + 3] = rx - 0.05; rainPos[i * 6 + 4] = ry - 0.55; rainPos[i * 6 + 5] = rz;
  }
  const rainGeo = new THREE.BufferGeometry();
  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
  const rainLines = new THREE.LineSegments(
    rainGeo,
    new THREE.LineBasicMaterial({ color: 0x9ab0c4, transparent: true, opacity: 0.28 })
  );
  rainLines.visible = activeMood === 'rainy-night';
  group.add(rainLines);

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const moodPresets = {
    morning:       { bg: 0x8ea9c0, fogColor: 0xc8bca8, fogNear: 45, fogFar: 340, hemiSky: 0xfff8ec, hemiGround: 0x4f4a42, hemiInt: 1.25, emissive: 0.12 },
    'golden-hour': { bg: 0x7b5d56, fogColor: 0xb88662, fogNear: 40, fogFar: 320, hemiSky: 0xffd7a4, hemiGround: 0x3b312a, hemiInt: 1.05, emissive: 0.35 },
    'warm-dusk':   { bg: 0x262936, fogColor: 0x3c3438, fogNear: 36, fogFar: 290, hemiSky: 0x9aa4bc, hemiGround: 0x2a241f, hemiInt: 0.78, emissive: 0.65 },
    'rainy-night': { bg: 0x10141c, fogColor: 0x181c24, fogNear: 28, fogFar: 240, hemiSky: 0x687b96, hemiGround: 0x181615, hemiInt: 0.62, emissive: 0.85 },
  };
  const mp = moodPresets[activeMood] || moodPresets['warm-dusk'];
  skyline.matA.emissiveIntensity = mp.emissive;
  skyline.matB.emissiveIntensity = mp.emissive * 0.78;

  const terraceLight = new THREE.PointLight(0xffdfb0, 12, 24, 1.3);
  terraceLight.position.set(1.5, 4.4, 0);
  group.add(terraceLight);

  return {
    group,
    bounds: { type: 'rect', x1: x1 + 0.2, z1: z1 + 0.2, x2: x2 - 0.2, z2: z2 - 0.2 },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: { ...mp, farClip: manifest.farClip, bloomStrength: 0.18 },
    setMood(next) {
      const p = moodPresets[next] || moodPresets['warm-dusk'];
      sky.setPreset(next);
      skyline.matA.emissiveIntensity = p.emissive;
      skyline.matB.emissiveIntensity = p.emissive * 0.78;
      rainLines.visible = next === 'rainy-night';
      bollardMat.color.set(next === 'morning' ? 0xb8a888 : 0xffd79e);
      return { ...p, farClip: manifest.farClip, bloomStrength: 0.18 };
    },
    update(dt, t) {
      if (sageAnchor) sageAnchor.update(t);
      if (rainLines.visible) {
        const attr = rainGeo.attributes.position;
        for (let i = 0; i < rainCount; i++) {
          let y = attr.getY(i * 2) - dt * 16;
          if (y < 0) y += 10;
          attr.setY(i * 2, y);
          attr.setY(i * 2 + 1, y - 0.55);
        }
        attr.needsUpdate = true;
      }
    },
  };
}

// ── CELL 04: THE MAKER'S GARAGE & WORKSHOP ─────────────────────────────────

function buildMakersGarage(ctx) {
  const { shared, tools, runningTools, aniso, manifest } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const W = 18, D = 14, H = 5.2;
  const hw = W / 2, hd = D / 2;

  // Sealed concrete floor with muted brass bay markings
  const floorTex = makeGarageFloorTexture(aniso);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.68, metalness: 0.12 })
  );
  floor.rotation.x = -Math.PI / 2;
  group.add(floor);

  // Warm muted brick walls + dark exposed-rafter ceiling
  const brickMat = new THREE.MeshStandardMaterial({ map: makeBrickTexture([6, 2], aniso), roughness: 0.9 });
  const brickSide = new THREE.MeshStandardMaterial({ map: makeBrickTexture([5, 2], aniso), roughness: 0.9 });
  _box(group, W, H, 0.18, 0, H / 2,  hd, brickMat);  // North
  _box(group, W, H, 0.18, 0, H / 2, -hd, brickMat);  // South
  _box(group, 0.18, H, D,  hw, H / 2, 0, brickSide); // East
  _box(group, 0.18, H, D, -hw, H / 2, 0, brickSide); // West
  _box(group, W, 0.16, D, 0, H, 0, shared.concreteDark);

  // Lower sealed concrete wainscot dado (protects brick, looks authentic)
  const inX = hw - 0.09, inZ = hd - 0.09;
  _box(group, W, 1.05, 0.04, 0, 0.525,  inZ - 0.02, shared.concreteDark);
  _box(group, W, 1.05, 0.04, 0, 0.525, -inZ + 0.02, shared.concreteDark);
  _box(group, 0.04, 1.05, D,  inX - 0.02, 0.525, 0, shared.concreteDark);
  _box(group, 0.04, 1.05, D, -inX + 0.02, 0.525, 0, shared.concreteDark);

  // Exposed dark steel roof trusses & hanging warm pendant shop lamps
  for (const tx of [-5.8, -1.8, 2.2, 6.2]) {
    _box(group, 0.18, 0.34, D, tx, H - 0.25, 0, shared.steelDark);
    for (const tz of [-3.2, 3.2]) {
      _box(group, 0.03, 0.95, 0.03, tx, H - 0.9, tz, shared.steelDark);
      const shade = new THREE.Mesh(new THREE.ConeGeometry(0.38, 0.26, 14, 1, true), shared.steelDark);
      shade.position.set(tx, H - 1.42, tz);
      group.add(shade);
      const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.10, 10, 8), shared.tungstenSoft);
      bulb.position.set(tx, H - 1.48, tz);
      group.add(bulb);
    }
  }

  // Return door [D4] on East wall -> Central Atrium
  buildPortalDoor(group, shared, interactables, {
    id: 'd4-return', label: 'Central Atrium', subtitle: 'L0 Main Concourse [1]',
    accent: '#d4c5a9', target: 'central-atrium', transition: 'door', isGarage: true,
    x: inX, z: 0, rotY: -Math.PI / 2, spawnPos: [-7.2, 1.65, 5.4], spawnYaw: -Math.PI / 2,
  });

  // Giant ribbed sectional garage bay door on South wall (warm dusk upper panes)
  const gDoor = new THREE.Mesh(
    new THREE.PlaneGeometry(6.2, 3.9),
    new THREE.MeshBasicMaterial({ map: makeGarageDoorTexture(), color: 0xe6e0d6, toneMapped: false })
  );
  gDoor.position.set(0, 1.95, -inZ + 0.06);
  group.add(gDoor);
  _box(group, 6.45, 0.16, 0.14, 0, 3.96, -inZ + 0.06, shared.steelDark);

  // Helper: butcher-block workbench + rolling red tool chest
  const bbMat = new THREE.MeshStandardMaterial({ map: makeButcherBlockTexture([3, 1]), roughness: 0.48 });
  const buildWorkbench = (cx, cz, bw, bd, rotY = 0) => {
    const g = new THREE.Group();
    g.position.set(cx, 0, cz);
    g.rotation.y = rotY;
    _box(g, bw, 0.08, bd, 0, 0.90, 0, bbMat);
    for (const lx of [-bw / 2 + 0.12, 0, bw / 2 - 0.12]) {
      _box(g, 0.08, 0.86, bd - 0.1, lx, 0.43, 0, shared.steelDark);
    }
    _box(g, bw - 0.24, 0.04, bd - 0.18, 0, 0.24, 0, shared.steel);
    group.add(g);
    _addObs(obstacles, cx, cz, bw, bd, rotY, 0.08);
  };
  const buildToolChest = (cx, cz, rotY = 0) => {
    const g = new THREE.Group();
    g.position.set(cx, 0, cz);
    g.rotation.y = rotY;
    _box(g, 1.1, 0.98, 0.56, 0, 0.53, 0, shared.redAccent);
    for (let i = 0; i < 4; i++) {
      _box(g, 0.96, 0.025, 0.04, 0, 0.24 + i * 0.2, 0.29, shared.steel);
    }
    group.add(g);
    _addObs(obstacles, cx, cz, 1.12, 0.58, rotY, 0.06);
  };

  // BAY A (North-West): Fabrication & Build Bench
  const pegMat = new THREE.MeshStandardMaterial({ map: makePegboardTexture(), roughness: 0.72 });
  buildWorkbench(-4.5, inZ - 0.56, 6.2, 0.92, 0);
  buildToolChest(-0.8, inZ - 0.42, 0);
  const pegA = new THREE.Mesh(new THREE.PlaneGeometry(5.6, 1.35), pegMat);
  pegA.position.set(-4.5, 3.05, inZ - 0.04);
  pegA.rotation.y = Math.PI;
  group.add(pegA);
  const bayATitle = new THREE.Mesh(
    new THREE.PlaneGeometry(3.2, 0.45),
    new THREE.MeshBasicMaterial({ map: makePlaqueTexture('BAY A · FABRICATION', 'BUILD · COMPILE · SERVE', '#88a888'), color: THEME.screenTint, toneMapped: false })
  );
  bayATitle.position.set(-4.5, 4.1, inZ - 0.04);
  bayATitle.rotation.y = Math.PI;
  group.add(bayATitle);
  ['converter-gui', 'artemis-server', 'agent', 'local_ollama_arena_agent'].forEach((tid, i) => {
    toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
      toolId: tid, x: -6.6 + i * 1.42, y: 1.78, z: inZ - 0.02, rotY: Math.PI, w: 1.24, h: 0.78, accent: '#88a888',
    }));
  });

  // BAY B (North-East): Teardown & Reverse-Engineering Bay + portrait ADB Mirror stand
  buildWorkbench(4.2, inZ - 0.56, 6.4, 0.92, 0);
  buildToolChest(8.0, inZ - 0.42, 0);
  const bayBTitle = new THREE.Mesh(
    new THREE.PlaneGeometry(3.6, 0.45),
    new THREE.MeshBasicMaterial({ map: makePlaqueTexture('BAY B · TEARDOWN & RE', 'GHIDRA · FRIDA · APKS · ADB', '#c4a070'), color: THEME.screenTint, toneMapped: false })
  );
  bayBTitle.position.set(4.2, 4.1, inZ - 0.04);
  bayBTitle.rotation.y = Math.PI;
  group.add(bayBTitle);
  ['ghidra', 'ghidra-scripts', 'frida', 'frida-hooks'].forEach((tid, i) => {
    toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
      toolId: tid, x: 1.9 + i * 1.45, y: 1.78, z: inZ - 0.02, rotY: Math.PI, w: 1.26, h: 0.78, accent: '#c4a070',
    }));
  });
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'ref-apks', x: 3.6, y: 2.88, z: inZ - 0.02, rotY: Math.PI, w: 1.45, h: 0.88, accent: '#a89a88',
  }));
  // Portrait-oriented phone-stand monitor for ADB Mirror!
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'mirror', x: 5.5, y: 2.88, z: inZ - 0.02, rotY: Math.PI, w: 0.68, h: 1.12, portrait: true, accent: '#8aaab8',
  }));

  // BAY C (West): Networking & Wiring Corner
  const rackMat = new THREE.MeshStandardMaterial({ map: makeServerRackTexture(), roughness: 0.5, metalness: 0.4 });
  _box(group, 0.86, 2.35, 0.92, -inX + 0.48, 1.175, -5.2, rackMat);
  _addObs(obstacles, -inX + 0.48, -5.2, 0.9, 0.96);
  buildWorkbench(-inX + 0.56, -0.4, 7.0, 0.92, Math.PI / 2);
  const bayCTitle = new THREE.Mesh(
    new THREE.PlaneGeometry(3.4, 0.45),
    new THREE.MeshBasicMaterial({ map: makePlaqueTexture('BAY C · WIRING & NET', 'PACKETS · WIREGUARD · BRIDGE', '#8aaab8'), color: THEME.screenTint, toneMapped: false })
  );
  bayCTitle.position.set(-inX + 0.04, 3.6, -0.4);
  bayCTitle.rotation.y = Math.PI / 2;
  group.add(bayCTitle);
  ['wireshark', 'gateway', 'mobile-networking', 'phone', 'llm-bridge'].forEach((tid, i) => {
    toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
      toolId: tid, x: -inX + 0.02, y: 1.78, z: -3.2 + i * 1.42, rotY: Math.PI / 2, w: 1.24, h: 0.78, accent: '#8aaab8',
    }));
  });

  // Center mobile project island table
  buildWorkbench(-0.4, 0.4, 2.8, 1.25, 0);

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const shopLightA = new THREE.PointLight(0xffe2b4, 15, 22, 1.3);
  shopLightA.position.set(-3.2, 3.6, 2.2);
  group.add(shopLightA);
  const shopLightB = new THREE.PointLight(0xffe8c6, 14, 22, 1.3);
  shopLightB.position.set(3.8, 3.6, 1.8);
  group.add(shopLightB);

  return {
    group,
    bounds: { type: 'rect', x1: -inX, z1: -inZ, x2: inX, z2: inZ },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: {
      bg: 0x1d1b18, fogColor: 0x22201c, fogNear: 18, fogFar: 48, farClip: manifest.farClip,
      hemiSky: 0xffe9c8, hemiGround: 0x2f2b26, hemiInt: 0.78, bloomStrength: 0.14,
    },
    update(_dt, t) {
      if (sageAnchor) sageAnchor.update(t);
    },
  };
}

// ── CELL 05: ACOUSTIC & VOICE SANCTUARY ────────────────────────────────────

function buildAcousticSanctuary(ctx) {
  const { shared, tools, runningTools, aniso, manifest } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const W = 12, D = 10, H = 4.0;
  const hw = W / 2, hd = D / 2;

  // Plush charcoal acoustic floor
  const floorTex = makeTiledFloorTexture('#292724', 128, [4, 4], aniso);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.92, metalness: 0.02 })
  );
  floor.rotation.x = -Math.PI / 2;
  group.add(floor);

  // Slatted walnut acoustic walls + warm cream felt ceiling clouds
  _box(group, W, H, 0.16, 0, H / 2,  hd, shared.walnutSlats);
  _box(group, W, H, 0.16, 0, H / 2, -hd, shared.plasterWarm);
  _box(group, 0.16, H, D,  hw, H / 2, 0, shared.walnutSlats);
  _box(group, 0.16, H, D, -hw, H / 2, 0, shared.walnutSlats);
  _box(group, W, 0.12, D, 0, H, 0, shared.concreteDark);
  _box(group, 6.8, 0.10, 4.8, 0, H - 0.18, 0.4, shared.plaster); // suspended acoustic cloud

  // Cream felt angled corner bass traps
  for (const [cx, cz, ry] of [[-5.6, 4.6, 0.78], [5.6, 4.6, -0.78], [-5.6, -4.6, -0.78], [5.6, -4.6, 0.78]]) {
    _box(group, 0.85, H - 0.1, 0.35, cx, H / 2, cz, shared.plaster, { rotY: ry });
  }

  const inX = hw - 0.08, inZ = hd - 0.08;

  // Return door [D3] at South + subtle glowing brass ON AIR lamp
  buildPortalDoor(group, shared, interactables, {
    id: 'd3-return', label: 'Central Atrium', subtitle: 'L0 Main Concourse [1]',
    accent: '#d4c5a9', target: 'central-atrium', transition: 'door',
    x: 0, z: -inZ, rotY: 0, spawnPos: [-4.6, 1.65, -7.2], spawnYaw: Math.PI,
  });
  const onAirMat = new THREE.MeshBasicMaterial({
    map: makePlaqueTexture('ON AIR', 'ACOUSTIC ISOLATION', '#e29072'), color: THEME.screenTint, toneMapped: false,
  });
  const onAir = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.28), onAirMat);
  onAir.position.set(0, 3.56, -inZ + 0.08);
  group.add(onAir);

  // Full-wall Audio Dream Lab live reactive spectrum screen (North wall)
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'audio-wall', kind: 'audio-wall', x: 0, y: 2.05, z: inZ - 0.02, rotY: Math.PI,
    w: 4.6, h: 2.1, cw: 1024, ch: 468, updateInterval: 0.05, walnutFrame: true,
    action: { type: 'open-audio' }, label: 'Audio Dream Lab · Open Studio',
  });
  // Audio-reactive warm vertical accent strips
  const stripMat = new THREE.MeshBasicMaterial({ color: 0xffd59e, toneMapped: false });
  const stripL = _box(group, 0.06, 2.2, 0.06, -2.65, 2.05, inZ - 0.06, stripMat);
  const stripR = _box(group, 0.06, 2.2, 0.06,  2.65, 2.05, inZ - 0.06, stripMat);

  // Studio mixing console desk + twin nearfield monitors + condenser mic
  _box(group, 3.2, 0.78, 1.05, 0, 0.39, 1.35, shared.walnut);
  _box(group, 2.8, 0.08, 0.72, 0, 0.84, 1.30, shared.bezel, { rotX: -0.22 });
  _addObs(obstacles, 0, 1.35, 3.25, 1.12);
  for (const sx of [-1.25, 1.25]) {
    _box(group, 0.32, 0.44, 0.34, sx, 1.05, 1.65, shared.bezel, { rotY: sx < 0 ? 0.35 : -0.35 });
  }
  const micStand = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 1.48, 8), shared.steel);
  micStand.position.set(-2.2, 0.74, 2.5);
  group.add(micStand);
  const micHead = new THREE.Mesh(new THREE.CapsuleGeometry(0.045, 0.09, 6, 10), shared.brass);
  micHead.position.set(-2.2, 1.54, 2.5);
  group.add(micHead);

  // Flanking tool stations
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'ears', x: -inX, y: 1.85, z: -1.3, rotY: Math.PI / 2, w: 1.55, h: 0.96, accent: '#b89878',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'csm', x: -inX, y: 1.85, z: 1.3, rotY: Math.PI / 2, w: 1.55, h: 0.96, accent: '#d4c5a9',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'speech-to-speech', x: inX, y: 1.85, z: -1.3, rotY: -Math.PI / 2, w: 1.55, h: 0.96, accent: '#8aaab8',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'kalidoface', x: inX, y: 1.85, z: 1.3, rotY: -Math.PI / 2, w: 1.55, h: 0.96, accent: '#9a88b8',
  }));

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const studioLight = new THREE.PointLight(0xffdcb0, 11, 16, 1.4);
  studioLight.position.set(0, 3.2, 0.5);
  group.add(studioLight);

  return {
    group,
    bounds: { type: 'rect', x1: -inX, z1: -inZ, x2: inX, z2: inZ },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: {
      bg: 0x1b1714, fogColor: 0x1f1a16, fogNear: 12, fogFar: 32, farClip: manifest.farClip,
      hemiSky: 0xffe4c4, hemiGround: 0x26201a, hemiInt: 0.68, bloomStrength: 0.2,
    },
    update(_dt, t) {
      if (sageAnchor) sageAnchor.update(t);
      const pulse = 0.85 + 0.15 * Math.sin(t * 2.8);
      stripL.scale.y = pulse;
      stripR.scale.y = pulse;
    },
  };
}

// ── CELL 06: OPS & AUTOMATION VAULT (B1) ───────────────────────────────────

function buildOpsVault(ctx) {
  const { shared, tools, runningTools, aniso, manifest } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const W = 14, D = 12, H = 3.8;
  const hw = W / 2, hd = D / 2;

  const floorTex = makeTiledFloorTexture('#2b2926', 64, [5, 4], aniso);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.72, metalness: 0.16 })
  );
  floor.rotation.x = -Math.PI / 2;
  group.add(floor);

  // Calm cream-concrete subterranean bunker walls
  _box(group, W, H, 0.18, 0, H / 2,  hd, shared.plasterWarm);
  _box(group, W, H, 0.18, 0, H / 2, -hd, shared.plasterWarm);
  _box(group, 0.18, H, D,  hw, H / 2, 0, shared.plasterWarm);
  _box(group, 0.18, H, D, -hw, H / 2, 0, shared.plasterWarm);
  _box(group, W, 0.14, D, 0, H, 0, shared.concreteDark);
  _box(group, 5.2, 0.04, 2.2, 0, H - 0.09, 0.2, shared.tungsten);

  const inX = hw - 0.09, inZ = hd - 0.09;

  // Elevator portal [EL] at South
  buildPortalDoor(group, shared, interactables, {
    id: 'el-vault', label: 'Elevator Core', subtitle: 'L0 Atrium · L+2 · L+3',
    accent: '#9a88b8', isElevator: true, target: 'elevator',
    x: 0, z: -inZ, rotY: 0,
  });

  // 4 dark server monolith racks flanking West & East
  const rackMat = new THREE.MeshStandardMaterial({ map: makeServerRackTexture(), roughness: 0.45, metalness: 0.45 });
  const ledStripMat = new THREE.MeshBasicMaterial({ color: 0x6a9a6a, toneMapped: false });
  for (const [rx, rz] of [[-5.7, -1.6], [-5.7, 1.8], [5.7, -1.6], [5.7, 1.8]]) {
    _box(group, 1.05, 2.75, 1.15, rx, 1.375, rz, rackMat);
    _box(group, 0.03, 2.55, 0.03, rx + (rx < 0 ? 0.54 : -0.54), 1.375, rz, ledStripMat);
    _addObs(obstacles, rx, rz, 1.12, 1.22);
  }

  // Solid walnut tactical console table at center + guarded Emergency Stop button
  _box(group, 4.4, 0.82, 1.2, 0, 0.41, 0.2, shared.walnut);
  _box(group, 4.46, 0.04, 1.26, 0, 0.84, 0.2, shared.brassDark);
  _addObs(obstacles, 0, 0.2, 4.48, 1.28);

  const eStop = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 0.08, 14), shared.redAccent);
  eStop.position.set(1.55, 0.90, 0.2);
  eStop.userData = { type: 'emergency-stop', label: 'Emergency Stop (Pause Training & Standby)', interactDist: 3.2 };
  group.add(eStop);
  interactables.push(eStop);

  // North wall: Live curved log wall + Playbooks & Guardian monitors
  buildFeatureScreen(group, shared, interactables, dynamicScreens, {
    id: 'vault-logs', kind: 'vault-logs', x: 0, y: 1.98, z: inZ - 0.02, rotY: Math.PI,
    w: 4.2, h: 2.05, cw: 960, ch: 468, updateInterval: 0.8, walnutFrame: true,
    action: { type: 'open-worlds' }, label: 'Live Ops & Streaming Audit Wall',
  });
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'playbooks', x: -3.7, y: 1.92, z: inZ - 0.02, rotY: Math.PI, w: 1.65, h: 1.0, accent: '#9a88b8',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'guardian', x: 3.7, y: 1.92, z: inZ - 0.02, rotY: Math.PI, w: 1.65, h: 1.0, accent: '#6a9a6a',
  }));
  toolScreens.push(buildToolMonitor(group, shared, interactables, tools, runningTools, {
    toolId: 'artemis-mcp', x: -3.8, y: 1.85, z: -inZ + 0.02, rotY: 0, w: 1.65, h: 1.0, accent: '#d4c5a9',
  }));

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const vaultLight = new THREE.PointLight(0xfff0d8, 11, 18, 1.35);
  vaultLight.position.set(0, 3.2, 0.2);
  group.add(vaultLight);

  return {
    group,
    bounds: { type: 'rect', x1: -inX, z1: -inZ, x2: inX, z2: inZ },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: {
      bg: 0x1a191b, fogColor: 0x201e22, fogNear: 14, fogFar: 38, farClip: manifest.farClip,
      hemiSky: 0xebe3d8, hemiGround: 0x242226, hemiInt: 0.72, bloomStrength: 0.14,
    },
    update(_dt, t, state) {
      if (sageAnchor) sageAnchor.update(t);
      ledStripMat.color.set(state.backendOk ? 0x6a9a6a : 0xc4a070);
    },
  };
}

// ── CELL 07: OBSERVATORY DECK (FILE GALAXY · L+2 ROOFTOP / L+3 ORBITAL) ───

function buildObservatoryDeck(ctx) {
  const { shared, interactables: _u, aniso, manifest, mood } = ctx;
  const group = new THREE.Group();
  const obstacles = [];
  const interactables = [];
  const dynamicScreens = [];
  const toolScreens = [];

  const R = 10.0;

  // Circular charcoal slate floor
  const floorTex = makeTiledFloorTexture('#282a2e', 64, [7, 7], aniso);
  const floor = new THREE.Mesh(
    new THREE.CylinderGeometry(R, R * 0.94, 0.45, 40),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.65, metalness: 0.22 })
  );
  floor.position.y = -0.225;
  group.add(floor);

  // Brass concentric orbit inlays
  for (const rr of [2.6, 5.4, 8.8, 9.8]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(rr, rr === 9.8 ? 0.08 : 0.025, 8, 56), shared.brass);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 0.015;
    group.add(ring);
  }

  // Geodesic dark-steel & brass panoramic glass dome
  const domeGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xcbd8e6, roughness: 0.06, metalness: 0.08,
    transparent: true, opacity: 0.10, depthWrite: false, side: THREE.BackSide,
  });
  const domeGlass = new THREE.Mesh(new THREE.SphereGeometry(R, 36, 18, 0, Math.PI * 2, 0, Math.PI * 0.5), domeGlassMat);
  group.add(domeGlass);

  const domeWire = new THREE.Mesh(
    new THREE.IcosahedronGeometry(R - 0.05, 2),
    new THREE.MeshBasicMaterial({ color: 0x7c705c, wireframe: true, transparent: true, opacity: 0.32 })
  );
  // Clip visually by scaling only upper hemisphere ring via thin meridian ribs instead of full sphere
  const ribGroup = new THREE.Group();
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    const arch = new THREE.Mesh(new THREE.TorusGeometry(R - 0.04, 0.055, 6, 36, Math.PI), shared.steelDark);
    arch.rotation.y = a;
    ribGroup.add(arch);
  }
  for (const hFrac of [0.28, 0.58, 0.84]) {
    const ry = R * hFrac;
    const rr = Math.sqrt(Math.max(0.2, R * R - ry * ry));
    const lat = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.04, 6, 48), shared.brassDark);
    lat.rotation.x = Math.PI / 2;
    lat.position.y = ry;
    ribGroup.add(lat);
  }
  group.add(ribGroup);
  // Dispose unused temp domeWire geometry/material cleanly
  domeWire.geometry.dispose();
  domeWire.material.dispose();

  // Low-profile South walnut-and-brass elevator bulkhead (leaves 270°+ sky open!)
  _box(group, 3.8, 3.35, 0.65, 0, 1.675, -8.8, shared.walnut);
  _box(group, 3.9, 0.08, 0.72, 0, 3.38, -8.8, shared.brass);
  _addObs(obstacles, 0, -8.8, 3.9, 0.8);
  buildPortalDoor(group, shared, interactables, {
    id: 'el-deck', label: 'Elevator Core', subtitle: 'L0 Atrium · B1 Vault',
    accent: '#8aaab8', isElevator: true, target: 'elevator',
    x: 0, z: -8.46, rotY: 0,
  });

  // Central illuminated File Galaxy well + mini spinning preview constellation
  const wellBase = new THREE.Mesh(new THREE.CylinderGeometry(2.35, 2.55, 0.32, 36), shared.steelDark);
  wellBase.position.y = 0.16;
  wellBase.userData = { type: 'enter-galaxy', label: 'Launch File Galaxy v3 (F)', interactDist: 5.0 };
  group.add(wellBase);
  interactables.push(wellBase);
  _addObs(obstacles, 0, 0, 3.4, 3.4, 0, 0.2);

  const starN = 900;
  const sPos = new Float32Array(starN * 3);
  const sCol = new Float32Array(starN * 3);
  const palette = [new THREE.Color('#8aaab8'), new THREE.Color('#d4c5a9'), new THREE.Color('#6a9a6a'), new THREE.Color('#9a88b8')];
  for (let i = 0; i < starN; i++) {
    const arm = i % 4;
    const rad = Math.pow(Math.random(), 0.72) * 2.15;
    const ang = arm * (Math.PI / 2) + rad * 2.4 + (Math.random() - 0.5) * 0.55;
    sPos[i * 3 + 0] = Math.cos(ang) * rad;
    sPos[i * 3 + 1] = 1.65 + (Math.random() - 0.5) * 0.45 * (1 - rad / 2.6);
    sPos[i * 3 + 2] = Math.sin(ang) * rad;
    const c = palette[arm];
    sCol[i * 3 + 0] = c.r; sCol[i * 3 + 1] = c.g; sCol[i * 3 + 2] = c.b;
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
  sGeo.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
  const miniGalaxy = new THREE.Points(
    sGeo,
    new THREE.PointsMaterial({ size: 0.055, vertexColors: true, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  group.add(miniGalaxy);

  // Invisible center hitbox for pressing E on the floating galaxy
  const galHit = new THREE.Mesh(
    new THREE.SphereGeometry(1.5, 10, 8),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  galHit.position.y = 1.65;
  galHit.userData = { type: 'enter-galaxy', label: 'Launch File Galaxy v3 (F)', interactDist: 5.8 };
  group.add(galHit);
  interactables.push(galHit);

  // Altitude Switch pedestal (L+2 Rooftop <-> L+3 Orbital) + archive pedestals
  const activeMood = mood || manifest.defaultMood || 'orbital';
  buildPedestal(group, shared, interactables, obstacles, {
    x: -3.4, z: -4.6, rotY: 0.5, title: 'ALTITUDE', subtitle: 'L+2 ROOFTOP ↔ L+3 ORBIT',
    accent: '#8aaab8', action: { type: 'cycle-mood' }, label: 'Toggle Rooftop / Orbital Altitude',
  });
  buildPedestal(group, shared, interactables, obstacles, {
    x: -6.2, z: 2.2, rotY: 1.25, title: 'DATASETS & RUNS', subtitle: 'ANALYZER & RECORDER',
    accent: '#d4c5a9', action: { type: 'open-observatory', tab: 'datasets' }, label: 'Open Datasets & Runs',
  });
  buildPedestal(group, shared, interactables, obstacles, {
    x: 6.2, z: 2.2, rotY: -1.25, title: 'SHARED / EXOFS', subtitle: 'LOCAL ARCHIVES',
    accent: '#6a9a6a', action: { type: 'terminal', toolId: 'shared-files' }, label: 'Shared Files & ExoFS',
  });

  // Low walnut perimeter benches
  for (const ang of [Math.PI * 0.25, -Math.PI * 0.25, Math.PI * 0.72, -Math.PI * 0.72]) {
    buildBench(group, shared, obstacles, Math.sin(ang) * 7.8, Math.cos(ang) * 7.8, 2.2, 0.56, ang + Math.PI);
  }

  // Outside vistas: Rooftop skyline vs Orbital Earth limb
  const sky = buildSkyDome(group, activeMood === 'rooftop' ? 'warm-dusk' : 'orbital', 1800);
  const rooftop = buildCitySkyline(group, { innerR: 26, outerR: 240, count: 64, baseY: -96, minH: 48, maxH: 135, seed: 707 });
  rooftop.group.visible = activeMood === 'rooftop';

  const earthGroup = new THREE.Group();
  const earth = new THREE.Mesh(
    new THREE.SphereGeometry(280, 48, 32),
    new THREE.MeshStandardMaterial({ color: 0x1e4068, emissive: 0x0c1e36, emissiveIntensity: 0.6, roughness: 0.85 })
  );
  earth.position.set(0, -305, 110);
  earthGroup.add(earth);
  const atmo = new THREE.Mesh(
    new THREE.SphereGeometry(284, 48, 32),
    new THREE.MeshBasicMaterial({ color: 0x7cb0d8, transparent: true, opacity: 0.16, side: THREE.BackSide, blending: THREE.AdditiveBlending })
  );
  atmo.position.copy(earth.position);
  earthGroup.add(atmo);
  earthGroup.visible = activeMood !== 'rooftop';
  group.add(earthGroup);

  const sageAnchor = buildSageAnchor(group, shared, interactables, manifest.sageAnchor);

  const deckLight = new THREE.PointLight(0xdce8f4, 8.5, 22, 1.35);
  deckLight.position.set(0, 5.2, 0);
  group.add(deckLight);

  const envFor = (m) => m === 'rooftop'
    ? { bg: 0x1a1e2a, fogColor: 0x2c282e, fogNear: 40, fogFar: 320, farClip: manifest.farClip, hemiSky: 0xaab4c8, hemiGround: 0x22201d, hemiInt: 0.72, bloomStrength: 0.18 }
    : { bg: 0x050811, fogColor: 0x080c16, fogNear: 120, fogFar: 1800, farClip: manifest.farClip, hemiSky: 0x8eaac4, hemiGround: 0x141820, hemiInt: 0.62, bloomStrength: 0.22 };

  return {
    group,
    bounds: { type: 'circle', cx: 0, cz: 0, r: 9.0 },
    obstacles,
    floorZones: [],
    interactables,
    dynamicScreens,
    toolScreens,
    sageAnchor,
    env: envFor(activeMood),
    setMood(next) {
      sky.setPreset(next === 'rooftop' ? 'warm-dusk' : 'orbital');
      rooftop.group.visible = next === 'rooftop';
      earthGroup.visible = next !== 'rooftop';
      return envFor(next);
    },
    update(dt, t) {
      if (sageAnchor) sageAnchor.update(t);
      miniGalaxy.rotation.y += dt * 0.22;
      if (earthGroup.visible) earth.rotation.y += dt * 0.008;
    },
  };
}

// ── Dispatcher ─────────────────────────────────────────────────────────────

const BUILDERS = {
  'central-atrium': buildCentralAtrium,
  'neural-observatory': buildNeuralObservatory,
  'common-ground': buildCommonGround,
  'makers-garage': buildMakersGarage,
  'acoustic-sanctuary': buildAcousticSanctuary,
  'ops-vault': buildOpsVault,
  'observatory-deck': buildObservatoryDeck,
};

export function buildProceduralCell(cellId, ctx) {
  const fn = BUILDERS[cellId] || buildCentralAtrium;
  const result = fn({ ...ctx, manifest: ctx.manifest || CELL_CATALOG[cellId] });
  result.group.name = `Cell_${cellId}`;
  return result;
}

import * as THREE from 'three';
import { installClientDiagnostics } from '/static/js/diagnostics.js';
import { createOllamaUI, getSelectedOllamaModel } from '/static/js/ollama_ui.js';

installClientDiagnostics();
const ollamaUI = createOllamaUI();
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { createFileGalaxy } from '/static/js/file_galaxy.js';
import { escapeHtml } from '/static/js/file_galaxy_core.js';
import { createSageBrowserMonitor } from '/static/js/sage_browser_monitor.js';
import {
  DEFAULT_CELL_ID, CELL_ORDER, CELL_CATALOG, ELEVATOR_FLOORS, EXTRA_TOOLS,
  validateCellId, formatBytesCompact,
} from '/static/js/world_manifests.js';
import { createWorldManager } from '/static/js/world_manager.js';
import { createGamepadControls } from '/static/js/gamepad_controls.js';
import { GAMEPAD_DEFAULTS, createVerticalState, stepVerticalMotion } from '/static/js/gamepad_core.js';

// Guard against optional/undefined objects being added to the scene graph.
const _origObject3DAdd = THREE.Object3D.prototype.add;
THREE.Object3D.prototype.add = function (...objects) {
  const valid = objects.filter((obj) => obj && obj.isObject3D);
  if (valid.length === 0) return this;
  return _origObject3DAdd.apply(this, valid);
};

// ═══════════════════════════════════════════════════
// ── CONFIGURATION
// ═══════════════════════════════════════════════════
const CFG = {
  CEILING_H: 3.4,
  EYE_H: 1.65,
  WALL_THICK: 0.15,
  DOOR_W: 2.8,
  DOOR_H: 2.6,
  MOVE_SPEED: 4.5,
  SPRINT_MULT: 1.8,
  PLAYER_RADIUS: 0.35,
  INTERACT_DIST: 2.8,
  MOUSE_SENS: 0.002,
};

const API = location.origin;
const runningTools = {};
let backendOk = false;

// ═══════════════════════════════════════════════════
// ── GLOBALS
// ═══════════════════════════════════════════════════
let scene, camera, renderer, composer, controls;
let bloomPassRef = null;
let worldRoot = null;
let brainRig = null;
let worldManager = null;
let clock, raycaster, interactRay;
let collisionBoxes = [];
let interactiveObjects = [];
let roomZones = [];
let currentRoom = 'Central Atrium';
let toolPanelOpen = false;
let datasetPanelOpen = false;
let outputModalOpen = false;
let analysisSummaryOpen = false;
let directoryOpen = false;
let worldsModalOpen = false;
let drawerOpen = false;
let trainingActive = false;
let backendHasLauncher = false;
let sageBrowser = null;
let gamepadCtrl = null;
let gamepadActive = false;
let inputHintMode = 'keyboard'; // 'keyboard' | 'gamepad'
let _gpAimZoom = 0;
let _gpBlockedMsg = '';
let _gpDiagLastMs = 0;
const _gpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const verticalState = createVerticalState();
const GP_MAX_PITCH = Math.PI * 0.455; // ~82 deg up/down

function _isFpsInputActive() {
  return Boolean(controls && (controls.isLocked || gamepadActive));
}

function isAnyModalOpen() {
  const gm = document.getElementById('game-menu');
  return toolPanelOpen || datasetPanelOpen || outputModalOpen || analysisSummaryOpen
    || directoryOpen || worldsModalOpen || drawerOpen || ollamaUI.isMenuOpen()
    || Boolean(sageBrowser && sageBrowser.isOpen())
    || Boolean(worldManager && (worldManager.isElevatorOpen() || worldManager.isTransitioning()))
    || Boolean(gm && gm.classList.contains('open'));
}

// Movement state
const moveState = { forward: false, backward: false, left: false, right: false, sprint: false };
const velocity = new THREE.Vector3();
const direction = new THREE.Vector3();
const playerPos = new THREE.Vector3(0, CFG.EYE_H, 0);

// ═══════════════════════════════════════════════════
// ── TOOL DATA
// ═══════════════════════════════════════════════════
const TOOLS = {
  artemis: { name: 'ARTEMIS (Sage)', desc: 'Unified AI kernel — memory, mind, senses, voice, bridge, guardian, feelings, appraisal. The central nervous system.', tags: ['Python','FastAPI','SQLite','WebSocket'], hasLaunch: true },
  ears: { name: 'ARTEMIS Ears', desc: 'Adaptive audio perception. Speech-to-text via faster-whisper, audio analysis via librosa. The hearing sense.', tags: ['Python','faster-whisper','librosa'], hasLaunch: true },
  csm: { name: 'CSM-1B Voice', desc: 'Conversational speech synthesis. Wav-to-wav generation on RTX 5070 Ti via WSL CUDA.', tags: ['Python','PyTorch','WSL/CUDA'], hasLaunch: true },
  'neural-sim': { name: 'Neural Simulation', desc: 'Real-time LLM training dashboard. Anatomical, density-scalable brain point clouds (human + AI), 48 diagnostic metrics, LoRA fine-tuning with MAML meta-learning, SAM optimizer, self-modification engine with Bayesian optimization & rollback, EWC continual learning, gradient surgery, EMA teacher distillation, live WebSocket brain reactivity.', tags: ['Python','Three.js','WSL/CUDA','LoRA','MAML','SAM','EWC','BayesOpt'], hasLaunch: true, url: new URL('/observatory', window.location.href).href },
  'artemis-server': { name: 'Artemis Server', desc: 'Portable HTTP file server with Cloudflare tunnel integration and Tkinter GUI.', tags: ['Go','Python/Tkinter'], hasLaunch: true },
  comms: { name: 'Comms Platform', desc: 'AI-coordinated node-to-node encrypted communication platform.', tags: ['Python','FastAPI','WebSocket'], hasLaunch: true },
  'converter-gui': { name: 'Bat→Exe Converter', desc: 'Reverse-engineered reimplementation. Converts .bat scripts to standalone .exe with custom C stubs.', tags: ['Python','C'], hasLaunch: true },
  gateway: { name: 'Gateway Router', desc: 'Dual-node virtual private router. WireGuard config generation and keepalive management.', tags: ['Python','WireGuard'], hasLaunch: true },
  mirror: { name: 'Mirror', desc: 'ADB screen mirror service. Captures Android device screen and serves it via FastAPI.', tags: ['Python','FastAPI','ADB'], hasLaunch: true },
  ghidra: { name: 'Ghidra 12.0.4', desc: 'Full static analysis suite for binaries — DEX, SO, APK, ELF, PE. Pre-built distribution.', tags: ['Java','Ghidra'], hasLaunch: true },
  frida: { name: 'Frida 17.8.2', desc: 'Runtime function hooking for Android. ARM + ARM64 server binaries ready.', tags: ['JavaScript','Android'], hasLaunch: false },
  wireshark: { name: 'Wireshark + Zeek + nDPI', desc: 'Packet capture, protocol dissection, JA3 fingerprinting, deep packet inspection.', tags: ['Network','WSL'], hasLaunch: false },
  'ghidra-scripts': { name: 'Ghidra Scripts', desc: '9 automated analysis scripts — decompilation, string extraction, import analysis, section mapping.', tags: ['Python','Ghidra'], hasLaunch: false },
  'frida-hooks': { name: 'Frida Hooks', desc: 'SSL pinning bypass, function tracing, memory dumping hook scripts.', tags: ['JavaScript','Frida'], hasLaunch: false },
  playbooks: { name: 'Playbooks', desc: '4 YAML automation playbooks — guardian-start, neural-sim-launch, WSL dep-check, WSL emergency-stop.', tags: ['YAML','Python'], hasLaunch: false },
  'ref-apks': { name: 'Reference APK Library', desc: '13 decompiled APK packages studied for architectural patterns and design principles.', tags: ['APK','Java','Smali'], hasLaunch: false },
};
Object.assign(TOOLS, EXTRA_TOOLS);

// Room definitions: which tools are in which room
const ROOM_TOOLS = {
  'AI Systems Lab': ['artemis','ears','csm','neural-sim'],
  'Built Tools Workshop': ['artemis-server','comms','converter-gui','gateway','mirror'],
  'Analysis Lab': ['ghidra','frida','wireshark'],
  'Scripts & Automation': ['ghidra-scripts','frida-hooks','playbooks','ref-apks'],
};

// ═══════════════════════════════════════════════════
// ── TEXTURE GENERATORS (Canvas)
// ═══════════════════════════════════════════════════

function makeCanvasTexture(w, h, drawFn) {
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  drawFn(ctx, w, h);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function wallTexture() {
  return makeCanvasTexture(256, 256, (ctx, w, h) => {
    // Warm cream base
    ctx.fillStyle = '#e8e0d4';
    ctx.fillRect(0, 0, w, h);
    // Subtle noise
    for (let i = 0; i < 800; i++) {
      const x = Math.random() * w, y = Math.random() * h;
      const v = 200 + Math.random() * 40;
      ctx.fillStyle = `rgb(${v},${v-8},${v-16})`;
      ctx.fillRect(x, y, 2, 2);
    }
    // Faint horizontal line (drywall seam)
    ctx.strokeStyle = 'rgba(180,170,155,.15)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, h/2); ctx.lineTo(w, h/2); ctx.stroke();
  });
}

function floorTexture() {
  return makeCanvasTexture(512, 512, (ctx, w, h) => {
    // Dark industrial floor
    ctx.fillStyle = '#3a3832';
    ctx.fillRect(0, 0, w, h);
    // Tile grid
    const tileSize = 64;
    ctx.strokeStyle = 'rgba(80,76,68,.3)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += tileSize) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y <= h; y += tileSize) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    // Subtle noise
    for (let i = 0; i < 2000; i++) {
      const x = Math.random() * w, y = Math.random() * h;
      const v = 50 + Math.random() * 20;
      ctx.fillStyle = `rgba(${v},${v-2},${v-4},.4)`;
      ctx.fillRect(x, y, 1, 1);
    }
  });
}

function ceilingTexture() {
  return makeCanvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#f0ece4';
    ctx.fillRect(0, 0, w, h);
    // Ceiling tile grid
    ctx.strokeStyle = 'rgba(180,172,160,.2)';
    ctx.lineWidth = 1;
    const tile = 128;
    for (let x = 0; x <= w; x += tile) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y <= h; y += tile) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
  });
}

function trimTexture() {
  return makeCanvasTexture(64, 64, (ctx, w, h) => {
    ctx.fillStyle = '#5a4a38';
    ctx.fillRect(0, 0, w, h);
    // Wood grain
    for (let y = 0; y < h; y += 2) {
      ctx.strokeStyle = `rgba(${70+Math.random()*20},${55+Math.random()*15},${40+Math.random()*10},.3)`;
      ctx.beginPath(); ctx.moveTo(0, y + Math.random()*2); ctx.lineTo(w, y + Math.random()*2); ctx.stroke();
    }
  });
}

function doorTexture() {
  return makeCanvasTexture(128, 256, (ctx, w, h) => {
    ctx.fillStyle = '#6a5a48';
    ctx.fillRect(0, 0, w, h);
    // Door panel insets
    ctx.strokeStyle = 'rgba(90,75,55,.5)';
    ctx.lineWidth = 2;
    ctx.strokeRect(12, 12, w-24, h/2 - 20);
    ctx.strokeRect(12, h/2 + 8, w-24, h/2 - 20);
    // Wood grain
    for (let y = 0; y < h; y += 3) {
      ctx.strokeStyle = `rgba(${80+Math.random()*20},${65+Math.random()*15},${48+Math.random()*10},.15)`;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    // Handle
    ctx.fillStyle = '#b8a888';
    ctx.fillRect(w - 24, h/2 - 6, 8, 12);
  });
}

function signTexture(text, accent = '#8a9aa8') {
  return makeCanvasTexture(512, 128, (ctx, w, h) => {
    // Dark background
    ctx.fillStyle = '#2a2824';
    ctx.fillRect(0,0,w,h);
    // Border
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.strokeRect(4,4,w-4,h-4);
    // Text
    ctx.font = 'bold 32px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = accent;
    ctx.fillText(text, w/2, h/2);
  });
}

function monitorTexture(toolId) {
  const tool = TOOLS[toolId];
  if (!tool) return makeCanvasTexture(512, 384, (ctx,w,h) => { ctx.fillStyle='#111';ctx.fillRect(0,0,w,h); });

  return makeCanvasTexture(512, 384, (ctx, w, h) => {
    // Screen bg
    ctx.fillStyle = '#0c0e10';
    ctx.fillRect(0,0,w,h);

    // Subtle grid
    ctx.strokeStyle = 'rgba(100,140,160,.06)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 32) { ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke(); }
    for (let y = 0; y < h; y += 32) { ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke(); }

    // Header bar
    ctx.fillStyle = 'rgba(60,90,110,.15)';
    ctx.fillRect(0,0,w,48);
    ctx.strokeStyle = 'rgba(100,140,160,.2)';
    ctx.beginPath();ctx.moveTo(0,48);ctx.lineTo(w,48);ctx.stroke();

    // Title
    ctx.font = 'bold 20px Segoe UI, sans-serif';
    ctx.fillStyle = '#a0c0d0';
    ctx.textAlign = 'left';
    ctx.fillText(tool.name, 16, 32);

    // Status indicator
    const running = runningTools[toolId];
    ctx.beginPath();
    ctx.arc(w - 24, 24, 6, 0, Math.PI*2);
    ctx.fillStyle = running ? '#6a9a6a' : '#5a5a5a';
    ctx.fill();

    // Description
    ctx.font = '14px Segoe UI, sans-serif';
    ctx.fillStyle = '#7a8a90';
    const words = tool.desc.split(' ');
    let line = '', lineY = 80;
    for (const word of words) {
      const test = line + word + ' ';
      if (ctx.measureText(test).width > w - 32) {
        ctx.fillText(line.trim(), 16, lineY);
        line = word + ' '; lineY += 20;
        if (lineY > 160) break;
      } else { line = test; }
    }
    if (line.trim()) ctx.fillText(line.trim(), 16, lineY);

    // Tags
    let tagX = 16;
    const tagY = 200;
    ctx.font = '12px Cascadia Code, monospace';
    for (const tag of tool.tags) {
      const tw = ctx.measureText(tag).width + 16;
      ctx.strokeStyle = 'rgba(100,140,160,.25)';
      ctx.strokeRect(tagX, tagY, tw, 22);
      ctx.fillStyle = '#6a8a9a';
      ctx.fillText(tag, tagX + 8, tagY + 15);
      tagX += tw + 6;
      if (tagX > w - 40) break;
    }

    // Bottom status bar
    ctx.fillStyle = 'rgba(60,90,110,.1)';
    ctx.fillRect(0, h-36, w, 36);
    ctx.font = '11px Cascadia Code, monospace';
    ctx.fillStyle = running ? '#6a9a6a' : '#5a5a5a';
    ctx.fillText(running ? '● RUNNING' : '○ STOPPED', 16, h-14);

    if (tool.hasLaunch) {
      ctx.fillStyle = '#4a6a7a';
      ctx.fillText('PRESS E TO MANAGE', w - 160, h-14);
    }

    // Scanline effect
    for (let y = 0; y < h; y += 4) {
      ctx.fillStyle = 'rgba(0,0,0,.04)';
      ctx.fillRect(0, y, w, 2);
    }
  });
}

function hubFloorTexture() {
  return makeCanvasTexture(512, 512, (ctx, w, h) => {
    // Dark floor base
    ctx.fillStyle = '#3a3832';
    ctx.fillRect(0, 0, w, h);
    // Compass rose / directional markers
    ctx.strokeStyle = 'rgba(160,150,130,.15)';
    ctx.lineWidth = 2;
    // Circle
    ctx.beginPath(); ctx.arc(w/2, h/2, 200, 0, Math.PI*2); ctx.stroke();
    ctx.beginPath(); ctx.arc(w/2, h/2, 140, 0, Math.PI*2); ctx.stroke();
    // Cross lines
    ctx.beginPath(); ctx.moveTo(w/2, 40); ctx.lineTo(w/2, h-40); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(40, h/2); ctx.lineTo(w-40, h/2); ctx.stroke();
    // ARTEMIS text
    ctx.font = 'bold 36px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(160,150,130,.12)';
    ctx.fillText('ARTEMIS', w/2, h/2 + 12);
    // Direction labels
    ctx.font = '14px Segoe UI, sans-serif';
    ctx.fillStyle = 'rgba(160,150,130,.2)';
    ctx.fillText('AI SYSTEMS', w/2, 70);
    ctx.fillText('SCRIPTS', w/2, h - 56);
    ctx.save(); ctx.translate(w-56, h/2); ctx.rotate(-Math.PI/2); ctx.fillText('ANALYSIS', 0, 0); ctx.restore();
    ctx.save(); ctx.translate(56, h/2); ctx.rotate(Math.PI/2); ctx.fillText('TOOLS', 0, 0); ctx.restore();
  });
}

// ═══════════════════════════════════════════════════
// ── MATERIALS
// ═══════════════════════════════════════════════════
let MAT = {};

function buildMaterials() {
  const wallTex = wallTexture();
  wallTex.wrapS = wallTex.wrapT = THREE.RepeatWrapping;
  wallTex.repeat.set(2, 1);

  const floorTex = floorTexture();
  floorTex.wrapS = floorTex.wrapT = THREE.RepeatWrapping;

  const ceilTex = ceilingTexture();
  ceilTex.wrapS = ceilTex.wrapT = THREE.RepeatWrapping;

  MAT = {
    wall: new THREE.MeshStandardMaterial({ map: wallTex, roughness: 0.85, metalness: 0.0 }),
    floor: new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.75, metalness: 0.1 }),
    ceiling: new THREE.MeshStandardMaterial({ map: ceilTex, roughness: 0.9, metalness: 0.0 }),
    trim: new THREE.MeshStandardMaterial({ map: trimTexture(), roughness: 0.6, metalness: 0.1 }),
    doorFrame: new THREE.MeshStandardMaterial({ color: 0x4a3a2a, roughness: 0.5, metalness: 0.1 }),
    monitorBezel: new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.3, metalness: 0.6 }),
    desk: new THREE.MeshStandardMaterial({ color: 0x5a5048, roughness: 0.55, metalness: 0.15 }),
    metal: new THREE.MeshStandardMaterial({ color: 0x8a8a8a, roughness: 0.35, metalness: 0.7 }),
    lightPanel: new THREE.MeshStandardMaterial({
      color: 0xfff8ee, emissive: 0xfff4e0, emissiveIntensity: 0.8, roughness: 1.0, metalness: 0.0
    }),
    lightPanelOff: new THREE.MeshStandardMaterial({
      color: 0xe0d8cc, roughness: 0.9, metalness: 0.0
    }),
  };
}

// ═══════════════════════════════════════════════════
// ── MAP DEFINITION
// ═══════════════════════════════════════════════════

// Each room: { name, x1,z1,x2,z2 (floor bounds), openings[], color, tools[] }
// Openings define which wall has a doorway and where

const ROOMS = [
  // Central Hub
  { name: 'Central Hub', x1:-4.5, z1:-4.5, x2:4.5, z2:4.5, color: '#a09888',
    openings: [
      { wall:'n', center:0 }, { wall:'e', center:0 },
      { wall:'s', center:0 }, { wall:'w', center:0 },
    ]
  },
  // North corridor
  { name: 'North Corridor', x1:-1.5, z1:4.5, x2:1.5, z2:9, color: '#8a9aa8', openings: [
    { wall:'s', center:0 }, { wall:'n', center:0 },
  ]},
  // AI Systems Lab
  { name: 'AI Systems Lab', x1:-5.5, z1:9, x2:5.5, z2:17, color: '#8aaab8', openings: [
    { wall:'s', center:0 },
  ], tools: ['artemis','ears','csm','neural-sim'] },
  // East corridor
  { name: 'East Corridor', x1:4.5, z1:-1.5, x2:9, z2:1.5, color: '#a0a888', openings: [
    { wall:'w', center:0 }, { wall:'e', center:0 },
  ]},
  // Analysis Lab
  { name: 'Analysis Lab', x1:9, z1:-5.5, x2:18, z2:5.5, color: '#a89a88', openings: [
    { wall:'w', center:0 },
  ], tools: ['ghidra','frida','wireshark'] },
  // South corridor
  { name: 'South Corridor', x1:-1.5, z1:-9, x2:1.5, z2:-4.5, color: '#9a8ab8', openings: [
    { wall:'n', center:0 }, { wall:'s', center:0 },
  ]},
  // Scripts & Automation
  { name: 'Scripts & Automation', x1:-5.5, z1:-17, x2:5.5, z2:-9, color: '#9a88b8', openings: [
    { wall:'n', center:0 },
  ], tools: ['ghidra-scripts','frida-hooks','playbooks','ref-apks'] },
  // West corridor
  { name: 'West Corridor', x1:-9, z1:-1.5, x2:-4.5, z2:1.5, color: '#88a898', openings: [
    { wall:'e', center:0 }, { wall:'w', center:0 },
  ]},
  // Built Tools Workshop
  { name: 'Built Tools Workshop', x1:-18, z1:-5.5, x2:-9, z2:5.5, color: '#88a888', openings: [
    { wall:'e', center:0 },
  ], tools: ['artemis-server','comms','converter-gui','gateway','mirror'] },
];

// ═══════════════════════════════════════════════════
// ── GEOMETRY BUILDERS
// ═══════════════════════════════════════════════════

function addBox(w, h, d, x, y, z, mat, castShadow=false, receiveShadow=false) {
  const geo = new THREE.BoxGeometry(w, h, d);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(x, y, z);
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  scene.add(mesh);
  return mesh;
}

function addCollisionBox(x1, z1, x2, z2, y=0, h=CFG.CEILING_H) {
  collisionBoxes.push(new THREE.Box3(
    new THREE.Vector3(Math.min(x1,x2), y, Math.min(z1,z2)),
    new THREE.Vector3(Math.max(x1,x2), y+h, Math.max(z1,z2))
  ));
}

function buildWallSegment(x, z, w, h, d, mat) {
  const mesh = addBox(w, h, d, x, h/2, z, mat, false, true);
  return mesh;
}

function buildRoom(room) {
  const { x1, z1, x2, z2, openings = [], name } = room;
  const w = x2 - x1, d = z2 - z1;
  const cx = (x1 + x2) / 2, cz = (z1 + z2) / 2;
  const H = CFG.CEILING_H;
  const T = CFG.WALL_THICK;
  const DW = CFG.DOOR_W;
  const DH = CFG.DOOR_H;

  // Floor
  const floorMat = (name === 'Central Hub') ?
    new THREE.MeshStandardMaterial({ map: hubFloorTexture(), roughness: 0.7, metalness: 0.1 }) :
    MAT.floor.clone();
  floorMat.map = floorMat.map || MAT.floor.map;
  if (floorMat.map && name !== 'Central Hub') {
    floorMat.map = floorMat.map.clone();
    floorMat.map.repeat.set(w/4, d/4);
    floorMat.map.wrapS = floorMat.map.wrapT = THREE.RepeatWrapping;
  }
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(w, d), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(cx, 0.001, cz);
  floor.receiveShadow = true;
  scene.add(floor);

  // Ceiling
  const ceilMat = MAT.ceiling.clone();
  if (ceilMat.map) {
    ceilMat.map = ceilMat.map.clone();
    ceilMat.map.repeat.set(w/3, d/3);
    ceilMat.map.wrapS = ceilMat.map.wrapT = THREE.RepeatWrapping;
  }
  const ceil = new THREE.Mesh(new THREE.PlaneGeometry(w, d), ceilMat);
  ceil.rotation.x = Math.PI / 2;
  ceil.position.set(cx, H, cz);
  scene.add(ceil);

  // Room zone for detection
  roomZones.push({ name, x1, z1, x2, z2 });

  // Walls — for each side, check if there's an opening
  const sides = [
    { wall: 'n', sx: x1, sz: z2, ex: x2, ez: z2, axis: 'x', normal: [0,0,-1] },
    { wall: 's', sx: x1, sz: z1, ex: x2, ez: z1, axis: 'x', normal: [0,0,1]  },
    { wall: 'e', sx: x2, sz: z1, ex: x2, ez: z2, axis: 'z', normal: [-1,0,0] },
    { wall: 'w', sx: x1, sz: z1, ex: x1, ez: z2, axis: 'z', normal: [1,0,0]  },
  ];

  for (const side of sides) {
    const opening = openings.find(o => o.wall === side.wall);

    if (side.axis === 'x') {
      // Wall runs along X
      const wallLen = Math.abs(side.ex - side.sx);
      const wallZ = side.sz;
      const wallCx = (side.sx + side.ex) / 2;

      if (opening) {
        const openCenter = wallCx + (opening.center || 0);
        const leftLen = openCenter - DW/2 - side.sx;
        const rightLen = side.ex - (openCenter + DW/2);

        // Left segment
        if (leftLen > 0.1) {
          const lx = side.sx + leftLen/2;
          buildWallSegment(lx, wallZ, leftLen, H, T, MAT.wall);
          addCollisionBox(side.sx, wallZ - T/2, side.sx + leftLen, wallZ + T/2);
        }
        // Right segment
        if (rightLen > 0.1) {
          const rx = side.ex - rightLen/2;
          buildWallSegment(rx, wallZ, rightLen, H, T, MAT.wall);
          addCollisionBox(side.ex - rightLen, wallZ - T/2, side.ex, wallZ + T/2);
        }
        // Lintel above door
        const lintelH = H - DH;
        if (lintelH > 0.1) {
          buildWallSegment(openCenter, wallZ, DW, lintelH, T, MAT.wall);
          // No collision for lintel (above player)
        }
        // Door frame
        addBox(0.08, DH, T+0.04, openCenter - DW/2, DH/2, wallZ, MAT.doorFrame);
        addBox(0.08, DH, T+0.04, openCenter + DW/2, DH/2, wallZ, MAT.doorFrame);
        addBox(DW+0.08, 0.08, T+0.04, openCenter, DH, wallZ, MAT.doorFrame);
      } else {
        // Solid wall
        buildWallSegment(wallCx, wallZ, wallLen, H, T, MAT.wall);
        addCollisionBox(side.sx, wallZ - T/2, side.ex, wallZ + T/2);
      }
    } else {
      // Wall runs along Z
      const wallLen = Math.abs(side.ez - side.sz);
      const wallX = side.sx;
      const wallCz = (side.sz + side.ez) / 2;

      if (opening) {
        const openCenter = wallCz + (opening.center || 0);
        const leftLen = openCenter - DW/2 - side.sz;
        const rightLen = side.ez - (openCenter + DW/2);

        if (leftLen > 0.1) {
          const lz = side.sz + leftLen/2;
          buildWallSegment(wallX, lz, T, H, leftLen, MAT.wall);
          addCollisionBox(wallX - T/2, side.sz, wallX + T/2, side.sz + leftLen);
        }
        if (rightLen > 0.1) {
          const rz = side.ez - rightLen/2;
          buildWallSegment(wallX, rz, T, H, rightLen, MAT.wall);
          addCollisionBox(wallX - T/2, side.ez - rightLen, wallX + T/2, side.ez);
        }
        const lintelH = H - DH;
        if (lintelH > 0.1) {
          buildWallSegment(wallX, openCenter, T, lintelH, DW, MAT.wall);
        }
        // Door frame
        addBox(T+0.04, DH, 0.08, wallX, DH/2, openCenter - DW/2, MAT.doorFrame);
        addBox(T+0.04, DH, 0.08, wallX, DH/2, openCenter + DW/2, MAT.doorFrame);
        addBox(T+0.04, 0.08, DW+0.08, wallX, DH, openCenter, MAT.doorFrame);
      } else {
        buildWallSegment(wallX, wallCz, T, H, wallLen, MAT.wall);
        addCollisionBox(wallX - T/2, side.sz, wallX + T/2, side.ez);
      }
    }
  }

  // Baseboards
  const baseH = 0.12, baseD = 0.03;
  const baseColor = new THREE.MeshStandardMaterial({ color: 0x4a3a2a, roughness: 0.6, metalness: 0.1 });
  // North baseboard
  if (!openings.find(o => o.wall === 'n'))
    addBox(w, baseH, baseD, cx, baseH/2, z2 - baseD/2, baseColor);
  // South baseboard
  if (!openings.find(o => o.wall === 's'))
    addBox(w, baseH, baseD, cx, baseH/2, z1 + baseD/2, baseColor);
  // East baseboard
  if (!openings.find(o => o.wall === 'e'))
    addBox(baseD, baseH, d, x2 - baseD/2, baseH/2, cz, baseColor);
  // West baseboard
  if (!openings.find(o => o.wall === 'w'))
    addBox(baseD, baseH, d, x1 + baseD/2, baseH/2, cz, baseColor);

  // Ceiling light panels
  buildCeilingLights(room);

  // Room sign above doorways (only for main rooms, not corridors)
  if (name.includes('Corridor') === false && name !== 'Central Hub') {
    buildRoomSign(room);
  }
}

function buildCeilingLights(room) {
  const { x1, z1, x2, z2 } = room;
  const w = x2 - x1, d = z2 - z1;
  const cx = (x1+x2)/2, cz = (z1+z2)/2;
  const H = CFG.CEILING_H;

  // Place lights in a grid pattern
  const spacing = 3.5;
  const panelW = 1.2, panelD = 0.4;

  for (let gx = cx - w/2 + spacing/2; gx < cx + w/2; gx += spacing) {
    for (let gz = cz - d/2 + spacing/2; gz < cz + d/2; gz += spacing) {
      // Light panel geometry
      addBox(panelW, 0.04, panelD, gx, H - 0.02, gz, MAT.lightPanel);

      // Recessed housing around it
      addBox(panelW + 0.1, 0.06, panelD + 0.1, gx, H - 0.04, gz, MAT.metal);

      // Actual light source
      const light = new THREE.PointLight(0xfff4e0, 0.6, 8, 1.5);
      light.position.set(gx, H - 0.1, gz);
      light.castShadow = false; // Performance
      scene.add(light);
    }
  }
}

function buildRoomSign(room) {
  // Find the room's entry opening
  const { openings, name, x1, z1, x2, z2 } = room;
  if (!openings || !openings.length) return;

  const opening = openings[0];
  const H = CFG.CEILING_H;
  const cx = (x1+x2)/2, cz = (z1+z2)/2;

  const tex = signTexture(name.toUpperCase(), room.color || '#8a9aa8');
  const signMat = new THREE.MeshStandardMaterial({
    map: tex, emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 0.15,
    roughness: 0.8, metalness: 0.2
  });

  let signX, signZ, rotY;
  switch (opening.wall) {
    case 's': signX = cx; signZ = z1 + 0.2; rotY = 0; break;
    case 'n': signX = cx; signZ = z2 - 0.2; rotY = Math.PI; break;
    case 'w': signX = x1 + 0.2; signZ = cz; rotY = Math.PI/2; break;
    case 'e': signX = x2 - 0.2; signZ = cz; rotY = -Math.PI/2; break;
  }

  const sign = new THREE.Mesh(new THREE.PlaneGeometry(2.0, 0.5), signMat);
  sign.position.set(signX, H - 0.5, signZ);
  sign.rotation.y = rotY;
  scene.add(sign);
}

// ═══════════════════════════════════════════════════
// ── TERMINAL (MONITOR) BUILDERS
// ═══════════════════════════════════════════════════

const monitorMeshes = {}; // toolId → mesh (for updating textures)

function buildTerminal(toolId, x, y, z, rotY) {
  const group = new THREE.Group();
  group.position.set(x, y, z);
  group.rotation.y = rotY;

  // Monitor bezel
  const bezelW = 1.1, bezelH = 0.85, bezelD = 0.06;
  const bezel = new THREE.Mesh(new THREE.BoxGeometry(bezelW, bezelH, bezelD), MAT.monitorBezel);
  bezel.castShadow = true;
  group.add(bezel);

  // Screen face
  const screenTex = monitorTexture(toolId);
  const screenMat = new THREE.MeshStandardMaterial({
    map: screenTex, emissive: 0xffffff, emissiveMap: screenTex,
    emissiveIntensity: 0.5, roughness: 0.1, metalness: 0.0,
  });
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.72), screenMat);
  screen.position.z = bezelD/2 + 0.002;
  screen.userData = { toolId, type: 'terminal' };
  group.add(screen);
  interactiveObjects.push(screen);
  monitorMeshes[toolId] = screen;

  // Monitor glow light
  const hex = TOOLS[toolId] ? 0x405060 : 0x303030;
  const glow = new THREE.PointLight(hex, 0.15, 2.5, 2);
  glow.position.z = 0.15;
  group.add(glow);

  // Wall mount bracket
  const bracket = new THREE.Mesh(
    new THREE.BoxGeometry(0.15, 0.15, 0.08),
    MAT.metal
  );
  bracket.position.z = -bezelD/2 - 0.04;
  group.add(bracket);

  scene.add(group);
  return group;
}

function buildDesk(x, z, w, d, rotY = 0) {
  const group = new THREE.Group();
  group.position.set(x, 0, z);
  group.rotation.y = rotY;

  const topH = 0.04, legH = 0.72, topY = legH + topH/2;

  // Desktop surface
  const top = new THREE.Mesh(new THREE.BoxGeometry(w, topH, d), MAT.desk);
  top.position.y = topY;
  top.castShadow = true;
  top.receiveShadow = true;
  group.add(top);

  // Legs
  const legGeo = new THREE.BoxGeometry(0.04, legH, 0.04);
  const offX = w/2 - 0.06, offZ = d/2 - 0.06;
  [[-offX,-offZ],[offX,-offZ],[offX,offZ],[-offX,offZ]].forEach(([lx,lz]) => {
    const leg = new THREE.Mesh(legGeo, MAT.metal);
    leg.position.set(lx, legH/2, lz);
    group.add(leg);
  });

  scene.add(group);

  // Add collision
  const cos = Math.cos(rotY), sin = Math.sin(rotY);
  const halfW = w/2 + 0.1, halfD = d/2 + 0.1;
  // Simplified AABB (ignores rotation for small desks)
  addCollisionBox(x - halfW, z - halfD, x + halfW, z + halfD, 0, topY + topH/2);

  return group;
}

function buildRoomFurniture(room) {
  if (!room.tools || !room.tools.length) return;

  const { x1, z1, x2, z2, tools } = room;
  const cx = (x1+x2)/2, cz = (z1+z2)/2;
  const rw = x2 - x1, rd = z2 - z1;

  // Place terminals along walls
  const monitorY = 1.55; // Eye-level mounted
  const wallOffset = 0.05; // Distance from wall

  // Determine which wall is the "back" (opposite to the opening)
  const opening = room.openings[0];
  let backWall, sideWall1, sideWall2;

  switch (opening.wall) {
    case 's': // Entry from south, back wall is north
      backWall = { axis: 'x', z: z2, dir: Math.PI, xRange: [x1+1.2, x2-1.2] };
      sideWall1 = { axis: 'z', x: x1, dir: Math.PI/2, zRange: [z1+1.5, z2-1] };
      sideWall2 = { axis: 'z', x: x2, dir: -Math.PI/2, zRange: [z1+1.5, z2-1] };
      break;
    case 'n':
      backWall = { axis: 'x', z: z1, dir: 0, xRange: [x1+1.2, x2-1.2] };
      sideWall1 = { axis: 'z', x: x1, dir: Math.PI/2, zRange: [z1+1, z2-1.5] };
      sideWall2 = { axis: 'z', x: x2, dir: -Math.PI/2, zRange: [z1+1, z2-1.5] };
      break;
    case 'w':
      backWall = { axis: 'z', x: x2, dir: -Math.PI/2, zRange: [z1+1.2, z2-1.2] };
      sideWall1 = { axis: 'x', z: z1, dir: 0, xRange: [x1+1.5, x2-1] };
      sideWall2 = { axis: 'x', z: z2, dir: Math.PI, xRange: [x1+1.5, x2-1] };
      break;
    case 'e':
      backWall = { axis: 'z', x: x1, dir: Math.PI/2, zRange: [z1+1.2, z2-1.2] };
      sideWall1 = { axis: 'x', z: z1, dir: 0, xRange: [x1+1, x2-1.5] };
      sideWall2 = { axis: 'x', z: z2, dir: Math.PI, xRange: [x1+1, x2-1.5] };
      break;
  }

  // Distribute terminals
  const walls = [backWall, sideWall1, sideWall2];
  let toolIdx = 0;

  for (const wall of walls) {
    if (toolIdx >= tools.length) break;

    // How many monitors fit on this wall
    let available;
    if (wall.axis === 'x') {
      available = (wall.xRange[1] - wall.xRange[0]);
    } else {
      available = (wall.zRange[1] - wall.zRange[0]);
    }
    const maxOnWall = Math.min(Math.floor(available / 1.6), tools.length - toolIdx, 3);
    if (maxOnWall <= 0) continue;

    for (let i = 0; i < maxOnWall && toolIdx < tools.length; i++, toolIdx++) {
      const t = (i + 0.5) / maxOnWall; // 0..1 evenly distributed

      let mx, mz;
      if (wall.axis === 'x') {
        mx = wall.xRange[0] + t * (wall.xRange[1] - wall.xRange[0]);
        mz = wall.z + (wall.dir === Math.PI ? -wallOffset : wallOffset);
      } else {
        mz = wall.zRange[0] + t * (wall.zRange[1] - wall.zRange[0]);
        mx = wall.x + (wall.dir === -Math.PI/2 ? -wallOffset : wallOffset);
      }

      buildTerminal(tools[toolIdx], mx, monitorY, mz, wall.dir);

      // Desk below each terminal
      const deskOff = 0.6;
      let dx = mx, dz = mz;
      if (wall.axis === 'x') {
        dz += (wall.dir === Math.PI ? -deskOff : deskOff);
      } else {
        dx += (wall.dir === -Math.PI/2 ? -deskOff : deskOff);
      }
      buildDesk(dx, dz, 1.0, 0.6, wall.dir);
    }
  }
}

// ═══════════════════════════════════════════════════
// ── LIGHTING
// ═══════════════════════════════════════════════════

function buildLighting() {
  // Ambient — very subtle warm fill
  const ambient = new THREE.AmbientLight(0xfff4e0, 0.15);
  scene.add(ambient);

  // Hemisphere — warm sky, cool ground
  const hemi = new THREE.HemisphereLight(0xfff4e0, 0x3a3832, 0.2);
  scene.add(hemi);
}

// ═══════════════════════════════════════════════════
// ── ENVIRONMENT DETAILS
// ═══════════════════════════════════════════════════

function buildEnvironmentDetails() {
  // Central Hub — large overhead light fixture
  const hubLight = new THREE.SpotLight(0xfff4e0, 1.5, 12, Math.PI/4, 0.5, 1);
  hubLight.position.set(0, CFG.CEILING_H - 0.1, 0);
  hubLight.target.position.set(0, 0, 0);
  scene.add(hubLight);
  scene.add(hubLight.target);

  // Hub center floor emblem glow
  const emblLight = new THREE.PointLight(0xd4c5a9, 0.1, 5, 2);
  emblLight.position.set(0, 0.1, 0);
  scene.add(emblLight);

  // Directional arrow signs on hub walls
  buildDirectionSign(0, 1.6, 4.3, 0, '↑ AI SYSTEMS', '#8aaab8');
  buildDirectionSign(0, 1.6, -4.3, Math.PI, '↑ SCRIPTS', '#9a88b8');
  buildDirectionSign(4.3, 1.6, 0, -Math.PI/2, '↑ ANALYSIS', '#a89a88');
  buildDirectionSign(-4.3, 1.6, 0, Math.PI/2, '↑ TOOLS', '#88a888');

  // Fire extinguisher in corridor (environmental detail)
  buildFireExtinguisher(-1.3, 0, 6.5);

  // Potted plant in hub corner
  buildPlant(3.5, 0, 3.5);
  buildPlant(-3.5, 0, -3.5);

  // Water cooler
  buildWaterCooler(3.8, 0, -3);

  // Clock on hub wall
  buildWallClock(0, 2.5, -4.4);
}

function buildDirectionSign(x, y, z, rotY, text, color) {
  const tex = makeCanvasTexture(400, 80, (ctx, w, h) => {
    ctx.fillStyle = '#2a2824';
    ctx.fillRect(0,0,w,h);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.strokeRect(2,2,w-4,h-4);
    ctx.font = 'bold 22px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    ctx.fillText(text, w/2, h/2);
  });
  const mat = new THREE.MeshStandardMaterial({
    map: tex, emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 0.1,
    roughness: 0.8, metalness: 0.2
  });
  const sign = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 0.24), mat);
  sign.position.set(x, y, z);
  sign.rotation.y = rotY;
  scene.add(sign);
}

function buildFireExtinguisher(x, y, z) {
  const group = new THREE.Group();
  group.position.set(x, y, z);
  // Body
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(0.06, 0.06, 0.35, 8),
    new THREE.MeshStandardMaterial({ color: 0xcc3333, roughness: 0.4, metalness: 0.3 })
  );
  body.position.y = 0.85;
  group.add(body);
  // Top
  const top = new THREE.Mesh(
    new THREE.CylinderGeometry(0.03, 0.06, 0.06, 8),
    new THREE.MeshStandardMaterial({ color: 0x333333, roughness: 0.3, metalness: 0.6 })
  );
  top.position.y = 1.06;
  group.add(top);
  // Wall bracket
  const bracket = new THREE.Mesh(
    new THREE.BoxGeometry(0.15, 0.04, 0.08),
    MAT.metal
  );
  bracket.position.y = 0.9;
  bracket.position.z = -0.05;
  group.add(bracket);
  scene.add(group);
}

function buildPlant(x, y, z) {
  const group = new THREE.Group();
  group.position.set(x, y, z);
  // Pot
  const pot = new THREE.Mesh(
    new THREE.CylinderGeometry(0.15, 0.12, 0.25, 8),
    new THREE.MeshStandardMaterial({ color: 0x6a5a4a, roughness: 0.7, metalness: 0.1 })
  );
  pot.position.y = 0.125;
  group.add(pot);
  // Foliage (simple sphere cluster)
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x4a7a4a, roughness: 0.8, metalness: 0.0 });
  for (let i = 0; i < 5; i++) {
    const leaf = new THREE.Mesh(new THREE.SphereGeometry(0.08 + Math.random()*0.06, 6, 6), leafMat);
    leaf.position.set((Math.random()-0.5)*0.12, 0.3 + Math.random()*0.15, (Math.random()-0.5)*0.12);
    group.add(leaf);
  }
  scene.add(group);
  addCollisionBox(x-0.2, z-0.2, x+0.2, z+0.2, 0, 0.5);
}

function buildWaterCooler(x, y, z) {
  const group = new THREE.Group();
  group.position.set(x, y, z);
  // Body
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.3, 0.9, 0.3),
    new THREE.MeshStandardMaterial({ color: 0xe8e0d8, roughness: 0.5, metalness: 0.2 })
  );
  body.position.y = 0.45;
  group.add(body);
  // Water bottle
  const bottle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.08, 0.1, 0.35, 8),
    new THREE.MeshStandardMaterial({ color: 0x88bbdd, roughness: 0.1, metalness: 0.0, transparent: true, opacity: 0.6 })
  );
  bottle.position.y = 1.1;
  group.add(bottle);
  scene.add(group);
  addCollisionBox(x-0.2, z-0.2, x+0.2, z+0.2, 0, 1.3);
}

function buildWallClock(x, y, z) {
  // Simple clock face
  const tex = makeCanvasTexture(128, 128, (ctx, w, h) => {
    ctx.fillStyle = '#f0ece4';
    ctx.beginPath(); ctx.arc(w/2, h/2, 60, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#4a3a2a';
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(w/2, h/2, 60, 0, Math.PI*2); ctx.stroke();
    // Hour marks
    for (let i = 0; i < 12; i++) {
      const a = (i/12) * Math.PI * 2 - Math.PI/2;
      ctx.beginPath();
      ctx.moveTo(w/2 + Math.cos(a)*48, h/2 + Math.sin(a)*48);
      ctx.lineTo(w/2 + Math.cos(a)*55, h/2 + Math.sin(a)*55);
      ctx.stroke();
    }
    // Hands (static — shows ~10:10)
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(w/2, h/2); ctx.lineTo(w/2-20, h/2-30); ctx.stroke();
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(w/2, h/2); ctx.lineTo(w/2+18, h/2-35); ctx.stroke();
    ctx.fillStyle = '#4a3a2a';
    ctx.beginPath(); ctx.arc(w/2, h/2, 3, 0, Math.PI*2); ctx.fill();
  });
  const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.6, metalness: 0.1 });
  const clock = new THREE.Mesh(new THREE.PlaneGeometry(0.4, 0.4), mat);
  clock.position.set(x, y, z);
  scene.add(clock);
}

// ═══════════════════════════════════════════════════
// ── AUDIO (Web Audio API)
// ═══════════════════════════════════════════════════

let audioCtx, footstepGain, ambientGain, masterGain;
let stepTimer = 0;
const STEP_INTERVAL = 0.45;
const SPRINT_STEP_INTERVAL = 0.28;

function initAudio() {
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();

  // Master gain — single point that menu can control
  masterGain = audioCtx.createGain();
  masterGain.gain.value = 1.0;
  masterGain.connect(audioCtx.destination);
  window.__artemis_master_gain = masterGain;

  // Apply any saved volume immediately
  try {
    const saved = JSON.parse(localStorage.getItem('artemis.settings.v1') || '{}');
    if (typeof saved.master === 'number') masterGain.gain.value = saved.mute ? 0 : saved.master;
  } catch(e) {}

  // Ambient hum
  ambientGain = audioCtx.createGain();
  ambientGain.gain.value = 0.008;
  ambientGain.connect(masterGain);

  // Very quiet HVAC-like noise
  const bufSize = audioCtx.sampleRate * 2;
  const noiseBuffer = audioCtx.createBuffer(1, bufSize, audioCtx.sampleRate);
  const data = noiseBuffer.getChannelData(0);
  for (let i = 0; i < bufSize; i++) {
    data[i] = (Math.random() * 2 - 1);
  }
  const noise = audioCtx.createBufferSource();
  noise.buffer = noiseBuffer;
  noise.loop = true;

  // Low-pass to make it a hum
  const filter = audioCtx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 120;
  filter.Q.value = 0.5;
  noise.connect(filter);
  filter.connect(ambientGain);
  noise.start();
  if (worldManager && typeof worldManager.onAudioReady === 'function') {
    worldManager.onAudioReady();
  }

  // Footstep gain node
  footstepGain = audioCtx.createGain();
  footstepGain.gain.value = 0.08;
  footstepGain.connect(masterGain);
}

function playFootstep() {
  if (!audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'triangle';
  osc.frequency.value = 80 + Math.random() * 60;
  gain.gain.setValueAtTime(0.06 + Math.random() * 0.03, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.08);
  osc.connect(gain);
  gain.connect(masterGain || audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.1);
}

function playInteractSound() {
  if (!audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'sine';
  osc.frequency.value = 600;
  osc.frequency.exponentialRampToValueAtTime(800, audioCtx.currentTime + 0.06);
  gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.12);
  osc.connect(gain);
  gain.connect(masterGain || audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.15);
}

// ═══════════════════════════════════════════════════
// ── NARRATOR SYSTEM (existing text overlay)
// ═══════════════════════════════════════════════════

const narratorEl = document.getElementById('narrator');
let narratorTimeout = null;
const visitedRooms = new Set();

const NARRATOR_LINES = {
  'Central Hub': "You find yourself at the center of everything. Four corridors branch outward — each one leading somewhere that matters.",
  'AI Systems Lab': "The AI Systems Lab. This is where thought happens, or at least, where the machinery that produces something resembling thought is kept carefully maintained.",
  'Built Tools Workshop': "The workshop. Every tool here was built by hand — reverse-engineered from something that already existed, then rebuilt from scratch. Because that's how you learn what something really does.",
  'Analysis Lab': "The Analysis Lab. Ghidra, Frida, Wireshark — the instruments of understanding. Nothing passes through this workspace without being understood first.",
  'Scripts & Automation': "Scripts and automation. The quiet workers. They do the tedious things reliably so you can do the interesting things freely.",
};

function narratorSpeak(text) {
  if (narratorTimeout) clearTimeout(narratorTimeout);
  narratorEl.textContent = text;
  narratorEl.classList.add('visible');
  narratorTimeout = setTimeout(() => {
    narratorEl.classList.remove('visible');
  }, 6000);
}

function checkRoomNarration(roomName) {
  if (visitedRooms.has(roomName)) return;
  if (!NARRATOR_LINES[roomName]) return;
  visitedRooms.add(roomName);
  setTimeout(() => narratorSpeak(NARRATOR_LINES[roomName]), 800);
}

// ═══════════════════════════════════════════════════
// ── VOICE NARRATION SYSTEM (new - proximity based)
// ═══════════════════════════════════════════════════

let currentVoiceRoom = null;
let voiceDelayTimer = null;
let currentVoiceAudio = null;
let ttsSpeaking = false;

// Mapping of room names to potential audio element IDs (fallback to TTS if no element found)
const ROOM_VOICE_IDS = {
  'Central Hub': 'voice-central-hub',
  'AI Systems Lab': 'voice-ai-systems',
  'Built Tools Workshop': 'voice-built-tools',
  'Analysis Lab': 'voice-analysis',
  'Scripts & Automation': 'voice-scripts',
  'North Corridor': 'voice-north-corridor',
  'South Corridor': 'voice-south-corridor',
  'East Corridor': 'voice-east-corridor',
  'West Corridor': 'voice-west-corridor'
};

function stopVoiceNarration() {
  if (voiceDelayTimer) {
    clearTimeout(voiceDelayTimer);
    voiceDelayTimer = null;
  }
  if (currentVoiceAudio) {
    currentVoiceAudio.pause();
    currentVoiceAudio.currentTime = 0;
    currentVoiceAudio = null;
  }
  if ('speechSynthesis' in window && ttsSpeaking) {
    window.speechSynthesis.cancel();
    ttsSpeaking = false;
  }
  currentVoiceRoom = null;
}

function _speakRoomFallback(roomName) {
  if ('speechSynthesis' in window && NARRATOR_LINES[roomName]) {
    const utter = new SpeechSynthesisUtterance(NARRATOR_LINES[roomName]);
    utter.rate = 1.0;
    utter.pitch = 1.0;
    utter.onend = () => {
      ttsSpeaking = false;
      currentVoiceRoom = null;
    };
    ttsSpeaking = true;
    window.speechSynthesis.speak(utter);
  }
}

function playVoiceForRoom(roomName) {
  // Prefer pre-recorded audio tag when present & playable; fall back cleanly to TTS.
  const audioId = ROOM_VOICE_IDS[roomName];
  const audioEl = audioId ? document.getElementById(audioId) : null;

  if (audioEl && audioEl.getAttribute('src')) {
    currentVoiceAudio = audioEl;
    audioEl.currentTime = 0;
    audioEl.onended = () => {
      currentVoiceAudio = null;
      currentVoiceRoom = null;
    };
    const p = audioEl.play();
    if (p && typeof p.catch === 'function') {
      p.catch(() => {
        if (currentVoiceAudio === audioEl) currentVoiceAudio = null;
        _speakRoomFallback(roomName);
      });
    }
    return;
  }

  _speakRoomFallback(roomName);
}

// Called whenever room changes (with up to 1s delay)
function handleVoiceRoomChange(nextRoomName) {
  if (currentVoiceRoom === nextRoomName) return;

  // Leaving current area: stop any pending or playing narration
  stopVoiceNarration();

  if (!nextRoomName || (!ROOM_VOICE_IDS[nextRoomName] && !NARRATOR_LINES[nextRoomName])) {
    return;
  }

  currentVoiceRoom = nextRoomName;

  // Start after up to 1 second; only if still in this room
  voiceDelayTimer = setTimeout(() => {
    if (currentVoiceRoom === nextRoomName) {
      playVoiceForRoom(nextRoomName);
    }
  }, 1000);
}

// ═══════════════════════════════════════════════════
// ── PLAYER / FPS CONTROLS
// ═══════════════════════════════════════════════════

function initControls() {
  controls = new PointerLockControls(camera, document.body);

  const lockScreen = document.getElementById('lock-screen');
  const crosshair = document.getElementById('crosshair');
  const hud = document.getElementById('hud');

  lockScreen.addEventListener('click', (e) => {
    if (e.target && e.target.closest && e.target.closest('.ls-actions, .ls-gp-hint')) return;
    if (typeof currentMode !== 'undefined' && currentMode !== 'fps') return;
    if (isAnyModalOpen()) return;
    controls.lock();
  });

  // Safety recovery: if somehow in unlocked FPS mode with no modal & no lock screen, clicking the canvas re-shows it.
  if (renderer && renderer.domElement) {
    renderer.domElement.addEventListener('click', () => {
      if (typeof currentMode !== 'undefined' && currentMode !== 'fps') return;
      if (gamepadActive && !controls.isLocked && !isAnyModalOpen()) {
        gamepadActive = false;
        crosshair.classList.remove('visible');
        lockScreen.classList.remove('hidden');
        return;
      }
      if (!controls.isLocked && !isAnyModalOpen() && !(sageBrowser && sageBrowser.isAnimatingCamera()) && lockScreen.classList.contains('hidden')) {
        lockScreen.classList.remove('hidden');
      }
    });
  }

  controls.addEventListener('lock', () => {
    // Suppress FPS HUD reveal when not in FPS mode (e.g. during galaxy transition).
    if (typeof currentMode !== 'undefined' && currentMode !== 'fps') return;
    gamepadActive = false;
    lockScreen.classList.add('hidden');
    crosshair.classList.add('visible');
    hud.classList.add('visible');
    if (!audioCtx) initAudio();
    else if (audioCtx.state === 'suspended') audioCtx.resume();
  });

  controls.addEventListener('unlock', () => {
    // Don't re-show FPS lock screen when we're in/entering galaxy mode or using gamepad FPS.
    if (typeof currentMode !== 'undefined' && currentMode !== 'fps') return;
    if (gamepadActive && !isAnyModalOpen()) {
      crosshair.classList.add('visible');
      return;
    }
    if (!isAnyModalOpen()) {
      lockScreen.classList.remove('hidden');
    }
    crosshair.classList.remove('visible');
    document.body.style.cursor = 'default';
  });

  // Keyboard (rebind-aware via window.__artemis_keymap)
  function _resolveAction(code) {
    const km = window.__artemis_keymap || {};
    if (km[code]) return km[code];
    switch (code) {
      case 'KeyW': case 'ArrowUp':    return 'forward';
      case 'KeyS': case 'ArrowDown':  return 'backward';
      case 'KeyA': case 'ArrowLeft':  return 'left';
      case 'KeyD': case 'ArrowRight': return 'right';
      case 'ShiftLeft': case 'ShiftRight': return 'sprint';
      case 'KeyE': return 'interact';
      case 'Escape': return 'escape';
      default: return null;
    }
  }

  document.addEventListener('keydown', (e) => {
    if (window.__artemis_consume_keys) return;
    _setInputHintMode('keyboard');
    const tag = (e.target && e.target.tagName) || '';
    const inText = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(e.target && e.target.isContentEditable);
    const action = _resolveAction(e.code);
    if (action === 'escape') {
      if (_closeTopModal()) { e.preventDefault(); return; }
      if (gamepadActive && currentMode === 'fps') {
        gamepadActive = false;
        crosshair.classList.remove('visible');
        lockScreen.classList.remove('hidden');
        e.preventDefault();
      }
      return;
    }
    if (!inText && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
      if ((e.code === 'KeyG' || e.code === 'Tab') && currentMode === 'fps') {
        if (directoryOpen) { e.preventDefault(); closeDirectory(); return; }
        if (!isAnyModalOpen()) { e.preventDefault(); openDirectory(); return; }
      }
      if (e.code === 'KeyB' && currentMode === 'fps' && !isAnyModalOpen()) {
        e.preventDefault();
        openSageMonitorAnywhere();
        return;
      }
      if (currentMode === 'fps' && !isAnyModalOpen() && /^Digit[1-7]$/.test(e.code)) {
        const idx = Number(e.code.slice(5)) - 1;
        const targetId = CELL_ORDER[idx];
        if (targetId && worldManager) {
          e.preventDefault();
          worldManager.goTo(targetId, { transition: 'fast-travel' });
          return;
        }
      }
    }
    if ((typeof currentMode !== 'undefined' && currentMode !== 'fps') || isAnyModalOpen()) return;
    switch (action) {
      case 'forward':  moveState.forward  = true; break;
      case 'backward': moveState.backward = true; break;
      case 'left':     moveState.left     = true; break;
      case 'right':    moveState.right    = true; break;
      case 'sprint':   moveState.sprint   = true; break;
      case 'interact': handleInteract();          break;
    }
  });

  document.addEventListener('keyup', (e) => {
    if (window.__artemis_consume_keys) return;
    const action = _resolveAction(e.code);
    switch (action) {
      case 'forward':  moveState.forward  = false; break;
      case 'backward': moveState.backward = false; break;
      case 'left':     moveState.left     = false; break;
      case 'right':    moveState.right    = false; break;
      case 'sprint':   moveState.sprint   = false; break;
    }
  });

  scene.add(controls.object);
}

function testCollision(pos) {
  const r = CFG.PLAYER_RADIUS;
  const playerBox = new THREE.Box3(
    new THREE.Vector3(pos.x - r, 0, pos.z - r),
    new THREE.Vector3(pos.x + r, CFG.EYE_H + 0.2, pos.z + r)
  );
  for (const box of collisionBoxes) {
    if (playerBox.intersectsBox(box)) return true;
  }
  return false;
}

function updateMovement(delta) {
  if (!_isFpsInputActive()) return;

  const gp = gamepadCtrl ? gamepadCtrl.getFpsFrame() : { moveX: 0, moveY: 0, lookX: 0, lookY: 0, sprint: 0, aimZoom: 0 };

  // Keyboard digital vector (normalized) + Xbox Left Stick analog vector (clamped to unit disc)
  let kbZ = Number(moveState.forward) - Number(moveState.backward);
  let kbX = Number(moveState.right) - Number(moveState.left);
  const kbLen = Math.hypot(kbX, kbZ);
  if (kbLen > 0) { kbX /= kbLen; kbZ /= kbLen; }

  let inX = kbX + gp.moveX;
  let inZ = kbZ - gp.moveY; // Left stick up is -1 -> forward (+1)
  const inLen = Math.hypot(inX, inZ);
  if (inLen > 1) { inX /= inLen; inZ /= inLen; }

  const sprintFactor = moveState.sprint ? 1.0 : gp.sprint;
  const crouchFactor = verticalState.crouched ? 0.56 : 1.0;
  const speed = CFG.MOVE_SPEED * (1 + (CFG.SPRINT_MULT - 1) * sprintFactor) * crouchFactor;
  const damping = 10;

  // Frame-rate-independent exponential velocity smoothing toward target m/s
  const targetVx = -inX * speed;
  const targetVz = -inZ * speed;
  const blend = Math.min(1, damping * delta);
  velocity.x += (targetVx - velocity.x) * blend;
  velocity.z += (targetVz - velocity.z) * blend;

  // Get horizontal movement basis in world space
  const forward = new THREE.Vector3();
  camera.getWorldDirection(forward);
  forward.y = 0;
  if (forward.lengthSq() < 1e-6) forward.set(0, 0, -1);
  else forward.normalize();
  const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

  const moveX = right.x * (-velocity.x * delta) + forward.x * (-velocity.z * delta);
  const moveZ = right.z * (-velocity.x * delta) + forward.z * (-velocity.z * delta);

  // Smooth vertical eye offset (crouch / jump; extensible for future physical mobile sensors)
  const vert = stepVerticalMotion(verticalState, delta);
  if (vert.landed) {
    if (audioCtx && audioCtx.state === 'running') playFootstep();
    if (gamepadCtrl) gamepadCtrl.rumble(28, 0.14, 0.08);
  }

  if (worldManager) {
    worldManager.resolveMove(camera, moveX, moveZ, CFG.PLAYER_RADIUS, delta, vert.eyeOffset);
  } else {
    const newPos = camera.position.clone();
    newPos.x += moveX;
    if (!testCollision(newPos)) camera.position.x = newPos.x;
    newPos.copy(camera.position);
    newPos.z += moveZ;
    if (!testCollision(newPos)) camera.position.z = newPos.z;
    camera.position.y = CFG.EYE_H + vert.eyeOffset;
  }

  // Smooth LT precision aim FOV zoom (skipped during cell transitions)
  if (worldManager && !worldManager.isTransitioning()) {
    const targetZoom = gp.aimZoom || 0;
    if (Math.abs(targetZoom - _gpAimZoom) > 0.002) {
      _gpAimZoom += (targetZoom - _gpAimZoom) * Math.min(1, delta * 12);
      const baseFov = Number(_gm_currentSettings().fov) || 75;
      camera.fov = Math.max(42, baseFov - _gpAimZoom * 12);
      camera.updateProjectionMatrix();
    }
  }

  // Footstep sounds (suppressed while airborne or gently crept)
  const isMoving = inLen > 0.14 && verticalState.grounded;
  if (isMoving && _isFpsInputActive()) {
    const stepInterval = sprintFactor > 0.35 ? SPRINT_STEP_INTERVAL : (verticalState.crouched ? STEP_INTERVAL * 1.45 : STEP_INTERVAL);
    stepTimer += delta;
    if (stepTimer >= stepInterval) {
      playFootstep();
      stepTimer = 0;
    }
  } else {
    stepTimer = STEP_INTERVAL * 0.8; // Reset near trigger for immediate step on move
  }

  // Room detection (handled per-cell by worldManager in v3)
  if (!worldManager) detectRoom();
}

function detectRoom() {
  const px = camera.position.x, pz = camera.position.z;
  let foundRoom = null;

  for (const zone of roomZones) {
    if (px >= zone.x1 && px <= zone.x2 && pz >= zone.z1 && pz <= zone.z2) {
      foundRoom = zone.name;
      if (currentRoom !== zone.name) {
        currentRoom = zone.name;
        document.getElementById('room-name').textContent = zone.name;
        checkRoomNarration(zone.name);
        handleVoiceRoomChange(zone.name); // NEW: trigger voice narrator
      }
      return;
    }
  }

  // Outside all defined zones
  if (currentRoom !== null) {
    currentRoom = null;
    document.getElementById('room-name').textContent = '';
    handleVoiceRoomChange(null); // NEW: stop or reset voice when leaving
  }
}

// ═══════════════════════════════════════════════════
// ── INTERACTION SYSTEM
// ═══════════════════════════════════════════════════

let aimedObject = null;
const interactPrompt = document.getElementById('interact-prompt');

function updateAimDetection() {
  if (!_isFpsInputActive() || (worldManager && worldManager.isTransitioning())) {
    if (aimedObject) { aimedObject = null; interactPrompt.classList.remove('visible'); }
    return;
  }

  raycaster.setFromCamera(new THREE.Vector2(0,0), camera);
  const intersects = raycaster.intersectObjects(interactiveObjects, true);

  if (intersects.length > 0) {
    const obj = intersects[0].object;
    const ud = obj.userData || {};
    const maxDist = ud.interactDist || CFG.INTERACT_DIST;
    if (intersects[0].distance <= maxDist && (ud.type || ud.toolId)) {
      const tool = ud.toolId ? TOOLS[ud.toolId] : null;
      const label = ud.label || (tool ? tool.name : ud.toolId || 'Interact');
      const keyTag = inputHintMode === 'gamepad' ? 'A' : (gamepadCtrl && gamepadCtrl.isConnected() ? 'E / A' : 'E');
      const text = `Press ${keyTag} — ${label}`;
      if (aimedObject !== obj || interactPrompt.textContent !== text) {
        aimedObject = obj;
        interactPrompt.textContent = text;
        interactPrompt.classList.add('visible');
      }
      return;
    }
  }
  if (aimedObject) {
    aimedObject = null;
    interactPrompt.classList.remove('visible');
  }
}

function handleInteract() {
  if (!aimedObject) return;
  const ud = aimedObject.userData || {};
  switch (ud.type) {
    case 'sage-browser':
      openSageMonitorAnywhere();
      return;
    case 'portal':
      playInteractSound();
      if (worldManager) {
        worldManager.goTo(ud.target, {
          transition: ud.transition || 'door',
          spawnPos: ud.spawnPos,
          spawnYaw: ud.spawnYaw,
          mood: ud.mood,
        });
      }
      return;
    case 'elevator':
      playInteractSound();
      if (worldManager) worldManager.openElevatorPicker();
      return;
    case 'open-directory':
      playInteractSound();
      openDirectory();
      return;
    case 'open-worlds':
      playInteractSound();
      openWorldsModal();
      return;
    case 'open-observatory':
      playInteractSound();
      openDrawer('observatory', ud.tab || 'observatory');
      return;
    case 'open-audio':
      playInteractSound();
      openDrawer('audio');
      return;
    case 'open-dataset':
      playInteractSound();
      openDatasetPanel();
      return;
    case 'enter-galaxy':
      playInteractSound();
      if (typeof window.enterGalaxyMode === 'function') window.enterGalaxyMode();
      return;
    case 'cycle-mood':
      playInteractSound();
      if (worldManager) worldManager.cycleMood();
      return;
    case 'tms-pulse':
      playInteractSound();
      triggerTmsPulse();
      return;
    case 'toggle-train':
      playInteractSound();
      toggleTraining();
      return;
    case 'emergency-stop':
      playInteractSound();
      triggerEmergencyStop();
      return;
  }
  if (ud.toolId) {
    playInteractSound();
    openToolPanel(ud.toolId);
  }
}

// ═══════════════════════════════════════════════════
// ── TOOL PANEL (UI)
// ═══════════════════════════════════════════════════

function openToolPanel(toolId) {
  const tool = TOOLS[toolId];
  if (!tool) return;

  toolPanelOpen = true;
  controls.unlock();

  document.getElementById('tp-title').textContent = tool.name;

  const body = document.getElementById('tp-body');
  body.innerHTML = '';

  // Description
  const desc = document.createElement('div');
  desc.className = 'tp-desc';
  desc.textContent = tool.desc;
  body.appendChild(desc);

  // Tags
  if (tool.tags.length) {
    const section = document.createElement('div');
    section.className = 'tp-section';
    section.innerHTML = '<div class="tp-section-label">Stack</div>';
    const tags = document.createElement('div');
    tags.className = 'tp-tags';
    tool.tags.forEach(t => {
      const tag = document.createElement('span');
      tag.className = 'tp-tag';
      tag.textContent = t;
      tags.appendChild(tag);
    });
    section.appendChild(tags);
    body.appendChild(section);
  }

  // Status
  const status = document.createElement('div');
  status.className = 'tp-status';
  status.innerHTML = `<div class="tp-status-dot ${runningTools[toolId] ? 'running' : ''}"></div>
    <span>${runningTools[toolId] ? 'Running' : 'Stopped'}</span>`;
  body.appendChild(status);

  // Actions (avoid noisy 404s when running standalone server.py without dashboard_server.py)
  const actions = document.createElement('div');
  actions.className = 'tp-actions';
  if (tool.hasLaunch && backendHasLauncher) {
    const launchBtn = document.createElement('button');
    launchBtn.className = 'tp-btn launch';
    launchBtn.textContent = '▶ Launch';
    launchBtn.onclick = () => launchTool(toolId);
    actions.appendChild(launchBtn);

    const stopBtn = document.createElement('button');
    stopBtn.className = 'tp-btn stop';
    stopBtn.textContent = '■ Stop';
    stopBtn.onclick = () => stopTool(toolId);
    actions.appendChild(stopBtn);

    const outputBtn = document.createElement('button');
    outputBtn.className = 'tp-btn';
    outputBtn.textContent = '🖥 Output';
    outputBtn.onclick = () => viewOutput(toolId);
    actions.appendChild(outputBtn);
  }
  if (tool.drawer === 'observatory' || toolId === 'neural-sim') {
    const obsBtn = document.createElement('button');
    obsBtn.className = 'tp-btn launch';
    obsBtn.textContent = '◈ Open Observatory';
    obsBtn.onclick = () => { closeToolPanel(); openDrawer('observatory', 'observatory'); };
    actions.appendChild(obsBtn);
  }
  if (tool.drawer === 'audio' || toolId === 'neural-sim') {
    const audBtn = document.createElement('button');
    audBtn.className = 'tp-btn';
    audBtn.textContent = '◉ Audio Dream Lab';
    audBtn.onclick = () => { closeToolPanel(); openDrawer('audio'); };
    actions.appendChild(audBtn);
  }
  if (tool.url && toolId !== 'neural-sim') {
    const webBtn = document.createElement('button');
    webBtn.className = 'tp-btn';
    webBtn.textContent = '↗ Open';
    webBtn.onclick = () => window.open(tool.url, '_blank', 'noopener');
    actions.appendChild(webBtn);
  }
  if (toolId === 'artemis') {
    const sageBtn = document.createElement('button');
    sageBtn.className = 'tp-btn launch';
    sageBtn.textContent = '◎ Sage Monitor (B)';
    sageBtn.onclick = () => { closeToolPanel(); openSageMonitorAnywhere(); };
    actions.appendChild(sageBtn);
  }
  if (actions.children.length) body.appendChild(actions);

  if (tool.hasLaunch && !backendHasLauncher && toolId !== 'neural-sim') {
    const note = document.createElement('div');
    note.className = 'tp-note';
    note.textContent = 'Standalone Neural-Sim mode — inspection view. Start dashboard_server.py to spawn external local processes.';
    body.appendChild(note);
  }

  document.getElementById('lock-screen')?.classList.add('hidden');
  document.getElementById('tool-panel').classList.add('open');
  document.body.style.cursor = 'default';
}

function closeToolPanel() {
  toolPanelOpen = false;
  document.getElementById('tool-panel').classList.remove('open');
  document.body.style.cursor = 'default';
  _maybeShowLockScreen();
}

// ═══════════════════════════════════════════════════
// ── API INTEGRATION
// ═══════════════════════════════════════════════════

async function checkBackend() {
  try {
    const resp = await fetch(`${API}/api/status`, { signal: AbortSignal.timeout(3000) });
    if (resp.ok) {
      backendOk = true;
      document.getElementById('status-dot').classList.add('ok');
      const data = await resp.json();
      backendHasLauncher = Boolean(data.tools && typeof data.tools === 'object');
      runningTools['neural-sim'] = true;
      // Update running status
      if (backendHasLauncher) {
        for (const [id, info] of Object.entries(data.tools)) {
          runningTools[id] = Boolean(info && info.running);
        }
      }
      refreshMonitors();
    }
  } catch {
    backendOk = false;
    document.getElementById('status-dot').classList.remove('ok');
  }
}

async function launchTool(id) {
  try {
    const r = await fetch(`${API}/api/launch`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({tool_id: id})
    });
    if (r.ok) {
      runningTools[id] = true;
      showToast(`${TOOLS[id]?.name || id} launched`, 'success');
      refreshMonitors();
      openToolPanel(id); // Refresh panel
    } else if (r.status === 404) {
      showToast('Process launcher requires running dashboard_server.py (standalone Neural-Sim is already running).', 'info');
    } else {
      const d = await r.json().catch(() => ({}));
      showToast(d.detail || 'Launch failed', 'error');
    }
  } catch(e) { showToast(`Error: ${e.message}`, 'error'); }
}

async function stopTool(id) {
  try {
    const r = await fetch(`${API}/api/stop`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({tool_id: id})
    });
    if (r.ok) {
      runningTools[id] = false;
      showToast(`${TOOLS[id]?.name || id} stopped`, 'success');
      refreshMonitors();
      openToolPanel(id);
    } else if (r.status === 404) {
      showToast('Process stop requires running dashboard_server.py.', 'info');
    } else {
      const d = await r.json().catch(() => ({}));
      showToast(d.detail || 'Stop failed', 'error');
    }
  } catch(e) { showToast(`Error: ${e.message}`, 'error'); }
}

async function viewOutput(id) {
  const modal = document.getElementById('output-modal');
  const content = document.getElementById('output-content');
  document.getElementById('output-title').textContent = `${TOOLS[id]?.name || id} — Output`;

  outputModalOpen = true;
  document.getElementById('lock-screen')?.classList.add('hidden');
  content.textContent = 'Loading...';
  modal.classList.add('open');

  try {
    const r = await fetch(`${API}/api/output/${id}`);
    if (r.ok) {
      const d = await r.json();
      content.textContent = d.output || '(no output)';
    } else if (r.status === 404) {
      content.textContent = 'Live process logs are only available when running the full dashboard_server.py launcher.';
    } else {
      content.textContent = '(failed to fetch output)';
    }
  } catch(e) {
    content.textContent = `Error: ${e.message}`;
  }
}

function closeOutputModal() {
  outputModalOpen = false;
  document.getElementById('output-modal').classList.remove('open');
  _maybeShowLockScreen();
}

function refreshMonitors() {
  for (const [toolId, mesh] of Object.entries(monitorMeshes)) {
    const newTex = monitorTexture(toolId);
    mesh.material.map = newTex;
    mesh.material.emissiveMap = newTex;
    mesh.material.needsUpdate = true;
  }
  if (worldManager && typeof worldManager.refreshToolScreens === 'function') {
    worldManager.refreshToolScreens();
  }
}

function showToast(msg, type='info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = msg;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

// ═══════════════════════════════════════════════════
// ── POST-PROCESSING
// ═══════════════════════════════════════════════════

function initPostProcessing() {
  composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.15,  // strength (subtle)
    0.8,   // radius
    0.85   // threshold (only bright things bloom)
  );
  bloomPassRef = bloomPass;
  composer.addPass(bloomPass);
}

// ═══════════════════════════════════════════════════
// ── INIT
// ═══════════════════════════════════════════════════

function updateLoadBar(pct) {
  document.getElementById('load-fill').style.width = pct + '%';
}

async function init() {
  clock = new THREE.Clock();
  raycaster = new THREE.Raycaster();

  // Scene
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1a1a1a);
  scene.fog = new THREE.Fog(0x1a1a1a, 15, 35);

  // Camera — far clip extended to 2000 for galaxy mode
  camera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.05, 2000);
  camera.position.set(0, CFG.EYE_H, 0);

  // Renderer
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = false; // v3 uses lean PBR + emissive/HDR lighting (0 full-scene shadow pass)
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:0;display:block;';
  document.body.appendChild(renderer.domElement);

  updateLoadBar(12);

  // Persistent CoreShell root (reparented cleanly by fileGalaxy.init() when entering Galaxy Mode)
  worldRoot = new THREE.Group();
  worldRoot.name = 'CoreShell_WorldRoot';
  scene.add(worldRoot);

  brainRig = new THREE.Group();
  brainRig.name = 'CoreShell_BrainRig';
  brainRig.visible = false;
  worldRoot.add(brainRig);

  updateLoadBar(24);

  // Controls & post-processing (ready before WorldManager pre-compiles shaders)
  initControls();
  initPostProcessing();
  updateLoadBar(38);

  // Persistent Sage 3-channel standalone wall monitor (lives inside CoreShell, survives cell swaps)
  sageBrowser = createSageBrowserMonitor({
    apiBase: API,
    getScene: () => scene,
    getParent: () => worldRoot,
    getCamera: () => camera,
    getRenderer: () => renderer,
    getControls: () => controls,
    interactiveObjects,
    moveState,
    getMode: () => currentMode,
    showToast,
    playInteractSound,
    onClosed: _maybeShowLockScreen,
  });
  sageBrowser.init();
  window.openSageBrowser = openSageMonitorAnywhere;
  window.closeSageBrowser = (opts) => { if (sageBrowser) sageBrowser.close(opts); };
  updateLoadBar(52);

  // Single-cell WorldManager (only 1 cell resident in VRAM at a time)
  worldManager = createWorldManager({
    apiBase: API,
    getScene: () => scene,
    getRenderer: () => renderer,
    getCamera: () => camera,
    getControls: () => controls,
    getBloomPass: () => bloomPassRef,
    getSageBrowser: () => sageBrowser,
    getBrainRig: () => brainRig,
    getTools: () => TOOLS,
    getRunningTools: () => runningTools,
    getState: () => ({
      ai: latestAiData,
      bio: latestBioData,
      selfModLog,
      backendOk,
      trainingActive,
      runningTools,
    }),
    getAudio: () => ({
      audioCtx: typeof audioCtx !== 'undefined' ? audioCtx : null,
      masterGain: typeof masterGain !== 'undefined' ? masterGain : null,
    }),
    interactiveObjects,
    worldRoot,
    closeAllModals: _closeAllOverlays,
    showToast,
    onCellChanged: _handleCellChanged,
    onAfterElevator: _maybeShowLockScreen,
    getTransitionPref: () => _gm_currentSettings().transitionStyle || 'auto',
    getBaseFov: () => _gm_currentSettings().fov || 72,
    getMasterVolume: () => {
      const s = _gm_currentSettings();
      return s.mute ? 0 : Math.max(0, Math.min(1, Number(s.master)));
    },
  });

  // Expose public streaming handle for debugging, Sage automation, and tests
  window.artemisWorlds = {
    goTo: (id, opts) => worldManager.goTo(id, opts),
    getActiveCellId: () => worldManager.getActiveCellId(),
    getStats: () => worldManager.getStats(),
    getWorldsList: () => worldManager.getWorldsList(),
    cycleMood: (dir) => worldManager.cycleMood(dir),
    setMood: (m) => worldManager.setMood(m),
    openDirectory,
    openWorldsModal,
    openElevatorPicker: () => worldManager.openElevatorPicker(),
    openDrawer,
    closeDrawer,
    refresh: () => worldManager.refreshWorldsIndex(),
  };

  // Discover optional drop-in Sketchfab GLB packs before loading the first cell (zero 404 probes)
  await worldManager.refreshWorldsIndex();
  updateLoadBar(68);

  // Event listeners & backend health polling
  window.addEventListener('resize', onResize);
  checkBackend();
  setInterval(checkBackend, 8000);

  // Mount persistent dual-brain rig (hidden outside Neural Observatory to save GPU)
  visitedRooms.clear();
  try { initBrainClouds(); } catch (e) { console.warn('[3d] initBrainClouds failed', e); }
  try { buildNeuralHUD(); } catch (e) { console.warn('[3d] buildNeuralHUD failed', e); }
  try { buildSelfModLog(); } catch (e) { console.warn('[3d] buildSelfModLog failed', e); }
  updateLoadBar(82);

  // Stream initial WorldCell (?cell=<id>&mood=<mood>, default central-atrium)
  const params = new URLSearchParams(window.location.search);
  const reqCell = params.get('cell');
  const initialCell = (reqCell && validateCellId(reqCell)) ? reqCell : DEFAULT_CELL_ID;
  const initialMood = params.get('mood') || undefined;
  const loaded = await worldManager.goTo(initialCell, { transition: 'instant', mood: initialMood });
  if (!loaded && initialCell !== DEFAULT_CELL_ID) {
    await worldManager.goTo(DEFAULT_CELL_ID, { transition: 'instant' });
  }
  updateLoadBar(94);

  // Microsoft Xbox One / Standard Gamepad API controller driver (alongside KB/mouse)
  gamepadCtrl = createGamepadControls({
    getSettings: _gm_currentSettings,
    getMode: () => currentMode,
    isLocked: () => Boolean(controls && controls.isLocked),
    isGamepadActive: () => gamepadActive,
    isTransitioning: () => Boolean(worldManager && worldManager.isTransitioning()),
    isSageOpen: () => Boolean(sageBrowser && (sageBrowser.isOpen() || sageBrowser.isAnimatingCamera())),
    getSageBrowser: () => sageBrowser,
    getFileGalaxy: () => fileGalaxy,
    isAimingInteract: () => Boolean(aimedObject),
    onEnterGamepadFps: () => {
      gamepadActive = true;
      document.getElementById('lock-screen')?.classList.add('hidden');
      document.getElementById('crosshair')?.classList.add('visible');
      document.getElementById('hud')?.classList.add('visible');
      if (!audioCtx) { try { initAudio(); } catch {} }
      else if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      _setInputHintMode('gamepad');
    },
    onInteract: () => { handleInteract(); },
    onJump: () => {
      const res = stepVerticalMotion(verticalState, 0, { jumpPressed: true });
      if (res.jumped && gamepadCtrl) gamepadCtrl.rumble(20, 0.1, 0.04);
    },
    onCrouchToggle: () => {
      stepVerticalMotion(verticalState, 0, { crouchToggled: true });
    },
    onStandUp: () => {
      if (!verticalState.crouched) return false;
      stepVerticalMotion(verticalState, 0, { standPressed: true });
      return true;
    },
    onToggleDirectory: () => { if (directoryOpen) closeDirectory(); else openDirectory(); },
    onToggleMenu: () => { toggleMenu(); },
    onOpenSage: () => { openSageMonitorAnywhere(); },
    onToggleGalaxy: () => {
      if (currentMode === 'galaxy' && typeof window.exitGalaxyMode === 'function') window.exitGalaxyMode();
      else if (currentMode === 'fps' && typeof window.enterGalaxyMode === 'function') window.enterGalaxyMode();
    },
    onToggleDrawer: () => { if (drawerOpen) closeDrawer(); else openDrawer('observatory', 'observatory'); },
    onOpenWorlds: () => { openWorldsModal(); },
    onCycleMood: (dir) => { if (worldManager) worldManager.cycleMood(dir); },
    onCloseTopModal: _closeTopModal,
    onFpsInput: _applyGamepadLook,
    onConnectionChange: (info) => {
      _refreshGamepadUI();
      if (info) {
        showToast(`${info.label} connected`, 'success');
      } else {
        if (gamepadActive && currentMode === 'fps' && !controls.isLocked && !isAnyModalOpen()) {
          gamepadActive = false;
          _maybeShowLockScreen();
        }
        _setInputHintMode('keyboard');
        showToast('Controller disconnected', 'info');
      }
    },
    onInputActivity: () => _setInputHintMode('gamepad'),
    onBlocked: (msg) => {
      _gpBlockedMsg = msg;
      _refreshGamepadUI();
      showToast(msg, 'info');
    },
  });
  _refreshGamepadUI();
  window.artemisGamepad = gamepadCtrl;

  // Bind File Galaxy AFTER worldRoot is populated so it captures the entire CoreShell cleanly
  showDatasetUploadBtn();
  initGalaxyScaffolding();
  document.getElementById('hud')?.classList.add('visible');

  updateLoadBar(100);
  await new Promise(r => setTimeout(r, 180));
  document.getElementById('loading').classList.add('done');
  document.getElementById('lock-screen').classList.remove('hidden');

  // Render loop
  animate();
}

// ═══════════════════════════════════════════════════
// ── ANIMATION LOOP
// ═══════════════════════════════════════════════════

function animate() {
  requestAnimationFrame(animate);

  const delta = Math.min(clock.getDelta(), 0.05); // Cap delta to prevent tunneling
  const time = performance.now() * 0.001;

  if (gamepadCtrl) {
    gamepadCtrl.update(delta);
    const gmEl = document.getElementById('game-menu');
    if (gmEl && gmEl.classList.contains('open')) {
      const nowMs = performance.now();
      if (nowMs - _gpDiagLastMs >= 100) {
        _gpDiagLastMs = nowMs;
        _renderGamepadDiag();
      }
    }
  }
  if (sageBrowser) sageBrowser.update(delta);

  if (currentMode === 'fps') {
    if (worldManager) worldManager.update(delta, time, aimedObject);
    if (!(sageBrowser && (sageBrowser.isOpen() || sageBrowser.isAnimatingCamera()))
        && !(worldManager && worldManager.isTransitioning())
        && !isAnyModalOpen()) {
      updateMovement(delta);
      updateAimDetection();
    }
  } else if (currentMode === 'galaxy' || currentMode === 'transition') {
    if (fileGalaxy) fileGalaxy.update(delta, time);
  }

  // Cinematic mote burst (only active during transition)
  if (window.__fx_mote_update) window.__fx_mote_update(delta);

  // ── BRAIN ANIMATION (skipped outside Neural Observatory) ────────────────
  if (brainRig && brainRig.visible) {
    animateBrains(time);
    if (typeof brainAnimFrame !== 'undefined' && brainAnimFrame % 60 === 0) {
      renderSelfModLog();
    }
  }

  composer.render();
}

function onResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
  if (fileGalaxy) fileGalaxy.onResize();
}

// ═══════════════════════════════════════════════════════════════════════
// ══ GALAXY MODE (v2 engine in /static/js/file_galaxy.js) ═══════════════
// ═══════════════════════════════════════════════════════════════════════

let currentMode = 'fps'; // 'fps' | 'galaxy' | 'transition'
const fileGalaxy = createFileGalaxy({
  apiBase: API,
  getScene: () => scene,
  getCamera: () => camera,
  getRenderer: () => renderer,
  getComposer: () => composer,
  getControls: () => controls,
  getAudio: () => ({
    audioCtx: typeof audioCtx !== 'undefined' ? audioCtx : null,
    masterGain: typeof masterGain !== 'undefined' ? masterGain : null,
    ambientGain: typeof ambientGain !== 'undefined' ? ambientGain : null,
  }),
  getMode: () => currentMode,
  setMode: (m) => {
    currentMode = m;
    if (m === 'fps') {
      if (worldManager) worldManager.restoreEnvForFps();
      _maybeShowLockScreen();
    }
    if (sageBrowser) sageBrowser.syncQuality();
  },
  isAnyModalOpen,
  closeAllModals: _closeAllOverlays,
  showToast,
});

function initGalaxyScaffolding() {
  fileGalaxy.init();
}

// Start
(async () => {
  await init();
})();

// ═══════════════════════════════════════════════════
// ── GAME MENU (M key)
// ═══════════════════════════════════════════════════
const GM_KEY = 'artemis.settings.v1';
const GM_DEFAULT_KEYS = {
  forward:  'KeyW',
  backward: 'KeyS',
  left:     'KeyA',
  right:    'KeyD',
  sprint:   'ShiftLeft',
  interact: 'KeyE',
};
const GM_DEFAULTS = {
  master: 1.0,
  mute: false,
  brightness: 1.0,
  fov: 75,
  walkSpeed: CFG.MOVE_SPEED,
  sprintMult: CFG.SPRINT_MULT,
  mouseSens: 1.0,
  transitionStyle: 'auto',
  gpLookSens: GAMEPAD_DEFAULTS.lookSens,
  gpDeadzone: GAMEPAD_DEFAULTS.deadzone,
  gpInvertY: GAMEPAD_DEFAULTS.invertY,
  gpVibration: GAMEPAD_DEFAULTS.vibration,
  keys: { ...GM_DEFAULT_KEYS },
};
let _gm_listening_for = null;

function _gm_loadRaw() {
  try {
    const raw = localStorage.getItem(GM_KEY);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    return { ...GM_DEFAULTS, ...obj, keys: { ...GM_DEFAULT_KEYS, ...(obj.keys || {}) } };
  } catch(e) { return null; }
}

function _gm_buildKeymap(keys) {
  const map = {};
  for (const action of Object.keys(keys)) {
    const code = keys[action];
    if (code) map[code] = action;
  }
  window.__artemis_keymap = map;
}

function _gm_applyToRuntime(s) {
  CFG.MOVE_SPEED  = Number(s.walkSpeed);
  CFG.SPRINT_MULT = Number(s.sprintMult);
  CFG.MOUSE_SENS  = Number(s.mouseSens);
  if (typeof camera !== 'undefined') {
    camera.fov = Number(s.fov);
    camera.updateProjectionMatrix();
  }
  if (typeof controls !== 'undefined' && controls && 'pointerSpeed' in controls) {
    controls.pointerSpeed = Number(s.mouseSens);
  }
  if (typeof renderer !== 'undefined' && renderer) {
    renderer.toneMappingExposure = Number(s.brightness);
  }
  if (window.__artemis_master_gain) {
    window.__artemis_master_gain.gain.value = s.mute ? 0 : Number(s.master);
  }
  document.querySelectorAll('audio').forEach(a => {
    a.volume = s.mute ? 0 : Math.min(1, Number(s.master));
  });
  if (typeof worldManager !== 'undefined' && worldManager && typeof worldManager.syncAudioVolume === 'function') {
    worldManager.syncAudioVolume();
  }
  _gm_buildKeymap(s.keys);
}

function _gm_renderKeybinds(keys) {
  const host = document.getElementById('gm-keybinds');
  if (!host) return;
  host.innerHTML = '';
  const labels = {
    forward: 'Forward', backward: 'Backward', left: 'Strafe Left',
    right: 'Strafe Right', sprint: 'Sprint', interact: 'Interact',
  };
  for (const action of Object.keys(GM_DEFAULT_KEYS)) {
    const row = document.createElement('div');
    row.className = 'gm-keybind-row';
    row.innerHTML = `<span>${labels[action] || action}</span>`;
    const btn = document.createElement('button');
    btn.className = 'gm-key-btn';
    btn.dataset.action = action;
    btn.textContent = (keys[action] || '—').replace(/^Key/, '');
    btn.addEventListener('click', () => _gm_beginRebind(action, btn));
    row.appendChild(btn);
    host.appendChild(row);
  }
}

function _gm_beginRebind(action, btn) {
  document.querySelectorAll('.gm-key-btn.listening').forEach(b => {
    b.classList.remove('listening');
    const a = b.dataset.action;
    const cur = (_gm_currentSettings().keys[a] || '—').replace(/^Key/, '');
    b.textContent = cur;
  });
  _gm_listening_for = action;
  window.__artemis_consume_keys = true;
  btn.classList.add('listening');
  btn.textContent = 'Press a key…';
}

function _gm_currentSettings() {
  return _gm_loadRaw() || { ...GM_DEFAULTS, keys: { ...GM_DEFAULT_KEYS } };
}

function _gm_readUI() {
  const s = _gm_currentSettings();
  const num = (id, def) => Number(document.getElementById(id)?.value ?? def);
  s.master     = num('gm-audio-master',  s.master);
  s.mute       = document.getElementById('gm-audio-mute')?.dataset.muted === '1';
  s.brightness = num('gm-display-bright', s.brightness);
  s.fov        = num('gm-display-fov',    s.fov);
  s.walkSpeed  = num('gm-walk-speed',     s.walkSpeed);
  s.sprintMult = num('gm-sprint-mult',    s.sprintMult);
  s.mouseSens  = num('gm-mouse-sens',     s.mouseSens);
  const trSel  = document.getElementById('gm-transition-style');
  if (trSel && trSel.value) s.transitionStyle = trSel.value;
  s.gpLookSens  = num('gm-gp-sens', s.gpLookSens ?? GAMEPAD_DEFAULTS.lookSens);
  s.gpDeadzone  = num('gm-gp-deadzone', s.gpDeadzone ?? GAMEPAD_DEFAULTS.deadzone);
  const invEl   = document.getElementById('gm-gp-invert-y');
  if (invEl) s.gpInvertY = invEl.dataset.on === '1';
  const vibEl   = document.getElementById('gm-gp-vibration');
  if (vibEl) s.gpVibration = vibEl.dataset.on === '1';
  return s;
}

function _gm_writeUI(s) {
  const set = (id, val) => { const el = document.getElementById(id); if (el) el.value = val; };
  set('gm-audio-master',      s.master);
  set('gm-display-bright',    s.brightness);
  set('gm-display-fov',       s.fov);
  set('gm-walk-speed',        s.walkSpeed);
  set('gm-sprint-mult',       s.sprintMult);
  set('gm-mouse-sens',        s.mouseSens);
  set('gm-transition-style',  s.transitionStyle || 'auto');
  set('gm-gp-sens',           s.gpLookSens ?? GAMEPAD_DEFAULTS.lookSens);
  set('gm-gp-deadzone',       s.gpDeadzone ?? GAMEPAD_DEFAULTS.deadzone);
  const invEl = document.getElementById('gm-gp-invert-y');
  if (invEl) {
    const on = Boolean(s.gpInvertY);
    invEl.dataset.on = on ? '1' : '0';
    invEl.textContent = on ? 'On' : 'Off';
  }
  const vibEl = document.getElementById('gm-gp-vibration');
  if (vibEl) {
    const on = s.gpVibration === undefined ? true : Boolean(s.gpVibration);
    vibEl.dataset.on = on ? '1' : '0';
    vibEl.textContent = on ? 'On' : 'Off';
  }
  const mute = document.getElementById('gm-audio-mute');
  if (mute) {
    mute.dataset.muted = s.mute ? '1' : '0';
    mute.textContent   = s.mute ? 'Unmute' : 'Mute';
  }
  _gm_renderKeybinds(s.keys);
}

function loadSettings() {
  const s = _gm_loadRaw() || { ...GM_DEFAULTS, keys: { ...GM_DEFAULT_KEYS } };
  _gm_writeUI(s);
  _gm_applyToRuntime(s);
  return s;
}

function saveSettings() {
  const s = _gm_readUI();
  localStorage.setItem(GM_KEY, JSON.stringify(s));
  _gm_applyToRuntime(s);
  showToast('Settings saved', 'success');
}

function resetSettings() {
  localStorage.removeItem(GM_KEY);
  loadSettings();
  showToast('Settings reset', 'success');
}

function showMenu() {
  const menu = document.getElementById('game-menu');
  if (!menu) return;
  _refreshGamepadUI();
  menu.classList.add('open');
  menu.setAttribute('aria-hidden', 'false');
  document.getElementById('lock-screen')?.classList.add('hidden');
  document.body.style.cursor = 'default';
  if (document.pointerLockElement) {
    try { document.exitPointerLock(); } catch(e) {}
  }
}

function hideMenu() {
  const menu = document.getElementById('game-menu');
  if (!menu) return;
  menu.classList.remove('open');
  menu.setAttribute('aria-hidden', 'true');
  saveSettings();
  _gm_listening_for = null;
  window.__artemis_consume_keys = false;
  if (gamepadCtrl) gamepadCtrl.clearFocus();
  _maybeShowLockScreen();
}

function toggleMenu() {
  const menu = document.getElementById('game-menu');
  if (menu && menu.classList.contains('open')) hideMenu();
  else showMenu();
}

document.addEventListener('keydown', (e) => {
  if (_gm_listening_for) {
    e.preventDefault();
    e.stopPropagation();
    if (e.code === 'Escape') {
      _gm_listening_for = null;
      window.__artemis_consume_keys = false;
      _gm_renderKeybinds(_gm_currentSettings().keys);
      return;
    }
    const action = _gm_listening_for;
    const s = _gm_readUI();
    s.keys = { ...s.keys, [action]: e.code };
    for (const a of Object.keys(s.keys)) {
      if (a !== action && s.keys[a] === e.code) s.keys[a] = '';
    }
    localStorage.setItem(GM_KEY, JSON.stringify(s));
    _gm_buildKeymap(s.keys);
    _gm_renderKeybinds(s.keys);
    _gm_listening_for = null;
    window.__artemis_consume_keys = false;
    return;
  }
  if (window.__artemis_consume_keys) return;
  if (e.code === 'KeyM' && !e.repeat) {
    const tag = (document.activeElement && document.activeElement.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    e.preventDefault();
    toggleMenu();
  }
}, true);

(function attachMenuHandlers() {
  const $ = (id) => document.getElementById(id);
  const close       = $('gm-close');
  const save        = $('gm-save');
  const reset       = $('gm-reset');
  const mute        = $('gm-audio-mute');
  const master      = $('gm-audio-master');
  const bright      = $('gm-display-bright');
  const fov         = $('gm-display-fov');
  const walk        = $('gm-walk-speed');
  const sprint      = $('gm-sprint-mult');
  const sens        = $('gm-mouse-sens');
  const rebindReset = $('gm-rebind-reset');

  if (close)  close.addEventListener('click', hideMenu);
  if (save)   save.addEventListener('click', saveSettings);
  if (reset)  reset.addEventListener('click', resetSettings);
  if (rebindReset) rebindReset.addEventListener('click', () => {
    const s = _gm_currentSettings();
    s.keys = { ...GM_DEFAULT_KEYS };
    localStorage.setItem(GM_KEY, JSON.stringify(s));
    _gm_buildKeymap(s.keys);
    _gm_renderKeybinds(s.keys);
    showToast('Bindings reset', 'success');
  });
  if (mute)   mute.addEventListener('click', () => {
    const now = mute.dataset.muted === '1';
    mute.dataset.muted = now ? '0' : '1';
    mute.textContent   = now ? 'Mute' : 'Unmute';
    _gm_applyToRuntime(_gm_readUI());
  });
  for (const el of [master, bright, fov, walk, sprint, sens]) {
    if (el) el.addEventListener('input', () => _gm_applyToRuntime(_gm_readUI()));
  }
  const trSel = $('gm-transition-style');
  if (trSel) trSel.addEventListener('change', () => {
    const s = _gm_readUI();
    localStorage.setItem(GM_KEY, JSON.stringify(s));
  });
  for (const el of [$('gm-gp-sens'), $('gm-gp-deadzone')]) {
    if (el) el.addEventListener('input', () => {
      localStorage.setItem(GM_KEY, JSON.stringify(_gm_readUI()));
    });
  }
  const gpInv = $('gm-gp-invert-y');
  if (gpInv) gpInv.addEventListener('click', () => {
    const now = gpInv.dataset.on === '1';
    gpInv.dataset.on = now ? '0' : '1';
    gpInv.textContent = now ? 'Off' : 'On';
    localStorage.setItem(GM_KEY, JSON.stringify(_gm_readUI()));
  });
  const gpVib = $('gm-gp-vibration');
  if (gpVib) gpVib.addEventListener('click', () => {
    const now = gpVib.dataset.on === '1';
    gpVib.dataset.on = now ? '0' : '1';
    gpVib.textContent = now ? 'Off' : 'On';
    localStorage.setItem(GM_KEY, JSON.stringify(_gm_readUI()));
    if (!now && gamepadCtrl) gamepadCtrl.rumble(55, 0.25, 0.15);
  });
  const gpRescan = $('gm-gp-rescan');
  if (gpRescan) gpRescan.addEventListener('click', () => {
    if (!gamepadCtrl) return;
    _gpBlockedMsg = '';
    const d = gamepadCtrl.rescan();
    _refreshGamepadUI();
    _renderGamepadDiag();
    if (d.active) showToast(`Detected ${d.active.label} (slot ${d.active.index})`, 'success');
    else if (d.blocked) showToast(_gpBlockedMsg || `Gamepad blocked (${d.errorName})`, 'info');
    else showToast(`No controller reported by browser (${d.slotCount} slots checked)`, 'info');
  });
  const gpRumble = $('gm-gp-rumble');
  if (gpRumble) gpRumble.addEventListener('click', () => {
    if (gamepadCtrl && gamepadCtrl.isConnected()) {
      gamepadCtrl.rumble(140, 0.45, 0.35);
      showToast('Rumble pulse sent', 'info');
    } else {
      showToast('Connect a controller first and press any button', 'info');
    }
  });
  const gpNewTab = $('gm-gp-newtab');
  if (gpNewTab) gpNewTab.addEventListener('click', () => {
    window.open(window.location.href, '_blank', 'noopener');
  });
  const gpBadge = $('gamepad-badge');
  if (gpBadge) gpBadge.addEventListener('click', (e) => {
    e.stopPropagation();
    if (gpBadge.classList.contains('blocked')) {
      window.open(window.location.href, '_blank', 'noopener');
    } else {
      toggleMenu();
    }
  });

  loadSettings();
})();


// ═══════════════════════════════════════════════════════════════════════════
// ██████████  ANATOMICAL BRAIN POINT CLOUD ENGINE  ██████████████████████
// ═══════════════════════════════════════════════════════════════════════════

// ── Brain state ──────────────────────────────────────────────────────────────
let humanBrainCloud = null;    // THREE.Points — the human-mind brain
let aiBrainCloud    = null;    // THREE.Points — the AI-mind brain
let brainGroup      = null;    // THREE.Group containing both
let brainConnLines  = null;    // THREE.LineSegments — synapse arcs
let brainWireframe  = null;    // subtle cortical surface
let brainParticleSystem = null;// floating neural dust
let brainAnimFrame  = 0;       // frame counter for animation
let neuralSimWs     = null;    // WebSocket to neural-sim backend
let latestBioData   = null;    // most recent bio metrics
let latestAiData    = null;    // most recent AI metrics
let latestSelfModify= null;    // most recent self-modification event
let brainInitDone   = false;

// ── Anatomical constants ─────────────────────────────────────────────────────
// Tune cloud density per device with ?brainPoints=32768. Clamp to a bounded,
// 1,024-point steps so shared URLs cannot request an unbounded allocation.
const BRAIN_POINT_BUDGET = (() => {
  const requested = Number(new URLSearchParams(window.location.search).get('brainPoints'));
  if (!Number.isFinite(requested) || requested <= 0) return 8192;
  return Math.max(1024, Math.min(65536, Math.round(requested / 1024) * 1024));
})();
const BRAIN = {
  N_HUMAN  : BRAIN_POINT_BUDGET, // points for human brain
  N_AI     : BRAIN_POINT_BUDGET, // points for AI brain
  N_SYNAPSES: 1200,  // synapse arc lines
  N_DUST   : 2000,   // floating particle dust
  SCALE    : 0.62,   // brain radius in world units
  SEPARATION: 1.55,  // horizontal offset from center (each brain)
  HEIGHT   : 2.25,   // y-position of brain center inside Neural Observatory rotunda
  Z_OFFSET : 0.0,    // centered in brainRig at rotunda origin (0, 0, 0)
};

// Lobe color map — used for human brain
const LOBE_COLORS = {
  frontal   : new THREE.Color(0.85, 0.55, 0.30),  // warm orange
  parietal  : new THREE.Color(0.45, 0.75, 0.55),  // mint green
  temporal  : new THREE.Color(0.40, 0.60, 0.90),  // cobalt blue
  occipital : new THREE.Color(0.80, 0.40, 0.75),  // violet
  limbic    : new THREE.Color(0.95, 0.80, 0.30),  // gold
  cerebellum: new THREE.Color(0.60, 0.85, 0.90),  // teal
  brainstem : new THREE.Color(0.70, 0.70, 0.70),  // silver
};

// AI brain layer colors — cool cyberpunk palette keyed by attention layer quartile
const AI_LAYER_COLORS = [
  new THREE.Color(0.10, 0.60, 1.00),   // deep blue — early layers
  new THREE.Color(0.20, 0.90, 0.80),   // cyan
  new THREE.Color(0.50, 0.30, 1.00),   // purple — mid layers
  new THREE.Color(0.80, 0.20, 0.80),   // magenta
  new THREE.Color(1.00, 0.55, 0.10),   // amber — late layers
];

// ─────────────────────────────────────────────────────────────────────────────
//  GEOMETRY GENERATOR — anatomically-shaped brain surface
//  Uses superellipsoid + multi-octave sulcal folds + lobe separation
// ─────────────────────────────────────────────────────────────────────────────

function generateBrainPositions(N, seed) {
  // Deterministic seeded RNG (xorshift32)
  let s = seed >>> 0 || 0x1234ABCD;
  function rand() {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return ((s >>> 0) / 0xFFFFFFFF);
  }

  const positions = new Float32Array(N * 3);
  const normals   = new Float32Array(N * 3); // for shading
  const lobes     = new Uint8Array(N);        // lobe id per point

  // Sample points on an anatomical brain surface via rejection sampling
  // on a deformed sphere
  let i = 0;
  let attempts = 0;

  while (i < N && attempts < N * 40) {
    attempts++;

    // Fibonacci sphere for uniform distribution base
    const theta = Math.acos(2.0 * rand() - 1.0);
    const phi   = 2.0 * Math.PI * rand();

    let x = Math.sin(theta) * Math.cos(phi);
    let y = Math.sin(theta) * Math.sin(phi);
    let z = Math.cos(theta);

    // ── BRAIN SHAPE DEFORMATION ──────────────────────────────────────────
    // 1. Overall brain ovoid (wider front-back than left-right)
    x *= 0.82;
    y *= 0.68;
    z *= 1.00;

    // 2. Flatten the bottom (brainstem area, negative y)
    if (y < -0.3) y *= 0.65;

    // 3. Bifurcation — left/right hemispheres (interhemispheric fissure)
    const hemiSign = x > 0 ? 1.0 : -1.0;
    if (Math.abs(x) < 0.08) {
      // Points near midline: clamp or remove most (keep only corpus callosum)
      if (rand() > 0.12) { attempts++; continue; }
    }
    // Push hemispheres apart slightly
    x += hemiSign * 0.04;

    // 4. Gyral folds (sulci & gyri) via multi-octave noise
    const nx = x, ny = y, nz = z;
    let sulcalR = 0.0;

    // Primary sulci (large folds)
    sulcalR += 0.055 * Math.sin(nx * 8.0 + 1.3) * Math.cos(ny * 6.5 + 0.7);
    sulcalR += 0.045 * Math.cos(nz * 7.5 + 2.1) * Math.sin(ny * 5.0 + 1.1);
    sulcalR += 0.038 * Math.sin(nz * 9.0 + ny * 6.0 + 0.5);
    // Secondary sulci
    sulcalR += 0.025 * Math.cos(nx * 15.0 + nz * 12.0 + 0.8);
    sulcalR += 0.020 * Math.sin(ny * 14.0 + nz * 11.0 + 1.6);
    // Tertiary (fine texture)
    sulcalR += 0.012 * Math.cos(nx * 22.0 + ny * 19.0 + 0.3);
    sulcalR += 0.010 * Math.sin(nz * 25.0 + nx * 18.0 + 2.0);

    // Apply sulcal deformation (radial)
    const r0 = Math.sqrt(x*x + y*y + z*z);
    const rDeformed = r0 + sulcalR;
    if (r0 > 1e-6) {
      x = x * rDeformed / r0;
      y = y * rDeformed / r0;
      z = z * rDeformed / r0;
    }

    // 5. Occipital pole — push back & narrow
    if (z < -0.4) { z *= 1.18; x *= 0.78; }

    // 6. Temporal lobes — bulge outward inferior-lateral
    if (y < -0.1 && Math.abs(x) > 0.3) {
      const tStrength = Math.max(0, (-y - 0.1) * (Math.abs(x) - 0.3));
      x += hemiSign * tStrength * 0.5;
      y -= tStrength * 0.3;
    }

    // 7. Frontal pole rounding
    if (z > 0.55) { z *= 0.92; }

    // 8. Scale to BRAIN.SCALE
    x *= BRAIN.SCALE;
    y *= BRAIN.SCALE;
    z *= BRAIN.SCALE;

    // Small jitter for pointcloud density variation
    x += (rand() - 0.5) * 0.008;
    y += (rand() - 0.5) * 0.008;
    z += (rand() - 0.5) * 0.008;

    // ── LOBE CLASSIFICATION ──────────────────────────────────────────────
    let lobe;
    const yn = y / BRAIN.SCALE;
    const zn = z / BRAIN.SCALE;
    const xn_abs = Math.abs(x) / BRAIN.SCALE;

    if (yn < -0.50 && zn < -0.55) {
      lobe = 5; // cerebellum (posterior-inferior)
    } else if (yn < -0.35 && xn_abs < 0.25) {
      lobe = 6; // brainstem (inferior midline)
    } else if (zn > 0.30) {
      lobe = 0; // frontal (anterior z)
    } else if (yn > 0.30 && zn < 0.10 && zn > -0.30) {
      lobe = 1; // parietal (superior mid)
    } else if (yn < -0.05 && xn_abs > 0.30) {
      lobe = 2; // temporal (lateral inferior)
    } else if (zn < -0.25) {
      lobe = 3; // occipital (posterior)
    } else {
      lobe = 4; // limbic / cingulate
    }

    // ── STORE ─────────────────────────────────────────────────────────────
    positions[i*3 + 0] = x;
    positions[i*3 + 1] = y;
    positions[i*3 + 2] = z;

    // Simple normal: radial outward from center
    const len = Math.sqrt(x*x+y*y+z*z)+1e-8;
    normals[i*3+0] = x/len; normals[i*3+1] = y/len; normals[i*3+2] = z/len;
    lobes[i] = lobe;
    i++;
  }

  return { positions, normals, lobes, count: i };
}

// ─────────────────────────────────────────────────────────────────────────────
//  POINT CLOUD SHADER MATERIAL
// ─────────────────────────────────────────────────────────────────────────────

function makeBrainMaterial(isAI) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime       : { value: 0.0 },
      uActivity   : { value: new Float32Array(64) },  // per-region activity (0..1)
      uPulse      : { value: 0.0 },  // global pulse amplitude
      uLearning   : { value: 0.0 },  // training activity (0..1)
      uAttention  : { value: 0.0 },  // attention entropy (0..1)
      uSelfModify : { value: 0.0 },  // self-modification flash
      uLoss       : { value: 0.0 },  // current loss (0..1 normalized)
      uConfidence : { value: 0.5 },
      uIsAI       : { value: isAI ? 1.0 : 0.0 },
      uBrainState : { value: 0.0 },  // 0=rest, 1=active, 2=learning, 3=modifying
    },
    vertexShader: `
      attribute float aActivity;    // per-point activity 0..1
      attribute float aLobe;        // lobe index 0..6
      attribute float aLayer;       // AI layer index 0..31
      attribute float aSize;        // base point size
      attribute vec3  aBaseColor;   // base color for this point
      varying float vActivity;
      varying float vLobe;
      varying float vLayer;
      varying vec3  vBaseColor;
      varying float vDepth;
      varying vec3  vWorldPos;
      uniform float uTime;
      uniform float uPulse;
      uniform float uLearning;
      uniform float uAttention;
      uniform float uSelfModify;
      uniform float uIsAI;
      uniform float uBrainState;

      // Simplex-inspired hash noise
      float hash(vec3 p) {
        p = fract(p * 0.3183099 + 0.1);
        p *= 17.0;
        return fract(p.x*p.y*p.z*(p.x+p.y+p.z));
      }
      float noise(vec3 p) {
        vec3 i = floor(p);
        vec3 f = fract(p);
        f = f*f*(3.0-2.0*f);
        return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),
                       mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
                   mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),
                       mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);
      }

      void main() {
        vActivity  = aActivity;
        vLobe      = aLobe;
        vLayer     = aLayer;
        vBaseColor = aBaseColor;

        // Animated position — gyral drift during learning
        vec3 pos = position;
        float nVal = noise(pos * 3.5 + uTime * 0.12);

        // Breathing oscillation (scale with activity)
        float breathe = 0.003 * sin(uTime * 1.3 + aLobe * 0.8) * (1.0 + aActivity * 2.0);
        pos += normalize(pos) * breathe;

        // During learning: active points ripple outward from center
        if (uLearning > 0.05) {
          float wave = sin(length(pos) * 14.0 - uTime * 4.0) * 0.5 + 0.5;
          pos += normalize(pos) * wave * aActivity * uLearning * 0.018;
        }

        // Self-modification flash — points radiate
        if (uSelfModify > 0.01) {
          pos += normalize(pos) * uSelfModify * aActivity * 0.04 * sin(uTime * 20.0);
        }

        // Attention entropy — randomize positions of low-attention points slightly
        float jitter = (1.0 - aActivity) * uAttention * 0.006;
        pos += vec3(nVal*2.0-1.0, hash(pos.yzx)*2.0-1.0, hash(pos.zxy)*2.0-1.0) * jitter;

        vDepth    = gl_Position.z;
        vWorldPos = (modelMatrix * vec4(pos, 1.0)).xyz;

        gl_Position  = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);

        // Point size: base * activity boost * learning amplification
        float sz = aSize * (0.85 + aActivity * 1.8);
        sz *= (1.0 + uPulse * aActivity * 1.2);
        sz *= (1.0 + uLearning * aActivity * 0.8);
        // Distance attenuation
        float dist = length(gl_Position.xyz);
        gl_PointSize = sz * (320.0 / max(dist, 1.0));
        gl_PointSize = clamp(gl_PointSize, 0.8, 14.0);
      }
    `,
    fragmentShader: `
      varying float vActivity;
      varying float vLobe;
      varying float vLayer;
      varying vec3  vBaseColor;
      varying float vDepth;
      varying vec3  vWorldPos;
      uniform float uTime;
      uniform float uPulse;
      uniform float uLearning;
      uniform float uSelfModify;
      uniform float uConfidence;
      uniform float uLoss;
      uniform float uIsAI;
      uniform float uBrainState;

      vec3 lobeColor(float l, float act) {
        // Lobe palette for human brain
        vec3 c;
        if      (l < 0.5) c = vec3(0.85, 0.55, 0.30); // frontal  — warm amber
        else if (l < 1.5) c = vec3(0.45, 0.75, 0.55); // parietal — mint
        else if (l < 2.5) c = vec3(0.40, 0.60, 0.90); // temporal — cobalt
        else if (l < 3.5) c = vec3(0.80, 0.40, 0.75); // occipital— violet
        else if (l < 4.5) c = vec3(0.95, 0.80, 0.30); // limbic   — gold
        else if (l < 5.5) c = vec3(0.60, 0.85, 0.90); // cerebellum- teal
        else              c = vec3(0.70, 0.70, 0.70); // brainstem - silver
        return c;
      }

      vec3 aiLayerColor(float layer, float act) {
        // Cool neural-net layers from input→output: blue→cyan→purple→magenta→amber
        float t = layer / 31.0;
        vec3 c0 = vec3(0.10, 0.55, 1.00);
        vec3 c1 = vec3(0.20, 0.90, 0.80);
        vec3 c2 = vec3(0.60, 0.25, 1.00);
        vec3 c3 = vec3(0.95, 0.20, 0.75);
        vec3 c4 = vec3(1.00, 0.60, 0.10);
        vec3 col;
        if      (t < 0.25) col = mix(c0, c1, t * 4.0);
        else if (t < 0.50) col = mix(c1, c2, (t-0.25)*4.0);
        else if (t < 0.75) col = mix(c2, c3, (t-0.50)*4.0);
        else               col = mix(c3, c4, (t-0.75)*4.0);
        return col;
      }

      void main() {
        // Circular point shape
        vec2 uv = gl_PointCoord * 2.0 - 1.0;
        float d = dot(uv, uv);
        if (d > 1.0) discard;

        // Soft edge falloff
        float alpha = 1.0 - smoothstep(0.4, 1.0, d);

        // Get base color
        vec3 col;
        if (uIsAI > 0.5) {
          col = aiLayerColor(vLayer, vActivity);
          // Mix with high-loss warning color (red shift)
          col = mix(col, vec3(1.0, 0.2, 0.1), uLoss * vActivity * 0.5);
        } else {
          col = lobeColor(vLobe, vActivity);
        }

        // Activity glow: bright white-hot core for active neurons
        float actGlow = pow(vActivity, 1.8);
        col = mix(col, vec3(1.0, 0.98, 0.90), actGlow * 0.55);

        // Pulse: global heartbeat
        float pulse = uPulse * sin(uTime * 3.14159) * 0.3;
        col += col * pulse * vActivity;

        // Self-modification flash — cool electric blue wave
        if (uSelfModify > 0.01) {
          float smFlash = uSelfModify * sin(uTime * 25.0 + vLayer * 0.8) * 0.5 + 0.5;
          col = mix(col, vec3(0.2, 0.8, 1.0), smFlash * vActivity * 0.7);
        }

        // Learning ripple — warm amber pulse from active regions
        if (uLearning > 0.05) {
          float learnGlow = uLearning * vActivity * (0.5 + 0.5 * sin(uTime * 6.0));
          col += vec3(0.4, 0.2, 0.0) * learnGlow * 0.6;
        }

        // Specular highlight on near edge
        float rim = 1.0 - smoothstep(0.0, 0.45, d);
        col += vec3(1.0) * rim * 0.08 * vActivity;

        // Dim inactive points significantly
        float baseAlpha = mix(0.04, 0.85, vActivity);
        alpha *= baseAlpha;
        alpha = clamp(alpha, 0.0, 1.0);

        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

// ─────────────────────────────────────────────────────────────────────────────
//  SYNAPSE ARCS — connecting line segments between active neurons
// ─────────────────────────────────────────────────────────────────────────────

function makeSynapseArcs(positions, N, maxArcs) {
  const arcPositions = [];
  const arcColors    = [];
  const arcCount     = maxArcs;

  // Pre-generate random arc pairs (updated dynamically each frame)
  for (let i = 0; i < arcCount; i++) {
    arcPositions.push(0,0,0, 0,0,0);
    arcColors.push(0,0,0, 0,0,0);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(arcPositions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(arcColors, 3));

  const mat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.25,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const lines = new THREE.LineSegments(geo, mat);
  lines.userData.sourcePositions = positions;
  lines.userData.N = N;
  return lines;
}

// ─────────────────────────────────────────────────────────────────────────────
//  CORTICAL SURFACE WIREFRAME (subtle mesh overlay)
// ─────────────────────────────────────────────────────────────────────────────

function makeCorticalWireframe(isAI) {
  // Create a low-poly brain-shaped wireframe using SphereGeometry + deformation
  const geo = new THREE.SphereGeometry(BRAIN.SCALE, 32, 24);
  const pos = geo.attributes.position;

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    // Apply same deformation as point cloud
    x *= 0.82; y *= 0.68;
    if (y < -0.3 * BRAIN.SCALE) y *= 0.65;
    if (z < -0.4 * BRAIN.SCALE) { z *= 1.18; x *= 0.78; }
    // Sulcal folds (coarser)
    const f = 0.035 * Math.sin(x * 8.5 + 0.8) * Math.cos(y * 7.0 + 0.5);
    const r = Math.sqrt(x*x+y*y+z*z) + f;
    const r0 = Math.sqrt(x*x+y*y+z*z) + 1e-6;
    x = x * r / r0; y = y * r / r0; z = z * r / r0;
    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();
  geo.computeBoundingSphere();

  const mat = new THREE.MeshBasicMaterial({
    color: isAI ? 0x1a4060 : 0x3a2a1a,
    wireframe: true,
    transparent: true,
    opacity: 0.04,
  });

  return new THREE.Mesh(geo, mat);
}

// ─────────────────────────────────────────────────────────────────────────────
//  NEURAL DUST — ambient floating particles around each brain
// ─────────────────────────────────────────────────────────────────────────────

function makeNeuralDust(N, isAI) {
  const positions = new Float32Array(N * 3);
  const velocities = new Float32Array(N * 3);
  const r = BRAIN.SCALE * 1.5;

  for (let i = 0; i < N; i++) {
    positions[i*3+0] = (Math.random()-0.5) * r * 2.2;
    positions[i*3+1] = (Math.random()-0.5) * r * 2.2;
    positions[i*3+2] = (Math.random()-0.5) * r * 2.2;
    velocities[i*3+0] = (Math.random()-0.5) * 0.002;
    velocities[i*3+1] = (Math.random()-0.5) * 0.001;
    velocities[i*3+2] = (Math.random()-0.5) * 0.002;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.userData.velocities = velocities;

  const mat = new THREE.PointsMaterial({
    size: 0.008,
    color: isAI ? 0x2080ff : 0xffaa44,
    transparent: true,
    opacity: 0.35,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  return new THREE.Points(geo, mat);
}

// ─────────────────────────────────────────────────────────────────────────────
//  BRAIN BUILDER — assembles the full brain point cloud group
// ─────────────────────────────────────────────────────────────────────────────

function buildBrainCloud(isAI, offsetX) {
  const N = isAI ? BRAIN.N_AI : BRAIN.N_HUMAN;
  const seed = isAI ? 0xDEADBEEF : 0xC0FFEE42;

  const { positions, normals, lobes, count } = generateBrainPositions(N, seed);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));

  // Activity attribute (0..1 per point — updated each frame from metrics)
  const activity = new Float32Array(count);
  activity.fill(0.08); // resting baseline
  geo.setAttribute('aActivity', new THREE.Float32BufferAttribute(activity, 1));

  // Lobe / layer attribute
  const lobeAttr  = new Float32Array(count);
  const layerAttr = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    lobeAttr[i]  = lobes[i];
    // For AI brain: assign layer based on position (z-depth maps to layer)
    if (isAI) {
      // Map y+z to layer 0..31
      const yn = (positions[i*3+1] + BRAIN.SCALE) / (BRAIN.SCALE * 2.0);
      const zn = (positions[i*3+2] + BRAIN.SCALE) / (BRAIN.SCALE * 2.0);
      layerAttr[i] = Math.floor((yn * 0.5 + zn * 0.5) * 31.0);
    } else {
      layerAttr[i] = lobes[i];
    }
  }
  geo.setAttribute('aLobe',  new THREE.Float32BufferAttribute(lobeAttr, 1));
  geo.setAttribute('aLayer', new THREE.Float32BufferAttribute(layerAttr, 1));

  // Seed size variation too: point positions and sizes reproduce exactly at
  // every density, which makes comparisons and bug reports repeatable.
  const sizeAttr = new Float32Array(count);
  let sizeSeed = (seed ^ 0x9E3779B9) >>> 0;
  for (let i = 0; i < count; i++) {
    sizeSeed ^= sizeSeed << 13;
    sizeSeed ^= sizeSeed >>> 17;
    sizeSeed ^= sizeSeed << 5;
    sizeAttr[i] = 2.5 + (sizeSeed >>> 0) / 0xFFFFFFFF * 1.8;
  }
  geo.setAttribute('aSize', new THREE.Float32BufferAttribute(sizeAttr, 1));

  // Base color per point
  const colorAttr = new Float32Array(count * 3);
  geo.setAttribute('aBaseColor', new THREE.Float32BufferAttribute(colorAttr, 3));

  const mat = makeBrainMaterial(isAI);
  const cloud = new THREE.Points(geo, mat);
  cloud.userData.isAI = isAI;
  cloud.userData.count = count;
  cloud.userData.basePositions = positions.slice(0, count * 3);

  // Synapse arcs
  const arcs = makeSynapseArcs(positions, count, BRAIN.N_SYNAPSES);
  arcs.position.set(offsetX, 0, 0);

  // Cortical wireframe
  const wire = makeCorticalWireframe(isAI);

  // Neural dust
  const dust = makeNeuralDust(BRAIN.N_DUST, isAI);

  // Group everything
  const group = new THREE.Group();
  group.add(cloud);
  group.add(wire);
  group.add(dust);
  group.position.set(offsetX, BRAIN.HEIGHT, BRAIN.Z_OFFSET);

  // Subtle floating rotation (different for each brain)
  group.userData.rotSpeed = isAI ? 0.0022 : -0.0018;
  group.userData.cloud = cloud;
  group.userData.arcs  = arcs;
  group.userData.dust  = dust;
  group.userData.wire  = wire;

  // Label
  const labelTex = makeCanvasTexture(512, 80, (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    ctx.font = 'bold 28px "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isAI ? '#50c8ff' : '#ffaa44';
    ctx.fillText(isAI ? '◈ AI MIND' : '◎ HUMAN MIND', w/2, h/2);
  });
  const labelMat = new THREE.SpriteMaterial({ map: labelTex, transparent: true,
    depthWrite: false, blending: THREE.AdditiveBlending });
  const label = new THREE.Sprite(labelMat);
  label.scale.set(1.2, 0.18, 1.0);
  label.position.set(0, -BRAIN.SCALE - 0.2, 0);
  group.add(label);

  return { group, cloud, arcs, dust };
}

// ─────────────────────────────────────────────────────────────────────────────
//  INITIALIZE BOTH BRAINS IN SCENE
// ─────────────────────────────────────────────────────────────────────────────

function initBrainClouds() {
  if (brainInitDone) return;
  brainInitDone = true;

  brainGroup = new THREE.Group();

  const humanResult = buildBrainCloud(false, -BRAIN.SEPARATION);
  const aiResult    = buildBrainCloud(true,  +BRAIN.SEPARATION);

  humanBrainCloud = humanResult.cloud;
  aiBrainCloud    = aiResult.cloud;

  brainGroup.add(humanResult.group);
  brainGroup.add(aiResult.group);

  const rig = brainRig || scene;
  // Add synapse arc groups inside brainRig
  rig.add(aiResult.arcs);
  aiResult.arcs.position.set(
    BRAIN.SEPARATION, BRAIN.HEIGHT, BRAIN.Z_OFFSET
  );

  // Floating connection arcs between human & AI brains
  buildInterBrainConnections();

  // Ambient light for brains (mounted inside brainRig so hidden outside Cell 02)
  const brainAmbient = new THREE.PointLight(0x204080, 0.8, 6.0, 1.5);
  brainAmbient.position.set(0, BRAIN.HEIGHT + 0.5, BRAIN.Z_OFFSET);
  rig.add(brainAmbient);

  const humanLight = new THREE.PointLight(0xff8833, 0.5, 3.5, 2.0);
  humanLight.position.set(-BRAIN.SEPARATION, BRAIN.HEIGHT + 0.3, BRAIN.Z_OFFSET);
  rig.add(humanLight);

  const aiLight = new THREE.PointLight(0x2090ff, 0.5, 3.5, 2.0);
  aiLight.position.set(+BRAIN.SEPARATION, BRAIN.HEIGHT + 0.3, BRAIN.Z_OFFSET);
  rig.add(aiLight);

  rig.add(brainGroup);

  // Connect to neural-sim WebSocket
  connectNeuralSimWS();

  console.log('[brain] Anatomical brain clouds initialized.');
}

// ─────────────────────────────────────────────────────────────────────────────
//  INTER-BRAIN CONNECTION ARCS (human → AI thought transfer)
// ─────────────────────────────────────────────────────────────────────────────

function buildInterBrainConnections() {
  const N_INTER = 80;
  const posArr = new Float32Array(N_INTER * 2 * 3);
  const colArr = new Float32Array(N_INTER * 2 * 3);

  // Pre-fill with placeholder positions (updated dynamically)
  for (let i = 0; i < N_INTER; i++) {
    posArr[i*6+0] = -BRAIN.SEPARATION; posArr[i*6+1] = BRAIN.HEIGHT; posArr[i*6+2] = BRAIN.Z_OFFSET;
    posArr[i*6+3] = +BRAIN.SEPARATION; posArr[i*6+4] = BRAIN.HEIGHT; posArr[i*6+5] = BRAIN.Z_OFFSET;
    // Gradient: warm→cool
    colArr[i*6+0]=1.0; colArr[i*6+1]=0.5; colArr[i*6+2]=0.1;
    colArr[i*6+3]=0.1; colArr[i*6+4]=0.5; colArr[i*6+5]=1.0;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colArr, 3));

  const mat = new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.12,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  brainConnLines = new THREE.LineSegments(geo, mat);
  (brainRig || scene).add(brainConnLines);
}

// ─────────────────────────────────────────────────────────────────────────────
//  REAL-TIME METRIC UPDATE — drive brain visuals from live training data
// ─────────────────────────────────────────────────────────────────────────────

function updateBrainFromMetrics(aiData, bioData) {
  if (!humanBrainCloud || !aiBrainCloud) return;

  const t = performance.now() * 0.001;

  // ── Human Brain (bio metrics) ────────────────────────────────────────────
  if (bioData) {
    const neuronActs = bioData.neuron_activities || [];
    const sparsity   = bioData.sparsity ?? 0.5;
    const firingRate = bioData.mean_firing_rate ?? 0.0;
    const plasticity = bioData.plasticity ?? 0.5;
    const delta      = bioData.delta ?? 0.0;
    const attention  = bioData.attention_focus ?? 0.5;
    const dopamine   = bioData.dopamine ?? 0.5;

    const hGeo = humanBrainCloud.geometry;
    const hAct = hGeo.getAttribute('aActivity');
    const N    = hGeo.attributes.position.count;

    for (let i = 0; i < N; i++) {
      const lobe = hGeo.getAttribute('aLobe').getX(i);

      // Map neural activities to spatial lobe groups
      let baseAct = 0.06;
      if (neuronActs.length > 0) {
        // Map point index to neuron via modulo
        const nIdx = i % neuronActs.length;
        baseAct = neuronActs[nIdx] || 0.0;
      } else {
        // Fallback: use firing rate with spatial variation
        baseAct = firingRate * 0.2 * (0.5 + 0.5 * Math.sin(i * 0.31 + t * 0.8));
      }

      // Lobe-specific modulation
      if (lobe === 0) baseAct *= (1.0 + attention * 0.8);     // frontal: attention
      if (lobe === 1) baseAct *= (1.0 + plasticity * 0.6);    // parietal: plasticity
      if (lobe === 4) baseAct *= (1.0 + dopamine * 1.2);      // limbic: dopamine
      if (lobe === 5) baseAct *= (1.0 + firingRate * 0.4);    // cerebellum: motor

      // Prediction error pulses in occipital
      if (lobe === 3) baseAct += Math.abs(delta) * 0.4 * (Math.sin(t * 8.0 + i * 0.2) * 0.5 + 0.5);

      hAct.setX(i, Math.min(1.0, Math.max(0.0, baseAct)));
    }
    hAct.needsUpdate = true;

    // Uniforms
    const hu = humanBrainCloud.material.uniforms;
    hu.uPulse.value     = Math.abs(delta) * 0.8 + firingRate * 0.3;
    hu.uLearning.value  = plasticity;
    hu.uAttention.value = attention;
    hu.uBrainState.value = sparsity > 0.8 ? 0.0 : 1.0; // resting vs active
  }

  // ── AI Brain (AI metrics) ───────────────────────────────────────────────
  if (aiData) {
    const gradNorms  = aiData.gradient_norms   || [];
    const actSurv    = aiData.activation_survival || [];
    const attnEntropy= aiData.attention_entropy || [];
    const loss       = aiData.loss   ?? 1.0;
    const confidence = aiData.confidence ?? 0.5;
    const lr         = aiData.effective_lr ?? 0.0;
    const clipRate   = aiData.clip_rate ?? 0.0;
    const forgetting = aiData.forgetting_score ?? 0.0;
    const embedDrift = aiData.embedding_drift ?? 0.0;
    const momentum   = aiData.momentum_velocity ?? 0.0;
    const cka        = aiData.mean_cka ?? 0.5;
    const snr        = aiData.gradient_snr ?? 1.0;
    const lossNorm   = Math.min(1.0, loss / 5.0);

    const aGeo = aiBrainCloud.geometry;
    const aAct = aGeo.getAttribute('aActivity');
    const N    = aGeo.attributes.position.count;
    const layers = aGeo.getAttribute('aLayer');

    const nLayers = Math.max(gradNorms.length, 1);

    for (let i = 0; i < N; i++) {
      const layerIdx = Math.floor(layers.getX(i));
      const lNorm    = gradNorms.length > 0
        ? Math.min(1.0, (gradNorms[Math.floor(layerIdx * gradNorms.length / 32)] || 0.0) / 5.0)
        : 0.0;
      const survival = actSurv.length > 0
        ? (actSurv[Math.floor(layerIdx * actSurv.length / 32)] || 0.5)
        : 0.5;

      // Activity = gradient × survival × (1 - forgetting penalty)
      let act = lNorm * 0.6 + survival * 0.25;
      act *= (1.0 - forgetting * 0.5);

      // Momentum adds fire
      act += momentum * 0.15 * (Math.sin(i * 0.17 + t * 2.5) * 0.5 + 0.5);

      // Attention: high-entropy = spread activation across more points
      if (attnEntropy.length > 0) {
        const ent = attnEntropy[i % attnEntropy.length] || 0.0;
        act += ent * 0.1;
      }

      // Loss uncertainty: high loss → flickering
      if (lossNorm > 0.6) {
        act *= (0.7 + 0.3 * Math.sin(t * 12.0 + i * 0.5));
      }

      aAct.setX(i, Math.min(1.0, Math.max(0.0, act)));
    }
    aAct.needsUpdate = true;

    const au = aiBrainCloud.material.uniforms;
    au.uLoss.value       = lossNorm;
    au.uConfidence.value = confidence;
    au.uPulse.value      = clipRate * 0.8 + momentum * 0.3;
    au.uLearning.value   = Math.min(1.0, lr * 100000.0);
    au.uAttention.value  = Math.min(1.0, cka);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
//  SELF-MODIFICATION VISUAL RESPONSE
// ─────────────────────────────────────────────────────────────────────────────

function triggerSelfModifyFlash() {
  if (!aiBrainCloud) return;
  const u = aiBrainCloud.material.uniforms;
  u.uSelfModify.value = 1.0;
  // Decay over 2 seconds
  let t0 = performance.now();
  (function decay() {
    const elapsed = (performance.now() - t0) / 2000.0;
    if (elapsed < 1.0) {
      u.uSelfModify.value = 1.0 - elapsed;
      requestAnimationFrame(decay);
    } else {
      u.uSelfModify.value = 0.0;
    }
  })();

  // Also pulse the synapse arcs
  if (brainConnLines) {
    brainConnLines.material.opacity = 0.8;
    setTimeout(() => { brainConnLines.material.opacity = 0.12; }, 600);
  }

  showToast('⚡ Self-Modification Applied', 'success');
}

// ─────────────────────────────────────────────────────────────────────────────
//  ANIMATE BRAINS EACH FRAME
// ─────────────────────────────────────────────────────────────────────────────

function animateBrains(time) {
  if (!brainGroup || !brainInitDone) return;

  brainAnimFrame++;
  const t = time;

  // Rotate each brain group
  brainGroup.children.forEach((child, idx) => {
    const rs = child.userData.rotSpeed || 0.002;
    child.rotation.y += rs;
    child.rotation.x = Math.sin(t * 0.15 + idx) * 0.04;

    // Float up/down gently
    child.position.y = BRAIN.HEIGHT + Math.sin(t * 0.8 + idx * 1.2) * 0.035;
  });

  // Update synapse arcs (every 3 frames for performance)
  if (brainAnimFrame % 3 === 0 && aiBrainCloud) {
    updateSynapseArcs();
  }

  // Update inter-brain connections (every 8 frames)
  if (brainAnimFrame % 8 === 0 && brainConnLines && latestAiData) {
    updateInterBrainConnections(t);
  }

  // Update neural dust positions
  brainGroup.children.forEach((child) => {
    const dust = child.userData.dust;
    if (!dust) return;
    const pos = dust.geometry.attributes.position;
    const vel = dust.geometry.userData.velocities;
    const N = pos.count;
    const r = BRAIN.SCALE * 1.5;
    for (let i = 0; i < N; i++) {
      let x = pos.getX(i) + vel[i*3+0];
      let y = pos.getY(i) + vel[i*3+1];
      let z = pos.getZ(i) + vel[i*3+2];
      if (Math.abs(x) > r) vel[i*3+0] *= -1;
      if (Math.abs(y) > r) vel[i*3+1] *= -1;
      if (Math.abs(z) > r) vel[i*3+2] *= -1;
      pos.setXYZ(i, x, y, z);
    }
    pos.needsUpdate = true;
  });

  // Update time uniforms
  if (humanBrainCloud) humanBrainCloud.material.uniforms.uTime.value = t;
  if (aiBrainCloud)    aiBrainCloud.material.uniforms.uTime.value    = t;
}

function updateSynapseArcs() {
  brainGroup.children.forEach((child) => {
    const arcs = child.userData.arcs;
    if (!arcs || !arcs.userData.sourcePositions) return;

    const src  = arcs.userData.sourcePositions;
    const N    = arcs.userData.N;
    const posAttr = arcs.geometry.attributes.position;
    const colAttr = arcs.geometry.attributes.color;
    const nArcs = posAttr.count / 2;
    const cloud  = child.userData.cloud;
    const actAttr = cloud ? cloud.geometry.getAttribute('aActivity') : null;

    for (let a = 0; a < nArcs; a++) {
      // Pick two random points that are active
      let i = Math.floor(Math.random() * (N/3)) * 3;
      let j = Math.floor(Math.random() * (N/3)) * 3;

      const actI = actAttr ? actAttr.getX(i/3) : 0.5;
      const actJ = actAttr ? actAttr.getX(j/3) : 0.5;

      // Only draw arcs between active neurons
      const shouldDraw = (actI + actJ) > 0.3;

      if (shouldDraw) {
        posAttr.setXYZ(a*2+0, src[i], src[i+1], src[i+2]);
        posAttr.setXYZ(a*2+1, src[j], src[j+1], src[j+2]);

        const bright = (actI + actJ) * 0.3;
        if (child.userData.isAI) {
          colAttr.setXYZ(a*2+0, 0.1, bright, 1.0);
          colAttr.setXYZ(a*2+1, bright, 0.5, 1.0);
        } else {
          colAttr.setXYZ(a*2+0, 1.0, bright * 0.5, 0.1);
          colAttr.setXYZ(a*2+1, 0.8, bright, 0.2);
        }
      } else {
        // Invisible
        posAttr.setXYZ(a*2+0, 0,0,0);
        posAttr.setXYZ(a*2+1, 0,0,0);
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  });
}

function updateInterBrainConnections(t) {
  if (!brainConnLines || !latestAiData) return;
  const posAttr = brainConnLines.geometry.attributes.position;
  const colAttr = brainConnLines.geometry.attributes.color;
  const N = posAttr.count / 2;

  const loss = (latestAiData.loss || 2.0);
  const lr   = (latestAiData.effective_lr || 0.0);

  for (let a = 0; a < N; a++) {
    // Animate connection points as waves between the two brains
    const phase = (a / N) * Math.PI * 2.0;
    const spread = BRAIN.SCALE * 0.8;
    const ay = (Math.random() - 0.5) * spread;
    const az = BRAIN.Z_OFFSET + (Math.random() - 0.5) * spread;
    const by = (Math.random() - 0.5) * spread;
    const bz = BRAIN.Z_OFFSET + (Math.random() - 0.5) * spread;

    posAttr.setXYZ(a*2+0, -BRAIN.SEPARATION + (Math.random()-0.5)*spread*0.5, BRAIN.HEIGHT + ay, az);
    posAttr.setXYZ(a*2+1, +BRAIN.SEPARATION + (Math.random()-0.5)*spread*0.5, BRAIN.HEIGHT + by, bz);

    // Color gradient: warm (human side) → cool (AI side)
    const intensity = 0.1 + 0.4 * Math.sin(t * 2.0 + phase);
    const lossColor = Math.min(1.0, loss / 5.0);
    colAttr.setXYZ(a*2+0, 1.0 - lossColor*0.3, 0.5, 0.1 + intensity*0.3);
    colAttr.setXYZ(a*2+1, 0.1 + intensity*0.3, 0.5 + lr*1000, 1.0 - lossColor*0.2);
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  NEURAL-SIM WEBSOCKET CONNECTION
// ─────────────────────────────────────────────────────────────────────────────

function connectNeuralSimWS() {
  // Use the current origin so deployed previews and reverse proxies work too.
  // The HTTP API and WebSocket share the dashboard origin.
  const wsUrl = new URL('/ws', window.location.href);
  wsUrl.protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  try {
    neuralSimWs = new WebSocket(wsUrl);

    neuralSimWs.onopen = () => {
      console.log('[brain-ws] Connected to neural-sim at', wsUrl);
    };

    neuralSimWs.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'metrics') {
          latestAiData  = msg.ai  || latestAiData;
          latestBioData = msg.bio || latestBioData;
          updateBrainFromMetrics(latestAiData, latestBioData);
          updateNeuralHUD(latestAiData, latestBioData);
        } else if (msg.type === 'self_modify_event') {
          latestSelfModify = msg;
          triggerSelfModifyFlash();
          logSelfModify(msg);
          if (worldManager) {
            worldManager.notifyEvent(msg.rolled_back ? 'self_mod_rollback' : 'self_mod_accept');
          }
        } else if (msg.type === 'train_state') {
          updateTrainStateHUD(msg.action);
        } else if (msg.type === 'cognitive_frame') {
          // Server-streamed analysis frame — drive brains directly
          if (analysisFrames.length === 0 || !datasetAnalyzing) {
            analysisFrames.push(msg);
          }
          applyFrame(msg);
        } else if (msg.type === 'analysis_complete') {
          if (msg.summary) showAnalysisSummary(msg.summary);
        }
      } catch {}
    };

    neuralSimWs.onerror = () => {};
    neuralSimWs.onclose = () => {
      // Retry every 5s
      setTimeout(connectNeuralSimWS, 5000);
    };
  } catch(e) {}
}

// ─────────────────────────────────────────────────────────────────────────────
//  NEURAL-SIM HUD OVERLAY (embedded in 3D world, near brains)
// ─────────────────────────────────────────────────────────────────────────────

let neuralHudCanvas = null;
let neuralHudTexture = null;
let neuralHudMesh = null;

function buildNeuralHUD() {
  neuralHudCanvas = document.createElement('canvas');
  neuralHudCanvas.width  = 512;
  neuralHudCanvas.height = 256;

  neuralHudTexture = new THREE.CanvasTexture(neuralHudCanvas);

  const mat = new THREE.MeshBasicMaterial({
    map: neuralHudTexture,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    side: THREE.DoubleSide,
  });

  const geo = new THREE.PlaneGeometry(2.2, 1.1);
  neuralHudMesh = new THREE.Mesh(geo, mat);
  neuralHudMesh.position.set(0, BRAIN.HEIGHT - BRAIN.SCALE - 0.72, BRAIN.Z_OFFSET - 0.25);
  neuralHudMesh.rotation.y = Math.PI; // face South (-Z) toward visitor entering rotunda
  (brainRig || scene).add(neuralHudMesh);

  renderNeuralHUD({}, {});
}

function renderNeuralHUD(ai, bio) {
  if (!neuralHudCanvas) return;
  const ctx = neuralHudCanvas.getContext('2d');
  const W = 512, H = 256;
  ctx.clearRect(0, 0, W, H);

  // Background panel
  ctx.fillStyle = 'rgba(10,14,22,0.72)';
  ctx.strokeStyle = 'rgba(80,200,255,0.25)';
  ctx.lineWidth = 1.5;
  roundRect(ctx, 4, 4, W-8, H-8, 8);
  ctx.fill(); ctx.stroke();

  // Title
  ctx.fillStyle = '#50c8ff';
  ctx.font = 'bold 13px "Segoe UI", monospace';
  ctx.textAlign = 'left';
  ctx.fillText('◈ NEURAL-SIM LIVE', 14, 22);

  const loss    = (ai.loss    ?? '—').toFixed ? (+ai.loss).toFixed(4) : '—';
  const lr      = (ai.effective_lr ?? '—').toFixed ? (+ai.effective_lr * 1e5).toFixed(2) + 'e-5' : '—';
  const conf    = (ai.confidence ?? '—').toFixed ? (+(ai.confidence)*100).toFixed(1)+'%' : '—';
  const step    = ai.step ?? '—';
  const fRate   = (bio.mean_firing_rate ?? '—').toFixed ? (+bio.mean_firing_rate).toFixed(1)+' Hz' : '—';
  const dopa    = (bio.dopamine ?? '—').toFixed ? (+bio.dopamine).toFixed(3) : '—';
  const forget  = (ai.forgetting_score ?? '—').toFixed ? (+ai.forgetting_score*100).toFixed(1)+'%' : '—';
  const snr     = (ai.gradient_snr ?? '—').toFixed ? (+ai.gradient_snr).toFixed(2) : '—';
  const cka     = (ai.mean_cka ?? '—').toFixed ? (+ai.mean_cka).toFixed(3) : '—';
  const plasticity = (bio.plasticity ?? '—').toFixed ? (+bio.plasticity).toFixed(3) : '—';

  const cols = [
    ['Loss',    loss,   '#ff6644'],
    ['LR',      lr,     '#aaffaa'],
    ['Conf.',   conf,   '#44ddff'],
    ['Step',    step,   '#d4c5a9'],
    ['Bio Hz',  fRate,  '#ffaa44'],
    ['Dopamine',dopa,   '#ff88ff'],
    ['Forget',  forget, '#ff4444'],
    ['Grad SNR',snr,    '#88ffcc'],
    ['CKA',     cka,    '#cc88ff'],
    ['Plasticity',plasticity,'#ffdd88'],
  ];

  ctx.font = '10px "Cascadia Code", monospace';
  const colW = W / 5;
  cols.forEach((c, idx) => {
    const col = idx % 5;
    const row = Math.floor(idx / 5);
    const px = 14 + col * colW;
    const py = 50 + row * 72;

    ctx.fillStyle = 'rgba(255,255,255,0.08)';
    roundRect(ctx, px-4, py-16, colW-6, 56, 4);
    ctx.fill();

    ctx.fillStyle = c[2];
    ctx.font = 'bold 14px "Cascadia Code", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(c[1], px + colW/2 - 8, py + 4);

    ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.font = '9px "Segoe UI", sans-serif';
    ctx.fillText(c[0], px + colW/2 - 8, py + 20);
  });

  // Mini loss bar
  const barY = H - 32;
  ctx.fillStyle = 'rgba(255,255,255,0.05)';
  ctx.fillRect(14, barY, W-28, 10);
  const lossNorm = Math.min(1.0, (ai.loss || 0) / 5.0);
  const barColor = `hsl(${120 - lossNorm*120}, 80%, 55%)`;
  ctx.fillStyle = barColor;
  ctx.fillRect(14, barY, (W-28) * (1.0 - lossNorm), 10);
  ctx.fillStyle = 'rgba(255,255,255,0.3)';
  ctx.font = '8px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('LOSS', 14, barY + 22);
  ctx.textAlign = 'right';
  ctx.fillText(loss, W-14, barY + 22);

  neuralHudTexture.needsUpdate = true;
}

function updateNeuralHUD(ai, bio) {
  renderNeuralHUD(ai || {}, bio || {});
}

function updateTrainStateHUD(action) {
  // Flash the AI brain on training events
  if (action === 'started') {
    trainingActive = true;
    if (aiBrainCloud) aiBrainCloud.material.uniforms.uLearning.value = 1.0;
    showToast('Neural-Sim: Training Started', 'success');
  } else if (action === 'completed' || action === 'paused' || action === 'stopped') {
    trainingActive = false;
    if (aiBrainCloud) aiBrainCloud.material.uniforms.uLearning.value = 0.0;
    if (action === 'completed') showToast('Neural-Sim: Training Complete', 'success');
  }
}

function logSelfModify(msg) {
  console.log(`[self-modify] Step ${msg.step}: ${msg.parameter} ${msg.old_value} → ${msg.new_value}`);
  console.log(`  Reason: ${msg.reason}`);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

// ─────────────────────────────────────────────────────────────────────────────
//  SELF-MODIFICATION LOG PANEL (3D floating text)
// ─────────────────────────────────────────────────────────────────────────────

let selfModLog = [];
let selfModLogCanvas = null;
let selfModLogTexture = null;
let selfModLogMesh = null;

function buildSelfModLog() {
  selfModLogCanvas  = document.createElement('canvas');
  selfModLogCanvas.width  = 400;
  selfModLogCanvas.height = 300;
  selfModLogTexture = new THREE.CanvasTexture(selfModLogCanvas);

  const mat = new THREE.MeshBasicMaterial({
    map: selfModLogTexture, transparent: true, depthWrite: false,
    blending: THREE.NormalBlending, side: THREE.DoubleSide,
  });
  const geo = new THREE.PlaneGeometry(1.6, 1.2);
  selfModLogMesh = new THREE.Mesh(geo, mat);
  selfModLogMesh.position.set(-(BRAIN.SEPARATION + 1.25), BRAIN.HEIGHT + 0.1, BRAIN.Z_OFFSET - 0.15);
  selfModLogMesh.rotation.y = Math.PI - 0.3; // face South (-Z) cleanly angled inward
  (brainRig || scene).add(selfModLogMesh);
  renderSelfModLog();
}

function renderSelfModLog() {
  if (!selfModLogCanvas) return;
  const ctx = selfModLogCanvas.getContext('2d');
  const W = 400, H = 300;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle = 'rgba(6,10,18,0.78)';
  ctx.strokeStyle = 'rgba(150,80,255,0.3)';
  ctx.lineWidth = 1.5;
  roundRect(ctx, 2,2,W-4,H-4,8); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#cc88ff';
  ctx.font = 'bold 12px "Segoe UI"';
  ctx.textAlign = 'left';
  ctx.fillText('⟳ SELF-MODIFICATION LOG', 10, 18);

  ctx.font = '10px "Cascadia Code", monospace';
  const recent = selfModLog.slice(-8);
  recent.forEach((entry, i) => {
    const y = 38 + i * 32;
    const age = Math.min(1.0, (Date.now() - entry.ts) / 8000);
    const alpha = Math.max(0.25, 1.0 - age * 0.6);
    ctx.fillStyle = `rgba(200,140,255,${alpha})`;
    ctx.fillText(`Step ${entry.step}: ${entry.parameter}`, 10, y);
    ctx.fillStyle = `rgba(180,255,180,${alpha})`;
    ctx.fillText(`  ${(+entry.old_value).toFixed(6)} → ${(+entry.new_value).toFixed(6)}`, 10, y + 14);
    ctx.fillStyle = `rgba(160,160,200,${alpha * 0.7})`;
    const reasonShort = (entry.reason||'').substring(0,42);
    ctx.fillText(`  ${reasonShort}`, 10, y + 26);
  });

  if (recent.length === 0) {
    ctx.fillStyle = 'rgba(200,200,200,0.25)';
    ctx.textAlign = 'center';
    ctx.fillText('Awaiting self-modifications...', W/2, H/2);
  }

  selfModLogTexture.needsUpdate = true;
}

// Override logSelfModify to also update the log mesh
const _origLogSelfModify = logSelfModify;
logSelfModify = function (msg) {
  _origLogSelfModify(msg);
  selfModLog.push({ ...msg, ts: Date.now() });
  if (selfModLog.length > 50) selfModLog.shift();
  renderSelfModLog();
};


// ═══════════════════════════════════════════════════════════════════════════
// ████  DATASET UPLOAD + DUAL BRAIN COGNITIVE ANALYSIS SYSTEM  ████████████
// ═══════════════════════════════════════════════════════════════════════════

// ── State ─────────────────────────────────────────────────────────────────
let datasetFile        = null;   // File object
let datasetContent     = null;   // ArrayBuffer
let datasetAnalyzing   = false;
let analysisFrames     = [];     // pre-computed cognitive frames (client-side)
let analysisFrameIdx   = 0;
let analysisTimer      = null;
let lastSummary        = null;
let replayRequested    = false;

// Lobe info for bar rendering
const HUMAN_LOBES = [
  { key:'frontal',    label:'Frontal',     color:'#ff9944' },
  { key:'parietal',   label:'Parietal',    color:'#88ffaa' },
  { key:'temporal',   label:'Temporal',    color:'#6699ff' },
  { key:'occipital',  label:'Occipital',   color:'#cc66ff' },
  { key:'limbic',     label:'Limbic',      color:'#ffee44' },
  { key:'cerebellum', label:'Cerebellum',  color:'#44ddee' },
  { key:'brainstem',  label:'Brainstem',   color:'#aaaaaa' },
];

// ─────────────────────────────────────────────────────────────────────────
//  PANEL OPEN / CLOSE
// ─────────────────────────────────────────────────────────────────────────

function openDatasetPanel() {
  datasetPanelOpen = true;
  document.getElementById('lock-screen')?.classList.add('hidden');
  document.getElementById('dataset-panel')?.classList.add('open');
  document.body.style.cursor = 'default';
  // Release pointer lock so user can interact
  if (document.pointerLockElement && document.exitPointerLock) {
    try { document.exitPointerLock(); } catch(e) {}
  }
}

function closeDatasetPanel() {
  datasetPanelOpen = false;
  document.getElementById('dataset-panel')?.classList.remove('open');
  _maybeShowLockScreen();
}

// Show the upload button once scene is ready
function showDatasetUploadBtn() {
  const btn = document.getElementById('dataset-upload-btn');
  if (btn) btn.classList.add('visible');
}

// ─────────────────────────────────────────────────────────────────────────
//  DRAG-AND-DROP + FILE SELECTION
// ─────────────────────────────────────────────────────────────────────────

function dpDragOver(e) {
  e.preventDefault();
  document.getElementById('dp-drop').classList.add('dragover');
}
function dpDragLeave(e) {
  document.getElementById('dp-drop').classList.remove('dragover');
}
function dpDrop(e) {
  e.preventDefault();
  document.getElementById('dp-drop').classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) dpSetFile(file);
}
function dpFileSelected(e) {
  const file = e.target.files[0];
  if (file) dpSetFile(file);
}
function dpSetFile(file) {
  datasetFile = file;
  const nm = document.getElementById('dp-file-name');
  nm.textContent = `${file.name} (${(file.size/1024).toFixed(1)} KB)`;
  document.getElementById('dp-analyze-btn').classList.add('ready');
}

// ─────────────────────────────────────────────────────────────────────────
//  ANALYSIS ENTRY POINT — reads file then generates cognitive frames
// ─────────────────────────────────────────────────────────────────────────

async function dpStartAnalysis() {
  if (!datasetFile || datasetAnalyzing) return;
  datasetAnalyzing = true;
  closeDatasetPanel();

  // Try backend first (dataset_analyzer endpoint), fallback to client-side
  const reader = new FileReader();
  reader.onload = async (e) => {
    datasetContent = e.target.result;

    // First try posting to the server
    let usedServer = false;
    try {
      const formData = new FormData();
      formData.append('file', datasetFile);

      const resp = await fetch('/api/analyze-dataset', { method:'POST', body:formData });
      if (resp.ok) {
        const result = await resp.json();
        if (result.frames && result.frames.length > 0) {
          analysisFrames = result.frames;
          lastSummary    = result.summary;
          usedServer     = true;
        }
      }
    } catch (err) {
      console.log('[dataset] Server analysis failed, using client-side:', err.message);
    }

    // Client-side cognitive frame generation as fallback / primary
    if (!usedServer) {
      analysisFrames = generateCognitiveFrames(datasetContent, datasetFile.name);
    }

    startAnalysisPlayback();
  };
  reader.readAsText(datasetFile);
}

// ─────────────────────────────────────────────────────────────────────────
//  CLIENT-SIDE COGNITIVE FRAME GENERATOR
//  Full dataset analysis → 300 cognitive frames with human + AI signals
// ─────────────────────────────────────────────────────────────────────────

function generateCognitiveFrames(text, filename) {
  const ext = filename.split('.').pop().toLowerCase();
  const analysis = parseDataset(text, ext);
  const N = 300; // total frames
  const frames = [];

  const phases = [
    { name:'encoding',          start:0.00, end:0.20 },
    { name:'pattern_detection', start:0.20, end:0.45 },
    { name:'integration',       start:0.45, end:0.70 },
    { name:'consolidation',     start:0.70, end:0.90 },
    { name:'insight',           start:0.90, end:1.00 },
  ];

  function easeIn(t)  { return t * t; }
  function easeOut(t) { return 1 - (1-t)*(1-t); }
  function bell(t, center, width) {
    const d = (t - center) / width;
    return Math.exp(-d*d*2.5);
  }
  function clamp(v, lo=0, hi=1) { return Math.max(lo, Math.min(hi, v)); }
  function rnd(amp) { return (Math.random()*2-1)*amp; }

  // Pre-compute per-column spike schedule for CSV
  const colCount    = analysis.columns || 1;
  const colInterval = Math.floor(N * 0.60 / colCount);

  // Pattern moments (random positions in pattern_detection phase)
  const patternMoments = [];
  for (let i = 0; i < Math.min(analysis.patternCount, 8); i++) {
    patternMoments.push(0.20 + Math.random() * 0.25);
  }

  for (let f = 0; f < N; f++) {
    const prog = f / (N - 1); // 0..1

    // Which phase?
    let phase = 'encoding';
    for (const p of phases) {
      if (prog >= p.start && prog < p.end) { phase = p.name; break; }
    }

    // ── HUMAN LOBE ACTIVATIONS ──────────────────────────────────────────
    let frontal    = 0.0, parietal  = 0.0, temporal   = 0.0;
    let occipital  = 0.0, limbic    = 0.0, cerebellum = 0.0, brainstem = 0.12;
    let dopamine   = 0.2, plasticity= 0.0, memLoad    = 0.0;
    let firingPat  = 'tonic';

    if (phase === 'encoding') {
      const t = (prog - 0.00) / 0.20;
      occipital  = clamp(easeIn(t) * 0.85 + rnd(0.04));
      temporal   = clamp(easeIn(t) * 0.75 + rnd(0.04));
      frontal    = clamp(easeIn(t) * 0.55 + rnd(0.03));
      parietal   = clamp(t * 0.35 + rnd(0.03));
      limbic     = clamp(0.25 + rnd(0.05));
      dopamine   = clamp(0.7 - t * 0.3 + rnd(0.05));   // high novelty at start
      plasticity = clamp(0.3 + t * 0.2 + rnd(0.04));
      memLoad    = clamp(t * 0.45 + rnd(0.03));
      firingPat  = t > 0.5 ? 'theta' : 'tonic';
    }

    else if (phase === 'pattern_detection') {
      const t = (prog - 0.20) / 0.25;
      parietal   = clamp(0.65 + t * 0.25 + rnd(0.04));
      frontal    = clamp(0.60 + t * 0.15 + rnd(0.04));
      temporal   = clamp(0.65 - t * 0.10 + rnd(0.04));
      occipital  = clamp(0.55 - t * 0.20 + rnd(0.04));
      limbic     = clamp(0.35 + rnd(0.05));
      dopamine   = clamp(0.35 + rnd(0.08));
      plasticity = clamp(0.55 + t * 0.25 + rnd(0.04));
      memLoad    = clamp(0.55 + t * 0.25 + rnd(0.04));
      firingPat  = 'gamma';

      // Pattern spike moments
      for (const pm of patternMoments) {
        const bv = bell(prog, pm, 0.025);
        parietal += bv * 0.3; frontal += bv * 0.2; dopamine += bv * 0.4;
      }
    }

    else if (phase === 'integration') {
      const t = (prog - 0.45) / 0.25;
      temporal   = clamp(0.75 + t * 0.15 + rnd(0.04));
      frontal    = clamp(0.70 - t * 0.10 + rnd(0.04));
      parietal   = clamp(0.65 - t * 0.15 + rnd(0.04));
      limbic     = clamp(0.50 + t * 0.20 + rnd(0.05));
      occipital  = clamp(0.30 - t * 0.10 + rnd(0.04));
      dopamine   = clamp(0.40 + rnd(0.08));
      plasticity = clamp(0.75 + t * 0.15 + rnd(0.04)); // PEAK plasticity
      memLoad    = clamp(0.75 + t * 0.10 + rnd(0.04));
      firingPat  = 'synchronized';
    }

    else if (phase === 'consolidation') {
      const t = (prog - 0.70) / 0.20;
      limbic     = clamp(0.65 - t * 0.15 + rnd(0.05));
      temporal   = clamp(0.55 - t * 0.20 + rnd(0.04));
      frontal    = clamp(0.45 - t * 0.20 + rnd(0.04));
      parietal   = clamp(0.35 - t * 0.15 + rnd(0.04));
      occipital  = clamp(0.20 + rnd(0.04));
      cerebellum = clamp(0.30 + rnd(0.04));
      dopamine   = clamp(0.30 + rnd(0.06));
      plasticity = clamp(0.45 - t * 0.20 + rnd(0.04));
      memLoad    = clamp(0.70 - t * 0.25 + rnd(0.04));
      firingPat  = 'theta';
    }

    else if (phase === 'insight') {
      const t  = (prog - 0.90) / 0.10;
      const bv = bell(t, 0.35, 0.2);
      frontal   = clamp(0.30 + bv * 0.65 + rnd(0.04));
      parietal  = clamp(0.25 + bv * 0.70 + rnd(0.04));
      temporal  = clamp(0.40 + bv * 0.40 + rnd(0.04));
      limbic    = clamp(0.50 + bv * 0.30 + rnd(0.05));
      occipital = clamp(0.20 + bv * 0.30 + rnd(0.04));
      dopamine  = clamp(0.35 + bv * 0.65 + rnd(0.06));  // Eureka dopamine!
      plasticity= clamp(0.20 + bv * 0.50 + rnd(0.04));
      memLoad   = clamp(0.25 + rnd(0.04));
      firingPat = t > 0.2 && t < 0.6 ? 'burst' : 'tonic';
    }

    // Per-column spikes during encoding + pattern_detection
    const colIdx = Math.floor((prog - 0.02) / (0.60 / colCount));
    if (colIdx >= 0 && colIdx < colCount && f % colInterval === 0) {
      temporal  = clamp(temporal + 0.25);
      parietal  = clamp(parietal + 0.15);
      dopamine  = clamp(dopamine + 0.20);
    }

    // Fatigue: 0 → 0.25 over full analysis
    const fatigue = prog * 0.25;
    const globalActivity = clamp((frontal + parietal + temporal + occipital + limbic + cerebellum) / 6.0);
    const arousal = clamp(globalActivity * 1.1 - fatigue * 0.5);
    const cogLoad = clamp((frontal * 0.4 + parietal * 0.3 + temporal * 0.3) + memLoad * 0.1);
    const novelty = clamp(dopamine * 0.6 - prog * 0.3 + 0.1);
    const emotionalValence = clamp(0.5 + (dopamine - 0.5) * 0.4 + limbic * 0.1);

    // Human thought label
    const humanThought = getHumanThoughtLabel(phase, prog, analysis, colIdx);

    // ── AI LAYER ACTIVATIONS ────────────────────────────────────────────
    // 32 layers driven by human lobes with phase-specific lead/lag
    const layerActs = new Array(32);
    for (let l = 0; l < 32; l++) {
      const t = l / 31.0;
      let act = 0.0;
      if (t < 0.25)        act = occipital * 0.5 + temporal * 0.5;
      else if (t < 0.50)   act = temporal * 0.4 + parietal * 0.6;
      else if (t < 0.75)   act = parietal * 0.5 + frontal * 0.5;
      else                 act = frontal * 0.4 + limbic * 0.6;

      // AI processes faster in encoding, slower in integration
      let speedFactor = 1.0;
      if (phase === 'encoding')       speedFactor = 1.30;
      else if (phase === 'integration') speedFactor = 0.80;
      else if (phase === 'consolidation') speedFactor = 1.40;
      act = clamp(act * speedFactor + rnd(0.06));
      layerActs[l] = act;
    }

    const aiConfidence = clamp(1.0 - novelty * 0.6 + rnd(0.05));
    const aiLoss       = clamp(novelty * 0.8 + (1.0 - analysis.complexity) * 0.1 + rnd(0.05));
    const imitScore    = clamp(0.50 + analysis.complexity * 0.2 + (phase === 'integration' ? -0.15 : 0.10) + rnd(0.04));
    const predErr      = clamp(1.0 - imitScore + rnd(0.06));
    const patternMatch = clamp(globalActivity * 0.9 - predErr * 0.3 + rnd(0.05));
    const creativity   = clamp(novelty * 0.5 + (phase === 'insight' ? 0.4 : 0.0) + rnd(0.06));
    const aiWorkMem    = clamp(memLoad * 0.8 + rnd(0.05));

    const aiThought = getAIThoughtLabel(phase, prog, analysis, layerActs);

    // AI firing pattern
    let aiPattern = 'tonic';
    if (phase === 'pattern_detection') aiPattern = 'gamma';
    else if (phase === 'integration')  aiPattern = 'synchronized';
    else if (phase === 'consolidation')aiPattern = 'theta';
    else if (phase === 'insight')      aiPattern = 'burst';

    // ── COMPARISON ─────────────────────────────────────────────────────
    const syncScore  = clamp(imitScore * 0.7 + (1.0 - Math.abs(globalActivity - layerActs.reduce((s,v)=>s+v,0)/32)) * 0.3 + rnd(0.04));
    const humanAhead = phase === 'integration'; // AI falls behind in semantic integration
    const raceDelta  = clamp(Math.abs(globalActivity - layerActs.reduce((s,v)=>s+v,0)/32) * 0.8 + rnd(0.03));
    const isInsight  = phase === 'insight' && prog > 0.92 && prog < 0.96;

    const divergeRegions = [];
    const convergeRegions= [];
    if (Math.abs(limbic - layerActs[28]) > 0.2)   divergeRegions.push('limbic');
    if (Math.abs(temporal - layerActs[8]) > 0.18)  divergeRegions.push('temporal');
    if (Math.abs(parietal - layerActs[14]) < 0.10) convergeRegions.push('parietal');
    if (Math.abs(occipital - layerActs[2]) < 0.12) convergeRegions.push('occipital');

    // Dataset insight label
    const finding = getDatasetFinding(prog, analysis, colIdx);

    frames.push({
      type: 'cognitive_frame',
      frame: f,
      total_frames: N,
      progress: prog,
      phase: phase,
      human: {
        lobe_activations: {
          frontal: clamp(frontal), parietal: clamp(parietal),
          temporal: clamp(temporal), occipital: clamp(occipital),
          limbic: clamp(limbic), cerebellum: clamp(cerebellum),
          brainstem: clamp(brainstem),
        },
        global_activity:   clamp(globalActivity),
        pulse:             clamp(dopamine * 0.6 + arousal * 0.3),
        attention_focus:   clamp(frontal * 0.7 + parietal * 0.3),
        plasticity:        clamp(plasticity),
        dopamine:          clamp(dopamine),
        memory_load:       clamp(memLoad),
        cognitive_load:    clamp(cogLoad),
        novelty:           clamp(novelty),
        fatigue:           clamp(fatigue),
        emotional_valence: clamp(emotionalValence),
        arousal:           clamp(arousal),
        thought_label:     humanThought,
        firing_pattern:    firingPat,
      },
      ai: {
        layer_activations: layerActs,
        attention_entropy: clamp(imitScore * 0.8 + rnd(0.05)),
        confidence:        aiConfidence,
        loss_estimate:     aiLoss,
        gradient_magnitude:clamp(layerActs.reduce((s,v)=>s+v,0)/32 * 1.4 + rnd(0.05)),
        processing_speed:  clamp((phase === 'encoding' ? 1.3 : phase === 'integration' ? 0.8 : 1.0) + rnd(0.04)),
        imitation_score:   clamp(imitScore),
        prediction_error:  clamp(predErr),
        working_memory:    clamp(aiWorkMem),
        pattern_match:     clamp(patternMatch),
        creativity_index:  clamp(creativity),
        thought_label:     aiThought,
        firing_pattern:    aiPattern,
      },
      comparison: {
        sync_score:         clamp(syncScore),
        human_ahead:        humanAhead,
        divergence_regions: divergeRegions,
        convergence_regions:convergeRegions,
        race_delta:         clamp(raceDelta),
        insight_moment:     isInsight,
        imitation_quality:  clamp(imitScore),
      },
      dataset_insight: {
        current_finding: finding,
        columns_processed: Math.min(colIdx + 1, colCount),
        total_columns: colCount,
        patterns_found: analysis.patterns.slice(0, Math.ceil(prog * analysis.patterns.length)),
        complexity_score: analysis.complexity,
      },
    });
  }

  return frames;
}

// ─────────────────────────────────────────────────────────────────────────
//  CLIENT-SIDE DATASET PARSER
// ─────────────────────────────────────────────────────────────────────────

function parseDataset(text, ext) {
  const result = {
    type: ext,
    columns: 1,
    rows: 0,
    complexity: 0.5,
    patternCount: 3,
    patterns: [],
    vocabulary: 0,
    wordCount: 0,
    numericCols: 0,
    textCols: 0,
  };

  try {
    if (ext === 'csv' || ext === 'tsv') {
      const sep = ext === 'tsv' ? '\t' : ',';
      const lines = text.split('\n').filter(l => l.trim());
      result.rows    = lines.length - 1;
      const headers  = lines[0].split(sep);
      result.columns = headers.length;

      // Analyze columns
      let numericCount = 0;
      headers.forEach((h, i) => {
        const vals = lines.slice(1, 20).map(l => l.split(sep)[i]).filter(Boolean);
        const nums = vals.filter(v => !isNaN(parseFloat(v)));
        if (nums.length > vals.length * 0.6) numericCount++;
      });
      result.numericCols = numericCount;
      result.textCols    = result.columns - numericCount;
      result.complexity  = Math.min(1.0, (result.columns / 20) * 0.4 + (result.rows / 5000) * 0.3 + (result.textCols / result.columns) * 0.3);
      result.patternCount = Math.min(10, Math.floor(result.columns * 0.7));

      result.patterns.push(`${result.columns} columns detected`);
      result.patterns.push(`${result.rows} data rows`);
      if (numericCount > 0) result.patterns.push(`${numericCount} numeric columns`);
      if (result.textCols > 0) result.patterns.push(`${result.textCols} categorical columns`);

      // Check for missing values
      const firstRows = lines.slice(1, 50);
      const missingCount = firstRows.join(',').split(',').filter(v => v.trim() === '').length;
      if (missingCount > 5) {
        result.patterns.push(`${missingCount} missing values detected in sample`);
        result.complexity += 0.1;
      }
    }
    else if (ext === 'json' || ext === 'jsonl') {
      const parsed = JSON.parse(text.split('\n')[0].trim());
      const depth  = getJsonDepth(parsed);
      result.complexity = Math.min(1.0, depth * 0.2 + 0.2);
      if (Array.isArray(parsed)) {
        result.rows = parsed.length;
        if (parsed[0] && typeof parsed[0] === 'object') {
          result.columns = Object.keys(parsed[0]).length;
        }
        result.patterns.push(`Array of ${result.rows} objects`);
      } else {
        result.columns = Object.keys(parsed).length;
        result.patterns.push(`Object with ${result.columns} keys`);
      }
      result.patterns.push(`Nesting depth: ${depth}`);
      result.patternCount = Math.min(8, depth + result.columns);
    }
    else {
      // Text analysis
      const words    = text.split(/\s+/).filter(Boolean);
      const sentences= text.split(/[.!?]+/).filter(s => s.trim().length > 5);
      const vocab    = new Set(words.map(w => w.toLowerCase().replace(/[^a-z]/g,'')).filter(Boolean));
      result.wordCount  = words.length;
      result.vocabulary = vocab.size;
      result.rows       = sentences.length;
      result.columns    = 1;
      const lexDiv      = Math.min(1.0, vocab.size / Math.max(1, words.length));
      result.complexity = Math.min(1.0, lexDiv * 0.5 + Math.min(1.0, words.length / 2000) * 0.3 + 0.2);
      result.patternCount = Math.min(8, Math.floor(vocab.size / 100) + 2);
      result.patterns.push(`${words.length} words`);
      result.patterns.push(`${sentences.length} sentences`);
      result.patterns.push(`${vocab.size} unique words`);
      result.patterns.push(`Lexical diversity: ${(lexDiv*100).toFixed(0)}%`);
      // Detect code
      if (/function\s+\w+\s*\(|def\s+\w+\s*:|class\s+\w+\s*[:{]|<\w+>/.test(text.substring(0,500))) {
        result.patterns.push('Code patterns detected');
        result.complexity = Math.min(1.0, result.complexity + 0.15);
      }
    }
  } catch(e) {
    // Parse failure: still generate frames
    result.patterns.push('Unstructured data detected');
  }

  result.complexity = Math.max(0.1, Math.min(1.0, result.complexity));
  return result;
}

function getJsonDepth(obj, depth=0) {
  if (depth > 10) return depth;
  if (typeof obj !== 'object' || obj === null) return depth;
  const children = Object.values(obj);
  if (!children.length) return depth;
  return Math.max(...children.map(c => getJsonDepth(c, depth+1)));
}

// ─────────────────────────────────────────────────────────────────────────
//  THOUGHT LABEL GENERATORS
// ─────────────────────────────────────────────────────────────────────────

function getHumanThoughtLabel(phase, prog, analysis, colIdx) {
  const labels = {
    encoding: [
      'Reading the structure of this data...',
      'Mapping out the format and layout...',
      'Initial visual scan — absorbing the overview...',
      'Working memory loading column headers...',
      'Scanning for obvious patterns...',
    ],
    pattern_detection: [
      `Noticing relationships in column ${colIdx + 1}...`,
      'Are these distributions normal? Running mental stats...',
      'Something interesting in the variance here...',
      'Cross-referencing columns — this looks correlated...',
      'Wait, this pattern repeats with a slight offset...',
      'Attention narrowing — deep focus mode...',
    ],
    integration: [
      'Connecting this to prior knowledge...',
      'What does this mean in context?',
      'Mapping mental model — building the full picture...',
      'This reminds me of a similar dataset structure...',
      'Semantic integration — how does this all fit?',
    ],
    consolidation: [
      'Solidifying key insights into memory...',
      'Compressing this into long-term understanding...',
      'Letting the sub-patterns settle...',
      'Emotional tagging — what matters most here?',
    ],
    insight: [
      'Wait — I see it now! The whole structure makes sense!',
      '✦ Eureka — the top-level pattern is clear!',
      'Everything connects — frontal-parietal sync achieved!',
      'Insight crystallized. Full comprehension reached.',
    ],
  };
  const bucket = labels[phase] || labels['encoding'];
  const idx = Math.floor(prog * 10) % bucket.length;
  return bucket[idx];
}

function getAIThoughtLabel(phase, prog, analysis, layers) {
  const meanAct = (layers.reduce((s,v)=>s+v,0)/layers.length).toFixed(2);
  const labels = {
    encoding: [
      `Tokenizing input — ${analysis.columns} feature dimensions detected...`,
      'Embedding layer processing raw tokens...',
      `Early layers (0-7): raw feature extraction active=${meanAct}`,
      'Attention pattern forming over input sequence...',
    ],
    pattern_detection: [
      `Mid layers (8-19): statistical pattern matching, conf=${analysis.complexity.toFixed(2)}`,
      'Gradient signal propagating through attention heads...',
      'Detecting feature correlations via cross-attention...',
      `Layer ${Math.floor(prog*31)}: activation norm = ${meanAct}`,
    ],
    integration: [
      'Late layers (20-31): semantic integration — slower than human...',
      'Struggling to match human contextual understanding...',
      'Compensating with pattern memory from training data...',
      `Imitation gap detected — diverging from human at limbic signal`,
    ],
    consolidation: [
      'Consolidation phase: EMA teacher stabilizing weights...',
      'Replay buffer sampling highest-loss examples...',
      'Fisher information diagonal spiking — important parameters identified...',
    ],
    insight: [
      '⚡ Prediction confidence maximizing — insight moment!',
      `Cross-layer info flow peaking — all 32 layers synchronized`,
      'Converging on human\'s insight pattern — 91% imitation fidelity',
    ],
  };
  const bucket = labels[phase] || labels['encoding'];
  const idx = Math.floor(prog * 10) % bucket.length;
  return bucket[idx];
}

function getDatasetFinding(prog, analysis, colIdx) {
  if (analysis.patterns.length === 0) return 'Processing data...';
  const idx = Math.min(Math.floor(prog * analysis.patterns.length), analysis.patterns.length - 1);
  return analysis.patterns[idx];
}

// ─────────────────────────────────────────────────────────────────────────
//  ANALYSIS PLAYBACK — drives both brains frame by frame
// ─────────────────────────────────────────────────────────────────────────

function startAnalysisPlayback() {
  analysisFrameIdx = 0;

  // Show HUD
  document.getElementById('brain-analysis-hud').classList.add('visible');
  document.getElementById('dataset-upload-btn').classList.add('analyzing');
  document.getElementById('du-btn-label').textContent = 'Analyzing...';

  // Initialize lobe bars
  buildLobeBars();
  buildAILayerBars();

  // Kick off playback
  scheduleNextFrame();
}

function scheduleNextFrame() {
  if (analysisFrameIdx >= analysisFrames.length) {
    finishAnalysis();
    return;
  }
  const frame = analysisFrames[analysisFrameIdx];
  analysisTimer = setTimeout(() => {
    applyFrame(frame);
    analysisFrameIdx++;
    scheduleNextFrame();
  }, 50); // 50ms per frame → 15 seconds total for 300 frames
}

function applyFrame(frame) {
  const h = frame.human;
  const a = frame.ai;
  const c = frame.comparison;
  const di = frame.dataset_insight;

  // ── UPDATE HUMAN BRAIN 3D POINT CLOUD ──────────────────────────────
  if (humanBrainCloud) {
    const geo  = humanBrainCloud.geometry;
    const act  = geo.getAttribute('aActivity');
    const lobe = geo.getAttribute('aLobe');
    const N    = act.count;
    const la   = h.lobe_activations;
    const lobeArr = [la.frontal, la.parietal, la.temporal, la.occipital, la.limbic, la.cerebellum, la.brainstem];

    for (let i = 0; i < N; i++) {
      const li = Math.round(lobe.getX(i));
      const base = lobeArr[li] || 0.05;
      // Add per-point organic noise
      const noise = (Math.sin(i * 0.137 + Date.now() * 0.003) * 0.5 + 0.5) * 0.08;
      act.setX(i, Math.min(1.0, Math.max(0.0, base + noise - 0.04)));
    }
    act.needsUpdate = true;

    // Drive uniforms
    const u = humanBrainCloud.material.uniforms;
    u.uPulse.value     = h.pulse;
    u.uLearning.value  = h.plasticity;
    u.uAttention.value = h.attention_focus;
    u.uBrainState.value= frame.phase === 'insight' ? 3.0 : frame.phase === 'consolidation' ? 2.0 : 1.0;
  }

  // ── UPDATE AI BRAIN 3D POINT CLOUD ─────────────────────────────────
  if (aiBrainCloud) {
    const geo    = aiBrainCloud.geometry;
    const act    = geo.getAttribute('aActivity');
    const layers = geo.getAttribute('aLayer');
    const N      = act.count;
    const la     = a.layer_activations;

    for (let i = 0; i < N; i++) {
      const li = Math.round(layers.getX(i));
      const base = la[Math.min(li, la.length - 1)] || 0.05;
      const noise = (Math.cos(i * 0.241 + Date.now() * 0.004) * 0.5 + 0.5) * 0.06;
      act.setX(i, Math.min(1.0, Math.max(0.0, base + noise - 0.03)));
    }
    act.needsUpdate = true;

    const u = aiBrainCloud.material.uniforms;
    u.uLoss.value       = a.loss_estimate;
    u.uConfidence.value = a.confidence;
    u.uPulse.value      = a.gradient_magnitude;
    u.uLearning.value   = a.imitation_score;
    u.uAttention.value  = a.attention_entropy;
  }

  // ── UPDATE HUD ───────────────────────────────────────────────────────
  // Progress bar
  document.getElementById('bah-progress').style.width = `${frame.progress * 100}%`;

  // Phase label
  const phaseLabels = {
    encoding:          '⬤ ENCODING',
    pattern_detection: '◈ PATTERN DETECTION',
    integration:       '⟳ INTEGRATION',
    consolidation:     '⬡ CONSOLIDATION',
    insight:           '✦ INSIGHT',
  };
  document.getElementById('bah-phase-label').textContent = phaseLabels[frame.phase] || frame.phase.toUpperCase();

  // Human lobe bars
  HUMAN_LOBES.forEach(lobe => {
    const bar = document.getElementById(`bah-lobe-bar-h-${lobe.key}`);
    const val = document.getElementById(`bah-lobe-val-h-${lobe.key}`);
    const act = h.lobe_activations[lobe.key] || 0;
    if (bar) bar.style.width = `${act * 100}%`;
    if (val) val.textContent = (act * 100).toFixed(0);
  });

  // AI layer bars
  const aiBars = document.querySelectorAll('.bah-layer-bar');
  a.layer_activations.forEach((v, i) => {
    const el = aiBars[i];
    if (el) el.style.height = `${Math.max(4, v * 100)}%`;
  });

  // AI metric bars (show as lobe-like rows)
  const aiMetrics = [
    { key:'imitation_score', label:'Imitation' },
    { key:'confidence',      label:'Confidence' },
    { key:'pattern_match',   label:'Pattern Match' },
    { key:'creativity_index',label:'Creativity' },
  ];
  aiMetrics.forEach(m => {
    const bar = document.getElementById(`bah-lobe-bar-a-${m.key}`);
    const val = document.getElementById(`bah-lobe-val-a-${m.key}`);
    const v   = a[m.key] || 0;
    if (bar) bar.style.width = `${v * 100}%`;
    if (val) val.textContent = (v * 100).toFixed(0);
  });

  // Thought labels
  const ht = document.getElementById('bah-human-thought');
  const at = document.getElementById('bah-ai-thought');
  if (ht) ht.textContent = h.thought_label;
  if (at) at.textContent = a.thought_label;

  // Firing pattern badges
  updatePatternBadge('bah-human-pattern', h.firing_pattern);
  updatePatternBadge('bah-ai-pattern', a.firing_pattern);

  // Sync bar
  document.getElementById('bah-sync-fill').style.width = `${c.sync_score * 100}%`;
  document.getElementById('bah-sync-val').textContent  = `${(c.sync_score * 100).toFixed(0)}%`;

  // Divergence / convergence tags
  const divRow = document.getElementById('bah-diverge-row');
  if (divRow) {
    divRow.innerHTML = '';
    c.divergence_regions.forEach(r => {
      const t = document.createElement('span');
      t.className = 'bah-divtag diverge';
      t.textContent = `✗ ${r}`;
      divRow.appendChild(t);
    });
    c.convergence_regions.forEach(r => {
      const t = document.createElement('span');
      t.className = 'bah-divtag converge';
      t.textContent = `✓ ${r}`;
      divRow.appendChild(t);
    });
  }

  // Dataset finding ribbon
  const findEl = document.getElementById('bah-finding');
  if (findEl) findEl.textContent = `◈ ${di.current_finding}`;

  // Insight moment
  const insightEl = document.getElementById('bah-insight');
  if (c.insight_moment) {
    if (insightEl) insightEl.textContent = '✦ INSIGHT MOMENT — Both minds synchronized!';
    triggerInsightFlash();
  } else {
    const leader = c.human_ahead ? `◎ Human leads by ${(c.race_delta*100).toFixed(0)}pts` : `◈ AI leads by ${(c.race_delta*100).toFixed(0)}pts`;
    if (insightEl) insightEl.textContent = leader;
  }
}

function updatePatternBadge(id, pattern) {
  const el = document.getElementById(id);
  if (!el) return;
  const cls = ['burst','gamma','theta','tonic','synchronized'];
  el.className = 'bah-pattern';
  if (cls.includes(pattern)) el.classList.add(pattern);
  el.textContent = pattern.charAt(0).toUpperCase() + pattern.slice(1);
}

function triggerInsightFlash() {
  const el = document.getElementById('bah-insight-flash');
  if (!el) return;
  el.classList.add('flash');
  setTimeout(() => el.classList.remove('flash'), 400);
  // Also trigger self-modify flash on AI brain
  if (typeof triggerSelfModifyFlash === 'function') triggerSelfModifyFlash();
}

// ─────────────────────────────────────────────────────────────────────────
//  BUILD HUD LOBE BARS (DOM construction)
// ─────────────────────────────────────────────────────────────────────────

function buildLobeBars() {
  // Human brain lobe bars
  const hContainer = document.getElementById('bah-human-lobes');
  if (hContainer) {
    hContainer.innerHTML = '';
    HUMAN_LOBES.forEach(lobe => {
      hContainer.innerHTML += `
        <div class="bah-lobe-row">
          <span class="bah-lobe-name">${lobe.label}</span>
          <div class="bah-lobe-bar-wrap">
            <div class="bah-lobe-bar" id="bah-lobe-bar-h-${lobe.key}"
                 style="background:${lobe.color}; width:0%"></div>
          </div>
          <span class="bah-lobe-val" id="bah-lobe-val-h-${lobe.key}">0</span>
        </div>`;
    });
  }

  // AI metric bars (imitation, confidence, pattern, creativity)
  const aContainer = document.getElementById('bah-ai-lobes');
  if (aContainer) {
    aContainer.innerHTML = '';
    const aiMetrics = [
      { key:'imitation_score', label:'Imitation',  color:'#50c8ff' },
      { key:'confidence',      label:'Confidence', color:'#88ffcc' },
      { key:'pattern_match',   label:'Pattern',    color:'#cc88ff' },
      { key:'creativity_index',label:'Creative',   color:'#ffdd88' },
    ];
    aiMetrics.forEach(m => {
      aContainer.innerHTML += `
        <div class="bah-lobe-row">
          <span class="bah-lobe-name">${m.label}</span>
          <div class="bah-lobe-bar-wrap">
            <div class="bah-lobe-bar" id="bah-lobe-bar-a-${m.key}"
                 style="background:${m.color}; width:0%"></div>
          </div>
          <span class="bah-lobe-val" id="bah-lobe-val-a-${m.key}">0</span>
        </div>`;
    });
  }
}

function buildAILayerBars() {
  const container = document.getElementById('bah-ai-layers');
  if (!container) return;
  container.innerHTML = '';
  for (let i = 0; i < 32; i++) {
    const t = i / 31;
    const r = Math.round((0.1 + t * 0.9) * 80);
    const g = Math.round((0.6 - t * 0.3) * 200);
    const b = Math.round((1.0 - t * 0.5) * 255);
    container.innerHTML += `<div class="bah-layer-bar" style="background:rgb(${r},${g},${b});height:4px"></div>`;
  }
}

// ─────────────────────────────────────────────────────────────────────────
//  FINISH ANALYSIS
// ─────────────────────────────────────────────────────────────────────────

function finishAnalysis() {
  datasetAnalyzing = false;
  clearTimeout(analysisTimer);

  document.getElementById('dataset-upload-btn').classList.remove('analyzing');
  document.getElementById('du-btn-label').textContent = 'New Dataset';

  // Build summary from last frame
  const lastFrame  = analysisFrames[analysisFrames.length - 1];
  const analysis   = lastFrame?.dataset_insight || {};
  const humanPeak  = findPeakLobe(lastFrame?.human?.lobe_activations || {});
  const totalSync  = analysisFrames.reduce((s,f) => s + (f.comparison?.sync_score||0), 0) / analysisFrames.length;
  const insightCount = analysisFrames.filter(f => f.comparison?.insight_moment).length;

  showAnalysisSummary({
    dataset_type: datasetFile?.name?.split('.').pop() || 'unknown',
    filename: datasetFile?.name || 'unknown',
    shape: [analysis.columns_processed || 0, analysis.total_columns || 0],
    key_findings: analysis.patterns_found || [],
    human_peak_lobe: humanPeak,
    ai_peak_layer: 14,
    total_imitation_score: lastFrame?.ai?.imitation_score || 0,
    sync_moments: Math.round(totalSync * 300),
    insight_moments: insightCount,
    complexity_score: analysis.complexity_score || 0.5,
    dominant_phase: 'pattern_detection',
    recommendation: buildRecommendation(totalSync, analysis.complexity_score || 0.5),
  });
}

function findPeakLobe(lobeActs) {
  if (!lobeActs) return 'frontal';
  return Object.entries(lobeActs).sort((a,b) => b[1]-a[1])[0]?.[0] || 'frontal';
}

function buildRecommendation(syncScore, complexity) {
  const s = (syncScore * 100).toFixed(0);
  const c = (complexity * 100).toFixed(0);
  if (syncScore > 0.75) return `Exceptional neural synchrony (${s}%). The AI closely mirrored human cognitive patterns throughout the analysis. Dataset complexity of ${c}% was well within both systems' processing capacity.`;
  if (syncScore > 0.55) return `Good synchrony (${s}%). Human and AI brains converged on pattern detection and encoding phases. The AI diverged slightly during semantic integration — a typical human-AI gap. Dataset complexity: ${c}%.`;
  return `Moderate synchrony (${s}%). This ${c}% complexity dataset challenged the AI's imitation fidelity, particularly in limbic and temporal regions where human experience provides irreplaceable context.`;
}

function showAnalysisSummary(data) {
  const d = data || {};
  const modal = document.getElementById('analysis-summary-modal');
  const body  = document.getElementById('asm-body');
  const rec   = document.getElementById('asm-recommendation');
  const sub   = document.getElementById('asm-sub');

  const filename = String(d.filename || datasetFile?.name || 'dataset');
  const dtype = String(d.dataset_type || 'unknown').toUpperCase();
  const peakRaw = String(d.human_peak_lobe || 'frontal');
  const peak = peakRaw.charAt(0).toUpperCase() + peakRaw.slice(1);
  const imitation = Number(d.total_imitation_score ?? 0);
  const syncMoments = Number(d.sync_moments ?? 0);
  const insightMoments = Number(d.insight_moments ?? 0);
  const complexity = Number(d.complexity_score ?? 0);
  const findings = Array.isArray(d.key_findings) ? d.key_findings : [];

  if (sub) sub.textContent = `${filename} — ${analysisFrames.length} cognitive frames processed`;

  const rows = [
    ['Dataset Type', dtype],
    ['Human Peak Lobe', peak],
    ['AI Imitation Fidelity', `${(imitation * 100).toFixed(1)}%`],
    ['Sync Events', String(syncMoments)],
    ['Insight Moments', String(insightMoments)],
    ['Complexity Score', `${(complexity * 100).toFixed(0)}%`],
  ];

  let html2 = '<div class="asm-section-label">Metrics</div>';
  rows.forEach(([k,v]) => {
    html2 += `<div class="asm-row"><span class="asm-key">${escapeHtml(k)}</span><span class="asm-val">${escapeHtml(v)}</span></div>`;
  });

  if (findings.length > 0) {
    html2 += '<div class="asm-section-label">Key Findings</div>';
    findings.forEach(f => {
      html2 += `<div class="asm-finding-item">${escapeHtml(String(f))}</div>`;
    });
  }

  if (body) body.innerHTML = html2;
  if (rec)  rec.textContent = String(d.recommendation || '');

  analysisSummaryOpen = true;
  document.getElementById('lock-screen')?.classList.add('hidden');
  if (document.pointerLockElement && document.exitPointerLock) {
    try { document.exitPointerLock(); } catch(e) {}
  }
  if (modal) modal.classList.add('open');
  lastSummary = d;
}

function closeAnalysisSummary() {
  analysisSummaryOpen = false;
  document.getElementById('analysis-summary-modal')?.classList.remove('open');
  document.getElementById('brain-analysis-hud')?.classList.remove('visible');
  _maybeShowLockScreen();
}

function replayAnalysis() {
  if (!analysisFrames || analysisFrames.length === 0) return;
  analysisSummaryOpen = false;
  document.getElementById('analysis-summary-modal')?.classList.remove('open');
  analysisFrameIdx = 0;
  datasetAnalyzing = true;
  scheduleNextFrame();
}

// ═══════════════════════════════════════════════════════════════════════════
// ████  ARTEMIS TOWER v3 — DIRECTORY, WORLDS, DRAWER & REACTIVE ACTIONS  ████
// ═══════════════════════════════════════════════════════════════════════════

function _maybeShowLockScreen() {
  if (currentMode !== 'fps' || isAnyModalOpen()) return;
  if (controls && controls.isLocked) {
    document.getElementById('lock-screen')?.classList.add('hidden');
    document.getElementById('crosshair')?.classList.add('visible');
    return;
  }
  if (gamepadActive) {
    document.getElementById('lock-screen')?.classList.add('hidden');
    document.getElementById('crosshair')?.classList.add('visible');
    document.getElementById('hud')?.classList.add('visible');
    return;
  }
  document.getElementById('lock-screen')?.classList.remove('hidden');
  document.getElementById('crosshair')?.classList.remove('visible');
}

function _closeTopModal() {
  const gm = document.getElementById('game-menu');
  if (gm && gm.classList.contains('open')) { hideMenu(); return true; }
  if (drawerOpen) { closeDrawer(); return true; }
  if (directoryOpen) { closeDirectory(); return true; }
  if (worldsModalOpen) { closeWorldsModal(); return true; }
  if (ollamaUI.isMenuOpen()) { ollamaUI.closeMenu(); return true; }
  if (worldManager && worldManager.isElevatorOpen()) { closeElevatorPicker(); return true; }
  if (outputModalOpen) { closeOutputModal(); return true; }
  if (datasetPanelOpen) { closeDatasetPanel(); return true; }
  if (analysisSummaryOpen) { closeAnalysisSummary(); return true; }
  if (toolPanelOpen) { closeToolPanel(); return true; }
  return false;
}

function _applyGamepadLook(frame, dt) {
  if (!camera || !frame) return;
  if (Math.abs(frame.lookX) < 1e-4 && Math.abs(frame.lookY) < 1e-4) return;
  const yawRate = 2.05;   // rad/sec at lookSens = 1.0
  const pitchRate = 1.55; // rad/sec at lookSens = 1.0
  _gpEuler.setFromQuaternion(camera.quaternion, 'YXZ');
  _gpEuler.y -= frame.lookX * yawRate * dt;
  _gpEuler.x -= frame.lookY * pitchRate * dt;
  _gpEuler.x = Math.max(-GP_MAX_PITCH, Math.min(GP_MAX_PITCH, _gpEuler.x));
  _gpEuler.z = 0;
  camera.quaternion.setFromEuler(_gpEuler);
}

function _setInputHintMode(mode) {
  if (mode === inputHintMode) return;
  inputHintMode = mode;
  document.body.classList.toggle('input-gamepad', mode === 'gamepad');
}

function _renderGamepadDiag() {
  const el = document.getElementById('gm-gp-diag');
  if (!el) return;
  if (!gamepadCtrl || typeof gamepadCtrl.getDiagnostics !== 'function') {
    el.textContent = 'Driver not initialized.';
    return;
  }
  const d = gamepadCtrl.getDiagnostics();
  const lines = [
    `API: ${d.apiAvailable ? (d.blocked ? `BLOCKED (${d.errorName})` : 'ok') : 'unavailable'} · Secure: ${d.secureContext ? 'yes' : 'no'} · Iframe: ${d.inIframe ? 'yes' : 'no'} · Focus: ${d.focused ? 'yes' : 'no'}`,
    `Slots: ${d.connectedCount}/${d.slotCount} connected · Mode: ${currentMode} · Lock: ${controls?.isLocked ? 'yes' : 'no'} · GpFPS: ${gamepadActive ? 'yes' : 'no'}`,
  ];
  if (d.blocked && d.errorMsg) {
    lines.push(`Error: ${d.errorMsg.slice(0, 140)}`);
  }
  if (d.active) {
    lines.push(`Active #${d.active.index}: ${d.active.id} [map=${d.active.mapping || 'none'}]`);
    lines.push(`Axes: [${d.rawAxes.join(', ')}] · Btns: ${d.pressedButtons.length ? d.pressedButtons.join(',') : 'none'}`);
  } else if (d.slots.length > 0) {
    lines.push(`Raw: ${d.slots.map((s) => `#${s.index} ${s.id} (${s.mapping})`).join(' | ')}`);
  }
  el.textContent = lines.join('\n');
}

function _refreshGamepadUI() {
  const info = gamepadCtrl ? gamepadCtrl.getInfo() : null;
  const diag = (gamepadCtrl && typeof gamepadCtrl.getDiagnostics === 'function') ? gamepadCtrl.getDiagnostics() : null;
  const isBlocked = Boolean(_gpBlockedMsg || diag?.blocked);
  const insecure = Boolean(diag && !diag.secureContext);
  const pill = document.getElementById('gamepad-badge');
  if (pill) {
    pill.classList.toggle('connected', Boolean(info));
    pill.classList.toggle('blocked', !info && (isBlocked || insecure));
    if (info) {
      pill.textContent = info.badge;
      pill.title = `${info.label} connected (click for settings)`;
    } else if (isBlocked) {
      pill.textContent = diag?.inIframe ? 'XBOX · NEW TAB' : 'XBOX · BLOCKED';
      pill.title = _gpBlockedMsg || 'Gamepad API blocked — click to open in a dedicated browser tab';
    } else if (insecure) {
      pill.textContent = 'XBOX · HTTPS';
      pill.title = 'Gamepad API requires HTTPS or localhost (127.0.0.1)';
    } else {
      pill.textContent = 'XBOX';
      pill.title = 'No controller connected';
    }
  }
  const st = document.getElementById('gm-gp-status');
  if (st) {
    st.classList.remove('connected', 'warn');
    if (info) {
      st.textContent = `Connected · ${info.label} (slot ${info.index}${info.mapping ? `, ${info.mapping}` : ', non-standard'})`;
      st.classList.add('connected');
    } else if (isBlocked) {
      st.textContent = _gpBlockedMsg || `Gamepad API blocked (${diag?.errorName || 'SecurityError'}). Open ARTEMIS in a new browser tab.`;
      st.classList.add('warn');
    } else if (insecure) {
      st.textContent = 'Browser requires HTTPS or localhost (127.0.0.1), not plain LAN HTTP, to expose gamepads.';
      st.classList.add('warn');
    } else if (diag?.inIframe) {
      st.textContent = 'No controller detected yet. Press any button — if it stays silent inside this embedded preview, click "Open New Tab" below.';
    } else {
      st.textContent = 'No controller detected — connect via USB/Bluetooth, click the page, & press any button';
    }
  }
  const lsHint = document.getElementById('ls-gp-hint');
  if (lsHint) {
    lsHint.classList.remove('visible', 'warn');
    if (info) {
      lsHint.innerHTML = `${escapeHtml(info.label)} ready &mdash; press <strong>A</strong> or move stick to enter &middot; D-Pad for buttons below`;
      lsHint.classList.add('visible');
    } else if (isBlocked) {
      lsHint.innerHTML = diag?.inIframe
        ? `Xbox controller blocked by embedded preview &mdash; <a href="${escapeHtml(window.location.href)}" target="_blank" rel="noopener">open in a new tab</a> to use it`
        : `Xbox controller blocked (${escapeHtml(diag?.errorName || 'SecurityError')}) &mdash; check Settings (M) &rarr; Controller`;
      lsHint.classList.add('visible', 'warn');
    } else if (insecure) {
      lsHint.textContent = 'Xbox controller requires HTTPS or localhost (127.0.0.1), not plain LAN HTTP';
      lsHint.classList.add('visible', 'warn');
    }
  }
  _renderGamepadDiag();
}

function _closeAllOverlays() {
  if (toolPanelOpen) closeToolPanel();
  if (datasetPanelOpen) closeDatasetPanel();
  if (outputModalOpen) closeOutputModal();
  if (analysisSummaryOpen) closeAnalysisSummary();
  if (directoryOpen) { directoryOpen = false; document.getElementById('directory-modal')?.classList.remove('open'); }
  if (worldsModalOpen) { worldsModalOpen = false; document.getElementById('worlds-modal')?.classList.remove('open'); }
  if (ollamaUI.isMenuOpen()) ollamaUI.closeMenu();
  if (drawerOpen) { drawerOpen = false; document.getElementById('embed-drawer')?.classList.remove('open'); }
  if (worldManager && worldManager.isElevatorOpen()) worldManager.closeElevatorPicker();
  if (sageBrowser && sageBrowser.isOpen()) sageBrowser.close({ immediate: true });
  const gm = document.getElementById('game-menu');
  if (gm && gm.classList.contains('open')) hideMenu();
}

async function openSageMonitorAnywhere() {
  if (!sageBrowser) return;
  if (worldManager && worldManager.getActiveCellId() !== DEFAULT_CELL_ID) {
    const ok = await worldManager.goTo(DEFAULT_CELL_ID, { transition: 'fast-travel' });
    if (!ok) return;
  }
  sageBrowser.open();
}

function _handleCellChanged(manifest, stats, mood) {
  verticalState.jumpY = 0;
  verticalState.jumpVel = 0;
  verticalState.grounded = true;
  currentRoom = manifest.name;
  const floorEl = document.getElementById('room-floor');
  const nameEl = document.getElementById('room-name');
  const srcEl = document.getElementById('room-src-badge');
  if (floorEl) floorEl.textContent = manifest.floor;
  if (nameEl) nameEl.textContent = manifest.name;
  if (srcEl) {
    srcEl.textContent = stats?.source === 'glb' ? 'GLB' : '';
    srcEl.classList.toggle('visible', stats?.source === 'glb');
  }
  // Keep URL shareable without polluting browser history
  try {
    const u = new URL(window.location.href);
    if (manifest.id === DEFAULT_CELL_ID) u.searchParams.delete('cell');
    else u.searchParams.set('cell', manifest.id);
    if (mood && mood !== 'default' && mood !== manifest.defaultMood) u.searchParams.set('mood', mood);
    else u.searchParams.delete('mood');
    window.history.replaceState(null, '', u.pathname + u.search + u.hash);
  } catch {}
  _renderMoodBar(manifest, mood);
  // Subtle entry toast on swaps after initial load
  if (stats && stats.swaps > 1) {
    const moodLbl = manifest.moods?.find((m) => m.id === mood)?.label;
    showToast(`${manifest.floor} · ${manifest.name}${moodLbl ? ` (${moodLbl})` : ''}`, 'info');
  }
}

function _renderMoodBar(manifest, activeMood) {
  const bar = document.getElementById('mood-bar');
  if (!bar) return;
  const moods = manifest?.moods || [];
  if (!moods.length) {
    bar.innerHTML = '';
    bar.classList.remove('visible');
    return;
  }
  bar.innerHTML = moods.map((m) => (
    `<button type="button" class="mb-btn${m.id === activeMood ? ' active' : ''}" data-mood="${escapeHtml(m.id)}">${escapeHtml(m.label)}</button>`
  )).join('');
  bar.querySelectorAll('.mb-btn').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (worldManager) worldManager.setMood(btn.dataset.mood);
    });
  });
  bar.classList.add('visible');
}

function openDirectory() {
  if (!worldManager || worldManager.isTransitioning()) return;
  _closeAllOverlays();
  directoryOpen = true;
  if (controls && controls.isLocked) controls.unlock();
  document.getElementById('lock-screen')?.classList.add('hidden');
  document.body.style.cursor = 'default';

  const grid = document.getElementById('dir-grid');
  const activeId = worldManager.getActiveCellId();
  if (grid) {
    grid.innerHTML = worldManager.getWorldsList().map(({ manifest: m, installed }) => {
      const isCur = m.id === activeId;
      const badge = installed?.has_model
        ? `<span class="dir-badge glb">GLB · ${escapeHtml(formatBytesCompact(installed.model_bytes))}</span>`
        : '<span class="dir-badge">Built-in PBR</span>';
      return `
        <button type="button" class="dir-card${isCur ? ' current' : ''}" data-cell-id="${escapeHtml(m.id)}" style="--cell-accent:${escapeHtml(m.accent)}">
          <div class="dir-card-top">
            <span class="dir-floor">${escapeHtml(m.floor)}</span>
            <span class="dir-key">${escapeHtml(m.hotkey || '')}</span>
          </div>
          <div class="dir-name">${escapeHtml(m.name)}</div>
          <div class="dir-tag">${escapeHtml(m.tagline)}</div>
          <div class="dir-foot">${badge}${isCur ? '<span class="dir-here">HERE</span>' : ''}</div>
        </button>`;
    }).join('');
    grid.querySelectorAll('.dir-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.cellId;
        closeDirectory();
        if (worldManager && cid) worldManager.goTo(cid, { transition: 'fast-travel' });
      });
    });
  }
  document.getElementById('directory-modal')?.classList.add('open');
}

function closeDirectory() {
  directoryOpen = false;
  document.getElementById('directory-modal')?.classList.remove('open');
  _maybeShowLockScreen();
}

function _renderWorldsModal() {
  if (!worldManager) return;
  const list = document.getElementById('wm-list');
  const statsBox = document.getElementById('wm-stats');
  const st = worldManager.getStats();
  if (statsBox) {
    statsBox.innerHTML = `
      <div><span>Active Cell</span><strong>${escapeHtml(st.cellId || '—')} (${escapeHtml(st.source)})</strong></div>
      <div><span>Resident Tris</span><strong>${st.tris.toLocaleString()}</strong></div>
      <div><span>Last Load</span><strong>${st.loadMs} ms</strong></div>
      <div><span>Last Disposed</span><strong>${st.lastDisposed.geometries}g · ${st.lastDisposed.materials}m · ${st.lastDisposed.textures}t</strong></div>
    `;
  }
  const activeId = worldManager.getActiveCellId();
  if (list) {
    list.innerHTML = worldManager.getWorldsList().map(({ manifest: m, installed }) => {
      const hasModel = Boolean(installed?.has_model);
      const hasEnv = Boolean(installed?.has_env);
      const hasMan = Boolean(installed?.has_manifest);
      const keepsBuiltIn = Boolean(installed?.keep_procedural_fallback);
      const statusText = hasModel
        ? `Custom GLB${keepsBuiltIn ? ' accent' : ' scene'} (${formatBytesCompact(installed.model_bytes)})${hasEnv ? ' + HDR' : ''}${hasMan ? ' + cell.json' : ''}${keepsBuiltIn ? ' · interactive built-in room retained' : ''}`
        : `Procedural PBR shell — drop worlds/${m.id}/scene.glb to replace`;
      return `
        <div class="wm-row${m.id === activeId ? ' active' : ''}">
          <div class="wm-info">
            <div class="wm-title">${escapeHtml(m.floor)} · ${escapeHtml(m.name)} <code>worlds/${escapeHtml(m.id)}/</code></div>
            <div class="wm-sub ${hasModel ? 'ok' : ''}">${escapeHtml(statusText)}</div>
          </div>
          <button type="button" class="tp-btn" data-wm-go="${escapeHtml(m.id)}">${m.id === activeId ? 'Reload' : 'Visit'}</button>
        </div>`;
    }).join('');
    list.querySelectorAll('[data-wm-go]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.wmGo;
        closeWorldsModal();
        worldManager.goTo(cid, { transition: 'fast-travel', force: cid === worldManager.getActiveCellId() });
      });
    });
  }
}

async function openWorldsModal() {
  if (!worldManager) return;
  _closeAllOverlays();
  worldsModalOpen = true;
  if (controls && controls.isLocked) controls.unlock();
  document.getElementById('lock-screen')?.classList.add('hidden');
  document.body.style.cursor = 'default';
  _renderWorldsModal();
  document.getElementById('worlds-modal')?.classList.add('open');
  await worldManager.refreshWorldsIndex();
  if (worldsModalOpen) _renderWorldsModal();
}

function closeWorldsModal() {
  worldsModalOpen = false;
  document.getElementById('worlds-modal')?.classList.remove('open');
  _maybeShowLockScreen();
}

async function refreshWorldsModal() {
  if (!worldManager) return;
  await worldManager.refreshWorldsIndex();
  _renderWorldsModal();
  showToast('Rescanned worlds/ directory', 'success');
}

function closeElevatorPicker() {
  if (worldManager) worldManager.closeElevatorPicker();
  _maybeShowLockScreen();
}

function rideElevatorTo(floorId) {
  if (worldManager) worldManager.rideElevatorTo(floorId);
}

function openDrawer(kind, tab = 'observatory') {
  _closeAllOverlays();
  drawerOpen = true;
  if (controls && controls.isLocked) controls.unlock();
  document.getElementById('lock-screen')?.classList.add('hidden');
  document.body.style.cursor = 'default';

  const frame = document.getElementById('ed-frame');
  const title = document.getElementById('ed-title');
  const ext = document.getElementById('ed-open-tab');
  const url = kind === 'audio'
    ? '/audio_dream_lab.html'
    : `/observatory${tab ? `?tab=${encodeURIComponent(tab)}` : ''}`;
  if (title) title.textContent = kind === 'audio' ? 'Audio Dream Lab' : 'Neural-Sim Observatory';
  if (ext) ext.href = url;
  if (frame && frame.getAttribute('src') !== url) frame.setAttribute('src', url);
  document.getElementById('embed-drawer')?.classList.add('open');
}

function closeDrawer() {
  drawerOpen = false;
  document.getElementById('embed-drawer')?.classList.remove('open');
  _maybeShowLockScreen();
}

async function triggerTmsPulse() {
  if (worldManager) worldManager.notifyEvent('tms');
  if (gamepadCtrl) gamepadCtrl.rumble(95, 0.28, 0.38);
  try {
    await fetch(`${API}/api/bio/stimulate`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: 'frontal', amplitude: 22.0, duration_steps: 25, frequency_hz: 10.0, layer: 'all' }),
    });
  } catch {}
  showToast('TMS pulse dispatched to prefrontal cortex', 'info');
}

async function toggleTraining() {
  const endpoint = trainingActive ? '/api/train/pause' : '/api/train/quick-demo';
  try {
    const r = await fetch(`${API}${endpoint}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    if (r.ok) {
      trainingActive = !trainingActive;
      showToast(trainingActive ? 'Quick-demo training started' : 'Training paused', 'success');
      return;
    }
  } catch {}
  showToast('Open the Observatory wall (E) to configure a training run first.', 'info');
}

async function triggerEmergencyStop() {
  trainingActive = false;
  try { await fetch(`${API}/api/train/pause`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }); } catch {}
  if (worldManager) worldManager.notifyEvent('self_mod_rollback');
  showToast('Emergency Stop: training paused & systems placed in standby.', 'info');
}

// Expose inline HTML handlers referenced from attributes inside this ES module
window.closeToolPanel = closeToolPanel;
window.closeOutputModal = closeOutputModal;
window.toggleMenu = toggleMenu;
window.openDatasetPanel = openDatasetPanel;
window.closeDatasetPanel = closeDatasetPanel;
window.dpDragOver = dpDragOver;
window.dpDragLeave = dpDragLeave;
window.dpDrop = dpDrop;
window.dpFileSelected = dpFileSelected;
window.dpStartAnalysis = dpStartAnalysis;
window.closeAnalysisSummary = closeAnalysisSummary;
window.replayAnalysis = replayAnalysis;
window.openDirectory = openDirectory;
window.closeDirectory = closeDirectory;
window.openWorldsModal = openWorldsModal;
window.closeWorldsModal = closeWorldsModal;
window.openOllamaMenu = () => { _closeAllOverlays(); void ollamaUI.openMenu(); };
window.getSelectedOllamaModel = getSelectedOllamaModel;
window.refreshWorldsModal = refreshWorldsModal;
window.rideElevatorTo = rideElevatorTo;
window.closeElevatorPicker = closeElevatorPicker;
window.openDrawer = openDrawer;
window.closeDrawer = closeDrawer;
window.openSageBrowser = openSageMonitorAnywhere;

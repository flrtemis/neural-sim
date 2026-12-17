/**
 * world_manifests.js — Pure declarative blueprints, visual theme DNA, tool
 * catalog, and geometry/collision helpers for ARTEMIS Tower v3 ("The Concourse").
 *
 * Intentionally free of Three.js / DOM dependencies so it can be unit-tested
 * directly under `node --test`.
 */

export const DEFAULT_CELL_ID = 'central-atrium';

export const EYE_H = 1.65;
export const DOOR_W = 2.8;
export const DOOR_H = 2.6;
export const PLAYER_RADIUS = 0.36;

export const CELL_ID_RE = /^[a-z0-9][a-z0-9-]{0,47}$/;

/**
 * Shared warm mid-century architectural palette (preserved verbatim from v1/v2
 * dashboard_3d.js & dashboard_3d.css so all 7 realms feel like one HQ).
 */
export const THEME = Object.freeze({
  wall: 0xe8e0d4,
  wallHex: '#e8e0d4',
  ceiling: 0xf0ece4,
  ceilingHex: '#f0ece4',
  floor: 0x3a3832,
  floorHex: '#3a3832',
  walnut: 0x5a4a38,
  walnutHex: '#5a4a38',
  doorFrame: 0x4a3a2a,
  doorFrameHex: '#4a3a2a',
  doorWood: 0x6a5a48,
  brass: 0xd4c5a9,
  brassHex: '#d4c5a9',
  brassHandle: 0xb8a888,
  muted: 0x8a7e6a,
  mutedHex: '#8a7e6a',
  tungsten: 0xfff4e0,
  tungstenBright: 0xfff8ee,
  bezel: 0x1a1a1a,
  steel: 0x8a8a8a,
  desk: 0x5a5048,
  screenBg: '#0c0e10',
  screenCyan: '#a0c0d0',
  screenTint: 0xd4d8e2, // Safe under UnrealBloomPass threshold 0.85
  statusOk: '#6a9a6a',
  statusWarn: '#c4a070',
  statusErr: '#a85a5a',
  bgDark: 0x1a1a1a,
});

export const TRANSITION_STYLES = Object.freeze(['auto', 'door', 'focus', 'fast-travel', 'instant']);

/**
 * Elevator spine floors in vertical order (top to bottom).
 */
export const ELEVATOR_FLOORS = Object.freeze([
  { id: 'L+3', label: 'L+3', title: 'Orbital Deck', subtitle: 'File Galaxy · Space', cellId: 'observatory-deck', mood: 'orbital', angle: -1.12, accent: '#8aaab8' },
  { id: 'L+2', label: 'L+2', title: 'Rooftop Deck', subtitle: 'File Galaxy · City', cellId: 'observatory-deck', mood: 'rooftop', angle: -0.38, accent: '#c4a070' },
  { id: 'L0',  label: 'L0',  title: 'Central Atrium', subtitle: 'Main Concourse & Sage', cellId: 'central-atrium', mood: 'auto', angle: 0.38, accent: '#d4c5a9' },
  { id: 'B1',  label: 'B1',  title: 'Ops Vault', subtitle: 'Playbooks & Guardian', cellId: 'ops-vault', mood: 'default', angle: 1.12, accent: '#9a88b8' },
]);

export const CELL_ORDER = Object.freeze([
  'central-atrium',
  'neural-observatory',
  'common-ground',
  'makers-garage',
  'acoustic-sanctuary',
  'ops-vault',
  'observatory-deck',
]);

/**
 * Complete catalog of the 7 themed WorldCells (single-cell VRAM streaming).
 * Coordinate convention: +Z = North, -Z = South, +X = East, -X = West.
 * Camera yaw convention (Three.js YXZ): forward = (-sin(yaw), 0, -cos(yaw)).
 *   yaw = 0        -> South (-Z)
 *   yaw = Math.PI  -> North (+Z)
 *   yaw = -PI/2    -> East  (+X)
 *   yaw = +PI/2    -> West  (-X)
 */
export const CELL_CATALOG = Object.freeze({
  'central-atrium': {
    id: 'central-atrium',
    hotkey: '1',
    floor: 'L0',
    wing: 'Center',
    name: 'Central Atrium',
    shortName: 'Atrium',
    tagline: 'Main Concourse & Sage’s Lounge',
    accent: '#a09888',
    areaM2: 324,
    heightM: 7.5,
    farClip: 60,
    audioProfile: 'atrium',
    defaultTransition: 'door',
    spawn: { pos: [0, EYE_H, -6.8], yaw: Math.PI }, // Facing North (+Z) straight into the hall
    sageAnchor: { pos: [5.9, 0, -4.1], yaw: 1.05, label: 'Sage · Lounge' },
    defaultMood: 'auto',
    moods: [],
    hasSageMonitor: true,
    hasBrains: false,
    tools: ['artemis', 'youtube', 'tv', 'lumen', 'artemis-mcp'],
    narrator: 'The Central Atrium. Warm plaster, walnut, and brass at the spine of everything — five wings and an elevator outward, and Sage’s monitor waiting on the east wall.',
    description: 'Double-height landing hall with Sage’s 3.84 m standalone 3-channel cinema monitor, the Operations status triptych, facility directory, ticking wall clock, and streaming gates to every wing.',
    sketchfabTip: 'Drop a warm baked modern office, loft, or double-height gallery GLB into worlds/central-atrium/scene.glb.',
  },
  'neural-observatory': {
    id: 'neural-observatory',
    hotkey: '2',
    floor: 'L0 · N',
    wing: 'North',
    name: 'Neural Observatory',
    shortName: 'Neural Lab',
    tagline: 'Dual-Brain Chamber & Live Telemetry',
    accent: '#8aaab8',
    areaM2: 201,
    heightM: 8.0,
    farClip: 48,
    audioProfile: 'neural',
    defaultTransition: 'door',
    spawn: { pos: [0, EYE_H, -6.4], yaw: Math.PI }, // Facing North (+Z) straight at the dual brains
    sageAnchor: { pos: [-2.6, 0, -4.8], yaw: -2.4, label: 'Sage · Observer' },
    defaultMood: 'default',
    moods: [],
    hasSageMonitor: false,
    hasBrains: true,
    tools: ['neural-sim'],
    narrator: 'The Neural Observatory. One thousand ninety spiking biological neurons coupled to a live transformer — every chart wrapped across the rotunda walls around them.',
    description: 'Circular stepped amphitheater hosting the dual anatomical 3D brains at center stage, surrounded by curved live walls for Observatory, Diagnostics, Transformer Lab, Bio Cortex & Pharm, and Self-Modify.',
    sketchfabTip: 'A round light-baked gallery with a central pedestal or clean sci-fi lab drops right into worlds/neural-observatory/scene.glb.',
  },
  'common-ground': {
    id: 'common-ground',
    hotkey: '3',
    floor: 'L0 · E',
    wing: 'East',
    name: 'Common Ground',
    shortName: 'City Overlook',
    tagline: 'Living City Terrace · Comms & Shared World',
    accent: '#c4a070',
    areaM2: 260,
    heightM: 12.0,
    farClip: 1800,
    audioProfile: 'city',
    defaultTransition: 'door',
    spawn: { pos: [-7.8, EYE_H, 0], yaw: -Math.PI / 2 }, // Facing East (+X) out toward the skyline
    sageAnchor: { pos: [4.8, 0, -2.6], yaw: 2.1, label: 'Sage · Balcony' },
    defaultMood: 'warm-dusk',
    moods: [
      { id: 'morning', label: 'Morning Sun' },
      { id: 'golden-hour', label: 'Golden Hour' },
      { id: 'warm-dusk', label: 'Warm Dusk' },
      { id: 'rainy-night', label: 'Rainy Night' },
    ],
    hasSageMonitor: false,
    hasBrains: false,
    tools: ['common-ground', 'comms', 'edge-chat-relay', 'universe', 'eotr'],
    narrator: 'Common Ground. Step past the glass and the whole city opens up — encrypted comms, shared rooms, and a quiet terrace to look out from.',
    description: 'Elevated concrete-and-walnut city overlook terrace with a 360° skyline, glass balustrade, pergola, atmosphere switcher, and kiosks for Common Ground, Comms, EdgeChatRelay, Universe, and EOTR.',
    sketchfabTip: 'Layer a PBR city block or rooftop terrace into worlds/common-ground/scene.glb plus an optional env.hdr skyline.',
  },
  'makers-garage': {
    id: 'makers-garage',
    hotkey: '4',
    floor: 'L0 · W',
    wing: 'West',
    name: 'The Maker’s Garage',
    shortName: 'Garage',
    tagline: 'Build · Reverse-Engineer · Reconstruct',
    accent: '#88a888',
    areaM2: 252,
    heightM: 5.2,
    farClip: 52,
    audioProfile: 'garage',
    defaultTransition: 'door',
    spawn: { pos: [7.4, EYE_H, 0], yaw: Math.PI / 2 }, // Facing West (-X) across all three bays
    sageAnchor: { pos: [4.8, 0, -2.8], yaw: 0.7, label: 'Sage · Workbench' },
    defaultMood: 'default',
    moods: [],
    hasSageMonitor: false,
    hasBrains: false,
    tools: [
      'converter-gui', 'artemis-server', 'agent', 'local_ollama_arena_agent',
      'ghidra', 'ghidra-scripts', 'frida', 'frida-hooks', 'ref-apks', 'mirror',
      'wireshark', 'gateway', 'mobile-networking', 'phone', 'llm-bridge',
    ],
    narrator: 'The Garage. Three honest bays — fabrication, teardown, and wiring. Everything built by hand, taken apart to understand it, and reconstructed better than it started.',
    description: 'Sealed-concrete private workshop with exposed steel trusses, butcher-block benches, pegboards, portrait ADB mirror stand, and a sectional bay door across Fabrication, Reverse-Engineering, and Networking bays.',
    sketchfabTip: 'Drop a realistic garage or baked industrial warehouse GLB into worlds/makers-garage/scene.glb.',
  },
  'acoustic-sanctuary': {
    id: 'acoustic-sanctuary',
    hotkey: '5',
    floor: 'L0 · SW',
    wing: 'South-West',
    name: 'Acoustic Sanctuary',
    shortName: 'Sound Studio',
    tagline: 'Audio Dream Lab · Voice & Expression',
    accent: '#b89878',
    areaM2: 120,
    heightM: 4.0,
    farClip: 40,
    audioProfile: 'studio',
    defaultTransition: 'door',
    spawn: { pos: [0, EYE_H, -3.7], yaw: Math.PI }, // Facing North (+Z) toward mixing desk & visualizer wall
    sageAnchor: { pos: [-3.4, 0, 1.4], yaw: -1.1, label: 'Sage · Vocal Booth' },
    defaultMood: 'default',
    moods: [],
    hasSageMonitor: false,
    hasBrains: false,
    tools: ['audio-dream-lab', 'ears', 'csm', 'speech-to-speech', 'kalidoface'],
    narrator: 'The Acoustic Sanctuary. Slatted walnut diffusers, warm glass, and a quiet floor where sound turns visible — listening, speaking, and expression.',
    description: 'Intimate boutique listening room and vocal studio with a 4.2 m live audio-reactive Audio Dream Lab visualizer wall, mixing desk, condenser mic, and stations for Ears, CSM-1B, speech-to-speech, and Kalidoface.',
    sketchfabTip: 'Drop a baked warm recording studio or cozy listening lounge GLB into worlds/acoustic-sanctuary/scene.glb.',
  },
  'ops-vault': {
    id: 'ops-vault',
    hotkey: '6',
    floor: 'B1',
    wing: 'Sub-Level',
    name: 'Ops Vault',
    shortName: 'Ops Vault',
    tagline: 'Playbooks · Guardian · Live Logs',
    accent: '#9a88b8',
    areaM2: 168,
    heightM: 3.8,
    farClip: 44,
    audioProfile: 'vault',
    defaultTransition: 'elevator',
    spawn: { pos: [0, EYE_H, -4.4], yaw: Math.PI }, // Facing North (+Z) toward tactical console & log wall
    sageAnchor: { pos: [3.2, 0, -1.8], yaw: 1.9, label: 'Sage · Overwatch' },
    defaultMood: 'default',
    moods: [],
    hasSageMonitor: false,
    hasBrains: false,
    tools: ['playbooks', 'guardian', 'artemis-mcp'],
    narrator: 'Sub-level one — the Ops Vault. Calm racks, steady amber standby, and the quiet workers that handle playbooks, safety guards, and live logs.',
    description: 'Subterranean retro-modern control room with glass-enclosed server monoliths, a solid walnut tactical table, a guarded emergency-stop console, and a curved 3-panel live output and MCP log wall.',
    sketchfabTip: 'Drop a control room or decimated server room GLB into worlds/ops-vault/scene.glb.',
  },
  'observatory-deck': {
    id: 'observatory-deck',
    hotkey: '7',
    floor: 'L+2 / L+3',
    wing: 'Crown',
    name: 'Observatory Deck',
    shortName: 'File Galaxy',
    tagline: 'Rooftop & Orbital Dome · Files & Archives',
    accent: '#8aaab8',
    areaM2: 314,
    heightM: 10.0,
    farClip: 2600,
    audioProfile: 'dome',
    bgm: Object.freeze({
      url: 'https://user.uploads.dev/file/5ca2c3e11243c1dec20b274ce6d8d2ec.mp3',
      volume: 0.45,
      loop: true,
    }),
    defaultTransition: 'elevator',
    spawn: { pos: [0, EYE_H, -6.8], yaw: Math.PI }, // Facing North (+Z) across the central galaxy well
    sageAnchor: { pos: [3.8, 0, -4.2], yaw: 2.3, label: 'Sage · Dome' },
    defaultMood: 'orbital',
    moods: [
      { id: 'rooftop', label: 'L+2 Rooftop' },
      { id: 'orbital', label: 'L+3 Orbital' },
    ],
    hasSageMonitor: false,
    hasBrains: false,
    tools: ['file-galaxy', 'shared-files', 'exofs'],
    narrator: 'The Observatory Deck. Every folder mapped as starlight beneath a single glass dome — ride between twilight skyline and quiet low orbit.',
    description: 'Circular geodesic glass-domed deck with a central illuminated File Galaxy well, seamless Rooftop/Orbital altitude switch, and pedestals for Datasets, Experiment Recorder, shared-files, and exofs.',
    sketchfabTip: 'A baked glass space dome with a replaceable background drops cleanly into worlds/observatory-deck/scene.glb.',
  },
});

/**
 * Extended metadata for ecosystem tools beyond the original 16 TOOLS in
 * dashboard_3d.js (merged without breaking any existing tool ID).
 */
export const EXTRA_TOOLS = Object.freeze({
  'artemis-mcp': {
    name: 'ARTEMIS MCP Hub',
    desc: 'Standalone Model Context Protocol server bridging the ARTEMIS ecosystem (stdio zero-idle-RAM mode or silent 0.0.0.0:9090 SSE daemon; port 8000 strictly reserved/banned).',
    tags: ['Python', 'MCP', 'SSE :9090', 'Offline-First'],
    hasLaunch: false,
  },
  lumen: {
    name: 'Lumen Browser',
    desc: 'Native x64 C++ ultra-lightweight desktop browser kept for your own direct use while Sage runs her standalone 3-channel monitor inside the Atrium.',
    tags: ['C++', 'Win32', 'Lightweight'],
    hasLaunch: false,
  },
  youtube: {
    name: 'YouTube Media Dock',
    desc: 'Plays via Sage’s standalone MEDIA channel when yt-dlp is installed locally, with 3D HRTF spatial audio, transcripts, and still-frame capture.',
    tags: ['MEDIA', 'yt-dlp', 'HRTF 3D'],
    hasLaunch: false,
    action: 'open-sage-media',
  },
  tv: {
    name: 'ARTEMIS TV',
    desc: 'Ambient media & local playlist playback routed straight to Sage’s 3.84 m cinema wall in the Central Atrium — zero external casting or mirroring.',
    tags: ['MEDIA', 'Local', 'Spatial'],
    hasLaunch: false,
    action: 'open-sage-media',
  },
  'common-ground': {
    name: 'Common Ground',
    desc: 'Shared social & gathering visuals anchored to the living City Overlook terrace. Swap the surrounding skyline mood from the terrace dial.',
    tags: ['City', 'Shared Space', 'Visuals'],
    hasLaunch: false,
    action: 'cycle-mood',
  },
  'edge-chat-relay': {
    name: 'EdgeChatRelay',
    desc: 'Local relay bridge for routing prompts and collaborative sessions between desktop chat tabs and local ARTEMIS tooling.',
    tags: ['Relay', 'Local', 'Automation'],
    hasLaunch: false,
  },
  universe: {
    name: 'Universe (Avatar World)',
    desc: 'Embodied 3D LLM avatar architecture — Sage existing inside a persistent virtual world. Each cell exposes a dedicated Sage anchor point ready for her rigged avatar.',
    tags: ['Three.js', 'Avatar', 'Sage'],
    hasLaunch: false,
  },
  eotr: {
    name: 'EOTR Archive',
    desc: 'Companion project workspace and notes linked into the Common Ground social & research wing.',
    tags: ['Project', 'Docs'],
    hasLaunch: false,
  },
  agent: {
    name: 'ARTEMIS Agent',
    desc: 'Autonomous local task agent (dedicated port 8010; avoids PdaNet port 8000).',
    tags: ['Python', 'Agent', ':8010'],
    hasLaunch: false,
  },
  local_ollama_arena_agent: {
    name: 'Local Ollama Agent',
    desc: 'Connects to dynamically discovered WSL2 CUDA Ollama (via wsl hostname -I or OLLAMA_HOST) with NO_PROXY protection for 172.16.0.0/12.',
    tags: ['Ollama', 'WSL2/CUDA', ':11434'],
    hasLaunch: false,
  },
  'mobile-networking': {
    name: 'Mobile Networking',
    desc: 'Tethering, proxy bypass, and PdaNet-safe routing helpers (keeps port 8000 clear across every ARTEMIS service).',
    tags: ['Networking', 'Routing', 'NO_PROXY'],
    hasLaunch: false,
  },
  phone: {
    name: 'Phone Bridge',
    desc: 'Android companion bridge scripts paired with ADB Mirror and WireGuard gateway tooling.',
    tags: ['Android', 'ADB', 'Bridge'],
    hasLaunch: false,
  },
  'llm-bridge': {
    name: 'LLM Bridge',
    desc: 'Unified routing layer between local Ollama instances, neural-sim /api/chat, and ARTEMIS services.',
    tags: ['Python', 'Bridge', 'HTTP'],
    hasLaunch: false,
  },
  'audio-dream-lab': {
    name: 'Audio Dream Lab',
    desc: 'Private local-only Web Audio visualizer with felt-peak markers and schema-validated JSON session export/import.',
    tags: ['Web Audio', 'FFT', 'Local'],
    hasLaunch: false,
    url: '/audio-dream-lab',
    action: 'open-audio-drawer',
  },
  'speech-to-speech': {
    name: 'Speech-to-Speech',
    desc: 'Low-latency conversational voice pipeline uniting Ears transcription with neural voice synthesis.',
    tags: ['Audio', 'Realtime', 'Voice'],
    hasLaunch: false,
  },
  kalidoface: {
    name: '3D Kalidoface Mirror',
    desc: 'Expression and blendshape tracking pipeline (dedicated port 8030) for driving Sage’s facial animation.',
    tags: ['Tracking', 'Blendshapes', ':8030'],
    hasLaunch: false,
  },
  guardian: {
    name: 'ARTEMIS Guardian',
    desc: 'System watchdog, safety checks, and supervised service lifecycle control paired with the B1 Ops Vault playbooks.',
    tags: ['Python', 'Watchdog', 'Safety'],
    hasLaunch: false,
  },
  'file-galaxy': {
    name: 'File Galaxy v3',
    desc: 'GPU-accelerated 3D filesystem constellation supporting unlimited local streaming scans, 5 layouts, power search, and duplicate detection.',
    tags: ['WebGPU', 'WebGL2', '100% Local'],
    hasLaunch: false,
    action: 'enter-galaxy',
  },
  'shared-files': {
    name: 'Shared Files Exchange',
    desc: 'Local cross-device file staging area indexed cleanly alongside the Observatory Deck archive.',
    tags: ['Storage', 'Local'],
    hasLaunch: false,
  },
  exofs: {
    name: 'ExoFS',
    desc: 'Experimental virtual filesystem & indexing bridge designed to complement File Galaxy exploration.',
    tags: ['Filesystem', 'Storage'],
    hasLaunch: false,
  },
});

export function validateCellId(id) {
  return typeof id === 'string' && CELL_ID_RE.test(id);
}

/**
 * Unit horizontal forward vector for a Three.js YXZ camera yaw (radians).
 */
export function forwardFromYaw(yaw) {
  return { x: -Math.sin(yaw), y: 0, z: -Math.cos(yaw) };
}

/**
 * Yaw angle (radians) that points a Three.js camera along horizontal (dx, dz).
 */
export function yawToFace(dx, dz) {
  return Math.atan2(-dx, -dz);
}

/**
 * Outward normal of a Three.js plane (local +Z) rotated by rotY around +Y.
 */
export function planeNormalFromRotY(rotY) {
  return { x: Math.sin(rotY), y: 0, z: Math.cos(rotY) };
}

/**
 * Rotation-aware axis-aligned bounding box for a placed rectangular prop.
 */
export function rotatedRectAabb(cx, cz, w, d, rotY = 0, pad = 0.06, yMin = 0, yMax = 2.5) {
  const c = Math.abs(Math.cos(rotY));
  const s = Math.abs(Math.sin(rotY));
  const hx = (w * c + d * s) * 0.5 + pad;
  const hz = (w * s + d * c) * 0.5 + pad;
  return { x1: cx - hx, z1: cz - hz, x2: cx + hx, z2: cz + hz, yMin, yMax };
}

function _num(v, fallback, min = -1e5, max = 1e5) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function _vec3(arr, fallback, min = -1e4, max = 1e4) {
  if (!Array.isArray(arr) || arr.length < 3) return [...fallback];
  return [
    _num(arr[0], fallback[0], min, max),
    _num(arr[1], fallback[1], min, max),
    _num(arr[2], fallback[2], min, max),
  ];
}

/**
 * Safely merge an optional user-supplied `worlds/<cell>/cell.json` override on
 * top of a built-in manifest (or synthesize one for a custom drop-in cell).
 */
export function mergeCellManifest(base, override) {
  const src = (override && typeof override === 'object') ? override : {};
  const fallback = base || {
    id: validateCellId(src.id) ? src.id : 'custom-cell',
    hotkey: '',
    floor: 'EXT',
    wing: 'Custom',
    name: 'Custom World',
    shortName: 'Custom',
    tagline: 'Drop-in 3D WorldCell',
    accent: '#d4c5a9',
    areaM2: 0,
    heightM: 6,
    farClip: 400,
    audioProfile: 'atrium',
    defaultTransition: 'door',
    spawn: { pos: [0, EYE_H, 0], yaw: Math.PI },
    sageAnchor: null,
    defaultMood: 'default',
    moods: [],
    hasSageMonitor: false,
    hasBrains: false,
    tools: [],
    narrator: '',
    description: 'User-supplied 3D WorldCell loaded from worlds/.',
    sketchfabTip: '',
  };

  const mt = (src.modelTransform && typeof src.modelTransform === 'object') ? src.modelTransform : {};
  const merged = {
    ...fallback,
    name: (typeof src.name === 'string' && src.name.trim()) ? src.name.trim().slice(0, 64) : fallback.name,
    tagline: (typeof src.tagline === 'string' && src.tagline.trim()) ? src.tagline.trim().slice(0, 96) : fallback.tagline,
    accent: (typeof src.accent === 'string' && /^#[0-9a-fA-F]{6}$/.test(src.accent)) ? src.accent : fallback.accent,
    farClip: _num(src.farClip, fallback.farClip, 15, 10000),
    keepProceduralFallback: Boolean(src.keepProceduralFallback),
    modelTransform: {
      scale: _num(mt.scale, 1.0, 0.001, 1000),
      offset: _vec3(mt.offset, [0, 0, 0], -5000, 5000),
      rotY: _num(mt.rotY, 0, -Math.PI * 4, Math.PI * 4),
    },
    spawn: {
      pos: _vec3(src.spawn?.pos, fallback.spawn.pos, -2000, 2000),
      yaw: _num(src.spawn?.yaw, fallback.spawn.yaw, -Math.PI * 4, Math.PI * 4),
    },
    sageAnchor: src.sageAnchor && Array.isArray(src.sageAnchor.pos)
      ? {
          pos: _vec3(src.sageAnchor.pos, [0, 0, 0]),
          yaw: _num(src.sageAnchor.yaw, 0),
          label: typeof src.sageAnchor.label === 'string' ? src.sageAnchor.label.slice(0, 40) : 'Sage · Anchor',
        }
      : (fallback.sageAnchor ? { ...fallback.sageAnchor, pos: [...fallback.sageAnchor.pos] } : null),
    bounds: null,
    customPortals: [],
    customScreens: [],
    customObstacles: [],
  };

  if (src.bounds && typeof src.bounds === 'object') {
    if (src.bounds.type === 'circle') {
      merged.bounds = {
        type: 'circle',
        cx: _num(src.bounds.cx, 0),
        cz: _num(src.bounds.cz, 0),
        r: _num(src.bounds.r, 8, 1.5, 1000),
      };
    } else if (src.bounds.type === 'rect') {
      const x1 = _num(src.bounds.x1, -8);
      const x2 = _num(src.bounds.x2, 8);
      const z1 = _num(src.bounds.z1, -8);
      const z2 = _num(src.bounds.z2, 8);
      merged.bounds = {
        type: 'rect',
        x1: Math.min(x1, x2),
        x2: Math.max(x1, x2),
        z1: Math.min(z1, z2),
        z2: Math.max(z1, z2),
      };
    }
  }

  if (Array.isArray(src.portals)) {
    merged.customPortals = src.portals
      .filter((p) => p && validateCellId(p.target) && Array.isArray(p.pos))
      .slice(0, 16)
      .map((p, i) => ({
        id: typeof p.id === 'string' ? p.id.slice(0, 40) : `portal-${i}`,
        label: typeof p.label === 'string' ? p.label.slice(0, 48) : p.target,
        target: p.target,
        transition: TRANSITION_STYLES.includes(p.transition) ? p.transition : 'door',
        pos: _vec3(p.pos, [0, 0, 0]),
        rotY: _num(p.rotY, 0),
      }));
  }

  if (Array.isArray(src.screens)) {
    merged.customScreens = src.screens
      .filter((s) => s && Array.isArray(s.pos))
      .slice(0, 32)
      .map((s, i) => ({
        id: typeof s.id === 'string' ? s.id.slice(0, 40) : `screen-${i}`,
        toolId: typeof s.toolId === 'string' ? s.toolId.slice(0, 48) : 'artemis',
        pos: _vec3(s.pos, [0, 1.65, 0]),
        rotY: _num(s.rotY, 0),
        size: [
          _num(s.size?.[0], 1.6, 0.3, 12),
          _num(s.size?.[1], 0.95, 0.2, 8),
        ],
      }));
  }

  return merged;
}

/**
 * Resolve horizontal player movement with smooth axis sliding against
 * cell outer bounds and rectangular obstacle AABBs, plus floor height lookup.
 */
export function resolveCellMovement(curX, curZ, dx, dz, radius, bounds, obstacles = [], floorZones = []) {
  const hitsObstacle = (x, z) => {
    for (let i = 0; i < obstacles.length; i++) {
      const b = obstacles[i];
      if (x + radius > b.x1 && x - radius < b.x2 && z + radius > b.z1 && z - radius < b.z2) {
        return true;
      }
    }
    return false;
  };

  const clampBounds = (x, z) => {
    if (!bounds) return { x, z };
    if (bounds.type === 'rect') {
      const minX = bounds.x1 + radius;
      const maxX = bounds.x2 - radius;
      const minZ = bounds.z1 + radius;
      const maxZ = bounds.z2 - radius;
      return {
        x: minX <= maxX ? Math.max(minX, Math.min(maxX, x)) : (bounds.x1 + bounds.x2) * 0.5,
        z: minZ <= maxZ ? Math.max(minZ, Math.min(maxZ, z)) : (bounds.z1 + bounds.z2) * 0.5,
      };
    }
    if (bounds.type === 'circle') {
      const rx = x - bounds.cx;
      const rz = z - bounds.cz;
      const maxR = Math.max(0.2, bounds.r - radius);
      const distSq = rx * rx + rz * rz;
      if (distSq > maxR * maxR) {
        const inv = maxR / Math.sqrt(distSq);
        return { x: bounds.cx + rx * inv, z: bounds.cz + rz * inv };
      }
    }
    return { x, z };
  };

  let nx = curX;
  let nz = curZ;

  // Slide along X
  if (dx !== 0) {
    const c = clampBounds(nx + dx, nz);
    if (!hitsObstacle(c.x, c.z)) {
      nx = c.x;
      nz = c.z;
    }
  }
  // Slide along Z
  if (dz !== 0) {
    const c = clampBounds(nx, nz + dz);
    if (!hitsObstacle(c.x, c.z)) {
      nx = c.x;
      nz = c.z;
    }
  }

  let floorY = 0;
  for (let i = 0; i < floorZones.length; i++) {
    const f = floorZones[i];
    if (f.type === 'circle') {
      const rx = nx - f.cx;
      const rz = nz - f.cz;
      if (rx * rx + rz * rz <= f.r * f.r) floorY = f.y;
    } else if (f.type === 'rect') {
      if (nx >= f.x1 && nx <= f.x2 && nz >= f.z1 && nz <= f.z2) floorY = f.y;
    }
  }

  return { x: nx, z: nz, floorY };
}

export function formatBytesCompact(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

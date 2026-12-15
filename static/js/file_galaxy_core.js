// Pure, zero-dependency File Galaxy v2 math, layout, search, color, and dataset engine.
// Imported by both the browser controller (file_galaxy.js) and Node unit tests.

export const MAX_GALAXY_FILES = 150_000;
const MAX_CONSTELLATION_EDGES = 18_000;
const MAX_CLUSTER_LABELS = 14;
const HEX_COLOR_RE = /^#[0-9a-fA-F]{3,8}$/;

export const SOURCE_COLORS = {
  android:   '#4dff4d',
  windows_c: '#4d8dff',
  windows_d: '#c04dff',
  wsl:       '#ff8c4d',
  engine:    '#4dff88',
  frontend:  '#4d8dff',
  docs:      '#ffd080',
  config:    '#ff8c4d',
  tests:     '#50e3c2',
  runtime:   '#c04dff',
};

export const FALLBACK_PALETTE = [
  '#4d8dff', '#4dff88', '#ffd080', '#c04dff',
  '#ff8c4d', '#50e3c2', '#ff6b9d', '#9be564',
  '#66d9ff', '#ffaa66', '#b892ff', '#7ce0b3',
];

export const FILE_CATEGORIES = {
  code:    { label: 'Code',            color: '#4dff88' },
  data:    { label: 'Data & Tables',   color: '#ffd080' },
  docs:    { label: 'Docs & Text',     color: '#f2e4c9' },
  image:   { label: 'Images',          color: '#ff6bd6' },
  audio:   { label: 'Audio',           color: '#4de8ff' },
  video:   { label: 'Video',           color: '#ff6b6b' },
  model:   { label: 'Models & Weights',color: '#b96bff' },
  archive: { label: 'Archives & Bins', color: '#7a9cff' },
  config:  { label: 'Config & Build',  color: '#ff964d' },
  other:   { label: 'Other',           color: '#a8a296' },
};

const EXT_TO_CATEGORY = new Map([
  // Code
  ...['.py','.js','.mjs','.cjs','.ts','.tsx','.jsx','.rs','.go','.c','.h','.cc','.cpp','.hpp',
      '.cs','.java','.kt','.swift','.rb','.php','.lua','.r','.jl','.scala','.dart','.sh',
      '.bash','.zsh','.ps1','.bat','.cmd','.html','.htm','.css','.scss','.less','.vue',
      '.svelte','.sql','.glsl','.wgsl','.vert','.frag','.asm','.zig','.nim','.ipynb']
    .map((e) => [e, 'code']),
  // Data
  ...['.json','.jsonl','.ndjson','.csv','.tsv','.parquet','.arrow','.feather','.sqlite',
      '.db','.xml','.h5','.hdf5','.npy','.npz','.pkl','.pickle','.msgpack','.avro']
    .map((e) => [e, 'data']),
  // Docs
  ...['.md','.markdown','.txt','.rst','.adoc','.pdf','.doc','.docx','.rtf','.odt','.tex','.log']
    .map((e) => [e, 'docs']),
  // Images
  ...['.png','.jpg','.jpeg','.gif','.webp','.svg','.bmp','.ico','.tif','.tiff','.avif','.heic','.psd']
    .map((e) => [e, 'image']),
  // Audio
  ...['.mp3','.wav','.ogg','.opus','.flac','.m4a','.aac','.aiff','.wma','.mid','.midi']
    .map((e) => [e, 'audio']),
  // Video
  ...['.mp4','.webm','.mov','.mkv','.avi','.m4v','.wmv','.flv']
    .map((e) => [e, 'video']),
  // Models / ML weights
  ...['.pt','.pth','.safetensors','.gguf','.ggml','.onnx','.ckpt','.bin','.pb','.tflite','.mlmodel','.lora']
    .map((e) => [e, 'model']),
  // Archives / executables / libraries
  ...['.zip','.7z','.rar','.tar','.gz','.tgz','.bz2','.xz','.zst','.exe','.dll','.pyd',
      '.so','.dylib','.msi','.dmg','.iso','.whl','.jar','.wasm','.deb','.rpm']
    .map((e) => [e, 'archive']),
  // Config
  ...['.yaml','.yml','.toml','.ini','.cfg','.conf','.env','.spec','.lock','.properties',
      '.gitignore','.gitattributes','.editorconfig','.npmrc','.eslintrc','.prettierrc']
    .map((e) => [e, 'config']),
]);

const TEXT_PREVIEW_EXTS = new Set([
  '.py','.js','.mjs','.cjs','.ts','.tsx','.jsx','.rs','.go','.c','.h','.cc','.cpp','.hpp',
  '.cs','.java','.kt','.swift','.rb','.php','.lua','.sh','.bash','.ps1','.bat','.cmd',
  '.html','.htm','.css','.scss','.less','.vue','.svelte','.sql','.glsl','.wgsl','.vert',
  '.frag','.json','.jsonl','.csv','.tsv','.xml','.md','.markdown','.txt','.rst','.tex',
  '.log','.yaml','.yml','.toml','.ini','.cfg','.conf','.env','.spec','.gitignore','.svg',
  '.ipynb','.properties','.editorconfig',
]);
const IMAGE_PREVIEW_EXTS = new Set(['.png','.jpg','.jpeg','.gif','.webp','.svg','.bmp','.ico','.avif']);
const AUDIO_PREVIEW_EXTS = new Set(['.mp3','.wav','.ogg','.opus','.flac','.m4a','.aac']);
const VIDEO_PREVIEW_EXTS = new Set(['.mp4','.webm','.mov']);

export const MIN_SIZE_STOPS = [
  { label: 'All sizes', bytes: 0 },
  { label: '1 KB+',     bytes: 1024 },
  { label: '10 KB+',    bytes: 10 * 1024 },
  { label: '100 KB+',   bytes: 100 * 1024 },
  { label: '1 MB+',     bytes: 1024 * 1024 },
  { label: '10 MB+',    bytes: 10 * 1024 * 1024 },
  { label: '100 MB+',   bytes: 100 * 1024 * 1024 },
  { label: '1 GB+',     bytes: 1024 * 1024 * 1024 },
];

export const LAYOUT_META = {
  spiral:   { label: 'Spiral',     hint: '4-arm barred galactic disk' },
  tree:     { label: 'Solar Tree', hint: 'Hierarchical folder orbits' },
  sphere:   { label: 'Dyson',      hint: 'Geodesic star shell' },
  timeline: { label: 'Timeline',   hint: 'Chronological double helix' },
  size:     { label: 'Size Core',  hint: 'Largest files near the core' },
};

export const COLOR_MODES = {
  source: { label: 'Folder / Source' },
  type:   { label: 'File Type' },
  size:   { label: 'Size Heat' },
  age:    { label: 'Recency' },
  depth:  { label: 'Folder Depth' },
};

export function hash32(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h / 0xffffffff;
}

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

export function formatBytes(n) {
  const v = Math.max(0, Number(n) || 0);
  if (v < 1024) return `${Math.round(v)} B`;
  if (v < 1024 ** 2) return `${(v / 1024).toFixed(1)} KB`;
  if (v < 1024 ** 3) return `${(v / 1024 ** 2).toFixed(1)} MB`;
  if (v < 1024 ** 4) return `${(v / 1024 ** 3).toFixed(2)} GB`;
  return `${(v / 1024 ** 4).toFixed(2)} TB`;
}

export function formatDate(ms) {
  const v = Number(ms);
  if (!Number.isFinite(v) || v <= 0) return 'Unknown';
  try {
    return new Date(v).toISOString().slice(0, 10);
  } catch {
    return 'Unknown';
  }
}

export function parseByteSize(token) {
  const m = String(token || '').trim().toLowerCase().match(/^(\d+(?:\.\d+)?)\s*(b|kb|k|mb|m|gb|g|tb|t)?$/);
  if (!m) return null;
  const num = parseFloat(m[1]);
  const unit = m[2] || 'b';
  const mult = unit === 'b' ? 1
    : unit.startsWith('k') ? 1024
    : unit.startsWith('m') ? 1024 ** 2
    : unit.startsWith('g') ? 1024 ** 3
    : 1024 ** 4;
  return num * mult;
}

export function classifyCategory(ext, name = '') {
  const e = (ext || '').toLowerCase();
  if (EXT_TO_CATEGORY.has(e)) return EXT_TO_CATEGORY.get(e);
  const low = (name || '').toLowerCase();
  if (low === 'license' || low === 'readme' || low === 'changelog') return 'docs';
  if (low === 'makefile' || low === 'cmakelists.txt' || low === 'procfile') return 'config';
  if (low.startsWith('.') && low.indexOf('.', 1) === -1) return 'config';
  return 'other';
}

export function detectPreviewKind(ext, name = '') {
  const e = (ext || '').toLowerCase();
  if (IMAGE_PREVIEW_EXTS.has(e)) return 'image';
  if (AUDIO_PREVIEW_EXTS.has(e)) return 'audio';
  if (VIDEO_PREVIEW_EXTS.has(e)) return 'video';
  if (TEXT_PREVIEW_EXTS.has(e)) return 'text';
  const low = (name || '').toLowerCase();
  if (low === 'license' || low === 'readme' || low === 'makefile' || low === 'changelog') return 'text';
  return null;
}

export function sanitizeHex(color, fallback = '#d4c5a9') {
  return HEX_COLOR_RE.test(color || '') ? color : fallback;
}

export function hexToRgb(hex) {
  let h = sanitizeHex(hex, '#d4c5a9').slice(1);
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  const n = parseInt(h.slice(0, 6), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function lerpRgb(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function sampleRamp(stops, t) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  return lerpRgb(stops[idx], stops[idx + 1], scaled - idx);
}

const SIZE_RAMP = [
  hexToRgb('#2d4a9e'),
  hexToRgb('#38b6ff'),
  hexToRgb('#ffd166'),
  hexToRgb('#ff7b29'),
  hexToRgb('#fff2d6'),
];
const AGE_RAMP = [
  hexToRgb('#59417a'),
  hexToRgb('#a66cff'),
  hexToRgb('#ffd080'),
  hexToRgb('#5ce1e6'),
  hexToRgb('#e6ffff'),
];
const DEPTH_RAMP = [
  hexToRgb('#fff0c2'),
  hexToRgb('#ff9b54'),
  hexToRgb('#ff5d8f'),
  hexToRgb('#9d4edd'),
  hexToRgb('#4ea8de'),
  hexToRgb('#64dfdf'),
];

export function dirOf(posixPath) {
  const idx = posixPath.lastIndexOf('/');
  return idx > 0 ? posixPath.slice(0, idx) : '';
}

export function normalizeDataset(raw, fallbackOrigin = 'Custom JSON', fileMapOut = null, rawFilesList = null) {
  if (!raw || typeof raw !== 'object' || !Array.isArray(raw.files)) {
    throw new Error('Expected a JSON object with a "files" array.');
  }
  const input = raw.files;
  const totalIn = input.length;
  const stride = totalIn > MAX_GALAXY_FILES ? totalIn / MAX_GALAXY_FILES : 1;
  const take = Math.min(totalIn, MAX_GALAXY_FILES);

  const files = new Array(take);
  const srcCounts = {};
  const srcBytes = {};
  const catCounts = {};
  const catBytes = {};
  let totalBytes = 0;
  let maxSize = 0;
  let maxDepth = 0;
  let minMtime = Infinity;
  let maxMtime = 0;

  for (let i = 0; i < take; i++) {
    const rawIdx = stride === 1 ? i : Math.min(totalIn - 1, Math.floor(i * stride));
    const f = input[rawIdx] || {};
    const p = String(f.p || f.n || `file_${rawIdx}`).replace(/\\/g, '/').replace(/^\/+/, '');
    const n = String(f.n || p.split('/').pop() || `file_${rawIdx}`);
    const dot = n.lastIndexOf('.');
    const ext = typeof f.ext === 'string'
      ? f.ext.toLowerCase()
      : (dot > 0 ? n.slice(dot).toLowerCase() : '');
    const src = String(f.src || 'other');
    const dir = dirOf(p);
    const depth = dir ? dir.split('/').length : 0;
    const size = Math.max(0, Number(f.s) || 0);
    const mtime = Number.isFinite(Number(f.m)) && Number(f.m) > 0 ? Number(f.m) : 0;
    const cat = classifyCategory(ext, n);
    const hasCoords = Number.isFinite(Number(f.x)) && Number.isFinite(Number(f.y)) && Number.isFinite(Number(f.z));

    files[i] = {
      n,
      p,
      dir,
      ext,
      src,
      cat,
      s: size,
      m: mtime,
      d: depth,
      x: hasCoords ? Number(f.x) : hash32(`${src}:x:${dir}`) + (hash32(`jx:${p}`) - 0.5) * 0.22,
      y: hasCoords ? Number(f.y) : hash32(`${src}:y:${dir}`) + (hash32(`jy:${p}`) - 0.5) * 0.35,
      z: hasCoords ? Number(f.z) : hash32(`${src}:z:${dir}`) + (hash32(`jz:${p}`) - 0.5) * 0.22,
    };

    if (fileMapOut && rawFilesList && rawFilesList[rawIdx]) {
      fileMapOut.set(i, rawFilesList[rawIdx]);
    }

    srcCounts[src] = (srcCounts[src] || 0) + 1;
    srcBytes[src] = (srcBytes[src] || 0) + size;
    catCounts[cat] = (catCounts[cat] || 0) + 1;
    catBytes[cat] = (catBytes[cat] || 0) + size;
    totalBytes += size;
    if (size > maxSize) maxSize = size;
    if (depth > maxDepth) maxDepth = depth;
    if (mtime > 0) {
      if (mtime < minMtime) minMtime = mtime;
      if (mtime > maxMtime) maxMtime = mtime;
    }
  }

  const rawSources = (raw.meta && raw.meta.sources && typeof raw.meta.sources === 'object')
    ? raw.meta.sources : {};
  const sources = {};
  let palIdx = 0;
  for (const key of Object.keys(srcCounts)) {
    const existing = rawSources[key] || {};
    const fallback = SOURCE_COLORS[key] || FALLBACK_PALETTE[palIdx++ % FALLBACK_PALETTE.length];
    sources[key] = {
      label: String(existing.label || key),
      color: sanitizeHex(existing.color, fallback),
      sampled_files: srcCounts[key],
      total_bytes: srcBytes[key],
    };
  }

  const categories = {};
  for (const [key, info] of Object.entries(FILE_CATEGORIES)) {
    if (catCounts[key]) {
      categories[key] = {
        label: info.label,
        color: info.color,
        count: catCounts[key],
        bytes: catBytes[key],
      };
    }
  }

  return {
    meta: {
      total_indexed: Math.max(take, Number(raw.meta && raw.meta.total_indexed) || totalIn),
      sampled_files: take,
      total_bytes: totalBytes,
      max_size: maxSize,
      max_depth: maxDepth,
      min_mtime: minMtime === Infinity ? 0 : minMtime,
      max_mtime: maxMtime,
      origin: String((raw.meta && raw.meta.origin) || fallbackOrigin),
      roots: Array.isArray(raw.meta && raw.meta.roots)
        ? [...raw.meta.roots]
        : [String((raw.meta && raw.meta.origin) || fallbackOrigin)],
      sources,
      categories,
    },
    files,
  };
}

export function mergeDatasets(base, incoming, baseFileMap = new Map(), incomingFileMap = new Map()) {
  if (!base || !base.files || base.files.length === 0) {
    return { dataset: incoming, fileMap: new Map(incomingFileMap) };
  }
  const baseOrigin = base.meta.origin || 'Set A';
  const incOrigin = incoming.meta.origin || 'Set B';
  const roots = [...new Set([...(base.meta.roots || [baseOrigin]), ...(incoming.meta.roots || [incOrigin])])];

  const existingSources = new Set(Object.keys(base.meta.sources || {}));
  const mergedSources = {};
  for (const [k, v] of Object.entries(base.meta.sources || {})) {
    mergedSources[k] = { ...v };
  }
  const srcRename = new Map();
  let palOffset = existingSources.size;
  for (const [k, v] of Object.entries(incoming.meta.sources || {})) {
    let targetKey = k;
    if (existingSources.has(targetKey)) {
      targetKey = `${incOrigin}/${k}`;
      let suffix = 2;
      while (existingSources.has(targetKey) || mergedSources[targetKey]) {
        targetKey = `${incOrigin}/${k}_${suffix++}`;
      }
    }
    srcRename.set(k, targetKey);
    const col = existingSources.has(k)
      ? FALLBACK_PALETTE[palOffset++ % FALLBACK_PALETTE.length]
      : v.color;
    mergedSources[targetKey] = {
      label: targetKey === k ? v.label : `${incOrigin} · ${v.label}`,
      color: col,
      sampled_files: v.sampled_files,
      total_bytes: v.total_bytes || 0,
    };
  }

  const combined = [];
  const rawFilesList = [];
  const prefixBase = (base.meta.roots || []).length === 1;
  for (let i = 0; i < base.files.length; i++) {
    const f = base.files[i];
    combined.push({
      ...f,
      p: prefixBase ? `${baseOrigin}/${f.p}` : f.p,
    });
    rawFilesList.push(baseFileMap.get(i) || null);
  }
  for (let i = 0; i < incoming.files.length; i++) {
    const f = incoming.files[i];
    combined.push({
      ...f,
      src: srcRename.get(f.src) || f.src,
      p: `${incOrigin}/${f.p}`,
    });
    rawFilesList.push(incomingFileMap.get(i) || null);
  }

  const newFileMap = new Map();
  const originLabel = roots.length <= 2 ? roots.join(' + ') : `${roots.length} merged sources`;
  const dataset = normalizeDataset({
    meta: {
      total_indexed: (base.meta.total_indexed || base.files.length) + (incoming.meta.total_indexed || incoming.files.length),
      origin: originLabel,
      roots,
      sources: mergedSources,
    },
    files: combined,
  }, originLabel, newFileMap, rawFilesList);
  return { dataset, fileMap: newFileMap };
}

export function buildExportPayload(dataset) {
  if (!dataset) return { meta: { total_indexed: 0, sources: {} }, files: [] };
  return {
    meta: {
      total_indexed: dataset.meta.total_indexed,
      sampled_files: dataset.files.length,
      origin: dataset.meta.origin,
      exported_at: new Date().toISOString(),
      sources: Object.fromEntries(
        Object.entries(dataset.meta.sources || {}).map(([k, v]) => [
          k,
          { label: v.label, color: v.color, sampled_files: v.sampled_files },
        ]),
      ),
    },
    files: dataset.files.map((f) => {
      const out = { n: f.n, p: f.p, ext: f.ext, src: f.src, s: f.s, x: round5(f.x), y: round5(f.y), z: round5(f.z) };
      if (f.m > 0) out.m = f.m;
      return out;
    }),
  };
}

function round5(v) {
  return Math.round((Number(v) || 0) * 1e5) / 1e5;
}

export function buildFolderIndex(files) {
  const map = new Map();
  for (let i = 0; i < files.length; i++) {
    const dir = files[i].dir || '';
    let list = map.get(dir);
    if (!list) { list = []; map.set(dir, list); }
    list.push(i);
  }
  return map;
}

function computeBoundsAndClusters(files, positions, meta) {
  const n = files.length;
  if (n === 0) return { center: [0, 0, 0], radius: 50, clusters: [] };
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    cx += positions[i * 3];
    cy += positions[i * 3 + 1];
    cz += positions[i * 3 + 2];
  }
  cx /= n; cy /= n; cz /= n;
  let maxR = 0;
  for (let i = 0; i < n; i++) {
    const dx = positions[i * 3] - cx;
    const dy = positions[i * 3 + 1] - cy;
    const dz = positions[i * 3 + 2] - cz;
    const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (r > maxR) maxR = r;
  }

  const accum = new Map();
  for (let i = 0; i < n; i++) {
    const f = files[i];
    let c = accum.get(f.src);
    if (!c) { c = { id: f.src, sx: 0, sy: 0, sz: 0, count: 0, bytes: 0 }; accum.set(f.src, c); }
    c.sx += positions[i * 3];
    c.sy += positions[i * 3 + 1];
    c.sz += positions[i * 3 + 2];
    c.count += 1;
    c.bytes += f.s;
  }
  const sources = (meta && meta.sources) || {};
  const clusters = Array.from(accum.values())
    .sort((a, b) => b.count - a.count)
    .slice(0, MAX_CLUSTER_LABELS)
    .map((c) => ({
      id: c.id,
      label: (sources[c.id] && sources[c.id].label) || c.id,
      color: (sources[c.id] && sources[c.id].color) || '#d4c5a9',
      x: c.sx / c.count,
      y: c.sy / c.count,
      z: c.sz / c.count,
      count: c.count,
      bytes: c.bytes,
    }));

  return { center: [cx, cy, cz], radius: Math.max(12, maxR || 50), clusters };
}

function buildSiblingEdges(files, positions, maxEdges = MAX_CONSTELLATION_EDGES) {
  const n = files.length;
  if (n < 2) return new Float32Array(0);
  const folders = buildFolderIndex(files);
  const segs = [];
  for (const list of folders.values()) {
    if (list.length < 2) continue;
    const hub = list[0];
    const hx = positions[hub * 3], hy = positions[hub * 3 + 1], hz = positions[hub * 3 + 2];
    const step = list.length > 40 ? Math.ceil(list.length / 40) : 1;
    for (let k = 1; k < list.length; k += step) {
      const idx = list[k];
      segs.push(hx, hy, hz, positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]);
      if (segs.length / 6 >= maxEdges) return new Float32Array(segs);
    }
  }
  return new Float32Array(segs);
}

function layoutSpiral(files, meta) {
  const n = files.length;
  const positions = new Float32Array(n * 3);
  if (n === 0) return { positions, edges: new Float32Array(0), ...computeBoundsAndClusters(files, positions, meta) };
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const f = files[i];
    if (f.x < minX) minX = f.x; if (f.x > maxX) maxX = f.x;
    if (f.y < minY) minY = f.y; if (f.y > maxY) maxY = f.y;
    if (f.z < minZ) minZ = f.z; if (f.z > maxZ) maxZ = f.z;
  }
  const rx = maxX - minX || 1, ry = maxY - minY || 1, rz = maxZ - minZ || 1;
  const ARMS = 4, ARM_SEP = (2 * Math.PI) / ARMS;
  const WIND = 0.16, DISK_R = 68, DISK_H = 5.5;
  for (let i = 0; i < n; i++) {
    const f = files[i];
    const nx = (f.x - minX) / rx;
    const ny = (f.y - minY) / ry;
    const nz = (f.z - minZ) / rz;
    const cx = nx - 0.5, cz = nz - 0.5;
    const dist = Math.sqrt(cx * cx + cz * cz) * 2;
    const angle = Math.atan2(cz, cx);
    const armIdx = Math.round((angle / ARM_SEP) % ARMS);
    const armBase = armIdx * ARM_SEP;
    const spiralAngle = armBase + dist * WIND * 20 + (angle - armBase) * 0.32;
    const r = 3.5 + Math.pow(dist, 0.82) * DISK_R;
    const yScale = (0.35 + Math.exp(-dist * 1.8) * 1.4) * DISK_H;
    positions[i * 3]     = Math.cos(spiralAngle) * r;
    positions[i * 3 + 1] = (ny - 0.5) * yScale;
    positions[i * 3 + 2] = Math.sin(spiralAngle) * r;
  }
  return { positions, edges: buildSiblingEdges(files, positions, 10_000), ...computeBoundsAndClusters(files, positions, meta) };
}

function layoutSolarTree(files, meta) {
  const n = files.length;
  const positions = new Float32Array(n * 3);
  if (n === 0) return { positions, edges: new Float32Array(0), ...computeBoundsAndClusters(files, positions, meta) };

  const nodes = new Map();
  const getNode = (path) => {
    let nd = nodes.get(path);
    if (!nd) {
      nd = { path, children: new Set(), fileIndices: [], weight: 0, x: 0, y: 0, z: 0, depth: path ? path.split('/').length : 0 };
      nodes.set(path, nd);
    }
    return nd;
  };
  const root = getNode('');
  for (let i = 0; i < n; i++) {
    const dir = files[i].dir || '';
    const nd = getNode(dir);
    nd.fileIndices.push(i);
    let cur = dir;
    while (cur) {
      const parent = dirOf(cur);
      getNode(parent).children.add(cur);
      cur = parent;
    }
  }

  // Iterative bottom-up weight pass
  const ordered = Array.from(nodes.values()).sort((a, b) => b.depth - a.depth);
  for (const nd of ordered) {
    let w = Math.max(1, nd.fileIndices.length);
    for (const chPath of nd.children) w += nodes.get(chPath).weight;
    nd.weight = w;
  }

  // Top-down radial orbital placement
  const topDown = [...ordered].reverse();
  const segs = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (const nd of topDown) {
    const childList = Array.from(nd.children).sort();
    const m = childList.length;
    if (m > 0) {
      const baseR = nd.depth === 0
        ? Math.min(52, Math.max(18, 14 + Math.sqrt(m) * 9))
        : Math.max(4.5, 22 / Math.pow(nd.depth + 0.7, 0.9));
      const baseAngle = nd.depth === 0 ? 0 : Math.atan2(nd.z, nd.x);
      const span = nd.depth === 0 ? Math.PI * 2 : Math.PI * 1.65;
      for (let k = 0; k < m; k++) {
        const ch = nodes.get(childList[k]);
        const frac = m === 1 ? 0 : (k / m - 0.5);
        const a = nd.depth === 0 ? (k / m) * Math.PI * 2 : baseAngle + frac * span;
        const rJitter = 0.85 + 0.35 * (k % 3) / 2;
        const r = baseR * rJitter * (0.75 + 0.25 * Math.min(2, Math.log10(ch.weight + 1)));
        ch.x = nd.x + Math.cos(a) * r;
        ch.z = nd.z + Math.sin(a) * r;
        ch.y = nd.y + (hash32(`ty:${ch.path}`) - 0.5) * (nd.depth === 0 ? 18 : 10 / nd.depth);
        if (segs.length / 6 < MAX_CONSTELLATION_EDGES) {
          segs.push(nd.x, nd.y, nd.z, ch.x, ch.y, ch.z);
        }
      }
    }
    const fCount = nd.fileIndices.length;
    const fBaseR = Math.min(11, Math.max(1.8, 1.4 + Math.sqrt(fCount) * 0.45));
    for (let k = 0; k < fCount; k++) {
      const fi = nd.fileIndices[k];
      const a = k * golden;
      const rr = fBaseR * Math.sqrt((k + 0.5) / Math.max(1, fCount));
      const tilt = (hash32(`fy:${files[fi].p}`) - 0.5) * Math.min(4.5, fBaseR * 0.65);
      positions[fi * 3]     = nd.x + Math.cos(a) * rr;
      positions[fi * 3 + 1] = nd.y + tilt;
      positions[fi * 3 + 2] = nd.z + Math.sin(a) * rr;
      if (fCount <= 28 && segs.length / 6 < MAX_CONSTELLATION_EDGES) {
        segs.push(nd.x, nd.y, nd.z, positions[fi * 3], positions[fi * 3 + 1], positions[fi * 3 + 2]);
      }
    }
  }

  // Normalize scale to a comfortable radius (~72)
  const bounds = computeBoundsAndClusters(files, positions, meta);
  if (bounds.radius > 110) {
    const s = 88 / bounds.radius;
    for (let i = 0; i < positions.length; i++) positions[i] *= s;
    for (let i = 0; i < segs.length; i++) segs[i] *= s;
    return { positions, edges: new Float32Array(segs), ...computeBoundsAndClusters(files, positions, meta) };
  }
  return { positions, edges: new Float32Array(segs), ...bounds };
}

function layoutSphere(files, meta) {
  const n = files.length;
  const positions = new Float32Array(n * 3);
  if (n === 0) return { positions, edges: new Float32Array(0), ...computeBoundsAndClusters(files, positions, meta) };
  // Sort indices by source then folder so each source forms a crisp continent
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const sa = files[a].src, sb = files[b].src;
    if (sa !== sb) return sa < sb ? -1 : 1;
    const da = files[a].dir, db = files[b].dir;
    return da < db ? -1 : da > db ? 1 : 0;
  });
  const golden = Math.PI * (3 - Math.sqrt(5));
  const maxLog = Math.max(1, Math.log10((meta && meta.max_size ? meta.max_size : 1024) + 1));
  const R = 48;
  for (let rank = 0; rank < n; rank++) {
    const i = order[rank];
    const y = n === 1 ? 0 : 1 - (rank / (n - 1)) * 2;
    const ringR = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * rank;
    const sizeBoost = (Math.log10(files[i].s + 1) / maxLog) * 14;
    const r = R + sizeBoost + (hash32(`sr:${files[i].p}`) - 0.5) * 3.0;
    positions[i * 3]     = Math.cos(theta) * ringR * r;
    positions[i * 3 + 1] = y * r;
    positions[i * 3 + 2] = Math.sin(theta) * ringR * r;
  }
  return { positions, edges: buildSiblingEdges(files, positions, 8_000), ...computeBoundsAndClusters(files, positions, meta) };
}

function layoutTimeline(files, meta) {
  const n = files.length;
  const positions = new Float32Array(n * 3);
  if (n === 0) return { positions, edges: new Float32Array(0), ...computeBoundsAndClusters(files, positions, meta) };
  const minM = (meta && meta.min_mtime) || 0;
  const maxM = (meta && meta.max_mtime) || 0;
  const hasTime = maxM > minM;
  const spanM = hasTime ? (maxM - minM) : Math.max(1, n - 1);
  const srcKeys = Object.keys((meta && meta.sources) || {}).sort();
  const srcIdx = new Map(srcKeys.map((k, idx) => [k, idx]));
  const srcCount = Math.max(1, srcKeys.length);
  const HEIGHT = 92;
  const TURNS = 6;
  const maxLog = Math.max(1, Math.log10((meta && meta.max_size ? meta.max_size : 1024) + 1));

  for (let i = 0; i < n; i++) {
    const f = files[i];
    const t = hasTime && f.m > 0
      ? (f.m - minM) / spanM
      : (n === 1 ? 0.5 : i / (n - 1));
    const strand = (srcIdx.get(f.src) || 0) / srcCount;
    const angle = t * Math.PI * 2 * TURNS + strand * Math.PI * 2 + (hash32(`ta:${f.p}`) - 0.5) * 0.55;
    const sizeFrac = Math.log10(f.s + 1) / maxLog;
    const r = 14 + sizeFrac * 24 + (hash32(`tr:${f.p}`) - 0.5) * 6;
    positions[i * 3]     = Math.cos(angle) * r;
    positions[i * 3 + 1] = (t - 0.5) * HEIGHT;
    positions[i * 3 + 2] = Math.sin(angle) * r;
  }
  return { positions, edges: buildSiblingEdges(files, positions, 6_000), ...computeBoundsAndClusters(files, positions, meta) };
}

function layoutSizeCore(files, meta) {
  const n = files.length;
  const positions = new Float32Array(n * 3);
  if (n === 0) return { positions, edges: new Float32Array(0), ...computeBoundsAndClusters(files, positions, meta) };
  const maxLog = Math.max(1, Math.log10((meta && meta.max_size ? meta.max_size : 1024) + 1));
  const srcKeys = Object.keys((meta && meta.sources) || {}).sort();
  const srcIdx = new Map(srcKeys.map((k, idx) => [k, idx]));
  const srcCount = Math.max(1, srcKeys.length);
  for (let i = 0; i < n; i++) {
    const f = files[i];
    const logFrac = Math.log10(f.s + 1) / maxLog; // 1 = largest, 0 = tiniest
    const r = 8 + Math.pow(1 - logFrac, 1.25) * 68 + (hash32(`br:${f.p}`) - 0.5) * 3.5;
    const sector = (srcIdx.get(f.src) || 0) / srcCount;
    const angle = sector * Math.PI * 2 + hash32(`ba:${f.p}`) * (Math.PI * 2 / Math.max(1, Math.min(srcCount, 6))) + logFrac * 1.4;
    const funnelY = -Math.pow(logFrac, 2.2) * 14 + (hash32(`by:${f.p}`) - 0.5) * (2.5 + (1 - logFrac) * 7);
    positions[i * 3]     = Math.cos(angle) * r;
    positions[i * 3 + 1] = funnelY;
    positions[i * 3 + 2] = Math.sin(angle) * r;
  }
  return { positions, edges: buildSiblingEdges(files, positions, 6_000), ...computeBoundsAndClusters(files, positions, meta) };
}

export function computeLayout(files, layoutName = 'spiral', meta = {}) {
  switch (layoutName) {
    case 'tree':     return layoutSolarTree(files, meta);
    case 'sphere':   return layoutSphere(files, meta);
    case 'timeline': return layoutTimeline(files, meta);
    case 'size':     return layoutSizeCore(files, meta);
    case 'spiral':
    default:         return layoutSpiral(files, meta);
  }
}

export function computeColors(files, mode = 'source', meta = {}) {
  const n = files.length;
  const colors = new Float32Array(n * 3);
  const sources = (meta && meta.sources) || {};
  const maxLog = Math.max(1, Math.log10((meta && meta.max_size ? meta.max_size : 1024) + 1));
  const minM = (meta && meta.min_mtime) || 0;
  const maxM = (meta && meta.max_mtime) || 0;
  const spanM = maxM > minM ? (maxM - minM) : 0;
  const maxDepth = Math.max(1, (meta && meta.max_depth) || 1);

  const srcRgbCache = new Map();
  const catRgbCache = new Map();
  for (const [k, v] of Object.entries(FILE_CATEGORIES)) catRgbCache.set(k, hexToRgb(v.color));

  for (let i = 0; i < n; i++) {
    const f = files[i];
    let rgb;
    if (mode === 'type') {
      rgb = catRgbCache.get(f.cat) || catRgbCache.get('other');
    } else if (mode === 'size') {
      rgb = sampleRamp(SIZE_RAMP, Math.log10(f.s + 1) / maxLog);
    } else if (mode === 'age') {
      const t = spanM > 0 && f.m > 0 ? (f.m - minM) / spanM : (n <= 1 ? 0.5 : i / (n - 1));
      rgb = sampleRamp(AGE_RAMP, t);
    } else if (mode === 'depth') {
      rgb = sampleRamp(DEPTH_RAMP, f.d / maxDepth);
    } else {
      rgb = srcRgbCache.get(f.src);
      if (!rgb) {
        const hex = (sources[f.src] && sources[f.src].color) || SOURCE_COLORS[f.src] || '#d4c5a9';
        rgb = hexToRgb(hex);
        srcRgbCache.set(f.src, rgb);
      }
    }
    colors[i * 3]     = rgb[0];
    colors[i * 3 + 1] = rgb[1];
    colors[i * 3 + 2] = rgb[2];
  }

  let legend = [];
  if (mode === 'type') {
    const cats = (meta && meta.categories) || {};
    legend = Object.entries(cats)
      .sort((a, b) => b[1].bytes - a[1].bytes)
      .map(([key, v]) => ({ key, label: v.label, color: v.color, count: v.count, bytes: v.bytes }));
  } else if (mode === 'size') {
    legend = [
      { key: 'tiny', label: 'Tiny', color: '#2d4a9e' },
      { key: 'small', label: 'Small', color: '#38b6ff' },
      { key: 'mid', label: 'Medium', color: '#ffd166' },
      { key: 'big', label: 'Large', color: '#ff7b29' },
      { key: 'huge', label: `Largest (${formatBytes(meta.max_size || 0)})`, color: '#fff2d6' },
    ];
  } else if (mode === 'age') {
    legend = [
      { key: 'old', label: minM ? `Oldest (${formatDate(minM)})` : 'Earlier', color: '#59417a' },
      { key: 'mid', label: 'Middle', color: '#ffd080' },
      { key: 'new', label: maxM ? `Newest (${formatDate(maxM)})` : 'Later', color: '#e6ffff' },
    ];
  } else if (mode === 'depth') {
    legend = [
      { key: 'd0', label: 'Root (depth 0)', color: '#fff0c2' },
      { key: 'dm', label: 'Mid', color: '#ff5d8f' },
      { key: 'dd', label: `Deepest (depth ${meta.max_depth || 0})`, color: '#64dfdf' },
    ];
  }
  return { colors, legend };
}

export function parseSearchQuery(rawQuery) {
  const q = String(rawQuery || '').trim();
  if (!q) return { predicates: [], hasQuery: false, error: null };
  const tokens = q.match(/(?:[^\s"]+|"[^"]*")+/g) || [];
  const predicates = [];
  for (const rawTok of tokens) {
    const tok = rawTok.replace(/^"|"$/g, '');
    const low = tok.toLowerCase();
    if (!low) continue;
    if (low.startsWith('ext:')) {
      let ext = low.slice(4);
      if (ext && !ext.startsWith('.')) ext = '.' + ext;
      predicates.push((f) => f.ext === ext);
    } else if (low.startsWith('dir:')) {
      const needle = low.slice(4);
      predicates.push((f) => (f.dir || '').toLowerCase().includes(needle));
    } else if (low.startsWith('src:')) {
      const needle = low.slice(4);
      predicates.push((f) => f.src.toLowerCase().includes(needle));
    } else if (low.startsWith('cat:') || low.startsWith('type:')) {
      const needle = low.slice(low.indexOf(':') + 1);
      predicates.push((f) => f.cat === needle || (FILE_CATEGORIES[f.cat]?.label.toLowerCase().includes(needle)));
    } else if (low.startsWith('regex:')) {
      const pat = tok.slice(6);
      try {
        const re = new RegExp(pat, 'i');
        predicates.push((f) => re.test(f.p) || re.test(f.n));
      } catch (err) {
        return { predicates: [], hasQuery: true, error: `Invalid regex: ${err.message}` };
      }
    } else if (low.startsWith('>=') || low.startsWith('>')) {
      const eq = low.startsWith('>=');
      const bytes = parseByteSize(low.slice(eq ? 2 : 1));
      if (bytes !== null) predicates.push((f) => (eq ? f.s >= bytes : f.s > bytes));
      else predicates.push((f) => f.p.toLowerCase().includes(low));
    } else if (low.startsWith('<=') || low.startsWith('<')) {
      const eq = low.startsWith('<=');
      const bytes = parseByteSize(low.slice(eq ? 2 : 1));
      if (bytes !== null) predicates.push((f) => (eq ? f.s <= bytes : f.s < bytes));
      else predicates.push((f) => f.p.toLowerCase().includes(low));
    } else {
      predicates.push((f) =>
        f.n.toLowerCase().includes(low)
        || f.p.toLowerCase().includes(low)
        || f.ext.includes(low),
      );
    }
  }
  return { predicates, hasQuery: predicates.length > 0, error: null };
}

export function matchSearch(files, rawQuery) {
  const parsed = parseSearchQuery(rawQuery);
  if (!parsed.hasQuery || parsed.error) {
    return { indices: [], hasQuery: parsed.hasQuery, error: parsed.error };
  }
  const indices = [];
  const preds = parsed.predicates;
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    let ok = true;
    for (let k = 0; k < preds.length; k++) {
      if (!preds[k](f)) { ok = false; break; }
    }
    if (ok) indices.push(i);
  }
  return { indices, hasQuery: true, error: null };
}

export function findDuplicateGroups(files) {
  const buckets = new Map();
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    if (f.s <= 0) continue;
    const key = `${f.n.toLowerCase()}|${f.s}`;
    let list = buckets.get(key);
    if (!list) { list = []; buckets.set(key, list); }
    list.push(i);
  }
  const groups = [];
  const indexSet = new Set();
  let totalReclaimable = 0;
  for (const [key, indices] of buckets.entries()) {
    if (indices.length < 2) continue;
    const first = files[indices[0]];
    const reclaimable = first.s * (indices.length - 1);
    totalReclaimable += reclaimable;
    for (const idx of indices) indexSet.add(idx);
    groups.push({ key, name: first.n, size: first.s, count: indices.length, reclaimable, indices });
  }
  groups.sort((a, b) => b.reclaimable - a.reclaimable);
  return { groups, indexSet, totalReclaimable };
}

export function getTopLargest(files, limit = 12) {
  const top = [];
  for (let i = 0; i < files.length; i++) {
    const s = files[i].s;
    if (top.length < limit) {
      top.push({ idx: i, file: files[i] });
      if (top.length === limit) top.sort((a, b) => b.file.s - a.file.s);
    } else if (s > top[limit - 1].file.s) {
      top[limit - 1] = { idx: i, file: files[i] };
      for (let k = limit - 1; k > 0 && top[k].file.s > top[k - 1].file.s; k--) {
        const tmp = top[k - 1]; top[k - 1] = top[k]; top[k] = tmp;
      }
    }
  }
  top.sort((a, b) => b.file.s - a.file.s);
  return top;
}

export function rawEntriesFromFileList(fileList) {
  const list = Array.from(fileList || []);
  if (list.length === 0) return null;
  const firstRel = (list[0].webkitRelativePath || list[0]._relPath || list[0].name).replace(/\\/g, '/');
  const rootName = firstRel.includes('/') ? firstRel.split('/')[0] : 'Local folder';
  const files = new Array(list.length);
  for (let i = 0; i < list.length; i++) {
    const file = list[i];
    const rel = (file.webkitRelativePath || file._relPath || file.name).replace(/\\/g, '/');
    const parts = rel.split('/');
    const inside = parts.length > 1 ? parts.slice(1).join('/') : rel;
    const insideParts = inside.split('/');
    const dot = file.name.lastIndexOf('.');
    const ext = dot > 0 ? file.name.slice(dot).toLowerCase() : '';
    const src = insideParts.length > 1 ? insideParts[0] : (ext ? ext.slice(1) : 'root');
    files[i] = {
      n: file.name,
      p: inside,
      ext,
      src,
      s: file.size || 0,
      m: file.lastModified || 0,
    };
  }
  return { rootName, raw: { meta: { total_indexed: list.length, origin: rootName }, files }, list };
}

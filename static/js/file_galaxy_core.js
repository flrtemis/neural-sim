// Pure, zero-dependency File Galaxy v3 math, layout, search, color, streaming, and dataset engine.
// Imported by the browser controller (file_galaxy.js) and Node unit tests.

export const STAR_BUDGET_PRESETS = [
  { count: 150_000,   label: '150k', hint: 'Fast · light laptop GPU' },
  { count: 350_000,   label: '350k', hint: 'Balanced · default WebGL2' },
  { count: 750_000,   label: '750k', hint: 'High · default WebGPU' },
  { count: 1_500_000, label: '1.5M', hint: 'Ultra · desktop GPU' },
];
export const MAX_GALAXY_FILES = 350_000;
const HARD_MAX_STARS = 1_500_000;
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
  if (v < 1024 ** 5) return `${(v / 1024 ** 4).toFixed(2)} TB`;
  return `${(v / 1024 ** 5).toFixed(2)} PB`;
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

export function normalizeDataset(raw, fallbackOrigin = 'Custom JSON', fileMapOut = null, rawFilesList = null, maxFiles = MAX_GALAXY_FILES) {
  if (!raw || typeof raw !== 'object' || !Array.isArray(raw.files)) {
    throw new Error('Expected a JSON object with a "files" array.');
  }
  const cap = Math.max(1, Math.min(HARD_MAX_STARS, Math.floor(Number(maxFiles) || MAX_GALAXY_FILES)));
  const input = raw.files;
  const totalIn = input.length;
  const stride = totalIn > cap ? totalIn / cap : 1;
  const take = Math.min(totalIn, cap);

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

    const entry = {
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
    if (typeof f._rootId === 'string' && f._rootId) entry._rootId = f._rootId;
    if (typeof f._relPath === 'string' && f._relPath) entry._relPath = f._relPath;
    files[i] = entry;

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

  let totalBytesScanned = totalBytes;
  const metaScanned = Number(raw.meta && raw.meta.total_bytes_scanned);
  if (Number.isFinite(metaScanned) && metaScanned >= totalBytes) {
    totalBytesScanned = metaScanned;
  } else if (stride > 1) {
    let allBytes = 0;
    for (let j = 0; j < totalIn; j++) {
      allBytes += Math.max(0, Number(input[j] && input[j].s) || 0);
    }
    totalBytesScanned = Math.max(totalBytes, allBytes);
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
      total_bytes_scanned: totalBytesScanned,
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

export function mergeDatasets(base, incoming, baseFileMap = new Map(), incomingFileMap = new Map(), maxFiles = MAX_GALAXY_FILES) {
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
    const next = {
      ...f,
      p: prefixBase ? `${baseOrigin}/${f.p}` : f.p,
    };
    if (f._rootId && !next._relPath) next._relPath = f.p;
    combined.push(next);
    rawFilesList.push(baseFileMap.get(i) || null);
  }
  for (let i = 0; i < incoming.files.length; i++) {
    const f = incoming.files[i];
    const next = {
      ...f,
      src: srcRename.get(f.src) || f.src,
      p: `${incOrigin}/${f.p}`,
    };
    if (f._rootId && !next._relPath) next._relPath = f.p;
    combined.push(next);
    rawFilesList.push(incomingFileMap.get(i) || null);
  }

  const baseScanned = Number(base.meta.total_bytes_scanned ?? base.meta.total_bytes) || 0;
  const incScanned = Number(incoming.meta.total_bytes_scanned ?? incoming.meta.total_bytes) || 0;
  const newFileMap = new Map();
  const originLabel = roots.length <= 2 ? roots.join(' + ') : `${roots.length} merged sources`;
  const dataset = normalizeDataset({
    meta: {
      total_indexed: (base.meta.total_indexed || base.files.length) + (incoming.meta.total_indexed || incoming.files.length),
      total_bytes_scanned: baseScanned + incScanned,
      origin: originLabel,
      roots,
      sources: mergedSources,
    },
    files: combined,
  }, originLabel, newFileMap, rawFilesList, maxFiles);
  return { dataset, fileMap: newFileMap };
}

export function buildExportPayload(dataset) {
  if (!dataset) return { meta: { total_indexed: 0, sources: {} }, files: [] };
  return {
    meta: {
      total_indexed: dataset.meta.total_indexed,
      sampled_files: dataset.files.length,
      total_bytes_scanned: dataset.meta.total_bytes_scanned ?? dataset.meta.total_bytes ?? 0,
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

export function computeBoundsAndClusters(files, positions, meta) {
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

export function buildSiblingEdges(files, positions, maxEdges = MAX_CONSTELLATION_EDGES) {
  const n = files.length;
  if (n < 2 || maxEdges <= 0) return new Float32Array(0);
  // On massive galaxies, evenly stride through files so we don't allocate a
  // million-entry Map just to emit up to 18k constellation filaments.
  const stride = n > 120_000 ? Math.max(1, Math.floor(n / 120_000)) : 1;
  const folders = new Map();
  for (let i = 0; i < n; i += stride) {
    const dir = files[i].dir || '';
    let list = folders.get(dir);
    if (!list) { list = []; folders.set(dir, list); }
    list.push(i);
  }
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
  // Bucket by source (O(n) instead of O(n log n) string comparisons) so each
  // source forms a crisp continent even at 1M+ stars.
  const buckets = new Map();
  for (let i = 0; i < n; i++) {
    const s = files[i].src;
    let list = buckets.get(s);
    if (!list) { list = []; buckets.set(s, list); }
    list.push(i);
  }
  const srcKeys = [...buckets.keys()].sort();
  const order = new Uint32Array(n);
  let cursor = 0;
  for (let k = 0; k < srcKeys.length; k++) {
    const list = buckets.get(srcKeys[k]);
    if (list.length <= 40_000) {
      list.sort((a, b) => (files[a].dir < files[b].dir ? -1 : files[a].dir > files[b].dir ? 1 : 0));
    }
    for (let j = 0; j < list.length; j++) order[cursor++] = list[j];
  }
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

// ── Streaming & Reservoir Sampling (v3) ─────────────────────────────────────

export function mulberry32(seed = 0x9e3779b9) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeStreamingSpiralPos(x, y, z, out, offset) {
  // Deterministic 4-arm barred spiral over expected hashed-coordinate range [-0.11, 1.11].
  const nx = Math.max(0, Math.min(1, (x + 0.11) / 1.22));
  const ny = Math.max(0, Math.min(1, (y + 0.175) / 1.35));
  const nz = Math.max(0, Math.min(1, (z + 0.11) / 1.22));
  const ARMS = 4;
  const ARM_SEP = (Math.PI * 2) / ARMS;
  const WIND = 0.16;
  const DISK_R = 68;
  const DISK_H = 5.5;
  const cx = nx - 0.5;
  const cz = nz - 0.5;
  const dist = Math.sqrt(cx * cx + cz * cz) * 2;
  const angle = Math.atan2(cz, cx);
  const armIdx = Math.round((angle / ARM_SEP) % ARMS);
  const armBase = armIdx * ARM_SEP;
  const spiralAngle = armBase + dist * WIND * 20 + (angle - armBase) * 0.32;
  const r = 3.5 + Math.pow(dist, 0.82) * DISK_R;
  const yScale = (0.35 + Math.exp(-dist * 1.8) * 1.4) * DISK_H;
  out[offset]     = Math.cos(spiralAngle) * r;
  out[offset + 1] = (ny - 0.5) * yScale;
  out[offset + 2] = Math.sin(spiralAngle) * r;
}

const _CAT_RGB_FAST = Object.fromEntries(
  Object.entries(FILE_CATEGORIES).map(([k, v]) => [k, hexToRgb(v.color)]),
);

export function computeSingleFileColor(f, mode, sourceRgb, maxLogSize, minMtime, maxMtime, maxDepth, out, offset) {
  let rgb;
  if (mode === 'type') {
    rgb = _CAT_RGB_FAST[f.cat] || _CAT_RGB_FAST.other;
  } else if (mode === 'size') {
    rgb = sampleRamp(SIZE_RAMP, Math.log10((f.s || 0) + 1) / Math.max(1, maxLogSize));
  } else if (mode === 'age') {
    const span = maxMtime > minMtime ? (maxMtime - minMtime) : 0;
    const t = span > 0 && f.m > 0 ? (f.m - minMtime) / span : 0.5;
    rgb = sampleRamp(AGE_RAMP, t);
  } else if (mode === 'depth') {
    rgb = sampleRamp(DEPTH_RAMP, (f.d || 0) / Math.max(1, maxDepth));
  } else {
    rgb = sourceRgb || _CAT_RGB_FAST.other;
  }
  out[offset]     = rgb[0];
  out[offset + 1] = rgb[1];
  out[offset + 2] = rgb[2];
}

export function compactTupleToRaw(tuple) {
  // Compact NDJSON wire tuple from local native scanner: [rel_posix, size, mtime_ms]
  const rel = String(tuple[0] || '').replace(/\\/g, '/').replace(/^\/+/, '');
  const parts = rel.split('/');
  const name = parts[parts.length - 1] || 'file';
  const dot = name.lastIndexOf('.');
  const ext = dot > 0 ? name.slice(dot).toLowerCase() : '';
  const src = parts.length > 1 ? parts[0] : (ext ? ext.slice(1) : 'root');
  return {
    n: name,
    p: rel,
    ext,
    src,
    s: Math.max(0, Number(tuple[1]) || 0),
    m: Math.max(0, Number(tuple[2]) || 0),
  };
}

export function createStreamingAccumulator(opts = {}) {
  const maxStars = Math.max(1, Math.min(HARD_MAX_STARS, Math.floor(Number(opts.maxStars) || MAX_GALAXY_FILES)));
  const origin = String(opts.origin || 'Local folder');
  const rootId = typeof opts.rootId === 'string' && opts.rootId ? opts.rootId : '';
  const baseDataset = opts.baseDataset && Array.isArray(opts.baseDataset.files) && opts.baseDataset.files.length > 0
    ? opts.baseDataset
    : null;
  const isMerge = Boolean(baseDataset);
  const rng = typeof opts.rng === 'function' ? opts.rng : mulberry32(opts.seed ?? 0x517cc1b7);

  const files = [];
  const fileMap = new Map();
  const sources = {};
  const srcRgb = new Map();
  const categories = {};
  const srcRename = new Map();
  const existingBaseSources = new Set();

  let palOffset = 0;
  let totalSeen = 0;
  let totalBytesSampled = 0;
  let totalBytesScanned = 0;
  let maxSize = 0;
  let maxDepth = 0;
  let minMtime = Infinity;
  let maxMtime = 0;
  let baseCount = 0;
  let baseScannedCount = 0;
  let baseScannedBytes = 0;

  let roots = [origin];
  if (isMerge) {
    const baseOrigin = baseDataset.meta.origin || 'Set A';
    roots = [...new Set([...(baseDataset.meta.roots || [baseOrigin]), origin])];
    for (const [k, v] of Object.entries(baseDataset.meta.sources || {})) {
      existingBaseSources.add(k);
      const col = sanitizeHex(v.color, FALLBACK_PALETTE[palOffset++ % FALLBACK_PALETTE.length]);
      sources[k] = { label: String(v.label || k), color: col, sampled_files: 0, total_bytes: 0 };
      srcRgb.set(k, hexToRgb(col));
    }
    const prefixBase = (baseDataset.meta.roots || []).length === 1;
    const baseFiles = baseDataset.files;
    const baseMap = opts.baseFileMap instanceof Map ? opts.baseFileMap : new Map();
    const keepBase = Math.min(baseFiles.length, maxStars);
    for (let i = 0; i < keepBase; i++) {
      const f = baseFiles[i];
      const clone = {
        ...f,
        p: prefixBase ? `${baseOrigin}/${f.p}` : f.p,
      };
      if (f._rootId && !clone._relPath) clone._relPath = f.p;
      files.push(clone);
      if (baseMap.has(i)) fileMap.set(i, baseMap.get(i));
      addStats(clone);
    }
    baseCount = files.length;
    baseScannedCount = Math.max(baseCount, Number(baseDataset.meta.total_indexed) || baseCount);
    baseScannedBytes = Math.max(
      totalBytesSampled,
      Number(baseDataset.meta.total_bytes_scanned ?? baseDataset.meta.total_bytes) || totalBytesSampled,
    );
    totalSeen = baseScannedCount;
    totalBytesScanned = baseScannedBytes;
  }

  function ensureSource(rawSrc, newSourcesOut) {
    const keyIn = String(rawSrc || 'other');
    let key = srcRename.get(keyIn);
    if (!key) {
      key = keyIn;
      if (isMerge && existingBaseSources.has(key)) {
        key = `${origin}/${keyIn}`;
        let suffix = 2;
        while (existingBaseSources.has(key) || sources[key]) {
          key = `${origin}/${keyIn}_${suffix++}`;
        }
      }
      srcRename.set(keyIn, key);
    }
    if (!sources[key]) {
      const col = sanitizeHex(
        (key === keyIn ? SOURCE_COLORS[key] : null) || FALLBACK_PALETTE[palOffset++ % FALLBACK_PALETTE.length],
        '#d4c5a9',
      );
      sources[key] = {
        label: key === keyIn ? keyIn : `${origin} · ${keyIn}`,
        color: col,
        sampled_files: 0,
        total_bytes: 0,
      };
      srcRgb.set(key, hexToRgb(col));
      if (newSourcesOut) newSourcesOut.push(key);
    }
    return key;
  }

  function addStats(entry) {
    const srcMeta = sources[entry.src];
    if (srcMeta) {
      srcMeta.sampled_files++;
      srcMeta.total_bytes += entry.s;
    }
    let catMeta = categories[entry.cat];
    if (!catMeta) {
      const info = FILE_CATEGORIES[entry.cat] || FILE_CATEGORIES.other;
      catMeta = { label: info.label, color: info.color, count: 0, bytes: 0 };
      categories[entry.cat] = catMeta;
    }
    catMeta.count++;
    catMeta.bytes += entry.s;
    totalBytesSampled += entry.s;
    if (entry.s > maxSize) maxSize = entry.s;
    if (entry.d > maxDepth) maxDepth = entry.d;
    if (entry.m > 0) {
      if (entry.m < minMtime) minMtime = entry.m;
      if (entry.m > maxMtime) maxMtime = entry.m;
    }
  }

  function removeStats(entry) {
    const srcMeta = sources[entry.src];
    if (srcMeta) {
      srcMeta.sampled_files = Math.max(0, srcMeta.sampled_files - 1);
      srcMeta.total_bytes = Math.max(0, srcMeta.total_bytes - entry.s);
    }
    const catMeta = categories[entry.cat];
    if (catMeta) {
      catMeta.count = Math.max(0, catMeta.count - 1);
      catMeta.bytes = Math.max(0, catMeta.bytes - entry.s);
    }
    totalBytesSampled = Math.max(0, totalBytesSampled - entry.s);
  }

  function normalizeOne(raw, newSourcesOut) {
    const rel = String(raw.p || raw.n || 'file').replace(/\\/g, '/').replace(/^\/+/, '');
    const p = isMerge ? `${origin}/${rel}` : rel;
    const n = String(raw.n || rel.split('/').pop() || 'file');
    const dot = n.lastIndexOf('.');
    const ext = typeof raw.ext === 'string'
      ? raw.ext.toLowerCase()
      : (dot > 0 ? n.slice(dot).toLowerCase() : '');
    const src = ensureSource(raw.src, newSourcesOut);
    const dir = dirOf(p);
    const depth = dir ? dir.split('/').length : 0;
    const size = Math.max(0, Number(raw.s) || 0);
    const mtime = Number.isFinite(Number(raw.m)) && Number(raw.m) > 0 ? Number(raw.m) : 0;
    const cat = classifyCategory(ext, n);
    const hasCoords = Number.isFinite(Number(raw.x)) && Number.isFinite(Number(raw.y)) && Number.isFinite(Number(raw.z));
    const entry = {
      n,
      p,
      dir,
      ext,
      src,
      cat,
      s: size,
      m: mtime,
      d: depth,
      x: hasCoords ? Number(raw.x) : hash32(`${src}:x:${dir}`) + (hash32(`jx:${p}`) - 0.5) * 0.22,
      y: hasCoords ? Number(raw.y) : hash32(`${src}:y:${dir}`) + (hash32(`jy:${p}`) - 0.5) * 0.35,
      z: hasCoords ? Number(raw.z) : hash32(`${src}:z:${dir}`) + (hash32(`jz:${p}`) - 0.5) * 0.22,
    };
    if (rootId) {
      entry._rootId = rootId;
      entry._relPath = rel;
    }
    return entry;
  }

  function pushBatch(rawItems, handles = null, replacements = null, serverStats = null) {
    const appendedStart = files.length;
    let appendedCount = 0;
    const replacedSlots = [];
    const newSources = [];
    const items = rawItems || [];
    const useServerStats = Boolean(serverStats && Number.isFinite(serverStats.seen));

    for (let i = 0; i < items.length; i++) {
      const raw = items[i];
      if (!raw) continue;
      const sz = Math.max(0, Number(raw.s) || 0);
      if (!useServerStats) {
        totalSeen++;
        totalBytesScanned += sz;
      }
      const handle = handles ? handles[i] : null;
      if (files.length < maxStars) {
        const entry = normalizeOne(raw, newSources);
        const idx = files.length;
        files.push(entry);
        if (handle) fileMap.set(idx, handle);
        addStats(entry);
        appendedCount++;
      } else if (!useServerStats) {
        // Vitter's Algorithm R reservoir sampling for uniform global spread
        const slot = Math.floor(rng() * totalSeen);
        if (slot < maxStars) {
          const entry = normalizeOne(raw, newSources);
          removeStats(files[slot]);
          files[slot] = entry;
          if (handle) fileMap.set(slot, handle);
          else fileMap.delete(slot);
          addStats(entry);
          replacedSlots.push(slot);
        }
      } else {
        // Merging a server-sampled stream when base + incoming exceeds maxStars
        const mergedSeen = baseScannedCount + Number(serverStats.seen);
        const slot = Math.floor(rng() * Math.max(1, mergedSeen));
        if (slot < maxStars) {
          const entry = normalizeOne(raw, newSources);
          removeStats(files[slot]);
          files[slot] = entry;
          fileMap.delete(slot);
          addStats(entry);
          replacedSlots.push(slot);
        }
      }
    }

    if (replacements && replacements.length > 0) {
      for (let i = 0; i < replacements.length; i++) {
        const rep = replacements[i];
        const rawSlot = Math.floor(Number(rep.slot));
        if (!Number.isFinite(rawSlot) || rawSlot < 0) continue;
        // Offset slot by baseCount when merging into an existing galaxy
        const slot = isMerge
          ? ((baseCount + rawSlot) < files.length ? (baseCount + rawSlot) : Math.floor(rng() * Math.max(1, files.length)))
          : rawSlot;
        if (slot < 0 || slot >= files.length) continue;
        const entry = normalizeOne(rep.raw, newSources);
        removeStats(files[slot]);
        files[slot] = entry;
        fileMap.delete(slot);
        addStats(entry);
        replacedSlots.push(slot);
      }
    }

    if (useServerStats) {
      totalSeen = Math.max(files.length, baseScannedCount + Math.floor(Number(serverStats.seen) || 0));
      if (Number.isFinite(serverStats.bytes)) {
        totalBytesScanned = Math.max(totalBytesSampled, baseScannedBytes + Math.max(0, Number(serverStats.bytes)));
      }
    }

    return {
      appendedStart,
      appendedCount,
      replacedSlots,
      totalSeen,
      totalBytesScanned,
      sampledCount: files.length,
      newSources,
    };
  }

  function snapshotMeta() {
    const cleanSources = {};
    for (const [k, v] of Object.entries(sources)) {
      if (v.sampled_files > 0) cleanSources[k] = { ...v };
    }
    const cleanCats = {};
    for (const [k, v] of Object.entries(categories)) {
      if (v.count > 0) cleanCats[k] = { ...v };
    }
    const originLabel = roots.length <= 2 ? roots.join(' + ') : `${roots.length} merged sources`;
    return {
      total_indexed: Math.max(files.length, totalSeen),
      sampled_files: files.length,
      total_bytes: totalBytesSampled,
      total_bytes_scanned: Math.max(totalBytesSampled, totalBytesScanned),
      max_size: maxSize,
      max_depth: maxDepth,
      min_mtime: minMtime === Infinity ? 0 : minMtime,
      max_mtime: maxMtime,
      origin: originLabel,
      roots: [...roots],
      sources: cleanSources,
      categories: cleanCats,
    };
  }

  function finalize() {
    return {
      dataset: { meta: snapshotMeta(), files },
      fileMap,
    };
  }

  return {
    files,
    fileMap,
    maxStars,
    getSourceRgb: (src) => srcRgb.get(src) || _CAT_RGB_FAST.other,
    getStats: () => ({
      sampledCount: files.length,
      totalSeen,
      totalBytesSampled,
      totalBytesScanned,
      maxSize,
      maxDepth,
      minMtime: minMtime === Infinity ? 0 : minMtime,
      maxMtime,
      sampled: totalSeen > files.length,
    }),
    pushBatch,
    snapshotMeta,
    finalize,
  };
}

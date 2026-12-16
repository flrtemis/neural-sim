import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  MAX_GALAXY_FILES,
  buildExportPayload,
  buildFolderIndex,
  classifyCategory,
  computeColors,
  computeLayout,
  detectPreviewKind,
  escapeHtml,
  findDuplicateGroups,
  formatBytes,
  formatDate,
  getTopLargest,
  hash32,
  matchSearch,
  mergeDatasets,
  normalizeDataset,
  parseByteSize,
  rawEntriesFromFileList,
} from '../static/js/file_galaxy_core.js';

describe('file_galaxy_core helpers', () => {
  it('formats and parses sizes and dates safely', () => {
    assert.equal(formatBytes(0), '0 B');
    assert.equal(formatBytes(1536), '1.5 KB');
    assert.equal(formatBytes(5 * 1024 * 1024), '5.0 MB');
    assert.equal(parseByteSize('10kb'), 10_240);
    assert.equal(parseByteSize('1.5MB'), 1.5 * 1024 * 1024);
    assert.equal(parseByteSize('2g'), 2 * 1024 ** 3);
    assert.equal(parseByteSize('nope'), null);
    assert.equal(formatDate(0), 'Unknown');
    assert.equal(formatDate(Date.UTC(2026, 0, 15)), '2026-01-15');
    assert.equal(escapeHtml('<script>"&\''), '&lt;script&gt;&quot;&amp;&#39;');
    assert.equal(hash32('abc'), hash32('abc'));
    assert.notEqual(hash32('abc'), hash32('abd'));
  });

  it('classifies file categories and preview kinds', () => {
    assert.equal(classifyCategory('.py', 'main.py'), 'code');
    assert.equal(classifyCategory('.safetensors', 'w.safetensors'), 'model');
    assert.equal(classifyCategory('.mp3', 'song.mp3'), 'audio');
    assert.equal(classifyCategory('', 'LICENSE'), 'docs');
    assert.equal(detectPreviewKind('.py'), 'text');
    assert.equal(detectPreviewKind('.png'), 'image');
    assert.equal(detectPreviewKind('.flac'), 'audio');
    assert.equal(detectPreviewKind('.mp4'), 'video');
    assert.equal(detectPreviewKind('.exe'), null);
  });
});

describe('normalizeDataset, mergeDatasets, and export', () => {
  it('handles empty, single, missing-coord, and untrusted-color inputs', () => {
    const empty = normalizeDataset({ files: [] }, 'Empty');
    assert.equal(empty.files.length, 0);
    assert.equal(empty.meta.total_bytes, 0);
    assert.deepEqual(empty.meta.sources, {});

    const fMap = new Map();
    const fakeFile = { name: 'a.py', size: 100 };
    const one = normalizeDataset({
      meta: { sources: { '<bad>': { label: '<b>X</b>', color: 'javascript:alert(1)' } } },
      files: [{ n: 'a.py', p: 'sub\\a.py', src: '<bad>', s: 100, m: 1700000000000 }],
    }, 'Test', fMap, [fakeFile]);
    assert.equal(one.files[0].p, 'sub/a.py');
    assert.equal(one.files[0].dir, 'sub');
    assert.equal(one.files[0].d, 1);
    assert.equal(one.files[0].cat, 'code');
    assert.match(one.meta.sources['<bad>'].color, /^#[0-9a-f]{6}$/i);
    assert.equal(fMap.get(0), fakeFile);

    assert.throws(() => normalizeDataset(null));
    assert.throws(() => normalizeDataset({}));
  });

  it('uniformly samples inputs exceeding MAX_GALAXY_FILES', () => {
    const total = MAX_GALAXY_FILES + 500;
    const rawFiles = new Array(total);
    for (let i = 0; i < total; i++) rawFiles[i] = { n: `f${i}.txt`, s: i };
    const norm = normalizeDataset({ files: rawFiles });
    assert.equal(norm.files.length, MAX_GALAXY_FILES);
    assert.equal(norm.meta.total_indexed, total);
  });

  it('merges two datasets with colliding source keys and preserves File maps', () => {
    const fA = { name: 'a.py' };
    const fB = { name: 'b.py' };
    const mapA = new Map();
    const mapB = new Map();
    const a = normalizeDataset({ meta: { origin: 'repoA' }, files: [{ n: 'a.py', p: 'src/a.py', src: 'src', s: 10 }] }, 'repoA', mapA, [fA]);
    const b = normalizeDataset({ meta: { origin: 'repoB' }, files: [{ n: 'b.py', p: 'src/b.py', src: 'src', s: 25 }] }, 'repoB', mapB, [fB]);
    const merged = mergeDatasets(a, b, mapA, mapB);
    assert.equal(merged.dataset.files.length, 2);
    assert.equal(merged.dataset.meta.total_bytes, 35);
    assert.equal(Object.keys(merged.dataset.meta.sources).length, 2);
    assert.equal(merged.fileMap.get(0), fA);
    assert.equal(merged.fileMap.get(1), fB);

    const exported = buildExportPayload(merged.dataset);
    assert.equal(exported.files.length, 2);
    assert.equal('cat' in exported.files[0], false);
  });
});

describe('layouts, colors, search, duplicates, and top largest', () => {
  const sampleRaw = {
    meta: { origin: 'demo' },
    files: [
      { n: 'old_tiny.txt', p: 'docs/old_tiny.txt', src: 'docs', s: 12, m: 1_600_000_000_000 },
      { n: 'app.py', p: 'src/app.py', src: 'src', s: 4_000, m: 1_700_000_000_000 },
      { n: 'util.py', p: 'src/sub/util.py', src: 'src', s: 2_000, m: 1_720_000_000_000 },
      { n: 'deep.py', p: `${'a/'.repeat(25)}deep.py`, src: 'a', s: 500, m: 1_730_000_000_000 },
      { n: 'dup.bin', p: 'x/dup.bin', src: 'x', s: 2_000_000, m: 1_740_000_000_000 },
      { n: 'DUP.BIN', p: 'y/DUP.BIN', src: 'y', s: 2_000_000, m: 1_750_000_000_000 },
      { n: 'empty.txt', p: 'x/empty.txt', src: 'x', s: 0 },
      { n: 'empty.txt', p: 'y/empty.txt', src: 'y', s: 0 },
      { n: 'huge.safetensors', p: 'models/huge.safetensors', src: 'models', s: 500_000_000, m: 1_760_000_000_000 },
      { n: 'beat.mp3', p: 'audio/beat.mp3', src: 'audio', s: 3_500_000, m: 1_755_000_000_000 },
    ],
  };
  const ds = normalizeDataset(sampleRaw);

  it('computes all 5 layouts cleanly with finite coordinates', () => {
    const emptyRes = computeLayout([], 'tree', { sources: {} });
    assert.equal(emptyRes.positions.length, 0);

    for (const name of ['spiral', 'tree', 'sphere', 'timeline', 'size']) {
      const res = computeLayout(ds.files, name, ds.meta);
      assert.equal(res.positions.length, ds.files.length * 3, `${name} positions length`);
      assert.ok(Array.from(res.positions).every(Number.isFinite), `${name} finite positions`);
      assert.ok(Array.from(res.edges).every(Number.isFinite), `${name} finite edges`);
      assert.ok(res.radius >= 12, `${name} radius`);
      assert.ok(res.clusters.length >= 1, `${name} clusters`);
    }

    // Timeline places newest file higher (y) than oldest file
    const tl = computeLayout(ds.files, 'timeline', ds.meta);
    assert.ok(tl.positions[8 * 3 + 1] > tl.positions[0 * 3 + 1]);

    // Size core places huge file closer to axis than tiny file
    const sz = computeLayout(ds.files, 'size', ds.meta);
    const rTiny = Math.hypot(sz.positions[0], sz.positions[2]);
    const rHuge = Math.hypot(sz.positions[8 * 3], sz.positions[8 * 3 + 2]);
    assert.ok(rHuge < rTiny, `expected huge (${rHuge}) closer to core than tiny (${rTiny})`);
  });

  it('computes all 5 color modes with valid RGB values', () => {
    for (const mode of ['source', 'type', 'size', 'age', 'depth']) {
      const { colors, legend } = computeColors(ds.files, mode, ds.meta);
      assert.equal(colors.length, ds.files.length * 3);
      assert.ok(Array.from(colors).every((v) => Number.isFinite(v) && v >= 0 && v <= 1));
      if (mode !== 'source') assert.ok(legend.length > 0, `${mode} legend`);
    }
  });

  it('supports power search filters and rejects invalid regex gracefully', () => {
    assert.equal(matchSearch(ds.files, 'ext:py').indices.length, 3);
    assert.equal(matchSearch(ds.files, 'ext:py dir:sub').indices.length, 1);
    assert.equal(matchSearch(ds.files, '>10mb').indices.length, 1);
    assert.equal(matchSearch(ds.files, 'cat:audio').indices.length, 1);
    assert.equal(matchSearch(ds.files, 'src:docs').indices.length, 1);
    assert.equal(matchSearch(ds.files, 'regex:^src/.*\\.py$').indices.length, 2);
    const bad = matchSearch(ds.files, 'regex:[unclosed');
    assert.ok(bad.error && bad.error.includes('Invalid regex'));
  });

  it('finds case-insensitive same-name+size duplicates (excluding 0-byte) and top largest', () => {
    const dupes = findDuplicateGroups(ds.files);
    assert.equal(dupes.groups.length, 1);
    assert.equal(dupes.groups[0].count, 2);
    assert.equal(dupes.totalReclaimable, 2_000_000);
    assert.ok(dupes.indexSet.has(4) && dupes.indexSet.has(5));

    const top = getTopLargest(ds.files, 3);
    assert.deepEqual(top.map((t) => t.file.n), ['huge.safetensors', 'beat.mp3', 'dup.bin']);

    const folders = buildFolderIndex(ds.files);
    assert.equal(folders.get('x').length, 2);
  });

  it('builds raw entries from browser FileList-like objects', () => {
    const prep = rawEntriesFromFileList([
      { name: 'readme.md', webkitRelativePath: 'myproj/readme.md', size: 55, lastModified: 1234 },
      { name: 'index.js', webkitRelativePath: 'myproj/web/index.js', size: 99, lastModified: 5678 },
    ]);
    assert.equal(prep.rootName, 'myproj');
    assert.equal(prep.raw.files[0].src, 'md');
    assert.equal(prep.raw.files[1].src, 'web');
    assert.equal(prep.raw.files[1].m, 5678);
  });

  it('tracks true total_bytes_scanned and custom maxFiles cap in normalizeDataset & mergeDatasets', () => {
    const raw = { files: Array.from({ length: 100 }, (_, i) => ({ n: `f${i}.bin`, s: 1000 })) };
    const norm = normalizeDataset(raw, 'Big', null, null, 20);
    assert.equal(norm.files.length, 20);
    assert.equal(norm.meta.total_indexed, 100);
    assert.equal(norm.meta.total_bytes, 20_000);
    assert.equal(norm.meta.total_bytes_scanned, 100_000);

    const a = normalizeDataset({ files: [{ n: 'a.txt', p: 'sub/a.txt', src: 'sub', s: 10, _rootId: 'r1' }] }, 'RootA');
    const b = normalizeDataset({ files: [{ n: 'b.txt', p: 'sub/b.txt', src: 'sub', s: 25, _rootId: 'r2' }] }, 'RootB');
    const merged = mergeDatasets(a, b, new Map(), new Map(), 50);
    assert.equal(merged.dataset.meta.total_bytes_scanned, 35);
    assert.equal(merged.dataset.files[0]._rootId, 'r1');
    assert.equal(merged.dataset.files[0]._relPath, 'sub/a.txt');
    assert.equal(merged.dataset.files[1]._rootId, 'r2');
    assert.equal(merged.dataset.files[1]._relPath, 'sub/b.txt');
    assert.equal(formatBytes(2 * 1024 ** 5), '2.00 PB');
  });

  it('streams chunks with deterministic reservoir sampling, merges, and server replacements', async () => {
    const {
      compactTupleToRaw,
      computeSingleFileColor,
      computeStreamingSpiralPos,
      createStreamingAccumulator,
    } = await import('../static/js/file_galaxy_core.js');

    const acc = createStreamingAccumulator({ maxStars: 50, origin: 'Archive', seed: 42 });
    for (let b = 0; b < 4; b++) {
      const batch = Array.from({ length: 100 }, (_, i) => ({
        n: `f_${b}_${i}.dat`,
        p: `dir${b}/f_${b}_${i}.dat`,
        src: `dir${b}`,
        s: 500,
        m: 1_700_000_000_000 + b * 1000 + i,
      }));
      const handles = batch.map((x) => ({ h: x.n }));
      acc.pushBatch(batch, handles);
    }
    const { dataset, fileMap } = acc.finalize();
    assert.equal(dataset.files.length, 50);
    assert.equal(dataset.meta.total_indexed, 400);
    assert.equal(dataset.meta.total_bytes_scanned, 200_000);
    assert.equal(fileMap.size, 50);
    // Reservoir sample should draw from multiple batches (not just batch 0)
    const distinctSources = new Set(dataset.files.map((f) => f.src));
    assert.ok(distinctSources.size >= 3, `Expected spread across sources, got ${distinctSources.size}`);

    // Compact NDJSON tuple & server replacement path
    const raw = compactTupleToRaw(['models/weights.safetensors', 4096, 1700000000000]);
    assert.equal(raw.src, 'models');
    assert.equal(raw.ext, '.safetensors');
    const accSrv = createStreamingAccumulator({ maxStars: 2, origin: 'Disk', rootId: 'abc123' });
    accSrv.pushBatch([compactTupleToRaw(['a.txt', 10, 0]), compactTupleToRaw(['b.txt', 20, 0])], null, null, { seen: 2, bytes: 30 });
    accSrv.pushBatch(null, null, [{ slot: 0, raw: compactTupleToRaw(['c.txt', 99, 0]) }], { seen: 10, bytes: 999 });
    const srvOut = accSrv.finalize();
    assert.equal(srvOut.dataset.files[0].n, 'c.txt');
    assert.equal(srvOut.dataset.files[0]._rootId, 'abc123');
    assert.equal(srvOut.dataset.meta.total_indexed, 10);
    assert.equal(srvOut.dataset.meta.total_bytes_scanned, 999);

    // Deterministic streaming spiral placement & single-file color are finite
    const pos = new Float32Array(3);
    computeStreamingSpiralPos(0.4, 0.5, 0.6, pos, 0);
    assert.ok(pos.every(Number.isFinite));
    const col = new Float32Array(3);
    computeSingleFileColor(dataset.files[0], 'type', [1, 0, 0], 6, 0, 0, 2, col, 0);
    assert.ok(col.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));
  });
});

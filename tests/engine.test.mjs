import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  ABSOLUTE_MAX_STARS,
  DIRTY_ALL,
  DIRTY_POS,
  STAR_SHADER_WGSL,
  STAR_STRIDE_BYTES,
  STAGING_STARS,
  UNIFORM_BUFFER_BYTES,
  STAR_FRAGMENT_GLSL,
  STAR_VERTEX_GLSL,
  chooseCapacity,
  cleanGpuName,
  createGalaxyEngine,
  mergeDirtySpans,
  probeWebGpu,
} from '../static/js/engine.js';

function makeMockThree() {
  class BufferAttribute {
    constructor(array, itemSize) {
      this.array = array;
      this.itemSize = itemSize;
      this.needsUpdate = false;
      this.usage = 0;
      this.updateRanges = [];
    }
    setUsage(u) { this.usage = u; }
    clearUpdateRanges() { this.updateRanges = []; }
    addUpdateRange(start, count) { this.updateRanges.push({ start, count }); }
  }
  class BufferGeometry {
    constructor() {
      this.attrs = new Map();
      this.drawRange = { start: 0, count: 0 };
      this.disposed = false;
    }
    setAttribute(name, attr) { this.attrs.set(name, attr); }
    getAttribute(name) { return this.attrs.get(name); }
    setDrawRange(start, count) { this.drawRange = { start, count }; }
    dispose() { this.disposed = true; }
  }
  class ShaderMaterial {
    constructor(opts) { Object.assign(this, opts); this.userData = {}; this.disposed = false; }
    dispose() { this.disposed = true; }
  }
  class Points {
    constructor(geometry, material) {
      this.geometry = geometry;
      this.material = material;
      this.rotation = { x: 0, y: 0, z: 0 };
      this.visible = true;
      this.frustumCulled = true;
    }
  }
  class Group {
    constructor() { this.children = []; }
    add(o) { this.children.push(o); }
    remove(o) { this.children = this.children.filter((x) => x !== o); }
  }
  return { BufferAttribute, BufferGeometry, ShaderMaterial, Points, Group, AdditiveBlending: 2, DynamicDrawUsage: 35048 };
}

function makeMockCamera() {
  // Simple perspective-like column-major matrices looking down -Z from z=10
  const fov = (60 * Math.PI) / 180;
  const f = 1 / Math.tan(fov / 2);
  const aspect = 1;
  const near = 0.1;
  const far = 1000;
  const nf = 1 / (near - far);
  const proj = new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
  // Camera at (0, 0, 10) -> view translates world by (0, 0, -10)
  const view = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, -10, 1,
  ]);
  return {
    projectionMatrix: { elements: proj },
    matrixWorldInverse: { elements: view },
    updateMatrixWorld() {},
  };
}

function makeMockWebGpuEnv({ validationError = null, maxStorage = 128 * 1024 * 1024 } = {}) {
  const writes = [];
  const draws = [];
  let resolveLost;
  const lost = new Promise((r) => { resolveLost = r; });
  const device = {
    lost,
    destroyed: false,
    listeners: {},
    addEventListener(type, fn) { this.listeners[type] = fn; },
    pushErrorScope() {},
    async popErrorScope() { return validationError; },
    createShaderModule({ code }) {
      return {
        code,
        async getCompilationInfo() { return { messages: [] }; },
      };
    },
    createBindGroupLayout(d) { return d; },
    createPipelineLayout(d) { return d; },
    async createRenderPipelineAsync(d) { return d; },
    createBindGroup(d) { return d; },
    createBuffer(d) {
      return { ...d, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            draw(vc, ic, fv, fi) { draws.push({ vc, ic, fv, fi }); },
            end() {},
          };
        },
        finish() { return { cmd: true }; },
      };
    },
    queue: {
      writeBuffer(buf, offset, data, dataOffset, size) {
        assert.ok(data instanceof ArrayBuffer, 'writeBuffer must pass ArrayBuffer for byte-unit offsets');
        assert.equal(offset % 4, 0, 'bufferOffset must be 4-byte aligned');
        assert.equal(size % 4, 0, 'size must be 4-byte aligned');
        assert.ok(offset + size <= buf.size, `write overflow: ${offset}+${size} > ${buf.size}`);
        assert.ok(dataOffset + size <= data.byteLength, `src overflow: ${dataOffset}+${size} > ${data.byteLength}`);
        writes.push({ label: buf.label, offset, size });
      },
      submit() {},
    },
    destroy() { this.destroyed = true; },
  };
  const canvas = {
    id: '',
    width: 0,
    height: 0,
    style: { cssText: '', display: 'none' },
    removed: false,
    setAttribute() {},
    remove() { this.removed = true; },
    getContext(kind) {
      if (kind !== 'webgpu') return null;
      return {
        configure() {},
        unconfigure() {},
        getCurrentTexture() { return { createView() { return {}; } }; },
      };
    },
  };
  const prevDoc = globalThis.document;
  globalThis.document = {
    createElement(tag) {
      if (tag === 'canvas') return canvas;
      return { style: {}, setAttribute() {}, remove() {} };
    },
  };
  const navigatorObj = {
    gpu: {
      getPreferredCanvasFormat: () => 'bgra8unorm',
      async requestAdapter() {
        return {
          limits: {
            maxStorageBufferBindingSize: maxStorage,
            maxBufferSize: maxStorage * 2,
            maxStorageBuffersPerShaderStage: 8,
            maxTextureDimension2D: 16384,
          },
          info: { description: 'NVIDIA GeForce RTX 4090', vendor: 'nvidia', architecture: 'ada' },
          async requestDevice() { return device; },
        };
      },
    },
  };
  return {
    navigatorObj,
    canvasParent: { appendChild() {} },
    writes,
    draws,
    device,
    canvas,
    triggerLost: (info) => resolveLost(info),
    restoreDoc: () => { globalThis.document = prevDoc; },
  };
}

describe('engine.js helpers & shader invariants', () => {
  it('chooses geometric capacities, cleans GPU names, and merges dirty spans', () => {
    assert.equal(chooseCapacity(0), 0);
    assert.equal(chooseCapacity(54), 4_096);
    assert.equal(chooseCapacity(4_096), 4_096);
    assert.equal(chooseCapacity(4_097), 16_384);
    assert.equal(chooseCapacity(9_999_999), ABSOLUTE_MAX_STARS);

    assert.equal(
      cleanGpuName('ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 (0x00002684) Direct3D11 vs_5_0 ps_5_0)'),
      'NVIDIA GeForce RTX 4090',
    );
    assert.equal(cleanGpuName('AMD Radeon RX 7900 XTX'), 'AMD Radeon RX 7900 XTX');

    const spans = [];
    mergeDirtySpans(spans, 0, 100);
    mergeDirtySpans(spans, 100, 50);
    assert.deepEqual(spans, [{ start: 0, end: 150 }]);
    mergeDirtySpans(spans, 500, 10);
    assert.equal(spans.length, 2);
    // Overflow beyond MAX_DIRTY_RANGES (64) collapses into one bounding span
    for (let i = 0; i < 63; i++) mergeDirtySpans(spans, 1000 + i * 100, 1);
    assert.equal(spans.length, 1);
    assert.equal(spans[0].start, 0);
    // Subsequent spans never exceed MAX_DIRTY_RANGES
    for (let i = 63; i < 120; i++) mergeDirtySpans(spans, 1000 + i * 100, 1);
    assert.ok(spans.length <= 64);
  });

  it('passes static WGSL 1.0 and GLSL ES safety invariants', () => {
    assert.equal(STAR_STRIDE_BYTES, 64);
    assert.equal(UNIFORM_BUFFER_BYTES % 16, 0);
    assert.ok(STAR_SHADER_WGSL.includes('@vertex') && STAR_SHADER_WGSL.includes('fn vs_main'));
    assert.ok(STAR_SHADER_WGSL.includes('@fragment') && STAR_SHADER_WGSL.includes('fn fs_main'));
    assert.ok(!STAR_SHADER_WGSL.includes('pow('), 'Avoid pow() NaN hazards in WGSL');
    assert.ok(!STAR_SHADER_WGSL.includes('textureSample'), 'Analytical WGSL avoids uniform-control-flow hazards');
    assert.ok(!STAR_SHADER_WGSL.includes('gl_Position'));
    assert.ok(!STAR_FRAGMENT_GLSL.includes('pow('), 'Avoid pow() NaN hazards in GLSL');
    assert.ok(STAR_VERTEX_GLSL.includes('aBirth'));

    let braces = 0;
    let parens = 0;
    for (const ch of STAR_SHADER_WGSL) {
      if (ch === '{') braces++;
      else if (ch === '}') braces--;
      else if (ch === '(') parens++;
      else if (ch === ')') parens--;
      assert.ok(braces >= 0 && parens >= 0, 'Unbalanced delimiter in WGSL');
    }
    assert.equal(braces, 0);
    assert.equal(parens, 0);
  });

  it('probes WebGPU gracefully when unsupported', async () => {
    const res = await probeWebGpu({});
    assert.equal(res.supported, false);
  });
});

describe('GalaxyEngine WebGL2 & WebGPU lifecycle', () => {
  it('supports WebGL2 capacity growth, partial addUpdateRange, picking, and clear', async () => {
    const THREE = makeMockThree();
    const group = new THREE.Group();
    const engine = createGalaxyEngine({
      THREE,
      parentGroup: group,
      initialBackend: 'webgl2',
      navigatorObj: {},
    });
    const info = await engine.init();
    assert.equal(info.backend, 'webgl2');

    const arr = engine.ensureCapacity(10);
    engine.setCount(2);
    // Star 0 at world origin (0, 0, 0) -> center of 100x100 screen
    arr.pos[0] = 0; arr.pos[1] = 0; arr.pos[2] = 0; arr.alpha[0] = 1; arr.size[0] = 4;
    // Star 1 invisible at origin -> must be ignored by picker
    arr.pos[3] = 0; arr.pos[4] = 0; arr.pos[5] = 0; arr.alpha[1] = 0; arr.size[1] = 4;
    engine.setVisible(true);
    engine.markDirty(0, 2, DIRTY_ALL);
    engine.flushUploads();

    assert.equal(group.children.length, 1);
    const pts = group.children[0];
    assert.equal(pts.frustumCulled, false);
    assert.equal(pts.geometry.drawRange.count, 2);

    // Append star 2 far to the right and verify partial addUpdateRange upload only touches slot 2
    engine.setCount(3);
    arr.pos[6] = 6; arr.pos[7] = 0; arr.pos[8] = 0; arr.alpha[2] = 0.9;
    engine.markDirty(2, 1, DIRTY_POS);
    engine.flushUploads();
    assert.deepEqual(pts.geometry.getAttribute('position').updateRanges, [{ start: 6, count: 3 }]);

    const cam = makeMockCamera();
    assert.equal(engine.pickStar(50, 50, 100, 100, cam, 12), 0);
    arr.alpha[0] = 0;
    assert.equal(engine.pickStar(50, 50, 100, 100, cam, 12), -1);

    // Rotation transforms picked star correctly
    arr.pos[0] = 2; arr.pos[1] = 0; arr.pos[2] = 0; arr.alpha[1] = 0; arr.alpha[0] = 1;
    engine.setRotationY(Math.PI / 2); // (2, 0, 0) -> (0, 0, -2), still on center axis!
    const out = { x: 0, y: 0, z: 0, set(x, y, z) { this.x = x; this.y = y; this.z = z; } };
    engine.getStarWorldPos(0, out);
    assert.ok(Math.abs(out.x) < 1e-5 && Math.abs(out.z + 2) < 1e-5);
    assert.equal(engine.pickStar(50, 50, 100, 100, cam, 12), 0);

    // Preserve data across capacity growth
    const bigger = engine.ensureCapacity(5000, { preserve: true });
    assert.equal(bigger.capacity, 16_384);
    assert.equal(bigger.pos[0], 2);

    engine.clear();
    assert.equal(engine.getCount(), 0);
    engine.dispose();
    assert.equal(group.children.length, 0);
  });

  it('streams staged WebGPU writes, respects storage cap, and draws instanced quads', async () => {
    const env = makeMockWebGpuEnv({ maxStorage: 64 * 1024 * 1024 }); // 1M stars max
    try {
      const THREE = makeMockThree();
      const group = new THREE.Group();
      const engine = createGalaxyEngine({
        THREE,
        parentGroup: group,
        canvasParent: env.canvasParent,
        initialBackend: 'auto',
        navigatorObj: env.navigatorObj,
      });
      const info = await engine.init();
      assert.equal(info.backend, 'webgpu');
      assert.equal(info.gpuName, 'NVIDIA GeForce RTX 4090');
      assert.equal(info.maxStars, 1_048_576);
      assert.equal(group.children.length, 0);

      // Exceed STAGING_STARS to exercise multi-chunk staging upload
      const count = STAGING_STARS + 500;
      const arr = engine.ensureCapacity(count);
      engine.setCount(count);
      arr.pos[0] = 1; arr.alpha[0] = 1; arr.size[0] = 3;
      engine.markDirty(0, count, DIRTY_ALL);
      engine.setVisible(true);
      engine.setOpacity(1.0);
      engine.onResize(800, 600, 1);
      engine.render(makeMockCamera(), 0.016);

      const starWrites = env.writes.filter((w) => w.label === 'file-galaxy-stars');
      assert.equal(starWrites.length, 2);
      assert.equal(starWrites[0].offset, 0);
      assert.equal(starWrites[0].size, STAGING_STARS * STAR_STRIDE_BYTES);
      assert.equal(starWrites[1].offset, STAGING_STARS * STAR_STRIDE_BYTES);
      assert.equal(starWrites[1].size, 500 * STAR_STRIDE_BYTES);
      assert.equal(env.draws.length, 1);
      assert.deepEqual(env.draws[0], { vc: 6, ic: count, fv: 0, fi: 0 });
      assert.equal(env.canvas.style.display, 'block');

      // Hiding drops canvas display immediately
      engine.setVisible(false);
      assert.equal(env.canvas.style.display, 'none');

      // Switching live to WebGL2 rebuilds Three.js mesh with all stars preserved
      const glInfo = await engine.setBackend('webgl2');
      assert.equal(glInfo.backend, 'webgl2');
      assert.equal(group.children.length, 1);
      assert.equal(group.children[0].geometry.drawRange.count, count);
      engine.dispose();
    } finally {
      env.restoreDoc();
    }
  });

  it('falls back cleanly to WebGL2 on WebGPU validation error or device loss', async () => {
    const env1 = makeMockWebGpuEnv({ validationError: { message: 'bad shader' } });
    try {
      const THREE = makeMockThree();
      const engine = createGalaxyEngine({
        THREE,
        parentGroup: new THREE.Group(),
        canvasParent: env1.canvasParent,
        initialBackend: 'auto',
        navigatorObj: env1.navigatorObj,
      });
      const info = await engine.init();
      assert.equal(info.backend, 'webgl2');
      engine.dispose();
    } finally {
      env1.restoreDoc();
    }

    const env2 = makeMockWebGpuEnv();
    try {
      const THREE = makeMockThree();
      const group = new THREE.Group();
      const errors = [];
      const engine = createGalaxyEngine({
        THREE,
        parentGroup: group,
        canvasParent: env2.canvasParent,
        initialBackend: 'auto',
        navigatorObj: env2.navigatorObj,
        onError: (m) => errors.push(m),
      });
      await engine.init();
      engine.ensureCapacity(10);
      engine.setCount(10);
      env2.triggerLost({ reason: 'unknown', message: 'GPU reset' });
      await new Promise((r) => setTimeout(r, 10));
      assert.equal(engine.getInfo().backend, 'webgl2');
      assert.equal(group.children.length, 1);
      assert.ok(errors.some((e) => e.includes('GPU reset')));
      engine.dispose();
    } finally {
      env2.restoreDoc();
    }
  });
});

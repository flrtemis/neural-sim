/**
 * world_textures.js — Procedural PBR canvas textures, shared CoreShell
 * materials, and crisp diegetic wall-display painters for ARTEMIS Tower v3.
 *
 * All per-cell textures are returned inside a tracker Set so the WorldManager
 * can dispose them deterministically when leaving a cell (zero VRAM creep).
 */

import * as THREE from 'three';
import { THEME, CELL_ORDER, CELL_CATALOG } from '/static/js/world_manifests.js';

function _seededRand(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return { canvas: c, ctx: c.getContext('2d') };
}

export function makeTexture(w, h, drawFn, opts = {}) {
  const { canvas, ctx } = makeCanvas(w, h);
  drawFn(ctx, w, h);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = opts.linear ? THREE.NoColorSpace : THREE.SRGBColorSpace;
  if (opts.repeat) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(opts.repeat[0], opts.repeat[1]);
  }
  if (opts.noMipmap) {
    tex.generateMipmaps = false;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
  }
  if (opts.anisotropy) tex.anisotropy = opts.anisotropy;
  return tex;
}

export function roundRectPath(ctx, x, y, w, h, r = 6) {
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
  }
}

/**
 * Shared CoreShell materials (never disposed during cell transitions).
 * Marked with `userData.__shared = true`.
 */
export function createSharedMaterials(aniso = 4) {
  const mark = (obj) => {
    obj.userData = obj.userData || {};
    obj.userData.__shared = true;
    return obj;
  };

  const walnutTex = makeTexture(256, 256, (ctx, w, h) => {
    const rnd = _seededRand(101);
    ctx.fillStyle = '#564432';
    ctx.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 2) {
      const d = Math.floor((rnd() - 0.5) * 18);
      ctx.fillStyle = `rgb(${84 + d},${66 + d},${48 + d})`;
      ctx.fillRect(0, y, w, 2);
    }
    ctx.strokeStyle = 'rgba(30,20,12,0.18)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 40; i++) {
      const y = rnd() * h;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.bezierCurveTo(w * 0.3, y + (rnd() - 0.5) * 6, w * 0.7, y + (rnd() - 0.5) * 6, w, y);
      ctx.stroke();
    }
  }, { repeat: [1, 1], anisotropy: aniso });
  mark(walnutTex);

  const slatTex = makeTexture(256, 256, (ctx, w, h) => {
    const rnd = _seededRand(202);
    ctx.fillStyle = '#1c1814'; // dark acoustic felt backing
    ctx.fillRect(0, 0, w, h);
    const slats = 12;
    const step = w / slats;
    const sw = step * 0.64;
    for (let i = 0; i < slats; i++) {
      const x = i * step + step * 0.18;
      const g = ctx.createLinearGradient(x, 0, x + sw, 0);
      const v = Math.floor((rnd() - 0.5) * 12);
      g.addColorStop(0, `rgb(${74 + v},${57 + v},${41 + v})`);
      g.addColorStop(0.5, `rgb(${108 + v},${85 + v},${62 + v})`);
      g.addColorStop(1, `rgb(${68 + v},${52 + v},${37 + v})`);
      ctx.fillStyle = g;
      ctx.fillRect(x, 0, sw, h);
    }
  }, { repeat: [2, 2], anisotropy: aniso });
  mark(slatTex);

  const slatBump = makeTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#101010';
    ctx.fillRect(0, 0, w, h);
    const slats = 12;
    const step = w / slats;
    const sw = step * 0.64;
    ctx.fillStyle = '#f0f0f0';
    for (let i = 0; i < slats; i++) {
      ctx.fillRect(i * step + step * 0.18, 0, sw, h);
    }
  }, { linear: true, repeat: [2, 2], anisotropy: aniso });
  mark(slatBump);

  const plasterTex = makeTexture(256, 256, (ctx, w, h) => {
    const rnd = _seededRand(303);
    ctx.fillStyle = '#e8e0d4';
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 2400; i++) {
      const v = 220 + Math.floor(rnd() * 20);
      ctx.fillStyle = `rgba(${v},${v - 7},${v - 16},0.42)`;
      ctx.fillRect(rnd() * w, rnd() * h, 2, 2);
    }
    ctx.strokeStyle = 'rgba(150,140,124,0.16)';
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  }, { repeat: [4, 2], anisotropy: aniso });
  mark(plasterTex);

  const ceilingTex = makeTexture(256, 256, (ctx, w, h) => {
    const rnd = _seededRand(404);
    ctx.fillStyle = '#efeae1';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(165,156,142,0.28)';
    ctx.lineWidth = 2;
    for (let i = 0; i <= w; i += 128) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke();
    }
    for (let i = 0; i < 600; i++) {
      ctx.fillStyle = 'rgba(170,162,150,0.18)';
      ctx.fillRect(rnd() * w, rnd() * h, 1, 1);
    }
  }, { repeat: [6, 6], anisotropy: aniso });
  mark(ceilingTex);

  const doorTex = makeTexture(256, 512, (ctx, w, h) => {
    const rnd = _seededRand(505);
    ctx.fillStyle = '#5e4c3a';
    ctx.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 2) {
      const d = Math.floor((rnd() - 0.5) * 10);
      ctx.fillStyle = `rgb(${94 + d},${76 + d},${58 + d})`;
      ctx.fillRect(0, y, w, 2);
    }
    // Recessed mid-century panels
    ctx.strokeStyle = 'rgba(32,24,16,0.55)';
    ctx.lineWidth = 4;
    ctx.strokeRect(22, 26, w - 44, h * 0.42);
    ctx.strokeRect(22, h * 0.42 + 48, w - 44, h * 0.5 - 32);
    ctx.strokeStyle = 'rgba(212,197,169,0.22)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(26, 30, w - 52, h * 0.42 - 8);
    ctx.strokeRect(26, h * 0.42 + 52, w - 52, h * 0.5 - 40);
  }, { anisotropy: aniso });
  mark(doorTex);

  return {
    plaster: mark(new THREE.MeshStandardMaterial({ map: plasterTex, roughness: 0.88, metalness: 0.0 })),
    plasterWarm: mark(new THREE.MeshStandardMaterial({ color: 0xddd3c3, roughness: 0.86, metalness: 0.0 })),
    ceiling: mark(new THREE.MeshStandardMaterial({ map: ceilingTex, roughness: 0.92, metalness: 0.0 })),
    walnut: mark(new THREE.MeshStandardMaterial({ map: walnutTex, roughness: 0.56, metalness: 0.06 })),
    walnutSlats: mark(new THREE.MeshStandardMaterial({ map: slatTex, bumpMap: slatBump, bumpScale: 0.04, roughness: 0.62, metalness: 0.05 })),
    doorFrame: mark(new THREE.MeshStandardMaterial({ color: THEME.doorFrame, roughness: 0.48, metalness: 0.1 })),
    doorLeaf: mark(new THREE.MeshStandardMaterial({ map: doorTex, roughness: 0.5, metalness: 0.08 })),
    brass: mark(new THREE.MeshStandardMaterial({ color: THEME.brassHandle, roughness: 0.28, metalness: 0.82 })),
    brassDark: mark(new THREE.MeshStandardMaterial({ color: 0x7d6c52, roughness: 0.36, metalness: 0.72 })),
    bezel: mark(new THREE.MeshStandardMaterial({ color: THEME.bezel, roughness: 0.32, metalness: 0.55 })),
    steel: mark(new THREE.MeshStandardMaterial({ color: 0x74777c, roughness: 0.38, metalness: 0.72 })),
    steelDark: mark(new THREE.MeshStandardMaterial({ color: 0x26282b, roughness: 0.42, metalness: 0.68 })),
    desk: mark(new THREE.MeshStandardMaterial({ color: THEME.desk, roughness: 0.55, metalness: 0.12 })),
    leather: mark(new THREE.MeshStandardMaterial({ color: 0x5c3e2c, roughness: 0.62, metalness: 0.05 })),
    fabricDark: mark(new THREE.MeshStandardMaterial({ color: 0x2c2a26, roughness: 0.92, metalness: 0.0 })),
    concreteLight: mark(new THREE.MeshStandardMaterial({ color: 0x9c9589, roughness: 0.88, metalness: 0.04 })),
    concreteDark: mark(new THREE.MeshStandardMaterial({ color: 0x35332e, roughness: 0.78, metalness: 0.08 })),
    glass: mark(new THREE.MeshPhysicalMaterial({
      color: 0xdbe6ec, roughness: 0.08, metalness: 0.05,
      transparent: true, opacity: 0.22, depthWrite: false,
    })),
    glassDark: mark(new THREE.MeshStandardMaterial({
      color: 0x101418, roughness: 0.12, metalness: 0.4,
      transparent: true, opacity: 0.55,
    })),
    tungsten: mark(new THREE.MeshStandardMaterial({
      color: THEME.tungstenBright, emissive: THEME.tungsten,
      emissiveIntensity: 0.82, roughness: 0.9, metalness: 0.0,
    })),
    tungstenSoft: mark(new THREE.MeshStandardMaterial({
      color: 0xfff0d4, emissive: 0xffd9a0,
      emissiveIntensity: 0.62, roughness: 0.85, metalness: 0.0,
    })),
    foliage: mark(new THREE.MeshStandardMaterial({ color: 0x436642, roughness: 0.82, metalness: 0.0 })),
    foliageDark: mark(new THREE.MeshStandardMaterial({ color: 0x314d31, roughness: 0.85, metalness: 0.0 })),
    terracotta: mark(new THREE.MeshStandardMaterial({ color: 0x6f5e4d, roughness: 0.76, metalness: 0.05 })),
    redAccent: mark(new THREE.MeshStandardMaterial({ color: 0x9b3630, roughness: 0.36, metalness: 0.35 })),
    sageCore: mark(new THREE.MeshStandardMaterial({
      color: 0xf4e8d2, emissive: 0xd4c5a9, emissiveIntensity: 0.75,
      roughness: 0.2, metalness: 0.1,
    })),
  };
}

// ── Per-cell specialty surface textures ────────────────────────────────────

export function makeAtriumCompassTexture(aniso = 4) {
  return makeTexture(1024, 1024, (ctx, w, h) => {
    const rnd = _seededRand(701);
    const cx = w / 2, cy = h / 2;
    ctx.fillStyle = '#36342e';
    ctx.fillRect(0, 0, w, h);
    // Terrazzo grid & chips
    ctx.strokeStyle = 'rgba(90,84,74,0.34)';
    ctx.lineWidth = 2;
    for (let i = 0; i <= w; i += 128) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke();
    }
    const chips = ['#4a463d', '#5c564a', '#292722', '#70685a', '#8c806c'];
    for (let i = 0; i < 6500; i++) {
      ctx.fillStyle = chips[Math.floor(rnd() * chips.length)];
      ctx.globalAlpha = 0.22 + rnd() * 0.24;
      ctx.fillRect(rnd() * w, rnd() * h, 1.5 + rnd() * 2.5, 1.5 + rnd() * 2.5);
    }
    ctx.globalAlpha = 1;

    // Subtle inlaid dark border runner
    ctx.strokeStyle = 'rgba(212,197,169,0.22)';
    ctx.lineWidth = 4;
    ctx.strokeRect(48, 48, w - 96, h - 96);

    // Recessed brass compass rose
    const drawRing = (r, lw, alpha) => {
      ctx.strokeStyle = `rgba(212,197,169,${alpha})`;
      ctx.lineWidth = lw;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    };
    drawRing(320, 4, 0.36);
    drawRing(306, 1.5, 0.22);
    drawRing(210, 3, 0.28);
    drawRing(115, 2, 0.22);

    // Cardinal lines & degree ticks
    for (let i = 0; i < 36; i++) {
      const a = (i / 36) * Math.PI * 2;
      const inner = i % 3 === 0 ? 292 : 302;
      ctx.strokeStyle = `rgba(212,197,169,${i % 9 === 0 ? 0.45 : 0.18})`;
      ctx.lineWidth = i % 3 === 0 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * inner, cy + Math.sin(a) * inner);
      ctx.lineTo(cx + Math.cos(a) * 320, cy + Math.sin(a) * 320);
      ctx.stroke();
    }
    // 4-point subtle star
    ctx.fillStyle = 'rgba(212,197,169,0.14)';
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * 208, cy + Math.sin(a) * 208);
      ctx.lineTo(cx + Math.cos(a + 0.3) * 44, cy + Math.sin(a + 0.3) * 44);
      ctx.lineTo(cx, cy);
      ctx.closePath();
      ctx.fill();
    }

    // Center mark
    ctx.font = '300 44px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(212,197,169,0.34)';
    ctx.fillText('A R T E M I S', cx, cy);

    // Note: floor PlaneGeometry rotated -PI/2 around X maps canvas top (y=0) to -Z (South)
    // and canvas bottom (y=h) to +Z (North), canvas right (x=w) to +X (East).
    ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = 'rgba(212,197,169,0.32)';
    ctx.fillText('SANCTUARY · BRIEFING', cx, 148);
    ctx.save(); ctx.translate(cx, h - 148); ctx.rotate(Math.PI); ctx.fillText('NEURAL LAB · ELEVATOR', 0, 0); ctx.restore();
    ctx.save(); ctx.translate(w - 148, cy); ctx.rotate(Math.PI / 2); ctx.fillText('SAGE · COMMON GROUND', 0, 0); ctx.restore();
    ctx.save(); ctx.translate(148, cy); ctx.rotate(-Math.PI / 2); ctx.fillText('OPS · GARAGE', 0, 0); ctx.restore();
  }, { anisotropy: aniso });
}

export function makeTiledFloorTexture(baseHex = '#383630', tilePx = 64, repeat = [6, 6], aniso = 4) {
  return makeTexture(512, 512, (ctx, w, h) => {
    const rnd = _seededRand(702);
    ctx.fillStyle = baseHex;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(20,18,15,0.42)';
    ctx.lineWidth = 2;
    for (let i = 0; i <= w; i += tilePx) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke();
    }
    for (let i = 0; i < 3200; i++) {
      const v = 42 + Math.floor(rnd() * 34);
      ctx.fillStyle = `rgba(${v},${v - 2},${v - 5},0.3)`;
      ctx.fillRect(rnd() * w, rnd() * h, 2, 2);
    }
  }, { repeat, anisotropy: aniso });
}

export function makeGarageFloorTexture(aniso = 4) {
  return makeTexture(1024, 1024, (ctx, w, h) => {
    const rnd = _seededRand(801);
    ctx.fillStyle = '#3b3a36';
    ctx.fillRect(0, 0, w, h);
    // Concrete mottling
    for (let i = 0; i < 9000; i++) {
      const v = 44 + Math.floor(rnd() * 34);
      ctx.fillStyle = `rgba(${v},${v - 1},${v - 3},0.28)`;
      ctx.fillRect(rnd() * w, rnd() * h, 2 + rnd() * 5, 2 + rnd() * 5);
    }
    // Expansion joints
    ctx.strokeStyle = 'rgba(20,19,17,0.55)';
    ctx.lineWidth = 3;
    for (let x = 256; x < w; x += 256) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 256; y < h; y += 256) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    // Subtle muted brass/ochre bay outline stripes (matches ARTEMIS palette)
    ctx.strokeStyle = 'rgba(196,160,112,0.34)';
    ctx.lineWidth = 6;
    ctx.setLineDash([28, 16]);
    ctx.strokeRect(110, 620, 360, 310); // Bay A (NW)
    ctx.strokeRect(520, 620, 360, 310); // Bay B (NE)
    ctx.strokeRect(90, 210, 220, 360);  // Bay C (W)
    ctx.setLineDash([]);
    ctx.font = 'bold 20px "Cascadia Code", monospace';
    ctx.fillStyle = 'rgba(196,160,112,0.32)';
    ctx.textAlign = 'center';
    ctx.save(); ctx.translate(290, 665); ctx.rotate(Math.PI); ctx.fillText('BAY A · FABRICATION', 0, 0); ctx.restore();
    ctx.save(); ctx.translate(700, 665); ctx.rotate(Math.PI); ctx.fillText('BAY B · TEARDOWN / RE', 0, 0); ctx.restore();
    ctx.save(); ctx.translate(260, 390); ctx.rotate(-Math.PI / 2); ctx.fillText('BAY C · WIRING', 0, 0); ctx.restore();
  }, { anisotropy: aniso });
}

export function makeBrickTexture(repeat = [6, 2], aniso = 4) {
  return makeTexture(512, 256, (ctx, w, h) => {
    const rnd = _seededRand(802);
    ctx.fillStyle = '#4c463e'; // mortar
    ctx.fillRect(0, 0, w, h);
    const rows = 8, cols = 8;
    const bh = h / rows, bw = w / cols;
    for (let r = 0; r < rows; r++) {
      const off = (r % 2) * (bw * 0.5);
      for (let c = -1; c <= cols; c++) {
        const d = Math.floor((rnd() - 0.5) * 26);
        // Warm muted architectural taupe-brick
        ctx.fillStyle = `rgb(${128 + d},${96 + Math.floor(d * 0.8)},${80 + Math.floor(d * 0.6)})`;
        ctx.fillRect(c * bw + off + 3, r * bh + 3, bw - 6, bh - 6);
      }
    }
  }, { repeat, anisotropy: aniso });
}

export function makePegboardTexture() {
  return makeTexture(512, 256, (ctx, w, h) => {
    ctx.fillStyle = '#2a2824';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#6f6556';
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, w - 6, h - 6);
    ctx.fillStyle = '#141311';
    for (let y = 16; y < h - 10; y += 16) {
      for (let x = 16; x < w - 10; x += 16) {
        ctx.beginPath(); ctx.arc(x, y, 2.2, 0, Math.PI * 2); ctx.fill();
      }
    }
    // Stylized hanging tools
    ctx.fillStyle = '#9e9688';
    for (let i = 0; i < 6; i++) {
      const x = 44 + i * 26;
      const len = 56 + i * 14;
      ctx.fillRect(x, 42, 7, len);
      ctx.beginPath(); ctx.arc(x + 3.5, 42, 9, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#2a2824'; ctx.beginPath(); ctx.arc(x + 3.5, 40, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#9e9688';
    }
    // Screwdrivers
    for (let i = 0; i < 5; i++) {
      const x = 250 + i * 28;
      ctx.fillStyle = i % 2 === 0 ? '#9b3d34' : '#c4a070';
      ctx.fillRect(x - 4, 48, 12, 34);
      ctx.fillStyle = '#b4b8be';
      ctx.fillRect(x, 82, 4, 62);
    }
    // T-square / calipers
    ctx.fillStyle = '#8b959e';
    ctx.fillRect(420, 48, 48, 8);
    ctx.fillRect(440, 56, 8, 120);
  });
}

export function makeButcherBlockTexture(repeat = [2, 1]) {
  return makeTexture(512, 256, (ctx, w, h) => {
    const rnd = _seededRand(803);
    const strips = 10;
    const sh = h / strips;
    for (let i = 0; i < strips; i++) {
      let x = 0;
      while (x < w) {
        const seg = 64 + rnd() * 140;
        const d = Math.floor((rnd() - 0.5) * 28);
        ctx.fillStyle = `rgb(${152 + d},${114 + Math.floor(d * 0.8)},${76 + Math.floor(d * 0.6)})`;
        ctx.fillRect(x, i * sh, seg, sh - 1);
        x += seg;
      }
      ctx.fillStyle = 'rgba(40,26,14,0.28)';
      ctx.fillRect(0, (i + 1) * sh - 1, w, 1);
    }
  }, { repeat });
}

export function makeGarageDoorTexture() {
  return makeTexture(512, 512, (ctx, w, h) => {
    ctx.fillStyle = '#4e4b45';
    ctx.fillRect(0, 0, w, h);
    const panels = 5;
    const ph = h / panels;
    for (let i = 0; i < panels; i++) {
      const y = i * ph;
      ctx.fillStyle = i % 2 === 0 ? '#55524b' : '#504d47';
      ctx.fillRect(0, y + 3, w, ph - 6);
      ctx.strokeStyle = 'rgba(20,19,17,0.7)';
      ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      // Subtle horizontal ribs
      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.lineWidth = 1;
      for (let ry = y + 18; ry < y + ph - 10; ry += 18) {
        ctx.beginPath(); ctx.moveTo(12, ry); ctx.lineTo(w - 12, ry); ctx.stroke();
      }
    }
    // Frosted upper panes glowing softly with warm dusk light
    for (let c = 0; c < 4; c++) {
      const wx = 26 + c * 118;
      const g = ctx.createLinearGradient(wx, 22, wx, ph - 22);
      g.addColorStop(0, '#c8a982');
      g.addColorStop(1, '#7b6858');
      ctx.fillStyle = g;
      ctx.fillRect(wx, 22, 100, ph - 44);
      ctx.strokeStyle = '#2d2b27';
      ctx.lineWidth = 4;
      ctx.strokeRect(wx, 22, 100, ph - 44);
    }
  });
}

export function makeSkyscraperTexture(seed = 901) {
  return makeTexture(256, 512, (ctx, w, h) => {
    const rnd = _seededRand(seed);
    ctx.fillStyle = '#181a20';
    ctx.fillRect(0, 0, w, h);
    const cols = 10, rows = 28;
    const cw = w / cols, rh = h / rows;
    const palettes = ['#ffe1b0', '#f6c989', '#d9e6f2', '#c8b89a', '#8aaab8'];
    for (let r = 1; r < rows - 1; r++) {
      const floorLit = rnd() < 0.58;
      for (let c = 1; c < cols - 1; c++) {
        if (floorLit && rnd() < 0.62) {
          ctx.fillStyle = palettes[Math.floor(rnd() * palettes.length)];
          ctx.globalAlpha = 0.25 + rnd() * 0.6;
        } else {
          ctx.fillStyle = '#222630';
          ctx.globalAlpha = 0.55;
        }
        ctx.fillRect(c * cw + 3, r * rh + 3, cw - 6, rh - 6);
      }
    }
    ctx.globalAlpha = 1;
  }, { repeat: [1, 2] });
}

export function makeServerRackTexture() {
  return makeTexture(256, 512, (ctx, w, h) => {
    const rnd = _seededRand(950);
    ctx.fillStyle = '#111214';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#2c2a26';
    ctx.lineWidth = 4;
    ctx.strokeRect(4, 4, w - 8, h - 8);
    const units = 22;
    const uh = (h - 24) / units;
    for (let u = 0; u < units; u++) {
      const y = 12 + u * uh;
      ctx.fillStyle = u % 3 === 0 ? '#1b1c1f' : '#16171a';
      ctx.fillRect(14, y + 2, w - 28, uh - 4);
      // Vent perforations
      ctx.fillStyle = '#0c0d0f';
      for (let x = 22; x < w - 68; x += 6) {
        ctx.fillRect(x, y + 6, 3, uh - 12);
      }
      // Subtle restrained LEDs
      if (rnd() > 0.18) {
        ctx.fillStyle = rnd() > 0.22 ? '#6a9a6a' : '#c4a070';
        ctx.fillRect(w - 50, y + uh * 0.4, 8, 4);
        if (rnd() > 0.5) {
          ctx.fillStyle = '#8aaab8';
          ctx.fillRect(w - 36, y + uh * 0.4, 5, 4);
        }
      }
    }
  });
}

export function makeSkyDomeTexture(preset = 'warm-dusk') {
  return makeTexture(1024, 512, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    if (preset === 'morning') {
      g.addColorStop(0.0, '#4f6d8a');
      g.addColorStop(0.38, '#8faac2');
      g.addColorStop(0.50, '#e8d8c2');
      g.addColorStop(0.56, '#c7b8a3');
      g.addColorStop(1.0, '#4a453e');
    } else if (preset === 'golden-hour') {
      g.addColorStop(0.0, '#2a3346');
      g.addColorStop(0.30, '#6a5b63');
      g.addColorStop(0.47, '#d89b6a');
      g.addColorStop(0.52, '#f0c690');
      g.addColorStop(0.58, '#4a3a30');
      g.addColorStop(1.0, '#1e1a16');
    } else if (preset === 'rainy-night') {
      g.addColorStop(0.0, '#0a0d14');
      g.addColorStop(0.38, '#161d2b');
      g.addColorStop(0.50, '#2d2b30');
      g.addColorStop(0.58, '#1b1a1c');
      g.addColorStop(1.0, '#0d0d0f');
    } else if (preset === 'orbital') {
      g.addColorStop(0.0, '#03050a');
      g.addColorStop(0.45, '#050811');
      g.addColorStop(0.58, '#0c1b30');
      g.addColorStop(0.68, '#285680');
      g.addColorStop(0.75, '#7cb0d8');
      g.addColorStop(0.84, '#1d3652');
      g.addColorStop(1.0, '#0a1420');
    } else {
      // warm-dusk / rooftop default
      g.addColorStop(0.0, '#121824');
      g.addColorStop(0.32, '#2a2e3e');
      g.addColorStop(0.46, '#7a5c54');
      g.addColorStop(0.52, '#c8966b');
      g.addColorStop(0.58, '#2b2622');
      g.addColorStop(1.0, '#141210');
    }
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    // Stars for dusk / rainy-night / orbital
    if (preset === 'orbital' || preset === 'warm-dusk' || preset === 'rainy-night') {
      const rnd = _seededRand(preset === 'orbital' ? 4242 : 4243);
      const count = preset === 'orbital' ? 2400 : 280;
      const maxY = preset === 'orbital' ? h * 0.62 : h * 0.36;
      for (let i = 0; i < count; i++) {
        const a = 0.25 + rnd() * 0.75;
        ctx.fillStyle = rnd() < 0.2 ? `rgba(212,197,169,${a})` : `rgba(235,242,255,${a})`;
        const sz = rnd() < 0.08 ? 2.2 : 1.1;
        ctx.fillRect(rnd() * w, rnd() * maxY, sz, sz);
      }
    }
    // Soft horizon glow / cloud bands
    if (preset !== 'orbital') {
      const rnd = _seededRand(4244);
      ctx.fillStyle = preset === 'rainy-night' ? 'rgba(90,100,118,0.12)' : 'rgba(246,220,185,0.14)';
      for (let i = 0; i < 28; i++) {
        const cx = rnd() * w, cy = h * (0.28 + rnd() * 0.2);
        ctx.beginPath();
        ctx.ellipse(cx, cy, 50 + rnd() * 140, 6 + rnd() * 14, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      // Subtle swirling cloud arcs on the Earth limb
      const rnd = _seededRand(4245);
      ctx.fillStyle = 'rgba(230,242,255,0.18)';
      for (let i = 0; i < 40; i++) {
        ctx.beginPath();
        ctx.ellipse(rnd() * w, h * (0.72 + rnd() * 0.22), 60 + rnd() * 180, 5 + rnd() * 16, (rnd() - 0.5) * 0.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  });
}

// ── Signage & Diegetic Display Painters ────────────────────────────────────

export function makeTransomSignTexture(title, subtitle = '', accent = '#d4c5a9') {
  return makeTexture(640, 144, (ctx, w, h) => {
    ctx.fillStyle = '#1b1916';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 3;
    ctx.strokeRect(6, 6, w - 12, h - 12);
    // Accent pip bar
    ctx.fillStyle = accent;
    ctx.fillRect(20, 28, 6, h - 56);
    ctx.fillRect(w - 26, 28, 6, h - 56);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '600 34px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = '#efe6d4';
    ctx.fillText(title.toUpperCase(), w / 2, subtitle ? h * 0.41 : h * 0.52);

    if (subtitle) {
      ctx.font = '500 18px "Cascadia Code", monospace';
      ctx.fillStyle = accent;
      ctx.fillText(subtitle.toUpperCase(), w / 2, h * 0.72);
    }
  }, { noMipmap: true });
}

export function makePlaqueTexture(title, line1 = '', accent = '#d4c5a9') {
  return makeTexture(512, 128, (ctx, w, h) => {
    ctx.fillStyle = '#1f1c18';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(212,197,169,0.5)';
    ctx.lineWidth = 2;
    ctx.strokeRect(4, 4, w - 8, h - 8);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '600 28px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = accent;
    ctx.fillText(title.toUpperCase(), w / 2, line1 ? 46 : 64);
    if (line1) {
      ctx.font = '400 16px "Cascadia Code", monospace';
      ctx.fillStyle = '#c6baa4';
      ctx.fillText(line1, w / 2, 86);
    }
  }, { noMipmap: true });
}

export function paintToolScreen(ctx, w, h, tool, running = false, accent = '#a0c0d0') {
  ctx.fillStyle = '#0b0d10';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(160,192,208,0.06)';
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // Header
  ctx.fillStyle = 'rgba(212,197,169,0.07)';
  ctx.fillRect(0, 0, w, 58);
  ctx.fillStyle = accent;
  ctx.fillRect(0, 56, w, 2);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = '600 24px "Segoe UI", system-ui, sans-serif';
  ctx.fillStyle = '#e8dfd0';
  ctx.fillText(tool?.name || 'Terminal', 22, 29);

  // Status dot
  ctx.beginPath();
  ctx.arc(w - 28, 29, 8, 0, Math.PI * 2);
  ctx.fillStyle = running ? THEME.statusOk : '#5c5a55';
  ctx.fill();

  // Body description
  ctx.font = '16px "Segoe UI", system-ui, sans-serif';
  ctx.fillStyle = '#9eaab0';
  const words = String(tool?.desc || '').split(/\s+/);
  let line = '', ly = 96;
  for (const word of words) {
    const test = line ? `${line} ${word}` : word;
    if (ctx.measureText(test).width > w - 44) {
      ctx.fillText(line, 22, ly);
      line = word;
      ly += 24;
      if (ly > h - 118) break;
    } else {
      line = test;
    }
  }
  if (line && ly <= h - 110) ctx.fillText(line, 22, ly);

  // Tags
  let tx = 22;
  const ty = h - 88;
  ctx.font = '13px "Cascadia Code", monospace';
  for (const tag of (tool?.tags || []).slice(0, 5)) {
    const tw = ctx.measureText(tag).width + 18;
    if (tx + tw > w - 22) break;
    ctx.strokeStyle = 'rgba(212,197,169,0.28)';
    ctx.strokeRect(tx, ty, tw, 26);
    ctx.fillStyle = '#c8bca6';
    ctx.fillText(tag, tx + 9, ty + 13);
    tx += tw + 8;
  }

  // Footer
  ctx.fillStyle = 'rgba(20,22,26,0.9)';
  ctx.fillRect(0, h - 42, w, 42);
  ctx.font = '13px "Cascadia Code", monospace';
  ctx.fillStyle = running ? THEME.statusOk : '#7a756b';
  ctx.fillText(running ? '● ACTIVE' : '○ STANDBY', 22, h - 21);
  ctx.textAlign = 'right';
  ctx.fillStyle = accent;
  ctx.fillText('PRESS E TO INSPECT', w - 22, h - 21);
}

/**
 * Shared dynamic panel painters invoked by the WorldManager on a throttled
 * cadence (2 Hz unfocused, 15–30 Hz when aimed/active).
 */
export function paintDynamicScreen(entry, t, state) {
  const { ctx, canvas, kind } = entry;
  const w = canvas.width, h = canvas.height;
  const ai = state.ai || {};
  const bio = state.bio || {};

  if (kind === 'clock') {
    const now = new Date();
    const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.46;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#f2ede3';
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#4a3a2a';
    ctx.lineWidth = 8;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = '#b8a888';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, r - 8, 0, Math.PI * 2); ctx.stroke();
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * Math.PI * 2 - Math.PI / 2;
      const major = i % 5 === 0;
      ctx.strokeStyle = major ? '#362a1e' : 'rgba(74,58,42,0.4)';
      ctx.lineWidth = major ? 4 : 1.5;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * (r - (major ? 22 : 13)), cy + Math.sin(a) * (r - (major ? 22 : 13)));
      ctx.lineTo(cx + Math.cos(a) * (r - 9), cy + Math.sin(a) * (r - 9));
      ctx.stroke();
    }
    const sec = now.getSeconds() + now.getMilliseconds() / 1000;
    const min = now.getMinutes() + sec / 60;
    const hr = (now.getHours() % 12) + min / 60;
    const hand = (frac, len, lw, color) => {
      const a = frac * Math.PI * 2 - Math.PI / 2;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * len, cy + Math.sin(a) * len); ctx.stroke();
    };
    hand(hr / 12, r * 0.52, 7, '#2d241b');
    hand(min / 60, r * 0.74, 5, '#2d241b');
    hand(sec / 60, r * 0.80, 2, '#9b3d34');
    ctx.fillStyle = '#b8a888';
    ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
    entry.texture.needsUpdate = true;
    return;
  }

  // Common dark glass frame
  const drawFrame = (title, subtitle, accent = '#d4c5a9', badge = '') => {
    ctx.fillStyle = '#0b0d10';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(212,197,169,0.06)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 48) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 0; y < h; y += 48) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    ctx.fillStyle = 'rgba(212,197,169,0.07)';
    ctx.fillRect(0, 0, w, 64);
    ctx.fillStyle = accent;
    ctx.fillRect(0, 62, w, 2);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = '600 24px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = '#efe6d4';
    ctx.fillText(title, 26, 26);
    ctx.font = '13px "Cascadia Code", monospace';
    ctx.fillStyle = accent;
    ctx.fillText(subtitle, 26, 48);
    if (badge) {
      ctx.textAlign = 'right';
      ctx.font = '13px "Cascadia Code", monospace';
      ctx.fillStyle = '#c8bca6';
      ctx.fillText(badge, w - 26, 34);
      ctx.textAlign = 'left';
    }
  };

  if (kind === 'atrium-pulse') {
    const ok = Boolean(state.backendOk);
    drawFrame('SYSTEM PULSE', 'ARTEMIS ECOSYSTEM · LIVE TELEMETRY', '#8aaab8', ok ? '● BACKEND ONLINE' : '○ OFFLINE STANDBY');
    const rows = [
      ['Neural-Sim Core', ok ? `Step ${ai.step ?? 0} · Loss ${Number.isFinite(ai.loss) ? ai.loss.toFixed(3) : '—'}` : 'Standby', ok ? THEME.statusOk : THEME.statusWarn],
      ['Bio Cortex', `${bio.n_neurons || 1090} neurons · ${Number.isFinite(bio.mean_firing_rate) ? bio.mean_firing_rate.toFixed(1) : '—'} Hz`, ok ? '#8aaab8' : '#6c6860'],
      ['Active Cell', `${state.cell?.name || 'Central Atrium'} (${state.stats?.source || 'procedural'})`, '#d4c5a9'],
      ['Worlds Installed', `${state.worldsInstalled || 0} / 7 custom GLB packs`, state.worldsInstalled > 0 ? THEME.statusOk : '#9a9080'],
      ['Streaming VRAM', `1 active cell · ${state.stats?.tris ? Math.round(state.stats.tris / 1000) + 'k' : '—'} tris`, '#a0c0d0'],
      ['Port 8000 Guard', 'ENFORCED (PdaNet reserved)', THEME.statusOk],
      ['ARTEMIS MCP', 'External stdio / :9090 SSE', '#9a88b8'],
      ['Ollama WSL2/CUDA', 'Dynamic discovery (:11434)', '#c4a070'],
    ];
    let y = 96;
    for (const [k, v, col] of rows) {
      ctx.fillStyle = 'rgba(255,255,255,0.025)';
      ctx.fillRect(26, y - 14, w - 52, 34);
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(42, y + 3, 5, 0, Math.PI * 2); ctx.fill();
      ctx.font = '500 16px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = '#d4c5a9';
      ctx.fillText(k, 60, y + 4);
      ctx.textAlign = 'right';
      ctx.font = '14px "Cascadia Code", monospace';
      ctx.fillStyle = col;
      ctx.fillText(v, w - 38, y + 4);
      ctx.textAlign = 'left';
      y += 40;
    }
    // Mini loss history sparkline
    const hist = state.lossHistory || [];
    ctx.strokeStyle = 'rgba(138,170,184,0.3)';
    ctx.strokeRect(26, h - 102, w - 52, 68);
    if (hist.length > 1) {
      const mn = Math.min(...hist), mx = Math.max(...hist) + 1e-4;
      ctx.strokeStyle = '#8aaab8';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      hist.forEach((val, i) => {
        const px = 30 + (i / (hist.length - 1)) * (w - 60);
        const py = h - 38 - ((val - mn) / (mx - mn)) * 58;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    } else {
      ctx.font = '13px "Cascadia Code", monospace';
      ctx.fillStyle = '#6e6a62';
      ctx.fillText('Awaiting live training steps — press E for Ops & Observatory', 40, h - 66);
    }
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'atrium-directory') {
    drawFrame('FACILITY DIRECTORY', 'ARTEMIS TOWER v3 · 7 STREAMED REALMS', '#d4c5a9', 'PRESS E OR G');
    let y = 94;
    for (const cid of CELL_ORDER) {
      const c = CELL_CATALOG[cid];
      const active = state.cell?.id === cid;
      ctx.fillStyle = active ? 'rgba(212,197,169,0.16)' : 'rgba(255,255,255,0.025)';
      ctx.fillRect(26, y - 16, w - 52, 48);
      ctx.fillStyle = c.accent;
      ctx.fillRect(26, y - 16, 5, 48);
      ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = active ? '#fff4e0' : '#dfd4c0';
      ctx.fillText(`[${c.hotkey}]  ${c.name}`, 44, y + 2);
      ctx.font = '13px "Cascadia Code", monospace';
      ctx.fillStyle = '#9a9080';
      ctx.fillText(c.tagline, 44, y + 22);
      ctx.textAlign = 'right';
      ctx.fillStyle = c.accent;
      ctx.fillText(`${c.floor} · ${c.areaM2}m²`, w - 38, y + 10);
      ctx.textAlign = 'left';
      y += 58;
    }
    ctx.font = '13px "Cascadia Code", monospace';
    ctx.fillStyle = '#8a7e6a';
    ctx.fillText('Keys 1–7 fast-travel · Walk any door or ride the North elevator', 26, h - 28);
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'atrium-sage') {
    const sb = state.sageStatus || {};
    drawFrame('ARTEMIS · SAGE CORE', 'EMBODIED COMPANION & STANDALONE MONITOR', '#c4a070', `CH: ${String(sb.channel || 'media').toUpperCase()}`);
    // Calm animated breathing ring
    const cx = 148, cy = 224;
    const pulse = 0.5 + 0.5 * Math.sin(t * 1.4);
    for (let i = 0; i < 3; i++) {
      ctx.strokeStyle = `rgba(212,197,169,${0.18 + (2 - i) * 0.12 + pulse * 0.1})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 44 + i * 24 + pulse * 6, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = '#efe2c8';
    ctx.beginPath(); ctx.arc(cx, cy, 18 + pulse * 3, 0, Math.PI * 2); ctx.fill();
    ctx.textAlign = 'center';
    ctx.font = '600 14px "Cascadia Code", monospace';
    ctx.fillStyle = '#d4c5a9';
    ctx.fillText('SAGE · PRESENT', cx, cy + 120);
    ctx.textAlign = 'left';

    const items = [
      ['Monitor Mode', `${String(sb.channel || 'media').toUpperCase()} · ${sb.mediaPlaying ? 'Playing' : sb.running ? 'Web Live' : '0 Idle RAM'}`],
      ['Avatar Anchor', 'Mounted in all 7 cells (ready for GLB/VRM)'],
      ['Voice & Hearing', 'Ears (faster-whisper) · CSM-1B · Studio SW'],
      ['Your Browser', 'Lumen.exe stays yours (no casting/mirroring)'],
      ['Persistence', 'CoreShell stays alive across cell swaps'],
      ['Quick Open', 'Press B anywhere to focus Sage’s monitor'],
    ];
    let y = 114;
    for (const [k, v] of items) {
      ctx.font = '600 14px "Cascadia Code", monospace';
      ctx.fillStyle = '#c4a070';
      ctx.fillText(k.toUpperCase(), 290, y);
      ctx.font = '15px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = '#d8d0c2';
      ctx.fillText(v, 290, y + 20);
      y += 52;
    }
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'neural-obs') {
    drawFrame('OBSERVATORY & DIAGNOSTICS', 'LIVE TRAJECTORY · SPIKE RASTER · 48 METRICS', '#8aaab8', 'PRESS E FOR FULL TAB');
    // Loss curve
    const hist = state.lossHistory || [];
    ctx.strokeStyle = 'rgba(138,170,184,0.28)';
    ctx.strokeRect(28, 86, w * 0.56, 200);
    ctx.font = '12px "Cascadia Code", monospace';
    ctx.fillStyle = '#8aaab8';
    ctx.fillText(`LEARNING LOSS  ${Number.isFinite(ai.loss) ? ai.loss.toFixed(4) : '—'}   STEP ${ai.step ?? 0}`, 38, 106);
    ctx.strokeStyle = '#8aaab8';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    if (hist.length > 1) {
      const mn = Math.min(...hist), mx = Math.max(...hist) + 1e-4;
      hist.forEach((v, i) => {
        const px = 36 + (i / (hist.length - 1)) * (w * 0.56 - 16);
        const py = 276 - ((v - mn) / (mx - mn)) * 150;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
    } else {
      for (let i = 0; i <= 48; i++) {
        const f = i / 48;
        const px = 36 + f * (w * 0.56 - 16);
        const py = 200 - Math.exp(-f * 2.5) * 60 + Math.sin(t * 1.5 + i * 0.35) * 6;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
    }
    ctx.stroke();

    // CKA mini matrix
    const mx0 = w * 0.56 + 52, my0 = 86, ms = 200;
    ctx.strokeStyle = 'rgba(212,197,169,0.24)';
    ctx.strokeRect(mx0, my0, ms, ms);
    const cka = Array.isArray(ai.cka_matrix) && ai.cka_matrix.length ? ai.cka_matrix : [[1, 0.62, 0.38], [0.62, 1, 0.71], [0.38, 0.71, 1]];
    const n = cka.length;
    const cs = (ms - 28) / Math.max(1, n);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = Math.max(0, Math.min(1, Number(cka[r]?.[c]) || 0));
        ctx.fillStyle = `rgba(138,170,184,${0.12 + v * 0.85})`;
        ctx.fillRect(mx0 + 14 + c * cs, my0 + 20 + r * cs, cs - 3, cs - 3);
      }
    }
    ctx.fillStyle = '#c8bca6';
    ctx.fillText('LINEAR CKA', mx0 + 14, my0 + 14);

    // Spike raster band
    ctx.strokeStyle = 'rgba(212,197,169,0.22)';
    ctx.strokeRect(28, 306, w - 56, h - 338);
    ctx.fillStyle = '#c4a070';
    ctx.fillText(`SPIKE RASTER (1,090 NEURONS) · RATE ${Number.isFinite(bio.mean_firing_rate) ? bio.mean_firing_rate.toFixed(1) : '12.4'} Hz`, 38, 326);
    const rate = Math.max(0.15, Math.min(1, (bio.mean_firing_rate || 14) / 60));
    for (let i = 0; i < 180; i++) {
      const rx = 36 + ((i * 53 + Math.floor(t * 28)) % (w - 76));
      const ry = 342 + ((i * 37) % Math.max(20, h - 384));
      if (((i * 19 + Math.floor(t * 8)) % 10) / 10 < rate) {
        ctx.fillStyle = i % 5 === 0 ? '#8aaab8' : '#e0b070';
        ctx.fillRect(rx, ry, 3, 5);
      }
    }
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'neural-transformer') {
    drawFrame('TRANSFORMER LAB', 'TRAINING STUDIO · ATTENTION · LOGIT LENS', '#a0c0d0', 'PRESS E TO OPEN');
    const kpis = [
      ['PRESET', String(ai.preset || 'nano').toUpperCase()],
      ['STEP', String(ai.step ?? 0)],
      ['LOSS', Number.isFinite(ai.loss) ? ai.loss.toFixed(4) : '—'],
      ['LR', Number.isFinite(ai.lr) ? ai.lr.toExponential(1) : '—'],
      ['LORA', ai.lora_only ? 'LORA-ONLY' : 'FULL'],
      ['STATE', state.trainingActive ? 'TRAINING' : 'IDLE'],
    ];
    kpis.forEach(([k, v], i) => {
      const x = 28 + (i % 3) * ((w - 80) / 3 + 12);
      const y = 88 + Math.floor(i / 3) * 86;
      const bw = (w - 80) / 3;
      ctx.fillStyle = 'rgba(255,255,255,0.03)';
      ctx.fillRect(x, y, bw, 72);
      ctx.strokeStyle = 'rgba(160,192,208,0.22)';
      ctx.strokeRect(x, y, bw, 72);
      ctx.font = '12px "Cascadia Code", monospace';
      ctx.fillStyle = '#8aaab8';
      ctx.fillText(k, x + 14, y + 22);
      ctx.font = '600 22px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = '#efe6d4';
      ctx.fillText(v, x + 14, y + 50);
    });
    // Attention pattern visualization
    ctx.strokeStyle = 'rgba(160,192,208,0.22)';
    ctx.strokeRect(28, 276, w - 56, h - 308);
    ctx.font = '12px "Cascadia Code", monospace';
    ctx.fillStyle = '#c8bca6';
    ctx.fillText('CAUSAL ATTENTION HEAD PROFILE (LOWER-TRIANGULAR)', 42, 298);
    const cols = 10, rows = 10;
    const cell = Math.min(20, (h - 350) / rows);
    for (let hIdx = 0; hIdx < 2; hIdx++) {
      const ox = 60 + hIdx * 280;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c <= r; c++) {
          const v = 0.2 + 0.8 * Math.pow(0.5 + 0.5 * Math.sin(t * 1.1 + r * 0.7 - c * 1.3 + hIdx * 2), 2);
          ctx.fillStyle = hIdx === 0 ? `rgba(138,170,184,${v})` : `rgba(196,160,112,${v})`;
          ctx.fillRect(ox + c * (cell + 2), 316 + r * (cell + 2), cell, cell);
        }
      }
    }
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'neural-bio') {
    const bands = bio.oscillation_bands || { delta: 0.22, theta: 0.26, alpha: 0.28, beta: 0.16, gamma: 0.08 };
    drawFrame('BIO CORTEX & PHARM', '10-CH EEG · PSD · NEUROMODULATORS · TMS', '#c4a070', String(bio.preset_name || 'AWAKE').toUpperCase());
    // EEG traces
    const chNames = ['F1', 'F2', 'C1', 'C2', 'P1', 'P2', 'O1', 'O2'];
    chNames.forEach((ch, idx) => {
      const cy = 104 + idx * 32;
      ctx.font = '12px "Cascadia Code", monospace';
      ctx.fillStyle = '#9a9080';
      ctx.fillText(ch, 28, cy);
      ctx.strokeStyle = idx % 2 === 0 ? '#c4a070' : '#8aaab8';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let x = 0; x < w - 100; x += 6) {
        const px = 62 + x;
        const py = cy + Math.sin(t * (3 + idx * 0.5) + x * 0.04 + idx) * 7 + Math.sin(t * 9 + x * 0.11) * 3;
        if (x === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    // Band bars
    const order = ['delta', 'theta', 'alpha', 'beta', 'gamma'];
    const cols = ['#8aaab8', '#9a88b8', '#6a9a6a', '#c4a070', '#c87860'];
    const bw = (w - 110) / 5;
    order.forEach((b, i) => {
      const val = Math.max(0.02, Math.min(1, Number(bands[b]) || 0.15));
      const x = 36 + i * (bw + 10);
      const bh = val * 140;
      ctx.fillStyle = cols[i];
      ctx.fillRect(x, h - 58 - bh, bw, bh);
      ctx.font = '12px "Cascadia Code", monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#d4c5a9';
      ctx.fillText(b.toUpperCase(), x + bw / 2, h - 36);
      ctx.fillStyle = '#9a9080';
      ctx.fillText(`${Math.round(val * 100)}%`, x + bw / 2, h - 68 - bh);
    });
    ctx.textAlign = 'left';
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'neural-selfmod') {
    drawFrame('SELF-MODIFY & EVOLUTION', 'PARETO FRONT · 8 GENOMES · BAYESOPT', '#9a88b8', 'PRESS E TO OPEN');
    ctx.strokeStyle = 'rgba(154,136,184,0.28)';
    ctx.strokeRect(28, 88, w - 56, 220);
    ctx.font = '12px "Cascadia Code", monospace';
    ctx.fillStyle = '#9a88b8';
    ctx.fillText('PARETO FRONTIER (LOSS ↓ vs FORGETTING ↓)', 40, 108);
    for (let i = 0; i < 8; i++) {
      const f = i / 7;
      const px = 64 + f * (w - 140);
      const py = 136 + Math.pow(1 - f, 1.5) * 140 + Math.sin(t + i) * 4;
      ctx.fillStyle = i < 4 ? '#6a9a6a' : '#9a88b8';
      ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2); ctx.fill();
    }
    const logs = state.selfModLines || ['Awaiting self-modification proposals…'];
    ctx.font = '13px "Cascadia Code", monospace';
    let y = 342;
    for (const line of logs.slice(-7)) {
      ctx.fillStyle = '#c8bca6';
      ctx.fillText(String(line).slice(0, 68), 32, y);
      y += 28;
    }
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'audio-wall') {
    drawFrame('AUDIO DREAM LAB', 'ACOUSTIC SANCTUARY · LIVE SPECTRUM & FELT-PEAKS', '#b89878', 'PRESS E TO OPEN STUDIO');
    const bars = 64;
    const bw = (w - 72) / bars;
    const midY = h * 0.56;
    for (let i = 0; i < bars; i++) {
      const f = i / bars;
      const amp = (0.18 + 0.65 * Math.sin(f * Math.PI)) * (
        0.55 + 0.28 * Math.sin(t * 2.4 + i * 0.28) + 0.17 * Math.cos(t * 5.1 - i * 0.43)
      );
      const bh = amp * (h * 0.56);
      const g = ctx.createLinearGradient(0, midY - bh / 2, 0, midY + bh / 2);
      g.addColorStop(0, '#d4c5a9');
      g.addColorStop(0.5, '#b88656');
      g.addColorStop(1, '#8aaab8');
      ctx.fillStyle = g;
      ctx.fillRect(36 + i * bw, midY - bh / 2, bw - 3, bh);
    }
    // Timeline hairline
    ctx.strokeStyle = 'rgba(212,197,169,0.28)';
    ctx.beginPath(); ctx.moveTo(36, h - 56); ctx.lineTo(w - 36, h - 56); ctx.stroke();
    const playX = 36 + ((t * 22) % (w - 72));
    ctx.fillStyle = '#efe6d4';
    ctx.beginPath(); ctx.arc(playX, h - 56, 5, 0, Math.PI * 2); ctx.fill();
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'common-ground-wall') {
    drawFrame('COMMON GROUND', `CITY OVERLOOK · ${String(state.mood || 'warm-dusk').replace('-', ' ').toUpperCase()}`, '#c4a070', 'SHARED WORLD');
    ctx.font = '300 42px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = '#efe6d4';
    ctx.textAlign = 'center';
    ctx.fillText('WHERE PEOPLE & AI MEET', w / 2, h * 0.36);
    ctx.font = '16px "Cascadia Code", monospace';
    ctx.fillStyle = '#c4a070';
    ctx.fillText('COMMON GROUND  ·  COMMS  ·  EDGECHATRELAY  ·  UNIVERSE', w / 2, h * 0.48);
    // Subtle minimalist skyline silhouette wave
    ctx.fillStyle = 'rgba(212,197,169,0.14)';
    const bld = [48, 92, 64, 138, 84, 118, 166, 98, 132, 74, 152, 110, 62, 124, 88, 52];
    const sw = (w - 120) / bld.length;
    bld.forEach((bh, i) => {
      const lift = bh + Math.sin(t * 0.8 + i) * 4;
      ctx.fillRect(60 + i * sw + 4, h - 60 - lift, sw - 8, lift);
    });
    ctx.font = '13px "Cascadia Code", monospace';
    ctx.fillStyle = '#9a9080';
    ctx.fillText('Press E on the Atmosphere Dial to shift skyline lighting (close-focus swap)', w / 2, h - 28);
    ctx.textAlign = 'left';
    entry.texture.needsUpdate = true;
    return;
  }

  if (kind === 'vault-logs') {
    drawFrame('OPS VAULT · LIVE LOG WALL', 'PLAYBOOKS · GUARDIAN · CELL STREAMER AUDIT', '#9a88b8', 'B1 SUB-LEVEL');
    const lines = (state.eventLog || []).slice(-12);
    ctx.font = '13px "Cascadia Code", monospace';
    let y = 96;
    if (!lines.length) {
      ctx.fillStyle = '#8a8296';
      ctx.fillText('[boot] ARTEMIS Tower v3 streaming engine initialized.', 28, y);
      ctx.fillText('[guard] Port 8000 reserved for PdaNet — blocked on all local servers.', 28, y + 26);
    } else {
      for (const ln of lines) {
        ctx.fillStyle = ln.includes('dispose') ? '#6a9a6a' : ln.includes('warn') ? '#c4a070' : '#c8c0d4';
        ctx.fillText(ln.slice(0, 74), 28, y);
        y += 30;
      }
    }
    entry.texture.needsUpdate = true;
    return;
  }
}

export function paintElevatorDial(ctx, w, h, currentAngle, label = 'L0', moving = false) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#191612';
  roundRectPath(ctx, 8, 8, w - 16, h - 16, 12);
  ctx.fill();
  ctx.strokeStyle = '#b8a888';
  ctx.lineWidth = 4;
  ctx.stroke();

  const cx = w / 2, cy = h * 0.82, r = h * 0.62;
  ctx.strokeStyle = 'rgba(212,197,169,0.35)';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI * 1.1, Math.PI * 1.9); ctx.stroke();

  const stops = [
    { l: 'L+3', a: -1.12 },
    { l: 'L+2', a: -0.38 },
    { l: 'L0',  a: 0.38 },
    { l: 'B1',  a: 1.12 },
  ];
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const s of stops) {
    const theta = -Math.PI / 2 + s.a;
    const active = s.l === label && !moving;
    ctx.font = active ? '700 26px "Segoe UI", sans-serif' : '500 20px "Segoe UI", sans-serif';
    ctx.fillStyle = active ? '#fff4e0' : '#8a7e6a';
    ctx.fillText(s.l, cx + Math.cos(theta) * (r * 0.78), cy + Math.sin(theta) * (r * 0.78));
  }
  // Brass needle
  const na = -Math.PI / 2 + currentAngle;
  ctx.strokeStyle = '#e8d5b0';
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(na) * (r * 0.62), cy + Math.sin(na) * (r * 0.62));
  ctx.stroke();
  ctx.fillStyle = '#b8a888';
  ctx.beginPath(); ctx.arc(cx, cy, 10, 0, Math.PI * 2); ctx.fill();

  ctx.font = '600 18px "Cascadia Code", monospace';
  ctx.fillStyle = moving ? '#c4a070' : '#6a9a6a';
  ctx.fillText(moving ? 'TRANSIT…' : label, cx, h - 18);
}

#!/usr/bin/env python3
"""
Generate a crisp multi-resolution Windows .ico (PNG-in-ICO, 16..256 px) for
Neural-Sim v2 using only the Python standard library (zero external deps).
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _encode_rgba_png(size: int, pixels: bytearray) -> bytes:
    stride = size * 4
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + _png_chunk(b"IEND", b"")
    )


def _render_icon(size: int) -> bytes:
    """Render a dual-hemisphere cyan/amber neural glyph inside a dark rounded badge."""
    px = bytearray(size * size * 4)
    nodes = [
        (-0.34, -0.22, (56, 217, 245)),
        (-0.42, 0.14, (56, 217, 245)),
        (-0.18, 0.36, (52, 211, 153)),
        (0.0, 0.0, (240, 232, 212)),
        (0.34, -0.22, (255, 139, 74)),
        (0.42, 0.14, (255, 139, 74)),
        (0.18, 0.36, (212, 197, 169)),
        (0.0, -0.40, (130, 224, 248)),
    ]
    edges = [(0, 1), (0, 3), (0, 7), (1, 2), (1, 3), (2, 3), (4, 5), (4, 3), (4, 7), (5, 6), (5, 3), (6, 3), (2, 6)]

    def _seg_dist(x: float, y: float, ax: float, ay: float, bx: float, by: float) -> float:
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-9:
            return math.hypot(x - ax, y - ay)
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        return math.hypot(x - (ax + t * dx), y - (ay + t * dy))

    aa = 2.0 / max(1, size)
    for py in range(size):
        ny = (py + 0.5) / size * 2.0 - 1.0
        for pxx in range(size):
            nx = (pxx + 0.5) / size * 2.0 - 1.0
            # Rounded square SDF (radius 0.42, half-extent 0.90)
            qx = abs(nx) - 0.52
            qy = abs(ny) - 0.52
            sdf = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - 0.38
            if sdf > aa:
                continue
            alpha = max(0.0, min(1.0, 0.5 - sdf / aa))

            # Subtle deep-space obsidian gradient with cyan/amber ambient glow
            r = 8.0 + 18.0 * math.exp(-((nx + 0.32) ** 2 + ny * ny) * 2.8) + 46.0 * math.exp(-((nx - 0.32) ** 2 + ny * ny) * 2.8)
            g = 11.0 + 48.0 * math.exp(-((nx + 0.32) ** 2 + ny * ny) * 2.8) + 26.0 * math.exp(-((nx - 0.32) ** 2 + ny * ny) * 2.8)
            b = 20.0 + 62.0 * math.exp(-((nx + 0.32) ** 2 + ny * ny) * 2.8) + 18.0 * math.exp(-((nx - 0.32) ** 2 + ny * ny) * 2.8)

            # Thin gold-tinted outer ring
            ring = math.exp(-((abs(sdf + 0.03)) / max(0.028, aa * 1.1)) ** 2) * 0.55
            r += ring * 180.0
            g += ring * 165.0
            b += ring * 130.0

            # Synaptic edges
            ew = max(0.022, aa * 0.9)
            for ia, ib in edges:
                ax, ay, ca = nodes[ia]
                bx, by, cb = nodes[ib]
                d = _seg_dist(nx, ny, ax, ay, bx, by)
                if d < ew * 3.0:
                    w = math.exp(-(d / ew) ** 2) * 0.52
                    r += w * (ca[0] + cb[0]) * 0.5
                    g += w * (ca[1] + cb[1]) * 0.5
                    b += w * (ca[2] + cb[2]) * 0.5

            # Glowing neural nodes
            for cx, cy, (cr, cg, cb) in nodes:
                d = math.hypot(nx - cx, ny - cy)
                rad = 0.095 if (cx == 0.0 and cy == 0.0) else 0.072
                if d < rad * 3.2:
                    halo = math.exp(-(d / (rad * 1.35)) ** 2) * 0.65
                    core = math.exp(-(d / (rad * 0.62)) ** 2) * 1.15
                    r += halo * cr + core * (cr * 0.4 + 155.0)
                    g += halo * cg + core * (cg * 0.4 + 155.0)
                    b += halo * cb + core * (cb * 0.4 + 155.0)

            idx = (py * size + pxx) * 4
            px[idx] = max(0, min(255, int(r)))
            px[idx + 1] = max(0, min(255, int(g)))
            px[idx + 2] = max(0, min(255, int(b)))
            px[idx + 3] = max(0, min(255, int(alpha * 255.0)))

    return _encode_rgba_png(size, px)


def build_ico(out_path: Path, sizes: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)) -> None:
    images = [(s, _render_icon(s)) for s in sizes]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = bytearray()
    blob = bytearray()
    for s, data in images:
        dim = 0 if s >= 256 else s
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        blob.extend(data)
        offset += len(data)
    out_path.write_bytes(header + bytes(entries) + bytes(blob))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    target = root / "static" / "icons" / "neuralsim.ico"
    build_ico(target)
    print(f"Wrote {target} ({target.stat().st_size:,} bytes)")

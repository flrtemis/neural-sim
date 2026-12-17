# ARTEMIS Tower v3 — Drop-In 3D WorldCell Packs

Each room/realm in the 3D Command Center streams independently as a standalone **WorldCell** — only **one** cell is resident in WebGL VRAM at a time, and the previous cell's geometry, materials, and textures are explicitly disposed on transition.

**This is optional:** ARTEMIS runs normally without any downloaded world files or extra folders. When a cell folder has no `scene.glb`, ARTEMIS renders its built-in procedural PBR architectural shell automatically. To swap a room for a Sketchfab (or Blender) 3D world, place the files in a subfolder matching the cell ID below (for example, `worlds/central-atrium/scene.glb`):

| Cell Folder | Floor | Realm |
|---|---|---|
| `worlds/central-atrium/` | `L0` | Central Atrium & Sage's Lounge (landing cell) |
| `worlds/neural-observatory/` | `L0 · N` | Neural Observatory (Neural-Sim dual brains & telemetry walls) |
| `worlds/common-ground/` | `L0 · E` | Common Ground — City Overlook & Plaza |
| `worlds/makers-garage/` | `L0 · W` | The Maker's Garage & Workshop (build, RE, networking) |
| `worlds/acoustic-sanctuary/` | `L0 · SW` | Acoustic & Voice Sanctuary (Audio Dream Lab, Ears, CSM-1B) |
| `worlds/ops-vault/` | `B1` | Ops & Automation Vault (playbooks, guardian, logs) |
| `worlds/observatory-deck/` | `L+2 / L+3` | Observatory Deck (File Galaxy — rooftop / orbital) |

## Files Inside a Cell Folder

- `scene.glb` (or `scene.gltf` + sidecar `.bin` / textures) — Draco, KTX2/Basis Universal, and Meshopt compression are decoded automatically in Web Workers.
- `env.hdr` *(optional)* — equirectangular HDR environment map prefiltered via `PMREMGenerator` for realistic PBR reflections & ambient IBL.
- `preview.webp` / `preview.jpg` / `preview.png` *(optional)* — still image shown on the Skyrim-style door/fast-travel transition card while loading.
- `cell.json` *(optional)* — overrides spawn position/yaw, model transform (`scale`, `offset`, `rotY`), Sage's anchor spot, collision bounds/obstacles, portal frames, and live wall-monitor quad anchors. See `manifest.example.json`.

The repository includes three small, original GLB starter accents in `central-atrium`, `neural-observatory`, and `acoustic-sanctuary`. Their `cell.json` files deliberately keep each built-in room active, so the existing interactive screens, portals, and collision remain intact; these are not third-party Sketchfab downloads or full-room replacements. Remove a starter `scene.glb` to return that cell to its built-in look, or replace it with your own model.

For the standalone `Artemis.exe`, the default optional location is a `worlds/` folder beside the executable (the included starter packs ship inside the app). **You do not need to move or reorganize `Artemis.exe` to run Artemis.** For custom worlds, `worlds/` is the root and each cell gets its own subfolder (for example, `worlds/central-atrium/scene.glb`). Alternatively, set `ARTEMIS_WORLDS_DIR` to a separate Worlds root anywhere on disk (for example, `D:\ARTEMIS\worlds`); that root should contain the cell subfolders directly. A pack found in an external root takes precedence as a whole, so its own `cell.json` is used rather than silently inheriting a starter manifest.

## Quick Blender Prep Checklist (for Sketchfab Models)

1. Import the downloaded `glTF/GLB` (or `.fbx` / `.blend`) and normalize scale to `1 unit = 1 meter`, floor at `Z = 0` (Blender Z-up exports to Three.js Y-up).
2. Aim for **50k–250k triangles** per cell (`Decimate` modifier on oversized scans) and **baked lighting/AO** rather than dozens of dynamic lights.
3. Optional: name invisible simplified blocker meshes starting with `COLLISION_` so the loader turns them into player walk barriers automatically.
4. Export as **glTF Binary (`.glb`)** with **+Y Up**, **Compression (Draco)** enabled, and optionally run `gltf-transform optimize scene.glb scene.glb --compress draco --texture-compress ktx2` for `4–6×` lower GPU VRAM.
5. Refresh the browser (or open **Facility Directory → Worlds (`G`)**) to verify detection. New user-downloaded binary `.glb`/`.ktx2`/`.hdr` files are gitignored by default to avoid accidentally committing large packs; the three reviewed, small starter GLBs in this repository are tracked intentionally.

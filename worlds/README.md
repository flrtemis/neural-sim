# ARTEMIS Tower v3 — Drop-In 3D WorldCell Packs

Each room/realm in the 3D Command Center streams independently as a standalone **WorldCell** — only **one** cell is resident in WebGL VRAM at a time, and the previous cell's geometry, materials, and textures are explicitly disposed on transition.

When a cell folder has no `scene.glb`, ARTEMIS renders its built-in procedural PBR architectural shell automatically. To swap any room for a photorealistic Sketchfab (or Blender) 3D world, drop its files into a subfolder matching the cell ID below:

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

You can also point `ARTEMIS_WORLDS_DIR` to an external folder anywhere on disk (for example `D:\ARTEMIS\worlds`) so `.glb` packs never sit inside the repository or `NeuralSim.exe`.

## Quick Blender Prep Checklist (for Sketchfab Models)

1. Import the downloaded `glTF/GLB` (or `.fbx` / `.blend`) and normalize scale to `1 unit = 1 meter`, floor at `Z = 0` (Blender Z-up exports to Three.js Y-up).
2. Aim for **50k–250k triangles** per cell (`Decimate` modifier on oversized scans) and **baked lighting/AO** rather than dozens of dynamic lights.
3. Optional: name invisible simplified blocker meshes starting with `COLLISION_` so the loader turns them into player walk barriers automatically.
4. Export as **glTF Binary (`.glb`)** with **+Y Up**, **Compression (Draco)** enabled, and optionally run `gltf-transform optimize scene.glb scene.glb --compress draco --texture-compress ktx2` for `4–6×` lower GPU VRAM.
5. Refresh the browser (or open **Facility Directory → Worlds (`G`)**) to verify detection. Binary `.glb`/`.ktx2`/`.hdr` files are gitignored by default.

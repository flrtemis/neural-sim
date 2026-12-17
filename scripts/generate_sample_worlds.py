"""Generate compact, original glTF 2.0 starter accents for the built-in WorldCells.

Run from the repository root with Python's standard library only. The included
models intentionally complement (rather than replace) Artemis's interactive
procedural rooms, so tool screens, portals, and collision remain in place.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MATERIALS = [
    {"name": "Warm brushed brass", "pbrMetallicRoughness": {"baseColorFactor": [0.72, 0.43, 0.17, 1], "metallicFactor": 0.78, "roughnessFactor": 0.28}},
    {"name": "Soft ivory ceramic", "pbrMetallicRoughness": {"baseColorFactor": [0.88, 0.79, 0.62, 1], "metallicFactor": 0.08, "roughnessFactor": 0.36}},
    {"name": "Glacier glass", "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.65, 0.76, 1], "metallicFactor": 0.42, "roughnessFactor": 0.24}, "emissiveFactor": [0.025, 0.12, 0.18]},
    {"name": "Deep blue enamel", "pbrMetallicRoughness": {"baseColorFactor": [0.10, 0.19, 0.34, 1], "metallicFactor": 0.58, "roughnessFactor": 0.31}},
    {"name": "Rosewood", "pbrMetallicRoughness": {"baseColorFactor": [0.34, 0.13, 0.075, 1], "metallicFactor": 0.05, "roughnessFactor": 0.48}},
    {"name": "Opal light", "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.89, 0.75, 1], "metallicFactor": 0.14, "roughnessFactor": 0.2}, "emissiveFactor": [0.16, 0.12, 0.055]},
]

class Scene:
    def __init__(self, title: str):
        self.title = title
        self.meshes: list[dict] = []
        self.nodes: list[dict] = []
        self.binary = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    @staticmethod
    def _dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def _orient(self, positions, normals, triangles):
        oriented = []
        for a, b, c in triangles:
            p, q, r = positions[a], positions[b], positions[c]
            u = [q[i] - p[i] for i in range(3)]
            v = [r[i] - p[i] for i in range(3)]
            cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
            n = [normals[a][i] + normals[b][i] + normals[c][i] for i in range(3)]
            oriented.extend((a, c, b) if self._dot(cross, n) < 0 else (a, b, c))
        return oriented

    def mesh(self, name, material, positions, normals, triangles):
        triangles = self._orient(positions, normals, triangles)
        while len(self.binary) % 4:
            self.binary.append(0)
        p_offset = len(self.binary)
        for p in positions:
            self.binary.extend(struct.pack("<3f", *p))
        p_view = len(self.views)
        self.views.append({"buffer": 0, "byteOffset": p_offset, "byteLength": len(positions) * 12, "target": 34962})
        p_accessor = len(self.accessors)
        mins = [min(p[i] for p in positions) for i in range(3)]
        maxs = [max(p[i] for p in positions) for i in range(3)]
        self.accessors.append({"bufferView": p_view, "componentType": 5126, "count": len(positions), "type": "VEC3", "min": mins, "max": maxs})

        while len(self.binary) % 4:
            self.binary.append(0)
        n_offset = len(self.binary)
        for n in normals:
            self.binary.extend(struct.pack("<3f", *n))
        n_view = len(self.views)
        self.views.append({"buffer": 0, "byteOffset": n_offset, "byteLength": len(normals) * 12, "target": 34962})
        n_accessor = len(self.accessors)
        self.accessors.append({"bufferView": n_view, "componentType": 5126, "count": len(normals), "type": "VEC3"})

        while len(self.binary) % 4:
            self.binary.append(0)
        i_offset = len(self.binary)
        for index in triangles:
            self.binary.extend(struct.pack("<H", index))
        i_view = len(self.views)
        self.views.append({"buffer": 0, "byteOffset": i_offset, "byteLength": len(triangles) * 2, "target": 34963})
        i_accessor = len(self.accessors)
        self.accessors.append({"bufferView": i_view, "componentType": 5123, "count": len(triangles), "type": "SCALAR", "min": [min(triangles)], "max": [max(triangles)]})
        self.meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": p_accessor, "NORMAL": n_accessor}, "indices": i_accessor, "material": material, "mode": 4}]})
        self.nodes.append({"name": name, "mesh": len(self.meshes) - 1})

    def box(self, name, material, center, size):
        cx, cy, cz = center
        x, y, z = (s / 2 for s in size)
        faces = [
            ([(x,-y,-z),(x,y,-z),(x,y,z),(x,-y,z)], (1,0,0)),
            ([(-x,-y,z),(-x,y,z),(-x,y,-z),(-x,-y,-z)], (-1,0,0)),
            ([(-x,y,-z),(-x,y,z),(x,y,z),(x,y,-z)], (0,1,0)),
            ([(-x,-y,z),(-x,-y,-z),(x,-y,-z),(x,-y,z)], (0,-1,0)),
            ([(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)], (0,0,1)),
            ([(x,-y,-z),(-x,-y,-z),(-x,y,-z),(x,y,-z)], (0,0,-1)),
        ]
        positions, normals, triangles = [], [], []
        for corners, normal in faces:
            start = len(positions)
            positions.extend([(cx+a, cy+b, cz+c) for a,b,c in corners])
            normals.extend([normal] * 4)
            triangles.extend([(start,start+1,start+2),(start,start+2,start+3)])
        self.mesh(name, material, positions, normals, triangles)

    def cylinder(self, name, material, center, radius, height, segments=24, top_radius=None):
        cx, cy, cz = center
        rt = radius if top_radius is None else top_radius
        positions, normals, triangles = [], [], []
        for i in range(segments):
            a = 2*math.pi*i/segments
            b = 2*math.pi*(i+1)/segments
            n0, n1 = (math.cos(a), 0, math.sin(a)), (math.cos(b), 0, math.sin(b))
            base = len(positions)
            positions.extend([(cx+radius*math.cos(a),cy-height/2,cz+radius*math.sin(a)),
                              (cx+rt*math.cos(a),cy+height/2,cz+rt*math.sin(a)),
                              (cx+rt*math.cos(b),cy+height/2,cz+rt*math.sin(b)),
                              (cx+radius*math.cos(b),cy-height/2,cz+radius*math.sin(b))])
            normals.extend([n0,n0,n1,n1])
            triangles.extend([(base,base+1,base+2),(base,base+2,base+3)])
        # Flat, separately-normaled end caps.
        for y, r, normal, flip in ((cy+height/2,rt,(0,1,0),True),(cy-height/2,radius,(0,-1,0),False)):
            center_index = len(positions)
            positions.append((cx,y,cz)); normals.append(normal)
            ring_start = len(positions)
            for i in range(segments):
                a = 2*math.pi*i/segments
                positions.append((cx+r*math.cos(a),y,cz+r*math.sin(a))); normals.append(normal)
            for i in range(segments):
                j, k = ring_start+i, ring_start+(i+1)%segments
                triangles.append((center_index,k,j) if flip else (center_index,j,k))
        self.mesh(name, material, positions, normals, triangles)

    def torus(self, name, material, center, major, minor, axis="y", segments=40, sides=8):
        cx, cy, cz = center
        positions, normals, triangles = [], [], []
        for i in range(segments):
            theta = 2*math.pi*i/segments
            for j in range(sides):
                phi = 2*math.pi*j/sides
                radial = major + minor*math.cos(phi)
                if axis == "y":
                    p = (radial*math.cos(theta), minor*math.sin(phi), radial*math.sin(theta))
                    n = (math.cos(phi)*math.cos(theta), math.sin(phi), math.cos(phi)*math.sin(theta))
                elif axis == "x":
                    p = (minor*math.sin(phi), radial*math.cos(theta), radial*math.sin(theta))
                    n = (math.sin(phi), math.cos(phi)*math.cos(theta), math.cos(phi)*math.sin(theta))
                else:
                    p = (radial*math.cos(theta), radial*math.sin(theta), minor*math.sin(phi))
                    n = (math.cos(phi)*math.cos(theta), math.cos(phi)*math.sin(theta), math.sin(phi))
                positions.append((cx+p[0],cy+p[1],cz+p[2])); normals.append(n)
        for i in range(segments):
            for j in range(sides):
                a=i*sides+j; b=((i+1)%segments)*sides+j
                c=((i+1)%segments)*sides+(j+1)%sides; d=i*sides+(j+1)%sides
                triangles.extend([(a,b,c),(a,c,d)])
        self.mesh(name, material, positions, normals, triangles)

    def sphere(self, name, material, center, radius, rings=12, segments=20):
        cx,cy,cz=center
        positions,normals,triangles=[],[],[]
        for ri in range(rings+1):
            phi=math.pi*ri/rings
            for si in range(segments):
                theta=2*math.pi*si/segments
                n=(math.sin(phi)*math.cos(theta),math.cos(phi),math.sin(phi)*math.sin(theta))
                normals.append(n); positions.append((cx+radius*n[0],cy+radius*n[1],cz+radius*n[2]))
        for ri in range(rings):
            for si in range(segments):
                a=ri*segments+si; b=ri*segments+(si+1)%segments
                c=(ri+1)*segments+(si+1)%segments; d=(ri+1)*segments+si
                triangles.extend([(a,b,c),(a,c,d)])
        self.mesh(name,material,positions,normals,triangles)

    def write(self, output: Path):
        doc = {
            "asset": {"version": "2.0", "generator": "ARTEMIS original sample WorldCell generator"},
            "scene": 0, "scenes": [{"name": self.title, "nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes, "meshes": self.meshes, "materials": MATERIALS,
            "accessors": self.accessors, "bufferViews": self.views,
            "buffers": [{"byteLength": len(self.binary)}],
        }
        json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        json_bytes += b" " * ((4-len(json_bytes)%4)%4)
        bin_bytes = bytes(self.binary) + b"\0"*((4-len(self.binary)%4)%4)
        total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(struct.pack("<4sII", b"glTF", 2, total)
                           + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
                           + struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes)


def central_atrium():
    s=Scene("Central Atrium · Concourse Orbit Chandelier")
    s.torus("Outer brass orbit",0,(0,5.2,1.2),1.8,.055,"y")
    s.torus("Inner ivory orbit",5,(0,4.75,1.2),1.15,.045,"x")
    s.torus("Crossed brass orbit",0,(0,4.75,1.2),1.15,.035,"z")
    for i in range(8):
        a=2*math.pi*i/8
        x,z=1.45*math.cos(a),1.2+1.45*math.sin(a)
        s.cylinder(f"Pendant {i+1}",0,(x,4.12,z),.028,.85,8)
        s.sphere(f"Lantern {i+1}",5,(x,3.65,z),.16,10,16)
    s.sphere("Atrium heart",1,(0,4.05,1.2),.38,16,24)
    s.cylinder("Upper suspension",0,(0,5.75,1.2),.035,1.05,12)
    s.torus("Ceiling collar",0,(0,6.3,1.2),.3,.045,"y",24,8)
    return s


def neural_observatory():
    s=Scene("Neural Observatory · Orbiting Signal Instrument")
    x,z=7.4,1.0
    s.cylinder("Instrument plinth",3,(x,.16,z),1.15,.32,40)
    s.torus("Blue horizontal field",2,(x,1.8,z),1.55,.06,"y")
    s.torus("Crossed vertical field",2,(x,1.8,z),1.18,.055,"x")
    s.torus("Tilted signal ring",0,(x,1.8,z),.92,.045,"z")
    s.sphere("Signal core",5,(x,1.8,z),.31,16,24)
    for i in range(6):
        a=2*math.pi*i/6
        px,pz=x+1.55*math.cos(a),z+1.55*math.sin(a)
        s.sphere(f"Telemetry node {i+1}",2,(px,1.8,z+1.55*math.sin(a)),.13,10,16)
        s.cylinder(f"Support {i+1}",0,(px,.92,pz),.025,1.6,8)
    s.torus("Base light ring",2,(x,.34,z),.78,.035,"y",36,8)
    return s


def acoustic_sanctuary():
    s=Scene("Acoustic Sanctuary · Resonance Chime Array")
    x,z=4.2,0.0
    s.cylinder("Rosewood sound base",4,(x,.14,z),1.22,.28,40)
    s.torus("Resonance halo",0,(x,2.9,z),1.38,.055,"y")
    s.torus("Upper harmonic ring",5,(x,3.45,z),.86,.045,"y")
    for i in range(12):
        a=2*math.pi*i/12
        px,pz=x+1.05*math.cos(a),z+1.05*math.sin(a)
        h=1.4+0.5*(1+math.sin(i*1.7))
        s.cylinder(f"Tuned chime {i+1}",0 if i%2==0 else 4,(px,.5+h/2,pz),.055,h,12,top_radius=.038)
        s.sphere(f"Chime cap {i+1}",5,(px,.52+h,pz),.075,8,12)
    s.sphere("Resonant center",2,(x,2.2,z),.26,16,24)
    for i in range(4):
        a=math.pi*i/2
        s.box(f"Acoustic fin {i+1}",(1,4,3,4)[i],(x+1.55*math.cos(a),1.3,z+1.55*math.sin(a)),(.12,2.6,.42))
    return s


PACKS = {
    "central-atrium": central_atrium,
    "neural-observatory": neural_observatory,
    "acoustic-sanctuary": acoustic_sanctuary,
}

if __name__ == "__main__":
    for cell_id, build in PACKS.items():
        folder = ROOT / "worlds" / cell_id
        build().write(folder / "scene.glb")
        (folder / "cell.json").write_text(json.dumps({
            "keepProceduralFallback": True,
            "modelTransform": {"scale": 1.0, "offset": [0, 0, 0], "rotY": 0},
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {folder / 'scene.glb'} ({(folder / 'scene.glb').stat().st_size:,} bytes)")

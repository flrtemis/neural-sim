from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CELLS = ("central-atrium", "neural-observatory", "acoustic-sanctuary")


def _read_glb(path: Path):
    blob = path.read_bytes()
    assert blob[:4] == b"glTF", f"{path} is not a GLB file"
    magic, version, declared_length = struct.unpack_from("<4sII", blob)
    assert magic == b"glTF" and version == 2 and declared_length == len(blob)
    offset = 12
    json_chunk = binary_chunk = None
    while offset < len(blob):
        length, kind = struct.unpack_from("<II", blob, offset)
        offset += 8
        chunk = blob[offset:offset + length]
        assert len(chunk) == length
        offset += length
        if kind == 0x4E4F534A:
            json_chunk = chunk
        elif kind == 0x004E4942:
            binary_chunk = chunk
    assert json_chunk is not None and binary_chunk is not None
    return json.loads(json_chunk.decode("utf-8")), binary_chunk


def test_original_sample_world_glbs_are_valid_bounded_and_installed(monkeypatch):
    import server

    monkeypatch.delenv("ARTEMIS_WORLDS_DIR", raising=False)
    assert len(SAMPLE_CELLS) >= 3
    for cell in SAMPLE_CELLS:
        folder = ROOT / "worlds" / cell
        glb = folder / "scene.glb"
        manifest_path = folder / "cell.json"
        assert glb.is_file() and 1_000 < glb.stat().st_size < 1_000_000
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["keepProceduralFallback"] is True
        doc, binary = _read_glb(glb)
        assert doc["asset"]["version"] == "2.0"
        assert len(doc.get("nodes", [])) >= 8
        assert len(doc.get("materials", [])) >= 4
        buffer_length = doc["buffers"][0]["byteLength"]
        assert buffer_length <= len(binary)
        for view in doc["bufferViews"]:
            assert view.get("buffer") == 0
            assert 0 <= view.get("byteOffset", 0) <= buffer_length
            assert view["byteOffset"] + view["byteLength"] <= buffer_length
        for accessor in doc["accessors"]:
            view = doc["bufferViews"][accessor["bufferView"]]
            component_size = {5123: 2, 5126: 4}[accessor["componentType"]]
            component_count = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            size = accessor["count"] * component_size * component_count
            assert start + size <= view["byteOffset"] + view["byteLength"]
            if accessor["componentType"] == 5126:
                values = struct.unpack_from(f"<{accessor['count'] * component_count}f", binary, start)
                assert all(math.isfinite(value) for value in values)
        for mesh in doc["meshes"]:
            for primitive in mesh["primitives"]:
                position_count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
                index_accessor = doc["accessors"][primitive["indices"]]
                index_view = doc["bufferViews"][index_accessor["bufferView"]]
                index_start = index_view.get("byteOffset", 0) + index_accessor.get("byteOffset", 0)
                indices = struct.unpack_from(f"<{index_accessor['count']}H", binary, index_start)
                assert len(indices) % 3 == 0 and max(indices) < position_count

    with TestClient(server.app) as client:
        response = client.get("/api/worlds")
        assert response.status_code == 200
        data = response.json()
        assert data["installed_models"] >= len(SAMPLE_CELLS)
        for cell in SAMPLE_CELLS:
            entry = next(item for item in data["cells"] if item["id"] == cell)
            assert entry["has_model"] and entry["keep_procedural_fallback"]
            fetched = client.get(entry["model_url"])
            assert fetched.status_code == 200 and fetched.content[:4] == b"glTF"


def test_external_world_pack_takes_precedence_as_a_unit(tmp_path, monkeypatch):
    import server

    cell = tmp_path / "central-atrium"
    cell.mkdir()
    custom_glb = b"glTF-user-override"
    (cell / "scene.glb").write_bytes(custom_glb)
    monkeypatch.setenv("ARTEMIS_WORLDS_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    with TestClient(server.app) as client:
        data = client.get("/api/worlds").json()
        entry = next(item for item in data["cells"] if item["id"] == "central-atrium")
        assert entry["has_model"]
        assert entry["has_manifest"] is False
        assert entry["keep_procedural_fallback"] is False
        assert client.get(entry["model_url"]).content == custom_glb

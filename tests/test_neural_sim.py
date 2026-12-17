"""Comprehensive test suite for Neural-Sim v2."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bio_model import IzhikevichNetwork
from corpora import CORPORA, SAMPLE_DATASETS
from metrics import bio_to_dict, linear_cka, sanitize_json
from micro_transformer import (
    ByteTokenizer,
    MicroTransformerLM,
    NumpyTrainer,
    TransformerConfig,
    _softmax,
)
from neuro_bridge import NeuroBridge
from self_modify import SelfModificationEngine


# ---------------------------------------------------------------------------
# Bio Cortex tests
# ---------------------------------------------------------------------------

def test_bio_dales_law_and_stability():
    net = IzhikevichNetwork({"bio": {"seed": 11}})
    for _ in range(300):
        net.simulate_step(compute_full_metrics=False)
    m = net.simulate_step(compute_full_metrics=True)
    assert m is not None
    assert 0.5 < m.mean_firing_rate < 120.0
    assert (net.W_cortical[net.exc_mask_cortical] >= 0.0).all()
    assert (net.W_cortical[net.inh_mask_cortical] <= 0.0).all()
    assert sum(m.oscillation_bands.values()) == pytest.approx(1.0, abs=1e-2)
    assert all(v > 0.0 for v in m.oscillation_bands.values())
    assert 0.0 <= m.theta_gamma_pac <= 1.0
    assert 0.0 <= m.lzc_complexity <= 1.5
    json.dumps(bio_to_dict(m), allow_nan=False)


def test_bio_tms_stimulation_and_lesion():
    net = IzhikevichNetwork({"bio": {"seed": 3}})
    net.warmup(60)
    # Lesion occipital -> spikes inside occipital drop to zero
    net.set_lesion("occipital", True)
    occ_mask = net._lobe_masks["occipital"]
    for _ in range(15):
        net.simulate_step(compute_full_metrics=False)
        assert not net.spikes[occ_mask].any()
    net.set_lesion("occipital", False)

    # Strong frontal TMS stimulus elevates frontal rate over baseline
    base_fr = float(net.firing_rates[net._lobe_masks["frontal"]].mean())
    net.stimulate("frontal", amplitude=42.0, duration_steps=30)
    for _ in range(30):
        net.simulate_step(compute_full_metrics=False)
    stim_fr = float(net.firing_rates[net._lobe_masks["frontal"]].mean())
    assert stim_fr > base_fr * 1.4


def test_bio_gaba_inhibition_and_presets():
    net_base = IzhikevichNetwork({"bio": {"seed": 5}})
    net_block = IzhikevichNetwork({"bio": {"seed": 5}})
    net_block.apply_preset("gaba_block")
    for _ in range(120):
        net_base.simulate_step(compute_full_metrics=False)
        net_block.simulate_step(compute_full_metrics=False)
    r_base = float(net_base.firing_rates[:1000].mean())
    r_block = float(net_block.firing_rates[:1000].mean())
    assert r_block > r_base

    net_base.trigger_sleep_cycle(duration_steps=12)
    assert net_base.get_state()["preset_name"] == "nrem_sleep"
    for _ in range(12):
        net_base.simulate_step(compute_full_metrics=False)
    assert net_base.get_state()["preset_name"] == "awake"


# ---------------------------------------------------------------------------
# MicroTransformerLM & NumpyTrainer tests
# ---------------------------------------------------------------------------

def test_transformer_finite_difference_gradients():
    cfg = TransformerConfig(name="fd", n_layers=2, d_model=12, n_heads=2, d_ff=20, lora_rank=3, dtype="float64")
    model = MicroTransformerLM(cfg, seed=19)
    rng = np.random.RandomState(123)
    for k in model.params:
        if "lora_B" in k:
            model.params[k] = rng.randn(*model.params[k].shape) * 0.15

    x = np.array([[65, 66, 67, 68], [97, 98, 99, 100]], dtype=np.int64)
    y = np.array([[66, 67, 68, 69], [98, 99, 100, 101]], dtype=np.int64)
    teacher = rng.randn(2, 4, 256) * 0.4
    alpha = 0.25

    model.loss_and_grad(x, y, teacher_logits=teacher, distill_alpha=alpha)
    analytic = {k: v.copy() for k, v in model.grads.items()}

    def eval_loss() -> float:
        logits = model.forward(x)
        p = _softmax(logits, axis=-1)
        bi, ti = np.arange(2)[:, None], np.arange(4)[None, :]
        ce = float(-np.log(np.clip(p[bi, ti, y], 1e-12, 1.0)).mean())
        ps = _softmax(logits / 2.0, axis=-1)
        pt = _softmax(teacher / 2.0, axis=-1)
        kl = float(np.sum(pt * (np.log(np.clip(pt, 1e-12, 1.0)) - np.log(np.clip(ps, 1e-12, 1.0)))) / 8.0 * 4.0)
        return ce + alpha * kl

    eps = 1e-6
    checked_keys = [
        "embed_tokens.weight",
        "layers.0.norm1.weight",
        "layers.0.attn.q_proj.weight",
        "layers.0.attn.k_proj.weight",
        "layers.0.attn.v_proj.weight",
        "layers.0.attn.o_proj.weight",
        "layers.0.attn.q_proj.lora_A",
        "layers.0.attn.q_proj.lora_B",
        "layers.0.mlp.w_gate",
        "layers.0.mlp.w_up",
        "layers.1.mlp.w_down",
        "norm_f.weight",
        "lm_head.weight",
    ]
    for k in checked_keys:
        arr = model.params[k]
        idx = tuple(rng.randint(0, s) for s in arr.shape)
        if k == "embed_tokens.weight":
            idx = (65, 2)
        if k == "lm_head.weight":
            idx = (3, 66)
        orig = arr[idx]
        arr[idx] = orig + eps
        lp = eval_loss()
        arr[idx] = orig - eps
        lm = eval_loss()
        arr[idx] = orig
        num = (lp - lm) / (2 * eps)
        an = analytic[k][idx]
        assert abs(num - an) < 1e-7 or abs(num - an) / (abs(num) + abs(an)) < 1e-4, f"{k}{idx}: {num} vs {an}"


def test_trainer_convergence_interpretability_and_checkpoint():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    tr = NumpyTrainer(cfg, preset="nano")
    chunks = tr._chunk_text(CORPORA["pattern_grammar"]["text"])
    losses = []
    last = {}
    for i in range(45):
        batch = [chunks[(i * 2) % len(chunks)], chunks[(i * 2 + 1) % len(chunks)]]
        last = tr.train_step_chunks(batch)
        losses.append(last["loss"])

    assert losses[-1] < losses[0] - 1.0
    json.dumps(last, allow_nan=False)
    assert len(last["cka_matrix"]) == 2
    assert len(last["activation_histograms"]) == 2

    # EWC anchor
    ewc = tr.snapshot_ewc(CORPORA["task_a_continual"]["text"], n_samples=2)
    assert ewc["status"] == "ok" and ewc["fisher_params"] > 0

    # Generation & token microscope
    gen = tr.model.generate(tr.tokenizer, "alpha -> ", max_tokens=12, temperature=0.5, seed=1)
    assert len(gen["tokens"]) == 12
    assert len(gen["tokens"][0]["top_k"]) == 8

    # Inspect + head ablation changes loss/logits
    insp_before = tr.model.inspect(tr.tokenizer, "alpha -> beta", max_tokens=16)
    tr.set_ablation(0, 0, True)
    tr.set_ablation(0, 1, True)
    insp_after = tr.model.inspect(tr.tokenizer, "alpha -> beta", max_tokens=16)
    assert insp_before["loss"] != insp_after["loss"]
    tr.clear_ablations()

    # Loss landscape
    x, y = chunks[0][None, :-1], chunks[0][None, 1:]
    land = tr.model.compute_loss_landscape(x, y, grid_size=5, radius=0.2)
    assert land["grid_size"] == 5 and len(land["z"]) == 5

    # Checkpoint round-trip
    ckpt = tr.model.export_checkpoint_b64()
    logits_ref = tr.model.forward(x)
    tr.reset("nano")
    tr.model.load_checkpoint_b64(ckpt)
    np.testing.assert_allclose(tr.model.forward(x), logits_ref, atol=1e-5)


def test_linear_cka_invariants():
    rng = np.random.RandomState(0)
    x = rng.randn(20, 8)
    assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-5)
    assert linear_cka(x, x * 5.0 + 12.0) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Bridge & Self-Modification tests
# ---------------------------------------------------------------------------

def test_neuro_bridge_modes():
    br = NeuroBridge({"bridge": {"mode": "coupled", "strength": 0.8}})
    mod, lobe = br.compute_ai_to_bio({"loss": 3.0, "mean_attention_entropy": 1.2, "raw_grad_norm": 1.5, "layer_activation_norms": [1.0, 2.0, 3.0]})
    assert any(abs(v) > 0 for v in mod.values()) and "frontal" in lobe
    gains = br.compute_bio_to_ai({"dopamine": 0.9, "acetylcholine": 0.7, "norepinephrine": 0.2, "criticality_sigma": 1.0, "brain_state": "active"})
    assert gains["lr_mult"] > 1.0

    br.configure(mode="uncoupled")
    mod0, lobe0 = br.compute_ai_to_bio({"loss": 1.0, "layer_activation_norms": [1.0]})
    assert all(v == 0.0 for v in mod0.values()) and lobe0 == {}
    g0 = br.compute_bio_to_ai({"dopamine": 1.0})
    assert all(v == 1.0 for v in g0.values())


def test_self_modify_confidence_pareto_rollback_and_json():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    tr = NumpyTrainer(cfg, preset="nano")
    sm = SelfModificationEngine(tr.model, tr.tokenizer, tr, cfg)

    # Multiple evaluations produce valid strictly-finite JSON & grow GP/Pareto
    for step, loss in [(10, 4.5), (35, 3.6), (60, 2.9), (85, 2.5)]:
        tr.state.step = step
        tr.state.total_loss = loss
        asyncio.run(sm.evaluate({"step": step, "loss": loss, "forgetting_score": 0.05, "clip_rate": 0.6 if step == 10 else 0.0}))

    opt = sm.get_optimization_state()
    json.dumps(opt, allow_nan=False)
    assert opt["gp_observations"] == 4
    assert opt["gp_fitted"] is True
    assert len(opt["pareto_front"]) >= 1
    assert len(sm.history) >= 1

    # Delayed confidence scoring recorded at least one winning outcome
    assert any(len(v) > 0 for v in sm._confidence_history.values())

    # Auto-rollback triggers on sharp loss spike
    sm._save_rollback_state(2.0)
    orig_lr = tr._base_lr
    tr.update_param("learning_rate", 0.015)
    rb = None
    for l in (3.2, 3.5, 3.8, 4.0):
        res = sm.observe_loss(l)
        if res is not None:
            rb = res
            break
    assert rb is not None and rb.rolled_back is True
    assert tr._base_lr == pytest.approx(orig_lr, rel=1e-4)

    # Fitness penalizes higher forgetting
    sm.reset()
    sm._evolve_population(tr.get_state(), loss=2.0, forgetting=0.0)
    sm._evolve_population(tr.get_state(), loss=2.0, forgetting=0.8)
    assert sm._population_fitness[0] > sm._population_fitness[1]


# ---------------------------------------------------------------------------
# FastAPI REST & WebSocket integration tests
# ---------------------------------------------------------------------------

def test_server_endpoints_and_websocket():
    import server

    server._initialized = False
    with TestClient(server.app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "ARTEMIS" in home.text
        assert "/static/vendor/three.module.min.js" in home.text
        assert "cdn.jsdelivr.net" not in home.text

        obs = client.get("/observatory")
        assert obs.status_code == 200
        assert "NEURAL-SIM" in obs.text
        assert 'id="file-audio-local"' in obs.text
        assert 'accept="audio/*"' in obs.text
        assert 'data-tab="audio"' in obs.text
        assert client.get("/observatory.html").status_code == 200

        d3 = client.get("/3d")
        assert d3.status_code == 200
        assert "/static/vendor/three.module.min.js" in d3.text
        assert "/static/vendor/addons/" in d3.text
        assert "cdn.jsdelivr.net" not in d3.text
        assert client.get("/dashboard_3d.html").status_code == 200
        adl = client.get("/audio-dream-lab")
        assert adl.status_code == 200 and 'id="fileInput"' in adl.text and 'accept="audio/*"' in adl.text
        assert client.get("/audio_dream_lab.html").status_code == 200
        assert "javascript" in client.get("/session_validation.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/audio_input.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/three.module.min.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/controls/PointerLockControls.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/postprocessing/UnrealBloomPass.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/loaders/GLTFLoader.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/loaders/DRACOLoader.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/loaders/KTX2Loader.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/vendor/addons/loaders/RGBELoader.js").headers.get("content-type", "")
        assert "wasm" in client.get("/static/vendor/addons/libs/draco/gltf/draco_decoder.wasm").headers.get("content-type", "")
        assert "wasm" in client.get("/static/vendor/addons/libs/basis/basis_transcoder.wasm").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/world_manifests.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/world_textures.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/world_builders.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/world_manager.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/gamepad_core.js").headers.get("content-type", "")
        assert "javascript" in client.get("/static/js/gamepad_controls.js").headers.get("content-type", "")

        # WorldCell streaming catalog & safe traversal-protected serving
        w = client.get("/api/worlds")
        assert w.status_code == 200
        wj = w.json()
        assert len(wj["cells"]) >= 7
        assert all("path" not in c for c in wj["cells"])  # never leak host filesystem paths
        assert client.get("/worlds/../server.py").status_code in (400, 403, 404)
        assert client.get("/worlds/central-atrium/../../server.py").status_code in (400, 403, 404)
        assert client.get("/worlds/central-atrium/evil.py").status_code in (400, 403, 404)
        assert client.get("/worlds/BAD_ID/scene.glb").status_code in (400, 403, 404)

        # Also verify drop-in WorldCell pack serving + MIME types via temp ARTEMIS_WORLDS_DIR
        import os as _os, tempfile as _tf
        with _tf.TemporaryDirectory() as td:
            gdir = Path(td) / "makers-garage"
            gdir.mkdir()
            (gdir / "scene.glb").write_bytes(b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00")
            (gdir / "cell.json").write_text('{"name":"Custom Garage"}', encoding="utf-8")
            (gdir / "secret.py").write_text("print(1)", encoding="utf-8")
            prev = _os.environ.get("ARTEMIS_WORLDS_DIR")
            _os.environ["ARTEMIS_WORLDS_DIR"] = td
            try:
                w2 = client.get("/api/worlds").json()
                assert w2["installed_models"] >= 1
                mg = next(c for c in w2["cells"] if c["id"] == "makers-garage")
                assert mg["has_model"] is True and mg["has_manifest"] is True and mg["model_bytes"] == 12
                glb = client.get(mg["model_url"])
                assert glb.status_code == 200 and glb.content.startswith(b"glTF")
                assert "gltf-binary" in glb.headers.get("content-type", "")
                assert client.get("/worlds/makers-garage/secret.py").status_code in (400, 403, 404)
            finally:
                if prev is None:
                    _os.environ.pop("ARTEMIS_WORLDS_DIR", None)
                else:
                    _os.environ["ARTEMIS_WORLDS_DIR"] = prev

        h = client.get("/api/health").json()
        assert h["status"] == "ok" and h["backend"] == "numpy-transformer"

        st = client.get("/api/status").json()
        assert st["bio"]["n_neurons"] == 1090

        corp = client.get("/api/corpora").json()
        assert len(corp["corpora"]) >= 6

        # Switch to fast nano preset for API tests
        assert client.post("/api/model/preset", json={"preset": "nano"}).status_code == 200
        assert client.post("/api/model/lora-mode", json={"lora_only": True}).json()["state"]["lora_only"] is True
        assert client.post("/api/model/lora-mode", json={"lora_only": False}).status_code == 200

        # Param update
        assert client.post("/api/param", json={"name": "sam_rho", "value": 0.05}).status_code == 200

        # Bio controls
        assert client.post("/api/bio/stimulate", json={"target": "frontal", "amplitude": 20, "duration_steps": 10}).status_code == 200
        assert client.post("/api/bio/lesion", json={"lobe": "temporal", "lesioned": True}).json()["lesioned_lobes"] == ["temporal"]
        assert client.post("/api/bio/lesion", json={"lobe": "all", "lesioned": False}).json()["lesioned_lobes"] == []
        assert client.post("/api/bio/preset", json={"preset": "gamma_flow"}).status_code == 200
        assert client.post("/api/bio/pharmacology", json={"modulator": "dopamine", "value": 0.8, "locked": True}).status_code == 200
        assert client.post("/api/bio/receptors", json={"gaba": 1.1}).status_code == 200
        assert len(client.get("/api/bio/positions").json()["positions"]) == 1090

        # Bridge
        assert client.post("/api/bridge", json={"mode": "coupled", "strength": 0.75}).json()["strength"] == 0.75

        # Inspect, ablate, chat, landscape
        insp = client.post("/api/inspect", json={"text": "hello world", "max_tokens": 12}).json()
        assert insp["n_layers"] == 2 and len(insp["logit_lens"]) == 2
        assert client.post("/api/ablate", json={"layer": 0, "head": 0, "ablated": True}).status_code == 200
        assert client.post("/api/ablate/clear").status_code == 200

        chat = client.post("/api/chat", json={"prompt": "hi ", "max_tokens": 8}).json()
        assert len(chat["tokens"]) == 8

        land = client.post("/api/landscape", json={"grid_size": 5, "radius": 0.2}).json()
        assert land["grid_size"] == 5

        # Checkpoint round-trip
        ckpt = client.get("/api/checkpoint/export").json()
        assert client.post("/api/checkpoint/import", json=ckpt).status_code == 200

        # Self-modify
        assert client.post("/api/self_modify").status_code == 200
        assert client.post("/api/self_modify/config", json={"strategy": "hybrid", "eval_every": 20}).status_code == 200
        assert client.get("/api/self_modify/state").status_code == 200

        # Dataset analyzer (instant REST via delay_scale=0)
        csv_bytes = SAMPLE_DATASETS["eeg_sleep_study.csv"]["content"].encode("utf-8")
        ds = client.post("/api/analyze-dataset?max_frames=30", files={"file": ("eeg.csv", csv_bytes, "text/csv")}).json()
        assert ds["status"] == "ok" and ds["frame_count"] == 30

        # Experiments CRUD
        exp = client.post("/api/experiments", json={"name": "test-run", "series": {"loss": [4.0, 2.5]}}).json()["experiment"]
        assert any(e["id"] == exp["id"] for e in client.get("/api/experiments").json()["experiments"])
        assert client.delete(f"/api/experiments/{exp['id']}").status_code == 200

        # WebSocket hello + ping + optional scalar audio_features drive
        with client.websocket_connect("/ws") as ws:
            hello = json.loads(ws.receive_text())
            assert hello["type"] == "hello"
            assert hello["bio_state"]["n_neurons"] == 1090
            ws.send_text(json.dumps({
                "type": "audio_features",
                "energy": 0.8,
                "low": 99.0,
                "mid": -4.0,
                "high": "bad",
                "flux": 0.5,
                "activation": 0.75,
            }))
            ws.send_text(json.dumps({"type": "ping"}))
            for _ in range(5):
                reply = json.loads(ws.receive_text())
                if reply["type"] == "pong":
                    break
            else:
                pytest.fail("Did not receive pong on WebSocket")
            assert server._audio_drive is not None
            assert server._audio_drive["low"] == 1.0
            assert server._audio_drive["mid"] == 0.0
            assert server._audio_drive["high"] == 0.0
            drive = server._current_audio_drive()
            assert drive is not None and drive[1]["temporal"] > 0.0
            ws.send_text(json.dumps({"type": "audio_features", "active": False}))
            ws.send_text(json.dumps({"type": "ping"}))
            for _ in range(5):
                reply = json.loads(ws.receive_text())
                if reply["type"] == "pong":
                    break
            assert server._audio_drive is None


def test_sanitize_json_handles_nan_and_inf():
    raw = {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": [np.float32(1.5), np.int64(7)]}
    clean = sanitize_json(raw)
    dumped = json.dumps(clean, allow_nan=False)
    assert json.loads(dumped) == {"a": 0.0, "b": 0.0, "c": 0.0, "d": [1.5, 7]}


def test_galaxy_endpoints_and_override(tmp_path, monkeypatch):
    import math
    from fastapi.testclient import TestClient
    import server

    server._galaxy_cache.clear()
    monkeypatch.setattr(server, "EXE_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)

    with TestClient(server.app) as client:
        for path in ("/galaxy_5k.json", "/galaxy_25k.json"):
            r = client.get(path)
            assert r.status_code == 200
            data = r.json()
            assert data["meta"]["total_indexed"] >= len(data["files"]) >= 1
            assert isinstance(data["meta"]["sources"], dict) and len(data["meta"]["sources"]) >= 1
            for src_meta in data["meta"]["sources"].values():
                assert src_meta["label"] and src_meta["color"].startswith("#")
                assert src_meta["sampled_files"] >= 1
            for f in data["files"]:
                assert set(("n", "p", "ext", "src", "s", "x", "y", "z")).issubset(f.keys())
                assert ".." not in f["p"].split("/")
                assert f["src"] in data["meta"]["sources"]
                for coord in (f["x"], f["y"], f["z"]):
                    assert math.isfinite(coord)

        # User-supplied galaxy_5k.json placed beside EXE_DIR takes precedence
        custom = {
            "meta": {"total_indexed": 1, "sources": {"custom": {"label": "Custom", "color": "#ff00ff", "sampled_files": 1}}},
            "files": [{"n": "demo.txt", "p": "demo.txt", "ext": ".txt", "src": "custom", "s": 42, "x": 0.1, "y": 0.2, "z": 0.3}],
        }
        (tmp_path / "galaxy_5k.json").write_text(json.dumps(custom), encoding="utf-8")
        r_custom = client.get("/galaxy_5k.json")
        assert r_custom.status_code == 200
        assert r_custom.json()["files"][0]["n"] == "demo.txt"

        # Optional /assets/ route rejects missing files and path traversal
        assert client.get("/assets/The%20Workshop.wav").status_code == 404
        assert client.get("/assets/../config.yaml").status_code == 404
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        (assets_dir / "note.txt").write_text("ok", encoding="utf-8")
        r_asset = client.get("/assets/note.txt")
        assert r_asset.status_code == 200 and r_asset.text == "ok"


def test_dashboard_3d_static_integrity():
    import re

    html = (ROOT / "dashboard_3d.html").read_text(encoding="utf-8")
    css = (ROOT / "static" / "css" / "dashboard_3d.css").read_text(encoding="utf-8")
    script = (ROOT / "static" / "js" / "dashboard_3d.js").read_text(encoding="utf-8")
    gal_js = (ROOT / "static" / "js" / "file_galaxy.js").read_text(encoding="utf-8")
    gal_core = (ROOT / "static" / "js" / "file_galaxy_core.js").read_text(encoding="utf-8")
    eng_js = (ROOT / "static" / "js" / "engine.js").read_text(encoding="utf-8")
    ollama_js = (ROOT / "static" / "js" / "ollama_ui.js").read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in html
    assert 'preload="auto"' not in html
    assert '/static/css/dashboard_3d.css' in html
    assert '/static/js/dashboard_3d.js' in html
    assert '/static/icons/neuralsim.ico' in html
    assert (ROOT / "static" / "icons" / "neuralsim.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"
    assert "http://" not in css.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in css
    for mod in (script, gal_js, gal_core, eng_js, ollama_js):
        assert "http://" not in mod and "https://" not in mod

    # No duplicate id="..." attributes on a single opening tag or across the document
    all_ids = []
    for tag in re.findall(r"<[a-zA-Z][^>]*>", html):
        ids_in_tag = re.findall(r'\bid="([^"]*)"', tag)
        assert len(ids_in_tag) <= 1, f"Duplicate id attribute in tag: {tag[:120]}"
        all_ids.extend(ids_in_tag)
    duped_ids = sorted({i for i in all_ids if all_ids.count(i) > 1})
    assert not duped_ids, f"Duplicate HTML IDs in dashboard_3d.html: {duped_ids}"

    # Every inline on* function call must be exported onto window (in dashboard_3d.js or file_galaxy.js)
    combined_js = script + "\n" + gal_js
    exported = set(re.findall(r"window\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=", combined_js))
    builtins = {"document", "window", "event", "this", "console", "history", "location"}
    inline_vals = re.findall(r'\bon[a-z]+="([^"]+)"', html)
    missing = set()
    for val in inline_vals:
        for fn in re.findall(r"(?<![.\w$])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", val):
            if fn not in builtins and fn not in exported:
                missing.add(fn)
    assert not missing, f"Inline handlers missing window export: {sorted(missing)}"

    # Every static DOM ID queried in dashboard_3d.js or file_galaxy.js must exist in dashboard_3d.html
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    queried = set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", script))
    queried |= set(re.findall(r"\$\(\s*['\"]([^'\"]+)['\"]\s*\)", gal_js))
    queried |= set(re.findall(r"\$\(\s*['\"]([^'\"]+)['\"]\s*\)", ollama_js))
    missing_ids = sorted(queried - html_ids)
    assert not missing_ids, f"Missing DOM IDs referenced by /3d JS: {missing_ids}"


def test_galaxy_local_scan_security_and_streaming(tmp_path, monkeypatch):
    import os
    from fastapi.testclient import TestClient
    import server

    scan_dir = tmp_path / "vault"
    (scan_dir / "src").mkdir(parents=True)
    (scan_dir / "node_modules" / "pkg").mkdir(parents=True)
    for i in range(18):
        (scan_dir / "src" / f"mod_{i}.py").write_bytes(b"x" * 100)
    (scan_dir / "src" / "hello.txt").write_text("0123456789ABCDEF", encoding="utf-8")
    (scan_dir / "node_modules" / "pkg" / "index.js").write_bytes(b"y" * 50)
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-leak", encoding="utf-8")
    try:
        os.symlink(outside, scan_dir / "escape.txt")
        has_symlink = True
    except OSError:
        has_symlink = False

    monkeypatch.delenv("NEURAL_SIM_LOCAL_SCAN", raising=False)
    monkeypatch.setattr(server, "_bind_host", "0.0.0.0")

    with TestClient(server.app) as client:
        # Disabled on 0.0.0.0 by default
        caps_off = client.get("/api/galaxy/capabilities")
        assert caps_off.status_code == 200 and caps_off.json()["local_scan"] is False
        assert client.post("/api/galaxy/scan-stream", json={"path": str(scan_dir)}).status_code == 403

        # Enabled on 127.0.0.1 loopback
        monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
        caps_on = client.get("/api/galaxy/capabilities")
        assert caps_on.status_code == 200 and caps_on.json()["local_scan"] is True

        # Cross-origin, forged-origin, and reverse-proxied requests are rejected
        for bad_hdrs in (
            {"Origin": "https://evil.example"},
            {"Origin": "http://localhost.evil.example"},
            {"X-Forwarded-For": "203.0.113.5"},
            {"Host": "7860-preview.e2b.app"},
        ):
            r_bad = client.post("/api/galaxy/scan-stream", json={"path": str(scan_dir)}, headers=bad_hdrs)
            assert r_bad.status_code == 403, f"Expected 403 for headers {bad_hdrs}, got {r_bad.status_code}"

        # Same-origin loopback stream with skip_system=True and reservoir cap max_stars=5
        r_stream = client.post(
            "/api/galaxy/scan-stream",
            json={"path": str(scan_dir), "max_stars": 5, "chunk_size": 100, "skip_system": True, "seed": 7},
            headers={"Origin": "http://127.0.0.1:7860"},
        )
        assert r_stream.status_code == 200
        events = [json.loads(line) for line in r_stream.text.splitlines() if line.strip()]
        assert events[0]["t"] == "meta" and events[0]["root_name"] == "vault"
        assert events[-1]["t"] == "done"
        done = events[-1]
        assert done["seen"] == 19  # 18 .py + hello.txt (node_modules skipped, symlink ignored)
        assert done["kept"] == 5
        assert done["bytes"] == 18 * 100 + 16
        root_id = events[0]["root_id"]

        # Without skip_system, node_modules file is included
        r_all = client.post(
            "/api/galaxy/scan-stream",
            json={"path": str(scan_dir), "max_stars": 100, "skip_system": False},
        )
        done_all = json.loads(r_all.text.splitlines()[-1])
        assert done_all["seen"] == 20 and done_all["bytes"] == 18 * 100 + 16 + 50

        # On-demand local preview (truncated + full + traversal/symlink rejection)
        r_slice = client.get(f"/api/galaxy/local-file?root_id={root_id}&rel=src/hello.txt&max_bytes=10")
        assert r_slice.status_code == 200 and r_slice.text == "0123456789"
        assert r_slice.headers.get("x-content-type-options") == "nosniff"
        r_full = client.get(f"/api/galaxy/local-file?root_id={root_id}&rel=src/hello.txt")
        assert r_full.status_code == 200 and r_full.text == "0123456789ABCDEF"
        assert "sandbox" in (r_full.headers.get("content-security-policy") or "")
        assert client.get(f"/api/galaxy/local-file?root_id={root_id}&rel=../secret.txt").status_code == 403
        assert client.get("/api/galaxy/local-file?root_id=unknown000&rel=src/hello.txt").status_code == 404
        if has_symlink:
            assert client.get(f"/api/galaxy/local-file?root_id={root_id}&rel=escape.txt").status_code == 403


def test_cors_origin_csrf_and_size_limits(tmp_path, monkeypatch):
    import base64
    import io
    import zipfile
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    import server

    monkeypatch.setenv("NEURAL_SIM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("NEURAL_SIM_CORS_ORIGINS", raising=False)
    server.set_cors_origins([])

    with TestClient(server.app) as client:
        # Cross-origin POST & preflight are rejected, and GET omits ACAO header
        r_post = client.post("/api/param", json={"name": "learning_rate", "value": 0.001}, headers={"Origin": "https://evil.example"})
        assert r_post.status_code == 403
        r_opt = client.options("/api/param", headers={"Origin": "https://evil.example"})
        assert r_opt.status_code == 403
        r_get = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert r_get.status_code == 200 and "access-control-allow-origin" not in r_get.headers

        # Cross-origin WebSocket is rejected (HTTP 403 / WS 1008 before accept)
        ws_accepted = False
        try:
            with client.websocket_connect("/ws", headers={"Origin": "https://evil.example"}):
                ws_accepted = True
        except WebSocketDisconnect as exc:
            assert exc.code in (1000, 1006, 1008)
        assert not ws_accepted, "Cross-origin WebSocket unexpectedly accepted"

        # Same-origin reverse-proxied preview host is allowed
        r_prev = client.post(
            "/api/param",
            json={"name": "learning_rate", "value": 0.002},
            headers={"Host": "7860-preview.e2b.app", "Origin": "https://7860-preview.e2b.app"},
        )
        assert r_prev.status_code == 200 and r_prev.headers.get("access-control-allow-origin") == "https://7860-preview.e2b.app"

        # Loopback-to-loopback is allowed
        r_loc = client.post(
            "/api/param",
            json={"name": "learning_rate", "value": 0.003},
            headers={"Host": "127.0.0.1:7860", "Origin": "http://localhost:9999"},
        )
        assert r_loc.status_code == 200 and r_loc.json().get("applied") is True

        # Unsupported param (meta_lr) reports applied=False honestly
        r_meta = client.post(
            "/api/param",
            json={"name": "meta_lr", "value": 0.01},
            headers={"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860"},
        )
        assert r_meta.status_code == 200 and r_meta.json().get("applied") is False

        # Explicit opt-in CORS origin is allowed
        monkeypatch.setenv("NEURAL_SIM_CORS_ORIGINS", "https://ftrtemis-neural-sim.hf.space")
        r_hf = client.post(
            "/api/param",
            json={"name": "learning_rate", "value": 0.003},
            headers={"Host": "127.0.0.1:7860", "Origin": "https://ftrtemis-neural-sim.hf.space"},
        )
        assert r_hf.status_code == 200

        # Zip-bomb .npz upload (> 64 MiB uncompressed) is rejected cleanly before np.load
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("bomb.npy", b"\x00" * (70 * 1024 * 1024))
        b64 = base64.b64encode(zbuf.getvalue()).decode("ascii")
        r_bomb = client.post("/api/checkpoint/import", json={"weights_npz_b64": b64})
        assert r_bomb.status_code == 400 and "size limit" in r_bomb.text.lower()

        # Oversized Content-Length on checkpoint import gets 413 immediately
        r_big = client.post(
            "/api/checkpoint/import",
            content=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": str(100 * 1024 * 1024)},
        )
        assert r_big.status_code == 413


def test_persistence_experiments_and_checkpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    dd = tmp_path / "persisted"
    monkeypatch.setenv("NEURAL_SIM_DATA_DIR", str(dd))

    with TestClient(server.app) as client:
        r_save = client.post(
            "/api/experiments",
            json={"name": "alpha-run", "series": {"loss": [5.0, 3.0]}, "meta": {"preset": "nano"}},
        )
        assert r_save.status_code == 200
        exp_id = r_save.json()["experiment"]["id"]
        assert (dd / "experiments.json").is_file()

        # Clear in-memory list and reload from disk to prove persistence across restarts
        server._experiments.clear()
        server.reload_persistence()
        r_list = client.get("/api/experiments").json()
        assert any(e["id"] == exp_id and e["name"] == "alpha-run" for e in r_list["experiments"])

        # Save local checkpoint & restore it after changing step/weights
        r_ck = client.post("/api/checkpoint/save-local")
        assert r_ck.status_code == 200
        assert (dd / "last_checkpoint.npz").is_file()
        assert client.get("/api/checkpoint/saved").json()["saved"] is not None
        r_rest = client.post("/api/checkpoint/restore")
        assert r_rest.status_code == 200

        assert client.delete(f"/api/experiments/{exp_id}").status_code == 200
        server._experiments.clear()
        server.reload_persistence()
        assert all(e["id"] != exp_id for e in server._experiments)


def test_dropout_gradients_ece_val_loss_prune_and_meta_lr():
    import asyncio
    from micro_transformer import MicroTransformerLM, TransformerConfig, _softmax

    # 1. Exact analytical backward with inverted residual dropout (p=0.3, fixed seed)
    cfg = TransformerConfig(name="tiny", n_layers=1, d_model=12, n_heads=2, d_ff=20, lora_rank=2, dtype="float64")
    model = MicroTransformerLM(cfg, seed=11)
    rng = np.random.RandomState(5)
    for k in model.params:
        if "lora_B" in k:
            model.params[k] = rng.randn(*model.params[k].shape) * 0.2
    x = np.array([[65, 66, 67, 68]], dtype=np.int64)
    y = np.array([[66, 67, 68, 69]], dtype=np.int64)

    model.loss_and_grad(x, y, dropout_p=0.3, dropout_rng=np.random.RandomState(99))
    analytic = {k: v.copy() for k, v in model.grads.items()}

    def eval_l() -> float:
        logits = model.forward(x, dropout_p=0.3, dropout_rng=np.random.RandomState(99))
        p = _softmax(logits, axis=-1)
        return float(-np.log(np.clip(p[0, np.arange(4), y[0]], 1e-12, 1.0)).mean())

    eps = 1e-6
    for k in ("layers.0.attn.o_proj.weight", "layers.0.mlp.w_down", "layers.0.attn.q_proj.lora_A", "layers.0.norm2.weight"):
        arr = model.params[k]
        idx = tuple(rng.randint(0, s) for s in arr.shape)
        orig = arr[idx]
        arr[idx] = orig + eps
        lp = eval_l()
        arr[idx] = orig - eps
        lm = eval_l()
        arr[idx] = orig
        num = (lp - lm) / (2 * eps)
        an = analytic[k][idx]
        assert abs(num - an) < 1e-7 or abs(num - an) / (abs(num) + abs(an)) < 1e-4, f"{k}{idx}: {num} vs {an}"

    # 2. Honest update_param return value (meta_lr unsupported), real dropout/prune, held-out val split
    yml = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    yml["training"]["step_delay_ms"] = 0
    tr = NumpyTrainer(yml, preset="nano")
    assert tr.update_param("dropout", 0.2) is True
    assert tr.update_param("meta_lr", 0.01) is False
    assert "meta_lr" in tr.get_state()["unsupported_params"]

    for k in tr.model.params:
        if "lora_B" in k:
            tr.model.params[k].fill(0.01)
    pr = tr.prune_lora(0.05)
    assert pr["pruned"] > 0 and pr["total"] == 4096 and pr["sparsity"] > 0.0

    # Long text triggers held-out validation split (>= 6 chunks)
    long_text = (CORPORA["neuro_ai"]["text"] + "\n") * 3
    asyncio.run(tr.train_on_text(long_text, num_steps=3))
    st = tr.get_state()
    assert st["val_split_active"] is True and st["val_loss"] is not None and st["val_loss"] > 0.0


def test_launch_port_selection(monkeypatch):
    import socket
    import launch

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = int(sock.getsockname()[1])
    try:
        # Busy port by non-Neural-Sim app -> auto-picks next free port when not explicit
        picked, existing = launch.resolve_listen_port("127.0.0.1", busy_port, explicit=False, open_browser=False)
        assert existing is None and picked != busy_port

        # Explicit --port on busy port -> raises actionable RuntimeError
        try:
            launch.resolve_listen_port("127.0.0.1", busy_port, explicit=True, open_browser=True)
            raise AssertionError("Expected RuntimeError for explicit busy port")
        except RuntimeError as exc:
            assert str(busy_port) in str(exc)

        # Existing Neural-Sim instance -> returns existing_url when open_browser=True
        monkeypatch.setattr(launch, "_probe_existing_neural_sim", lambda h, p, timeout=0.4: {"status": "ok", "version": "2.0.0", "ws_clients": 1})
        picked2, existing2 = launch.resolve_listen_port("127.0.0.1", busy_port, explicit=False, open_browser=True)
        assert picked2 == busy_port and existing2 == f"http://127.0.0.1:{busy_port}"
    finally:
        sock.close()


def test_torch_backend_contract():
    """Verify trainer.Trainer & model_loader satisfy server.py/launch.py interface contracts (AST, no torch install)."""
    import ast

    tr_src = (ROOT / "trainer.py").read_text(encoding="utf-8")
    tr_ast = ast.parse(tr_src, filename="trainer.py")
    trainer_cls = next((n for n in tr_ast.body if isinstance(n, ast.ClassDef) and n.name == "Trainer"), None)
    assert trainer_cls is not None
    methods = {n.name: n for n in trainer_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    required_methods = {
        "__init__", "train_on_text", "infer", "update_param", "pause", "resume",
        "stop", "get_state", "compute_fisher", "snapshot_ewc",
    }
    assert required_methods.issubset(methods.keys()), f"Missing Trainer methods: {required_methods - set(methods)}"
    assert isinstance(methods["train_on_text"], ast.AsyncFunctionDef)
    assert isinstance(methods["infer"], ast.AsyncFunctionDef)
    # train_on_text must reset state.running in a finally block
    assert any(isinstance(n, ast.Try) and n.finalbody for n in ast.walk(methods["train_on_text"]))

    init_attrs = {
        n.targets[0].attr
        for n in ast.walk(methods["__init__"])
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
        and isinstance(n.targets[0].value, ast.Name) and n.targets[0].value.id == "self"
    }
    for attr in ("model", "tokenizer", "state", "on_metrics", "bio_gains_provider", "backend_name", "_dropout"):
        assert attr in init_attrs, f"Trainer.__init__ missing self.{attr}"

    # Verify model_loader exports used by launch.py
    ml_ast = ast.parse((ROOT / "model_loader.py").read_text(encoding="utf-8"), filename="model_loader.py")
    ml_fns = {n.name for n in ml_ast.body if isinstance(n, ast.FunctionDef)}
    assert {"load_model", "get_embedding_layer"}.issubset(ml_fns)


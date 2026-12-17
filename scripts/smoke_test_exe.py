"""
Standalone smoke test for the built Artemis.exe executable.

Copies the executable into a completely empty temporary directory (with zero
repository files beside it), launches it, verifies HTTP routes, JS/CSS MIME
types, offline Three.js assets, REST endpoints, WebSocket streaming, external
config.yaml override, and clean shutdown.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, headers, resp.read()


def _http_post_json(url: str, payload: dict, timeout: float = 20.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _dump_logs(log_path: Path) -> None:
    if log_path.is_file():
        print("--- executable output ---", file=sys.stderr)
        print(log_path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        print("--- end output ---", file=sys.stderr)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-Artemis-executable>", file=sys.stderr)
        return 2

    src_exe = Path(sys.argv[1]).resolve()
    if not src_exe.is_file():
        print(f"Executable not found: {src_exe}", file=sys.stderr)
        return 2

    from websockets.sync.client import connect as ws_connect

    tmp_dir = Path(tempfile.mkdtemp(prefix="neural-sim-smoke-"))
    log_path = tmp_dir / "server.log"
    proc: subprocess.Popen | None = None
    try:
        exe = tmp_dir / src_exe.name
        shutil.copy2(src_exe, exe)
        print(f"Testing isolated copy: {exe} ({exe.stat().st_size:,} bytes)")

        # 1. --version check
        ver = subprocess.run(
            [str(exe), "--version"],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert ver.returncode == 0, f"--version failed: {ver.stdout}\n{ver.stderr}"
        assert "ARTEMIS" in ver.stdout, f"Unexpected --version: {ver.stdout!r}"
        print(f"  --version: {ver.stdout.strip()}")

        # 2. External config.yaml override check (preset: nano) in isolated dir
        (tmp_dir / "config.yaml").write_text("runtime:\n  default_preset: nano\n", encoding="utf-8")

        port = _free_port()
        base = f"http://127.0.0.1:{port}"
        data_dir = tmp_dir / "data"
        env = dict(os.environ)
        env["NEURAL_SIM_DATA_DIR"] = str(data_dir)
        kwargs: dict = {"env": env}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        with open(log_path, "wb") as log_file:
            proc = subprocess.Popen(
                [str(exe), "--no-browser", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(tmp_dir),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                **kwargs,
            )

        # Wait for health
        deadline = time.monotonic() + 90.0
        health = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Executable exited early with code {proc.returncode}")
            try:
                code, _, body = _http_get(f"{base}/api/health", timeout=2.0)
                if code == 200:
                    health = json.loads(body.decode("utf-8"))
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(0.35)
        assert health is not None and health.get("status") == "ok", "Server failed to become healthy"
        assert health.get("backend") == "numpy-transformer", f"Unexpected backend: {health}"
        print(f"  /api/health: {health}")

        # 3. Pages & static assets + Windows-safe MIME types
        code, _, body = _http_get(f"{base}/")
        assert code == 200 and b"/static/vendor/three.module.min.js" in body and b"cdn.jsdelivr.net" not in body

        code, _, body = _http_get(f"{base}/observatory")
        assert code == 200 and b"NEURAL-SIM" in body and b"file-audio-local" in body

        code, _, body = _http_get(f"{base}/3d")
        assert code == 200 and b"/static/vendor/three.module.min.js" in body and b"cdn.jsdelivr.net" not in body

        code, _, body = _http_get(f"{base}/galaxy_5k.json")
        assert code == 200, f"/galaxy_5k.json returned {code}"
        gal = json.loads(body.decode("utf-8"))
        assert gal.get("meta", {}).get("total_indexed", 0) >= 1 and len(gal.get("files", [])) >= 1, "Empty galaxy JSON"

        code, _, _ = _http_get(f"{base}/dashboard_3d.html")
        assert code == 200

        code, _, body = _http_get(f"{base}/audio-dream-lab")
        assert code == 200 and b"fileInput" in body

        code, _, _ = _http_get(f"{base}/audio_dream_lab.html")
        assert code == 200

        js_routes = [
            "/session_validation.js",
            "/static/js/app.js",
            "/static/js/audio_input.js",
            "/static/js/brain3d.js",
            "/static/js/charts.js",
            "/static/js/dashboard_3d.js",
            "/static/js/engine.js",
            "/static/js/file_galaxy.js",
            "/static/js/file_galaxy_core.js",
            "/static/js/gamepad_core.js",
            "/static/js/gamepad_controls.js",
            "/static/js/sage_browser_monitor.js",
            "/static/js/world_manifests.js",
            "/static/js/world_textures.js",
            "/static/js/world_builders.js",
            "/static/js/world_manager.js",
            "/static/vendor/three.module.min.js",
            "/static/vendor/OrbitControls.js",
            "/static/vendor/addons/controls/PointerLockControls.js",
            "/static/vendor/addons/controls/OrbitControls.js",
            "/static/vendor/addons/postprocessing/EffectComposer.js",
            "/static/vendor/addons/postprocessing/RenderPass.js",
            "/static/vendor/addons/postprocessing/UnrealBloomPass.js",
            "/static/vendor/addons/postprocessing/Pass.js",
            "/static/vendor/addons/postprocessing/ShaderPass.js",
            "/static/vendor/addons/postprocessing/MaskPass.js",
            "/static/vendor/addons/shaders/CopyShader.js",
            "/static/vendor/addons/shaders/LuminosityHighPassShader.js",
        ]
        for route in js_routes:
            code, hdrs, _ = _http_get(f"{base}{route}")
            ctype = hdrs.get("content-type", "")
            assert code == 200 and "javascript" in ctype, f"{route}: status={code} content-type={ctype!r}"

        code, hdrs, _ = _http_get(f"{base}/static/css/observatory.css")
        assert code == 200 and "css" in hdrs.get("content-type", "")
        code, hdrs, _ = _http_get(f"{base}/static/css/dashboard_3d.css")
        assert code == 200 and "css" in hdrs.get("content-type", "")
        code, _, ico = _http_get(f"{base}/static/icons/neuralsim.ico")
        assert code == 200 and ico[:4] == b"\x00\x00\x01\x00", "Invalid ICO header"
        print(f"  Verified {len(js_routes)} JS modules + 2 CSS + ICO + HTML routes (all 200, valid MIME types)")

        # 3b. Native loopback File Galaxy v3 streaming scanner & local preview
        code, _, body = _http_get(f"{base}/api/galaxy/capabilities")
        caps = json.loads(body.decode("utf-8"))
        assert code == 200 and caps.get("local_scan") is True, f"capabilities: {caps}"
        scan_sample = tmp_dir / "galaxy_sample"
        scan_sample.mkdir()
        (scan_sample / "note.txt").write_text("hello-galaxy", encoding="utf-8")
        scan_req = urllib.request.Request(
            f"{base}/api/galaxy/scan-stream",
            data=json.dumps({"path": str(scan_sample), "max_stars": 100}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(scan_req, timeout=15) as resp:
            ndjson_lines = [json.loads(ln) for ln in resp.read().decode("utf-8").splitlines() if ln.strip()]
        assert ndjson_lines[0]["t"] == "meta" and ndjson_lines[-1]["t"] == "done"
        assert ndjson_lines[-1]["seen"] == 1 and ndjson_lines[-1]["bytes"] == 12
        rid = ndjson_lines[0]["root_id"]
        code, _, preview = _http_get(f"{base}/api/galaxy/local-file?root_id={rid}&rel=note.txt&max_bytes=5")
        assert code == 200 and preview == b"hello"
        try:
            _http_get(f"{base}/api/galaxy/local-file?root_id={rid}&rel=../config.yaml")
            raise AssertionError("Traversal unexpectedly succeeded")
        except urllib.error.HTTPError as he:
            assert he.code == 403
        print("  /api/galaxy/{capabilities,scan-stream,local-file} verified")

        # 4. REST API + external config override verification
        code, _, body = _http_get(f"{base}/api/status")
        status_data = json.loads(body.decode("utf-8"))
        assert code == 200 and status_data["bio"]["n_neurons"] == 1090
        preset_name = status_data["training"].get("preset")
        assert preset_name == "nano", f"External config.yaml override did not apply: preset={preset_name!r}"

        code, stim = _http_post_json(
            f"{base}/api/bio/stimulate",
            {"target": "frontal", "amplitude": 20.0, "duration_steps": 10},
        )
        assert code == 200 and stim.get("status") == "ok"

        code, insp = _http_post_json(f"{base}/api/inspect", {"text": "neural sim", "max_tokens": 12})
        assert code == 200 and insp.get("n_layers") == 2

        code, chat = _http_post_json(f"{base}/api/chat", {"prompt": "hi ", "max_tokens": 6})
        assert code == 200 and len(chat.get("tokens", [])) == 6

        code, _, body = _http_get(f"{base}/api/checkpoint/export")
        ckpt = json.loads(body.decode("utf-8"))
        assert code == 200 and "weights_npz_b64" in ckpt
        code, _ = _http_post_json(f"{base}/api/checkpoint/import", ckpt)
        assert code == 200

        code, _ = _http_post_json(f"{base}/api/model/reset", {})
        assert code == 200

        # Multipart dataset upload check (verifies python-multipart inside frozen exe)
        boundary = "----NeuralSimSmokeBoundary"
        mp_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="sample.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
            f"t,x,y\n0,1.0,2.0\n1,1.5,2.5\n2,2.0,3.0\n3,2.5,3.5\n"
            f"\r\n--{boundary}--\r\n"
        ).encode("utf-8")
        mp_req = urllib.request.Request(
            f"{base}/api/analyze-dataset?max_frames=10",
            data=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(mp_req, timeout=20.0) as mp_resp:
            ds = json.loads(mp_resp.read().decode("utf-8"))
            assert mp_resp.status == 200 and ds.get("status") == "ok", f"analyze-dataset: {ds}"
        print("  REST API endpoints, multipart upload & config.yaml override verified")

        # 5. WebSocket hello, audio_features, ping/pong, clear
        ws_url = f"ws://127.0.0.1:{port}/ws"
        with ws_connect(ws_url, open_timeout=10, close_timeout=5, max_size=16 * 1024 * 1024) as ws:
            hello = json.loads(ws.recv(timeout=10))
            assert hello.get("type") == "hello"
            assert hello["bio_state"]["n_neurons"] == 1090

            ws.send(json.dumps({
                "type": "audio_features",
                "active": True,
                "energy": 0.7,
                "low": 0.6,
                "mid": 0.5,
                "high": 0.4,
                "flux": 0.3,
                "activation": 0.8,
            }))
            ws.send(json.dumps({"type": "ping"}))
            got_pong = False
            for _ in range(15):
                msg = json.loads(ws.recv(timeout=10))
                if msg.get("type") == "pong":
                    got_pong = True
                    break
            assert got_pong, "Did not receive pong over WebSocket"
            ws.send(json.dumps({"type": "audio_features", "active": False}))
        print("  WebSocket /ws verified")

        # 6. Brief quick-demo training run
        code, demo = _http_post_json(
            f"{base}/api/train/quick-demo",
            {"corpus_id": "pattern_grammar", "num_steps": 12},
        )
        assert code == 200 and demo.get("status") in ("training_started", "started", "ok"), f"quick-demo: {demo}"
        time.sleep(1.5)
        code, _, _ = _http_get(f"{base}/api/health")
        assert code == 200
        _http_post_json(f"{base}/api/train/stop", {})
        print("  /api/train/quick-demo verified")

        # 7. Cross-origin CSRF block, experiment persistence & graceful loopback shutdown
        evil_req = urllib.request.Request(
            f"{base}/api/train",
            data=json.dumps({"text": "hello"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        try:
            urllib.request.urlopen(evil_req, timeout=5)
            raise AssertionError("Cross-origin POST /api/train unexpectedly succeeded")
        except urllib.error.HTTPError as he:
            assert he.code == 403, f"Expected 403 for cross-origin POST, got {he.code}"

        code, exp_res = _http_post_json(
            f"{base}/api/experiments",
            {"name": "smoke-run", "series": {"loss": [4.0, 2.5]}, "meta": {"preset": "nano"}},
        )
        assert code == 200 and exp_res.get("persisted") is True
        exp_file = data_dir / "experiments.json"
        assert exp_file.is_file() and "smoke-run" in exp_file.read_text(encoding="utf-8")

        if os.name == "nt":
            repo_root = Path(__file__).resolve().parent.parent
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            import galaxy_local
            assert galaxy_local.probe_win32_folder_dialog() is True, "Win32 COM IFileOpenDialog probe failed"
            print("  Win32 COM IFileOpenDialog probe verified")

        code, sd = _http_post_json(f"{base}/api/shutdown", {})
        assert code == 200 and sd.get("status") == "shutting_down"
        rc = proc.wait(timeout=15)
        assert rc == 0, f"Expected clean exit 0 from /api/shutdown, got {rc}"
        proc = None
        print("  CSRF 403, disk persistence & graceful /api/shutdown verified")

        print("ALL STANDALONE EXECUTABLE SMOKE CHECKS PASSED.")
        return 0
    except Exception:
        import traceback
        traceback.print_exc()
        _dump_logs(log_path)
        return 1
    finally:
        if proc is not None:
            _terminate_tree(proc)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for sage_browser.py — URL safety, CLI, mock-CDP lifecycle, REST/WS & proxy."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import websockets
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sage_browser as sb
import server


# Minimal valid-header JPEG payload for mock screencast/screenshot frames
FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"


class _FakeProc:
    def __init__(self) -> None:
        self.pid = 42424
        self._rc: Optional[int] = None
        self.terminated = False

    def poll(self) -> Optional[int]:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0

    def kill(self) -> None:
        self.terminated = True
        self._rc = -9

    def wait(self, timeout: float = 0.0) -> int:
        self._rc = 0 if self._rc is None else self._rc
        return self._rc


class _MockCDPServer:
    """In-process real WebSocket server emulating Chromium's flattened CDP protocol."""

    def __init__(self) -> None:
        self.commands: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = [{"id": 1, "url": "about:blank", "title": ""}]
        self.hist_idx = 0
        self.screencast_on = False
        self.acks: List[int] = []
        self.closed_browser = False
        self.url: str = ""
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_evt: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ws_conn: Any = None

    def start(self) -> str:
        self._thread.start()
        assert self._ready.wait(timeout=5.0), "Mock CDP server failed to start"
        return self.url

    def stop(self) -> None:
        if self._loop and self._stop_evt:
            self._loop.call_soon_threadsafe(self._stop_evt.set)
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_evt = asyncio.Event()
        async with websockets.serve(self._handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            self.url = f"ws://127.0.0.1:{port}/devtools/browser/mock-1"
            self._ready.set()
            await self._stop_evt.wait()

    async def _send_frame(self, ws: Any, frame_sid: int) -> None:
        await ws.send(json.dumps({
            "method": "Page.screencastFrame",
            "sessionId": "sess-1",
            "params": {
                "sessionId": frame_sid,
                "data": base64.b64encode(FAKE_JPEG).decode("ascii"),
                "metadata": {"deviceWidth": 1280, "deviceHeight": 720},
            },
        }))

    async def _handler(self, ws: Any) -> None:
        self._ws_conn = ws
        async for raw in ws:
            msg = json.loads(raw)
            self.commands.append(msg)
            cid = msg["id"]
            method = msg["method"]
            params = msg.get("params") or {}
            sid = msg.get("sessionId")
            result: Dict[str, Any] = {}

            if method == "Target.getTargets":
                result = {"targetInfos": [{"targetId": "tgt-1", "type": "page", "url": "about:blank"}]}
            elif method == "Target.attachToTarget":
                result = {"sessionId": "sess-1"}
            elif method == "Page.navigate":
                u = params["url"]
                title = "Sage Home" if u.startswith("data:text/html") else f"Title: {u}"
                new_id = len(self.history) + 1
                self.history = self.history[: self.hist_idx + 1] + [{"id": new_id, "url": u, "title": title}]
                self.hist_idx = len(self.history) - 1
                result = {"frameId": "f-1"}
            elif method == "Page.getNavigationHistory":
                result = {"currentIndex": self.hist_idx, "entries": self.history}
            elif method == "Page.navigateToHistoryEntry":
                eid = params["entryId"]
                for i, e in enumerate(self.history):
                    if e["id"] == eid:
                        self.hist_idx = i
                        break
            elif method == "Page.startScreencast":
                self.screencast_on = True
                await ws.send(json.dumps({"id": cid, "result": {}, **({"sessionId": sid} if sid else {})}))
                await self._send_frame(ws, 1)
                continue
            elif method == "Page.stopScreencast":
                self.screencast_on = False
            elif method == "Page.screencastFrameAck":
                self.acks.append(int(params["sessionId"]))
            elif method == "Page.captureScreenshot":
                payload = FAKE_PNG if params.get("format") == "png" else FAKE_JPEG
                result = {"data": base64.b64encode(payload).decode("ascii")}
            elif method == "Runtime.evaluate":
                expr = params.get("expression", "")
                if "data-sage-id=\"2\"" in expr:
                    result = {"result": {"value": {"x": 320, "y": 240, "w": 120, "h": 40}}}
                elif "data-sage-id=\"999\"" in expr:
                    result = {"result": {"value": None}}
                else:
                    cur = self.history[self.hist_idx]
                    result = {"result": {"value": {
                        "title": cur["title"],
                        "url": cur["url"],
                        "scroll_y": 0,
                        "scroll_height": 1400,
                        "viewport_width": 1280,
                        "viewport_height": 720,
                        "truncated": False,
                        "text": "Hello Sage from mock page",
                        "elements": [
                            {"id": 1, "tag": "input", "role": "searchbox", "label": "Search", "value": "", "x": 640, "y": 200, "w": 400, "h": 40, "visible": True},
                            {"id": 2, "tag": "a", "role": "link", "label": "Docs", "href": "https://example.com/docs", "x": 320, "y": 240, "w": 120, "h": 40, "visible": True},
                        ],
                    }}}
            elif method == "Browser.close":
                self.closed_browser = True

            resp: Dict[str, Any] = {"id": cid, "result": result}
            if sid:
                resp["sessionId"] = sid
            await ws.send(json.dumps(resp))


# ---------------------------------------------------------------------------
# Pure helpers & CLI validation
# ---------------------------------------------------------------------------

def test_normalize_url_and_scheme_blocking():
    assert sb.normalize_url("") == sb.HOME_URL
    assert sb.normalize_url("home") == sb.HOME_URL
    assert sb.normalize_url("sage://home") == sb.HOME_URL
    assert sb.normalize_url("about:blank") == "about:blank"
    assert sb.normalize_url("https://example.com/a?b=1") == "https://example.com/a?b=1"
    assert sb.normalize_url("github.com/flrtemis") == "https://github.com/flrtemis"
    assert sb.normalize_url("127.0.0.1:7860") == "http://127.0.0.1:7860"
    assert sb.normalize_url("localhost:3000/app") == "http://localhost:3000/app"
    assert sb.normalize_url("example.com:8443/docs") == "https://example.com:8443/docs"
    assert sb.normalize_url("what is neural sim") == "https://duckduckgo.com/?q=what+is+neural+sim"

    for blocked in (
        "file:///C:/Windows/win.ini",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "javascript:123",
        "chrome://settings",
        "edge://flags",
        "data:text/html,<script>alert(1)</script>",
        "view-source:https://example.com",
    ):
        with pytest.raises(ValueError):
            sb.normalize_url(blocked)


def test_validate_external_upstream():
    assert sb.validate_external_upstream("") is None
    assert sb.validate_external_upstream("http://127.0.0.1:9095/") == "http://127.0.0.1:9095"
    assert sb.validate_external_upstream("http://localhost:9095") == "http://localhost:9095"
    for bad in ("https://127.0.0.1:9095", "http://example.com:9095", "http://127.0.0.1", "http://192.168.1.5:9095"):
        with pytest.raises(ValueError):
            sb.validate_external_upstream(bad)


def test_cli_rejects_port_8000_and_unflagged_remote():
    with pytest.raises(SystemExit) as exc:
        sb.parse_args(["--port", "8000"])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        sb.parse_args(["--host", "0.0.0.0"])
    assert exc2.value.code == 2

    args = sb.parse_args(["--host", "0.0.0.0", "--port", "9096", "--allow-remote"])
    assert args.port == 9096
    assert args.allow_remote is True


# ---------------------------------------------------------------------------
# Full REST + WebSocket + CDP lifecycle
# ---------------------------------------------------------------------------

def test_browser_lifecycle_rest_and_ws_stream(tmp_path: Path):
    cdp = _MockCDPServer()
    ws_url = cdp.start()
    procs: List[_FakeProc] = []
    captured_args: List[List[str]] = []

    def _launcher(args: List[str], profile: Path):
        captured_args.append(list(args))
        profile.mkdir(parents=True, exist_ok=True)
        p = _FakeProc()
        procs.append(p)
        return p, ws_url

    mgr = sb.SageBrowserManager(
        data_dir_provider=lambda: tmp_path,
        process_launcher=_launcher,
    )
    app = FastAPI()
    app.include_router(sb.create_browser_router(
        mgr,
        is_enabled=lambda: True,
        is_request_allowed=lambda _r: True,
        is_ws_allowed=lambda _w: True,
    ))

    try:
        with TestClient(app) as client:
            # Standby initially (0 idle browser process)
            st = client.get("/api/browser/status").json()
            assert st["enabled"] is True
            assert st["available"] is True
            assert st["running"] is False
            assert len(procs) == 0

            # GET screenshot/text and standby pointer move must NOT auto-spawn the browser
            assert client.get("/api/browser/screenshot").status_code == 503
            assert client.get("/api/browser/text").status_code == 503
            assert client.post("/api/browser/mouse", json={"event": "move", "x": 50, "y": 50}).status_code == 200
            assert len(procs) == 0

            # Start opens sage://home in an isolated profile with --headless=new and NO remote-allow-origins=*
            started = client.post("/api/browser/start", json={}).json()
            assert started["running"] is True
            assert started["url"] == sb.HOME_URL
            assert len(procs) == 1
            assert "--headless=new" in captured_args[0]
            assert f"--user-data-dir={tmp_path / 'sage_browser_profile'}" in captured_args[0]
            assert not any("remote-allow-origins=*" in a for a in captured_args[0])

            # Navigate + back/forward + blocked scheme
            nav = client.post("/api/browser/navigate", json={"url": "https://example.com"}).json()
            assert nav["url"] == "https://example.com"
            assert nav["can_go_back"] is True

            assert client.post("/api/browser/navigate", json={"url": "file:///etc/passwd"}).status_code == 400

            back = client.post("/api/browser/back").json()
            assert back["url"] == sb.HOME_URL
            assert back["can_go_forward"] is True

            fwd = client.post("/api/browser/forward").json()
            assert fwd["url"] == "https://example.com"

            # Dual semantic view + element_id click + missing element 404
            sem = client.get("/api/browser/text").json()
            assert "Hello Sage" in sem["text"]
            assert len(sem["elements"]) == 2

            clk = client.post("/api/browser/click", json={"element_id": 2})
            assert clk.status_code == 200
            assert clk.json() == {"ok": True, "x": 320.0, "y": 240.0}
            assert client.post("/api/browser/click", json={"element_id": 999}).status_code == 404

            # Type with clear + submit, scroll, screenshot jpeg & png
            assert client.post("/api/browser/type", json={"text": "neural", "clear": True, "submit": True}).status_code == 200
            assert any(c["method"] == "Input.insertText" and c["params"]["text"] == "neural" for c in cdp.commands)
            assert client.post("/api/browser/scroll", json={"delta_y": 300}).status_code == 200
            assert client.get("/api/browser/screenshot").content == FAKE_JPEG
            assert client.get("/api/browser/screenshot?format=png").content == FAKE_PNG

            # Live WebSocket stream receives initial state + binary JPEG + acks CDP frame + forwards input
            with client.websocket_connect("/ws/browser") as ws:
                first_txt = json.loads(ws.receive_text())
                assert first_txt["type"] == "state"
                assert first_txt["running"] is True
                frame = ws.receive_bytes()
                assert frame == FAKE_JPEG
                ws.send_text(json.dumps({"type": "mouse", "event": "move", "x": 100, "y": 120}))
                ws.send_text(json.dumps({"type": "insert_text", "text": "hi"}))
                time.sleep(0.08)

            # Give WS disconnect cleanup a moment to stop screencast
            time.sleep(0.1)
            assert 1 in cdp.acks
            assert cdp.screencast_on is False
            assert any(c["method"] == "Input.dispatchMouseEvent" and c["params"]["type"] == "mouseMoved" for c in cdp.commands)

            # Stop shuts down gracefully
            stopped = client.post("/api/browser/stop").json()
            assert stopped["running"] is False
            assert stopped["url"] == sb.HOME_URL
            assert cdp.closed_browser is True
            assert procs[0].terminated is True
    finally:
        cdp.stop()


# ---------------------------------------------------------------------------
# Security gating inside server.py (loopback-only)
# ---------------------------------------------------------------------------

def test_server_browser_routes_block_non_loopback(monkeypatch):
    monkeypatch.setattr(server, "_bind_host", "0.0.0.0")
    monkeypatch.delenv("NEURAL_SIM_LOCAL_SCAN", raising=False)
    with TestClient(server.app) as client:
        # GET /status returns HTTP 200 with enabled=False (no console 403 noise, no profile path leak)
        r = client.get("/api/browser/status")
        assert r.status_code == 200
        body = r.json()
        assert body["enabled"] is False
        assert body["available"] is False
        assert body["profile_dir"] == ""

        # Mutating / read-content routes return 403
        assert client.post("/api/browser/start", json={}).status_code == 403
        assert client.post("/api/browser/navigate", json={"url": "https://example.com"}).status_code == 403
        assert client.get("/api/browser/text").status_code == 403
        assert client.get("/api/browser/screenshot").status_code == 403

    # Even on 127.0.0.1, proxied requests carrying X-Forwarded-For are blocked
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    with TestClient(server.app) as client:
        r = client.get("/api/browser/status", headers={"X-Forwarded-For": "203.0.113.5"})
        assert r.status_code == 200 and r.json()["enabled"] is False
        assert client.post("/api/browser/start", json={}, headers={"X-Forwarded-For": "203.0.113.5"}).status_code == 403


def test_standalone_app_health_and_csrf_guard(tmp_path: Path):
    standalone = sb.create_standalone_app(data_dir=tmp_path)
    with TestClient(standalone) as client:
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["ok"] is True
        assert h.json()["mode"] == "standalone"
        # External browser origin blocked on POST and preflight OPTIONS
        assert client.post("/api/browser/start", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
        assert client.options("/api/browser/start", headers={"Origin": "https://evil.example"}).status_code == 403
        # Same-loopback origin allowed on preflight OPTIONS
        ok = client.options("/api/browser/start", headers={"Origin": "http://127.0.0.1:7860"})
        assert ok.status_code == 204
        assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:7860"


def test_external_upstream_offline_status_is_graceful(tmp_path: Path):
    mgr = sb.SageBrowserManager(data_dir_provider=lambda: tmp_path)
    app = FastAPI()
    app.include_router(sb.create_browser_router(
        mgr,
        is_enabled=lambda: True,
        is_request_allowed=lambda _r: True,
        is_ws_allowed=lambda _w: True,
        upstream_url="http://127.0.0.1:19999",
    ))
    with TestClient(app) as client:
        st = client.get("/api/browser/status").json()
        assert st["enabled"] is True
        assert st["available"] is False
        assert st["mode"] == "external"


def test_cdp_handshake_failure_returns_503_and_cleans_up(tmp_path: Path):
    proc = _FakeProc()
    proc._rc = 1  # Already exited -> retry loop exits immediately

    mgr = sb.SageBrowserManager(
        data_dir_provider=lambda: tmp_path,
        process_launcher=lambda _args, _prof: (proc, "ws://127.0.0.1:19998/devtools/browser/dead"),
    )
    app = FastAPI()
    app.include_router(sb.create_browser_router(
        mgr,
        is_enabled=lambda: True,
        is_request_allowed=lambda _r: True,
        is_ws_allowed=lambda _w: True,
    ))
    with TestClient(app) as client:
        r = client.post("/api/browser/start", json={})
        assert r.status_code == 503
        assert "CDP handshake failed" in r.json()["detail"]
        assert client.get("/api/browser/status").json()["running"] is False


def test_launch_args_stay_minimal(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SAGE_BROWSER_MUTE", raising=False)
    monkeypatch.delenv("SAGE_BROWSER_SOFTWARE_GL", raising=False)
    monkeypatch.delenv("SAGE_BROWSER_NO_SANDBOX", raising=False)
    mgr = sb.SageBrowserManager(data_dir_provider=lambda: tmp_path)
    args = mgr._build_launch_args("msedge.exe", tmp_path / "prof")
    assert args == [
        "msedge.exe",
        "--headless=new",
        "--remote-debugging-port=0",
        f"--user-data-dir={tmp_path / 'prof'}",
        "--no-first-run",
        "--no-default-browser-check",
        "about:blank",
    ]
    assert not any(a.startswith("--disable-features") for a in args)


def test_reader_and_media_channels_and_privacy(tmp_path: Path):
    import http.server
    import socketserver
    import struct
    import threading

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = (
                b"<html><head><title>Sage Test Doc</title><style>body{color:red}</style></head>"
                b"<body><h1>Hello Sage</h1><p>Read <a href='/next'>Next Page</a>.</p>"
                b"<script>window.bad=1;</script></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    try:
        mgr = sb.SageBrowserManager(data_dir_provider=lambda: tmp_path)
        app = FastAPI()
        app.include_router(sb.create_browser_router(
            mgr,
            is_enabled=lambda: True,
            is_request_allowed=lambda _r: True,
            is_ws_allowed=lambda _w: True,
        ))
        with TestClient(app) as client:
            # Offline reader home
            home = client.post("/api/browser/reader", json={"url": "sage://home"}).json()
            assert home["engine"] == "reader"
            assert "SAGE MONITOR" in home["text"]
            assert len(home["links"]) >= 2

            # Loopback HTML fetch + numbered link extraction + script/style stripping
            pg = client.post("/api/browser/reader", json={"url": f"http://127.0.0.1:{port}/", "prefer_lynx": False}).json()
            assert pg["title"] == "Sage Test Doc"
            assert "# Hello Sage" in pg["text"]
            assert "window.bad" not in pg["text"]
            assert "color:red" not in pg["text"]
            assert pg["links"] == [{"id": 1, "label": "Next Page", "url": f"http://127.0.0.1:{port}/next"}]

            # Blocked schemes & recursive fetch
            assert client.post("/api/browser/reader", json={"url": "file:///etc/passwd"}).status_code == 400
            assert client.post("/api/browser/reader", json={"url": "javascript:alert(1)"}).status_code == 400
            assert client.post("/api/browser/reader", json={"url": "http://127.0.0.1:7860/api/browser/status"}).status_code == 400

            # Media channel: local WAV + Range 206 + snapshot + text + invalid token/ext
            wav_file = tmp_path / "sample.wav"
            pcm = b"\x00\x00" * 400
            wav_bytes = (
                b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
                + b"data" + struct.pack("<I", len(pcm)) + pcm
            )
            wav_file.write_bytes(wav_bytes)
            bad_file = tmp_path / "secret.txt"
            bad_file.write_text("nope", encoding="utf-8")

            assert client.post("/api/browser/media/load", json={"url": str(bad_file)}).status_code == 400
            assert client.post("/api/browser/media/load", json={"url": "javascript:1"}).status_code == 400
            assert client.get("/api/browser/media/stream?token=doesnotexist123").status_code == 404

            res = client.post("/api/browser/media/load", json={"url": str(wav_file)}).json()
            item = res["item"]
            assert item["engine"] == "file"
            assert item["is_audio_only"] is True

            full = client.get(item["stream_url"])
            assert full.status_code == 200
            assert full.content == wav_bytes

            part = client.get(item["stream_url"], headers={"Range": "bytes=0-11"})
            assert part.status_code == 206
            assert part.content == b"RIFF" + wav_bytes[4:8] + b"WAVE"
            assert part.headers["content-range"] == f"bytes 0-11/{len(wav_bytes)}"

            # Snapshot round-trip
            assert client.post("/api/browser/media/snapshot", content=b"notjpeg").status_code == 400
            fake_jpg = b"\xff\xd8\xff\xe0testjpeg"
            assert client.post("/api/browser/media/snapshot", content=fake_jpg).status_code == 200
            got_jpg = client.get("/api/browser/media/snapshot")
            assert got_jpg.status_code == 200
            assert got_jpg.content == fake_jpg

            mt = client.get("/api/browser/media/text").json()
            assert "sample" in mt["title"]

            stopped = client.post("/api/browser/media/stop").json()
            assert stopped["active"] is None
            assert client.get("/api/browser/media/snapshot").status_code == 404

        # Privacy when disabled (non-loopback)
        app_off = FastAPI()
        app_off.include_router(sb.create_browser_router(
            mgr,
            is_enabled=lambda: False,
            is_request_allowed=lambda _r: False,
            is_ws_allowed=lambda _w: False,
        ))
        with TestClient(app_off) as c_off:
            ms = c_off.get("/api/browser/media/status").json()
            assert ms["enabled"] is False
            assert ms["active"] is None
            assert all(v is False for v in ms["tools"].values())
            assert c_off.post("/api/browser/reader", json={"url": "sage://home"}).status_code == 403
            assert c_off.post("/api/browser/media/load", json={"url": str(wav_file)}).status_code == 403
    finally:
        httpd.shutdown()


def test_cdp_timeouts_return_504_with_stderr(tmp_path: Path, monkeypatch):
    mgr = sb.SageBrowserManager(data_dir_provider=lambda: tmp_path)
    mgr._running = True
    mgr._session_id = "sess-timeout"
    mgr._stderr_tail = ["mock edge stderr line"]

    async def _slow_cdp(*_args, **_kwargs):
        raise asyncio.TimeoutError()

    monkeypatch.setattr(mgr, "_page_cdp", _slow_cdp)

    app = FastAPI()
    app.include_router(sb.create_browser_router(
        mgr,
        is_enabled=lambda: True,
        is_request_allowed=lambda _r: True,
        is_ws_allowed=lambda _w: True,
    ))
    with TestClient(app) as client:
        r_nav = client.post("/api/browser/navigate", json={"url": "http://127.0.0.1:7860/audio-dream-lab"})
        assert r_nav.status_code == 504
        assert "mock edge stderr line" in r_nav.json()["detail"]

        r_txt = client.get("/api/browser/text")
        assert r_txt.status_code == 504
        assert "mock edge stderr line" in r_txt.json()["detail"]

        r_shot = client.get("/api/browser/screenshot")
        assert r_shot.status_code == 504
        assert "mock edge stderr line" in r_shot.json()["detail"]

        # Reset flags so TestClient shutdown doesn't wait on a fake CDP socket.
        mgr._running = False
        mgr._session_id = None


def test_discover_media_tools_app_dir_and_prefer_mpv_exe(tmp_path: Path, monkeypatch):
    import sage_monitor_channels as smc

    app_dir = tmp_path / "artemis"
    tools_dir = app_dir / "tools"
    tools_dir.mkdir(parents=True)
    for var in ("SAGE_MPV_BIN", "SAGE_YTDLP_BIN", "SAGE_FFMPEG_BIN", "SAGE_LYNX_BIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(smc.shutil, "which", lambda _n: None)
    monkeypatch.setattr(smc, "_extra_win_search_dirs", lambda: [])
    monkeypatch.setattr(smc, "_search_winget_packages", lambda _n, _e: None)
    monkeypatch.setattr(smc, "_app_search_dirs", lambda: [app_dir, tools_dir])
    monkeypatch.setattr(smc.sys, "frozen", True, raising=False)

    exe_suffix = ".exe" if sys.platform == "win32" else ""
    yt = app_dir / f"yt-dlp{exe_suffix}"
    ff = tools_dir / f"ffmpeg{exe_suffix}"
    mpv_bin = app_dir / f"mpv{exe_suffix}"
    yt.write_bytes(b"")
    ff.write_bytes(b"")
    mpv_bin.write_bytes(b"")

    smc.clear_tool_cache()
    found = smc.discover_media_tools()
    assert found["ytdlp"] == str(yt)
    assert found["ffmpeg"] == str(ff)
    assert found["mpv"] == str(mpv_bin)
    assert found["lynx"] is None

    # Subsequent calls reuse the TTL cache without rescanning disk until cleared.
    calls = 0
    orig_find = smc._find_cli

    def _counting_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_find(*args, **kwargs)

    monkeypatch.setattr(smc, "_find_cli", _counting_find)
    assert smc.discover_media_tools()["mpv"] == str(mpv_bin)
    assert calls == 0
    smc.clear_tool_cache()
    assert smc.discover_media_tools()["mpv"] == str(mpv_bin)
    assert calls > 0
    smc.clear_tool_cache()

    # Prefer mpv.exe over mpv.com on Windows so killing the handle reaps mpv directly.
    mpv_com = tmp_path / "mpv.com"
    mpv_exe = tmp_path / "mpv.exe"
    mpv_com.write_bytes(b"")
    mpv_exe.write_bytes(b"")
    monkeypatch.setattr(smc.sys, "platform", "win32")
    assert smc._prefer_exe_over_com(str(mpv_com), "mpv") == str(mpv_exe)


def test_dynamic_media_routing_youtube_hls_mpv_and_html(tmp_path: Path, monkeypatch):
    import http.server
    import socketserver
    import subprocess as _sp
    import sage_monitor_channels as smc

    def _fake_run_with(payload: Dict[str, Any], rc: int = 0, stderr: str = ""):
        def _run(cmd, **_kwargs):
            return _sp.CompletedProcess(
                cmd,
                rc,
                stdout=json.dumps(payload).encode("utf-8"),
                stderr=stderr.encode("utf-8"),
            )
        return _run

    # 1. Split avc1 + m4a with ffmpeg + mpv -> ffmpeg_mux (video/mp4), preserves both headers
    media = smc.SageMediaManager()
    monkeypatch.setattr(
        smc,
        "discover_media_tools",
        lambda: {"ytdlp": "/bin/yt-dlp", "ffmpeg": "/bin/ffmpeg", "mpv": "/bin/mpv", "lynx": None},
    )
    split_mp4 = {
        "title": "Test 1080p",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "duration": 125,
        "requested_formats": [
            {"url": "https://cdn.example/v.mp4", "vcodec": "avc1.640028", "acodec": "none", "http_headers": {"User-Agent": "UA-V", "Cookie": "c=1"}},
            {"url": "https://cdn.example/a.m4a", "vcodec": "none", "acodec": "mp4a.40.2", "http_headers": {"User-Agent": "UA-A", "Referer": "https://www.youtube.com/"}},
        ],
    }
    monkeypatch.setattr(smc.subprocess, "run", _fake_run_with(split_mp4))
    pub = media.load_blocking("https://youtu.be/abc123", fetch_transcript=False)
    assert pub["kind"] == "ffmpeg_mux"
    assert pub["mime"] == "video/mp4"
    assert pub["seekable"] is False
    assert pub["has_fallback"] is True
    item = media.get_item(pub["token"])
    assert item is not None
    assert item.http_headers["Cookie"] == "c=1"
    assert item.audio_http_headers["Referer"] == "https://www.youtube.com/"
    assert item.fallback_modes == ["ffmpeg_transcode", "mpv_pipe"]

    ff_cmd, ff_mime = smc._build_ffmpeg_cmd("/bin/ffmpeg", item, "ffmpeg_mux", start_sec=12.5)
    assert ff_mime == "video/mp4"
    assert ff_cmd.count("-headers") == 2
    assert ff_cmd.count("-ss") == 2
    assert "Cookie: c=1\r\n" in ff_cmd
    assert "Referer: https://www.youtube.com/\r\n" in ff_cmd

    mpv_cmd, mpv_mime = smc._build_mpv_pipe_cmd("/bin/mpv", item, log_path="/tmp/m.log", start_sec=12.5, ytdlp_bin="/bin/yt-dlp")
    assert mpv_mime == "video/mp4"
    assert "--no-config" in mpv_cmd and "--really-quiet" in mpv_cmd
    assert "--of=mp4" in mpv_cmd and "--o=-" in mpv_cmd
    assert "--ofopts-add=movflags=frag_keyframe+empty_moov+default_base_moof" in mpv_cmd
    assert "--log-file=/tmp/m.log" in mpv_cmd
    assert "--start=12.50" in mpv_cmd
    assert "--script-opts-add=ytdl_hook-ytdl_path=/bin/yt-dlp" in mpv_cmd
    assert mpv_cmd[-2:] == ["--", "https://www.youtube.com/watch?v=abc123"]

    # 2. Explicit engine="mpv" promotes mpv_pipe while keeping yt-dlp metadata & ffmpeg fallback
    pub_mpv = media.load_blocking("https://youtu.be/abc123", fetch_transcript=False, engine="mpv")
    assert pub_mpv["kind"] == "mpv_pipe"
    assert pub_mpv["engine"] == "yt-dlp+mpv"
    assert pub_mpv["title"] == "Test 1080p"
    assert pub_mpv["duration"] == 125.0
    assert "ffmpeg_mux" in media.get_item(pub_mpv["token"]).fallback_modes

    # 3. Split vp9 + opus -> video/webm lossless remux
    split_webm = {
        "title": "VP9 Clip",
        "webpage_url": "https://www.youtube.com/watch?v=vp9",
        "requested_formats": [
            {"url": "https://cdn.example/v.webm", "vcodec": "vp9", "acodec": "none"},
            {"url": "https://cdn.example/a.webm", "vcodec": "none", "acodec": "opus"},
        ],
    }
    monkeypatch.setattr(smc.subprocess, "run", _fake_run_with(split_webm))
    pub_webm = media.load_blocking("https://youtu.be/vp9", fetch_transcript=False)
    assert pub_webm["kind"] == "ffmpeg_mux"
    assert pub_webm["mime"] == "video/webm"
    wb_cmd, wb_mime = smc._build_ffmpeg_cmd("/bin/ffmpeg", media.get_item(pub_webm["token"]), "ffmpeg_mux")
    assert wb_mime == "video/webm" and "-f" in wb_cmd and "webm" in wb_cmd

    # 4. HLS m3u8_native must never be raw-proxied as remote
    hls_info = {
        "title": "Live HLS",
        "webpage_url": "https://www.youtube.com/watch?v=live1",
        "url": "https://cdn.example/manifest.m3u8",
        "ext": "mp4",
        "protocol": "m3u8_native",
        "vcodec": "avc1",
        "acodec": "mp4a",
    }
    monkeypatch.setattr(smc.subprocess, "run", _fake_run_with(hls_info))
    pub_hls = media.load_blocking("https://youtu.be/live1", fetch_transcript=False)
    assert pub_hls["kind"] == "ffmpeg_remux"

    # Without ffmpeg (mpv only), HLS routes to mpv_pipe
    monkeypatch.setattr(
        smc,
        "discover_media_tools",
        lambda: {"ytdlp": "/bin/yt-dlp", "ffmpeg": None, "mpv": "/bin/mpv", "lynx": None},
    )
    pub_hls_mpv = media.load_blocking("https://youtu.be/live1", fetch_transcript=False)
    assert pub_hls_mpv["kind"] == "mpv_pipe"

    # 5. Split without ffmpeg falls back to non-HLS formats[] and preserves http_headers
    split_with_prog = {
        "title": "Fallback Prog",
        "webpage_url": "https://www.youtube.com/watch?v=prog1",
        "http_headers": {"User-Agent": "TopUA"},
        "requested_formats": [
            {"url": "https://cdn.example/v.mp4", "vcodec": "avc1", "acodec": "none"},
            {"url": "https://cdn.example/a.m4a", "vcodec": "none", "acodec": "mp4a"},
        ],
        "formats": [
            {"url": "https://cdn.example/p360.mp4", "ext": "mp4", "protocol": "https", "vcodec": "avc1", "acodec": "mp4a", "http_headers": {"X-Tok": "keep"}},
            {"url": "https://cdn.example/hls.m3u8", "ext": "mp4", "protocol": "m3u8_native", "vcodec": "avc1", "acodec": "mp4a"},
        ],
    }
    monkeypatch.setattr(smc.subprocess, "run", _fake_run_with(split_with_prog))
    pub_prog = media.load_blocking("https://youtu.be/prog1", fetch_transcript=False)
    assert pub_prog["kind"] == "remote"
    assert media.get_item(pub_prog["token"]).remote_url == "https://cdn.example/p360.mp4"
    assert media.get_item(pub_prog["token"]).http_headers == {"X-Tok": "keep"}

    # 6. yt-dlp missing with mpv present -> falls back directly to mpv_pipe
    monkeypatch.setattr(
        smc,
        "discover_media_tools",
        lambda: {"ytdlp": None, "ffmpeg": None, "mpv": "/bin/mpv", "lynx": None},
    )
    pub_no_yt = media.load_blocking("https://youtu.be/xyz", fetch_transcript=False)
    assert pub_no_yt["kind"] == "mpv_pipe"
    assert pub_no_yt["engine"] == "mpv"

    # Direct .m3u8 with only mpv -> mpv_pipe
    pub_m3u8 = media.load_blocking("https://streams.example/live/index.m3u8", fetch_transcript=False)
    assert pub_m3u8["kind"] == "mpv_pipe"

    # 7. Non-media HTML page on arbitrary host -> HTTP 415 so UI routes to Reader/Web
    class _HtmlOnly(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"<html><body>Hello world</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _HtmlOnly)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        mgr = sb.SageBrowserManager(data_dir_provider=lambda: tmp_path)
        app = FastAPI()
        app.include_router(sb.create_browser_router(
            mgr,
            is_enabled=lambda: True,
            is_request_allowed=lambda _r: True,
            is_ws_allowed=lambda _w: True,
        ))
        with TestClient(app) as client:
            r = client.post("/api/browser/media/load", json={"url": f"http://127.0.0.1:{port}/article"})
            assert r.status_code == 415
    finally:
        httpd.shutdown()


def test_stream_first_chunk_peek_auto_fallback_and_502(tmp_path: Path, monkeypatch):
    import sage_monitor_channels as smc

    fail_py = tmp_path / "fail.py"
    fail_py.write_text("import sys; sys.stderr.write('boom-codec\\n'); sys.exit(1)\n", encoding="utf-8")
    ok_py = tmp_path / "ok.py"
    ok_py.write_text("import sys; sys.stdout.buffer.write(b'\\x00\\x00\\x00\\x18ftypmp42DATA'); sys.stdout.buffer.flush()\n", encoding="utf-8")

    monkeypatch.setattr(
        smc,
        "discover_media_tools",
        lambda: {"ytdlp": None, "ffmpeg": "/bin/ffmpeg", "mpv": "/bin/mpv", "lynx": None},
    )

    media = smc.SageMediaManager()
    app = FastAPI()
    smc.register_channel_routes(
        app.router,
        media=media,
        normalize_fn=sb.normalize_url,
        is_enabled=lambda: True,
        is_request_allowed=lambda _r: True,
        require_access=lambda _r: None,
        broadcast_fn=lambda _m: None,
    )

    # Primary ffmpeg fails with stderr, auto-falls back to mpv_pipe which emits bytes
    monkeypatch.setattr(smc, "_build_ffmpeg_cmd", lambda *_a, **_kw: ([sys.executable, "-u", str(fail_py)], "video/mp4"))
    monkeypatch.setattr(smc, "_build_mpv_pipe_cmd", lambda *_a, **_kw: ([sys.executable, "-u", str(ok_py)], "video/mp4"))

    item = media._register(smc.MediaItem(
        token="tok_fallback_ok_1234",
        kind="ffmpeg_remux",
        source_url="https://streams.example/a.m3u8",
        remote_url="https://streams.example/a.m3u8",
        title="Stream A",
        mime="video/mp4",
        engine="ffmpeg",
        fallback_modes=["mpv_pipe"],
    ))
    with TestClient(app) as client:
        r = client.get(item.to_public()["stream_url"])
        assert r.status_code == 200
        assert r.content == b"\x00\x00\x00\x18ftypmp42DATA"
        assert r.headers.get("x-sage-engine") == "mpv"
        assert item.kind == "mpv_pipe"
        assert "boom-codec" in item.last_error

        # Fallback endpoint reports exhausted (409) now
        fb = client.post("/api/browser/media/fallback", json={"token": item.token})
        assert fb.status_code == 409
        assert "boom-codec" in fb.json()["detail"]

        # Invalid mode rejected with 400
        bad = client.get(f"{item.to_public()['stream_url']}&mode=exec_shell")
        assert bad.status_code == 400

        # When every engine fails before producing bytes, return 502 with stderr (never empty 200)
        monkeypatch.setattr(smc, "_build_mpv_pipe_cmd", lambda *_a, **_kw: ([sys.executable, "-u", str(fail_py)], "video/mp4"))
        item2 = media._register(smc.MediaItem(
            token="tok_fallback_fail_56",
            kind="ffmpeg_remux",
            source_url="https://streams.example/b.m3u8",
            remote_url="https://streams.example/b.m3u8",
            title="Stream B",
            mime="video/mp4",
            engine="ffmpeg",
            fallback_modes=["mpv_pipe"],
        ))
        r2 = client.get(item2.to_public()["stream_url"])
        assert r2.status_code == 502
        assert "boom-codec" in r2.json()["detail"]



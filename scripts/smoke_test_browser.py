#!/usr/bin/env python3
"""
Real headless browser end-to-end smoke test for Neural-Sim v2.

Runs Microsoft Edge (preinstalled on Windows / GitHub Actions windows-latest)
or Chromium via Playwright against a live Neural-Sim server (or an isolated
copy of Artemis.exe), verifying:
  - /               : Observatory boots, WebSocket connects, tabs switch, runtime badge renders
  - /audio-dream-lab: Audio Dream Lab boots with zero errors
  - /3d             : 3D Command Center + File Galaxy v3 loads, opens File Galaxy,
                      renders stars, switches layout & color mode, exercises native
                      loopback streaming scan via the real UI, checks engine HUD,
                      and exits cleanly without trapping the user.
  - Second /3d pass : Launches with --enable-unsafe-webgpu to exercise Dawn WGSL
                      compilation or confirm clean automatic fallback to WebGL2.

Note: Headless CI runners lack a discrete physical GPU and use SwiftShader/WARP
software rendering; physical GPU driver & 350k+ star FPS testing still requires
a real PC with a GPU.
"""

from __future__ import annotations

import argparse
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


def _wait_health(base: str, proc: subprocess.Popen, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.35)
    raise RuntimeError("Server did not become healthy in time")


def _sb_call(
    base: str,
    opener: urllib.request.OpenerDirector,
    method: str,
    path: str,
    body: dict | None = None,
    timeout: float = 30.0,
) -> bytes:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        dt = time.monotonic() - t0
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code} after {dt:.1f}s: {detail}") from exc
    except (TimeoutError, socket.timeout) as exc:
        dt = time.monotonic() - t0
        raise RuntimeError(f"{method} {path} timed out after {dt:.1f}s (limit {timeout:.1f}s)") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            dt = time.monotonic() - t0
            raise RuntimeError(f"{method} {path} timed out after {dt:.1f}s (limit {timeout:.1f}s)") from exc
        raise


def _run_sage_web_suite(base: str) -> None:
    """Exercise Sage's isolated CDP WEB browser alone after Playwright's Edge closes.

    Running two SwiftShader software-GL Edge instances concurrently (3D Three.js +
    UnrealBloomPass plus Page.startScreencast) saturates CPU-only CI runners and
    can contend on Windows Edge's named pipes. Pass 1 covers the 3D toolbar, READER,
    and MEDIA channels inside Playwright; this pass verifies the full WEB lifecycle
    with client timeouts strictly exceeding sage_browser.py's CDP timeouts.
    """
    time.sleep(1.5)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    sb_status = json.loads(_sb_call(base, opener, "GET", "/api/browser/status", timeout=15.0).decode("utf-8"))
    assert sb_status["enabled"] is True, f"Expected browser enabled on loopback: {sb_status}"
    assert sb_status["running"] is False, f"Expected browser in standby before WEB pass: {sb_status}"

    if not sb_status["available"]:
        if sys.platform == "win32":
            raise AssertionError(f"Expected Edge/Chromium available on Windows runner: {sb_status}")
        print(f"  /api/browser WEB pass skipped (engine unavailable on host: {sb_status.get('reason')})", flush=True)
        return

    started_ok = False
    stopped_ok = False
    print("  [sage-web] starting isolated browser (Playwright closed)...", flush=True)
    t0 = time.monotonic()
    started = json.loads(_sb_call(base, opener, "POST", "/api/browser/start", {}, timeout=95.0).decode("utf-8"))
    print(
        f"  [sage-web] /api/browser/start ({time.monotonic() - t0:.1f}s): "
        f"running={started['running']} loading={started['loading']} url={started['url']}",
        flush=True,
    )
    assert started["running"] is True, f"Expected browser running: {started}"
    started_ok = True

    try:
        # Navigate to deterministic local page (server Page.navigate timeout = 45s + 5s nav state)
        t0 = time.monotonic()
        nav = json.loads(
            _sb_call(base, opener, "POST", "/api/browser/navigate", {"url": f"{base}/audio-dream-lab"}, timeout=65.0).decode("utf-8")
        )
        print(
            f"  [sage-web] /api/browser/navigate ({time.monotonic() - t0:.1f}s): "
            f"url={nav['url']} loading={nav['loading']}",
            flush=True,
        )
        assert "/audio-dream-lab" in nav["url"], f"Unexpected nav url: {nav}"
        time.sleep(0.6)

        # Dual semantic + visual views (server timeouts: extract_text=25s, screenshot=30s)
        t0 = time.monotonic()
        sem = json.loads(_sb_call(base, opener, "GET", "/api/browser/text", timeout=40.0).decode("utf-8"))
        print(
            f"  [sage-web] /api/browser/text ({time.monotonic() - t0:.1f}s): "
            f"chars={len(sem.get('text', ''))} elements={len(sem.get('elements', []))}",
            flush=True,
        )
        assert len(sem.get("text", "")) > 20, f"Expected non-empty text: {sem}"
        assert isinstance(sem.get("elements"), list), "Expected elements list"

        t0 = time.monotonic()
        shot = _sb_call(base, opener, "GET", "/api/browser/screenshot", timeout=45.0)
        print(
            f"  [sage-web] /api/browser/screenshot ({time.monotonic() - t0:.1f}s): bytes={len(shot)}",
            flush=True,
        )
        assert shot[:3] == b"\xff\xd8\xff", f"Expected JPEG screenshot, got {len(shot)} bytes"

        # Blocked scheme check
        bad_req = urllib.request.Request(
            f"{base}/api/browser/navigate",
            data=json.dumps({"url": "file:///C:/Windows/win.ini"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener.open(bad_req, timeout=15.0)
            raise AssertionError("Expected file:// URL to be rejected with HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, f"Expected 400 for file://, got {exc.code}"
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError("POST /api/browser/navigate (file://) timed out after 15.0s") from exc
        print("  [sage-web] blocked file:// scheme rejected with HTTP 400", flush=True)

        # Clean sleep/stop
        t0 = time.monotonic()
        stopped = json.loads(_sb_call(base, opener, "POST", "/api/browser/stop", {}, timeout=25.0).decode("utf-8"))
        assert stopped["running"] is False, f"Expected browser stopped: {stopped}"
        stopped_ok = True
        print(
            f"  [sage-web] /api/browser/stop ({time.monotonic() - t0:.1f}s): ok "
            f"({started['engine']}, screenshot={len(shot)} B, elements={len(sem['elements'])})",
            flush=True,
        )
    finally:
        if started_ok and not stopped_ok:
            try:
                _sb_call(base, opener, "POST", "/api/browser/stop", {}, timeout=15.0)
            except Exception as stop_exc:
                print(f"  [sage-web] cleanup stop failed: {stop_exc}", flush=True)


def _is_ignorable_console_error(text: str, url: str = "") -> bool:
    low = (text or "").lower()
    ulow = (url or "").lower()
    # Optional unbundled/external background audio or favicon requests may fail offline.
    if "the workshop" in low or "/assets/" in low or "favicon.ico" in low:
        return True
    if "user.uploads.dev" in low or "user.uploads.dev" in ulow:
        return True
    # Chromium prints a generic "Failed to load resource: 404" for optional /assets/.
    if "failed to load resource" in low and "404" in low:
        return True
    return False


def _launch_browser(p, *, extra_args: list[str] | None = None):
    args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist",
        "--disable-gpu-sandbox",
        "--no-first-run",
        "--autoplay-policy=no-user-gesture-required",
    ]
    if extra_args:
        args.extend(extra_args)
    if sys.platform == "win32":
        try:
            return p.chromium.launch(channel="msedge", headless=True, args=args), "msedge"
        except Exception:
            pass
    return p.chromium.launch(headless=True, args=args), "chromium"


def _run_suite(base: str, scan_dir: Path, *, webgpu_probe: bool = False) -> None:
    from playwright.sync_api import sync_playwright

    page_errors: list[str] = []
    console_errors: list[str] = []
    bad_responses: list[str] = []

    def _attach(page):
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        def _on_console(msg):
            if msg.type != "error":
                return
            loc = msg.location if isinstance(msg.location, dict) else {}
            if not _is_ignorable_console_error(msg.text, loc.get("url", "")):
                console_errors.append(msg.text)

        page.on("console", _on_console)

        def _on_resp(resp):
            url = resp.url
            if resp.status >= 400:
                if "/assets/" in url or url.endswith("/favicon.ico") or "user.uploads.dev" in url:
                    return
                bad_responses.append(f"{resp.status} {url}")

        page.on("response", _on_resp)

    with sync_playwright() as p:
        extra = ["--enable-unsafe-webgpu"] if webgpu_probe else None
        browser, kind = _launch_browser(p, extra_args=extra)
        label = f"{kind}{'+webgpu-flag' if webgpu_probe else '+webgl2'}"
        print(f"  Browser launched: {label}")
        try:
            ctx = browser.new_context(viewport={"width": 1280, "height": 720})
            page = ctx.new_page()
            page.set_default_timeout(30_000)
            _attach(page)

            if not webgpu_probe:
                # 1. Classic 2D Observatory /observatory
                page.goto(f"{base}/observatory", wait_until="domcontentloaded", timeout=45_000)
                page.wait_for_function(
                    "() => document.getElementById('ws-text')?.textContent?.includes('Live')",
                    timeout=15_000,
                )
                sub = page.locator("#brand-sub").inner_text()
                assert "Micro-Model" in sub or "PyTorch" in sub, f"Unexpected brand-sub: {sub!r}"
                # Switch to Transformer Lab and verify runtime note + exact preset label
                page.locator("button.tab-btn[data-tab='transformer']").click()
                note = page.locator("#lab-runtime-note").inner_text()
                assert "Micro-Model" in note or "PyTorch" in note
                page.locator("button.tab-btn[data-tab='datasets']").click()
                dir_note = page.locator("#exp-data-dir-note").inner_text()
                assert dir_note.strip()
                # Quit button should be visible on loopback 127.0.0.1
                assert page.locator("#btn-shutdown").is_visible(), "Expected #btn-shutdown visible on loopback"
                print(f"  /observatory verified ({sub})")

                # 2. Audio Dream Lab
                page.goto(f"{base}/audio-dream-lab", wait_until="domcontentloaded")
                page.wait_for_timeout(400)
                assert page.locator("#fileInput").count() == 1
                print("  /audio-dream-lab verified")

            # 3. 3D Command Center (also default /) + Single-Cell Streaming + File Galaxy v3
            page.goto(f"{base}/?brainPoints=1024", wait_until="domcontentloaded", timeout=45_000)
            page.wait_for_function("() => typeof window.enterGalaxyMode === 'function' && Boolean(window.artemisWorlds?.getActiveCellId())", timeout=25_000)
            # Wait briefly for engine.init() to settle
            page.wait_for_timeout(1000)
            canvas_box = page.evaluate(
                "() => { const c = document.querySelector('canvas'); return c ? { w: c.width, h: c.height } : null; }"
            )
            assert canvas_box and canvas_box["w"] > 0 and canvas_box["h"] > 0, f"Invalid WebGL canvas: {canvas_box}"
            if not webgpu_probe:
                # Verify single-cell streaming & GPU resource disposal across realms
                assert page.evaluate("() => window.artemisWorlds.getActiveCellId()") == "central-atrium"
                for cid in ("neural-observatory", "common-ground", "makers-garage", "acoustic-sanctuary", "ops-vault", "observatory-deck", "central-atrium"):
                    ok = page.evaluate(f"() => window.artemisWorlds.goTo({cid!r}, {{ transition: 'instant' }})")
                    assert ok is True, f"Failed to stream cell {cid}"
                st = page.evaluate("() => window.artemisWorlds.getStats()")
                assert st["cellId"] == "central-atrium" and st["lastDisposed"]["geometries"] > 0, f"Unexpected world stats: {st}"
                print(f"  / 3D Command Center 7-cell streaming verified (last disposed {st['lastDisposed']})")

            # Enter File Galaxy
            page.evaluate("() => window.enterGalaxyMode()")
            page.wait_for_function(
                "() => document.getElementById('galaxy-hud')?.classList.contains('visible')",
                timeout=20_000,
            )
            page.wait_for_timeout(600)
            backend = page.locator("#gs-eng-badge").inner_text().strip()
            gpu_name = page.locator("#gs-eng-gpu").inner_text().strip()
            print(f"  /3d File Galaxy [{label}]: backend={backend!r}, gpu={gpu_name!r}")

            if not webgpu_probe:
                # Open sidebar, switch layout & color mode, exercise native loopback scan
                page.evaluate("() => window.toggleGalaxySidebar()")
                page.wait_for_timeout(250)
                page.evaluate("() => window.setGalaxyLayout('sphere')")
                page.wait_for_timeout(350)
                page.evaluate("() => window.setGalaxyColorMode('size')")
                page.wait_for_timeout(250)

                # Native scan panel should be visible on loopback
                native_vis = page.evaluate(
                    "() => getComputedStyle(document.getElementById('gs-native-panel')).display !== 'none'"
                )
                assert native_vis, "Expected #gs-native-panel visible on 127.0.0.1 loopback"
                page.fill("#gs-native-path", str(scan_dir))
                page.evaluate("() => window.startGalaxyNativeScan(false)")
                page.wait_for_function(
                    "() => (document.getElementById('galaxy-subtitle')?.textContent || '').includes('browser_sample')",
                    timeout=15_000,
                )
                page.wait_for_timeout(400)

                # Exit File Galaxy cleanly
                page.evaluate("() => window.exitGalaxyMode()")
                page.wait_for_function(
                    "() => !document.getElementById('galaxy-hud')?.classList.contains('visible')",
                    timeout=10_000,
                )
                print("  /3d File Galaxy layout/color/native-scan/exit verified")

                # 4. Sage standalone wall browser UI + zero-browser READER/MEDIA channels
                # (The isolated CDP WEB browser runs alone in _run_sage_web_suite after Edge #1 closes.)
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

                sb_status = json.loads(_sb_call(base, opener, "GET", "/api/browser/status", timeout=15.0).decode("utf-8"))
                print(f"  /api/browser/status: enabled={sb_status['enabled']} available={sb_status['available']} engine={sb_status['engine']}")
                assert sb_status["enabled"] is True, f"Expected browser enabled on loopback: {sb_status}"
                assert sb_status["running"] is False, "Expected browser in 0-idle-RAM standby initially"

                # Wait for File Galaxy exit transition to return to FPS mode before opening
                page.wait_for_function(
                    """() => {
                        const bar = document.getElementById('sage-browser-bar');
                        if (!bar) return false;
                        if (!bar.classList.contains('visible') && typeof window.openSageBrowser === 'function') {
                            window.openSageBrowser();
                        }
                        return bar.classList.contains('visible');
                    }""",
                    timeout=10_000,
                )
                print("  /3d Sage browser toolbar opened")

                # Verify READER channel (offline/loopback HTML -> text + links, 0 browser RAM;
                # timeout exceeds fetch_reader_page's 14s lynx + 12s HTTP fallback budget).
                rd = json.loads(_sb_call(base, opener, "POST", "/api/browser/reader", {"url": f"{base}/audio-dream-lab"}, timeout=35.0).decode("utf-8"))
                assert rd.get("engine") in ("lynx", "reader"), f"Unexpected reader engine: {rd}"
                assert len(rd.get("text", "")) > 20, f"Empty reader text: {rd}"
                print(f"  /api/browser/reader verified (engine={rd['engine']}, chars={len(rd['text'])})")

                # Verify MEDIA channel (local WAV -> same-origin HTTP 206 Range streaming)
                import struct as _struct
                wav_path = scan_dir / "tone.wav"
                pcm = b"\x00\x00" * 1600
                wav_bytes = (
                    b"RIFF" + _struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
                    + _struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                    + b"data" + _struct.pack("<I", len(pcm)) + pcm
                )
                wav_path.write_bytes(wav_bytes)
                loaded = json.loads(_sb_call(base, opener, "POST", "/api/browser/media/load", {"url": str(wav_path), "broadcast": False}, timeout=15.0).decode("utf-8"))
                stream_url = loaded["item"]["stream_url"]
                s_req = urllib.request.Request(f"{base}{stream_url}", headers={"Range": "bytes=0-11"})
                with opener.open(s_req, timeout=15.0) as s_resp:
                    assert s_resp.status == 206, f"Expected 206 Partial Content, got {s_resp.status}"
                    head = s_resp.read()
                    assert head[:4] == b"RIFF" and head[8:12] == b"WAVE", f"Bad WAV header slice: {head!r}"
                _sb_call(base, opener, "POST", "/api/browser/media/stop", {}, timeout=15.0)
                print(f"  /api/browser/media verified (engine={loaded['item']['engine']}, 206 Range ok)")

                page.evaluate("() => window.closeSageBrowser({ immediate: true })")
                page.wait_for_function(
                    "() => !document.getElementById('sage-browser-bar')?.classList.contains('visible')",
                    timeout=5_000,
                )
            ctx.close()
        finally:
            browser.close()

    if page_errors or console_errors or bad_responses:
        details = []
        if page_errors:
            details.append(f"pageerrors: {page_errors}")
        if console_errors:
            details.append(f"console.errors: {console_errors}")
        if bad_responses:
            details.append(f"bad HTTP responses: {bad_responses}")
        raise AssertionError(f"Browser E2E [{label}] failed:\n  " + "\n  ".join(details))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Headless browser E2E smoke test for Neural-Sim v2")
    parser.add_argument("--exe", type=str, default="", help="Path to Artemis.exe (or shim) to launch isolated")
    parser.add_argument("--url", type=str, default="", help="Existing server base URL (e.g. http://127.0.0.1:7860)")
    parser.add_argument("--require-browser", action="store_true", help="Fail if Playwright/browser is unavailable")
    args = parser.parse_args()

    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        msg = "playwright is not installed — skipping browser E2E smoke test."
        if args.require_browser:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        print(f"SKIP: {msg}")
        return 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="neural-sim-browser-"))
    scan_dir = tmp_dir / "browser_sample"
    scan_dir.mkdir()
    for i in range(8):
        (scan_dir / f"item_{i}.txt").write_text(f"sample {i}", encoding="utf-8")

    proc: subprocess.Popen | None = None
    log_path = tmp_dir / "server.log"
    try:
        if args.url:
            base = args.url.rstrip("/")
        elif args.exe:
            src_exe = Path(args.exe).resolve()
            exe = tmp_dir / src_exe.name
            shutil.copy2(src_exe, exe)
            port = _free_port()
            base = f"http://127.0.0.1:{port}"
            env = dict(os.environ)
            env["NEURAL_SIM_DATA_DIR"] = str(tmp_dir / "data")
            kwargs: dict = {"env": env}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            with open(log_path, "wb") as lf:
                proc = subprocess.Popen(
                    [str(exe), "--no-browser", "--host", "127.0.0.1", "--port", str(port)],
                    cwd=str(tmp_dir),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    **kwargs,
                )
            _wait_health(base, proc)
        else:
            parser.error("Provide --exe or --url")
            return 2

        _run_suite(base, scan_dir, webgpu_probe=False)
        try:
            _run_suite(base, scan_dir, webgpu_probe=True)
        except Exception as exc:
            # Software WebGPU inside headless CI is flagged experimental; fail on real errors,
            # but print clearly so logs distinguish WebGL2 vs WebGPU-flag behavior.
            print(f"ERROR during --enable-unsafe-webgpu pass: {exc}", file=sys.stderr)
            raise

        # Pass 2: run Sage's isolated CDP Edge/Chromium alone after both Playwright passes close.
        _run_sage_web_suite(base)

        print("ALL HEADLESS BROWSER E2E CHECKS PASSED.", flush=True)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        if log_path.exists():
            print("\n--- server log tail ---")
            print(log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
        print(f"SMOKE_FAILURE: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

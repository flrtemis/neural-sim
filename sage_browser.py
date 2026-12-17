"""
sage_browser.py — Standalone isolated browser engine service for Sage's 3D wall monitor.

Launches and owns a hidden, windowless Chromium-family browser (preferring Microsoft
Edge ``--headless=new`` on Windows, with Chrome/Chromium/Brave fallback on Linux/macOS)
using an isolated profile directory (``<data_dir>/sage_browser_profile``) completely
separate from the user's personal browser or ``Lumen.exe``. No external desktop window
is created, and nothing is cast or mirrored from outside the Command Center.

Can be used in three ways:
  1. Embedded lazily inside ``server.py`` via ``create_browser_router(...)`` (0 idle RAM
     until woken by the user on the ``/3d`` wall monitor or by Sage via ``/api/browser/*``).
  2. Standalone daemon on its own port (default ``127.0.0.1:9095``; port 8000 is banned):
         python sage_browser.py --host 127.0.0.1 --port 9095
  3. External backend proxy: set ``SAGE_BROWSER_URL=http://127.0.0.1:9095`` to point
     ``server.py`` at a standalone ``sage_browser.py`` process or any compatible
     loopback companion (e.g. a native WebView2 ``SageBrowser.exe``).

Depends only on the Python standard library + ``websockets`` (plus FastAPI/Pydantic/
uvicorn already required by Neural-Sim). Does NOT import ``httpx`` so ``Artemis.exe``
stays lean.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import websockets

from diagnostics import log_event, log_exception
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from galaxy_local import LOOPBACK_HOSTS, extract_host_only
from sage_monitor_channels import SageMediaManager, register_channel_routes, tools_summary

# ---------------------------------------------------------------------------
# Constants & configuration
# ---------------------------------------------------------------------------

BANNED_PORTS = frozenset({8000})  # Collides with PdaNet on the user's Windows host.
DEFAULT_STANDALONE_PORT = 9095
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
MIN_WIDTH, MAX_WIDTH = 640, 1920
MIN_HEIGHT, MAX_HEIGHT = 360, 1080
HOME_URL = "sage://home"
ALLOWED_SCHEMES = frozenset({"http", "https"})
MAX_TEXT_CHARS = 16_000
MAX_ELEMENTS = 160
MAX_WS_PAYLOAD = 16 * 1024 * 1024
_DEVTOOLS_RE = re.compile(r"DevTools listening on (ws://(?:127\.0\.0\.1|localhost|\[::1\]):\d+/\S+)")
_HOST_LIKE_RE = re.compile(
    r"^(localhost|\d{1,3}(?:\.\d{1,3}){3}|[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)(:\d{1,5})?(/.*)?$"
)

# Standard browser key metadata for CDP Input.dispatchKeyEvent
_SPECIAL_KEYS: Dict[str, Tuple[str, int, str]] = {
    "Backspace": ("Backspace", 8, ""),
    "Tab": ("Tab", 9, "\t"),
    "Enter": ("Enter", 13, "\r"),
    "Escape": ("Escape", 27, ""),
    "Space": ("Space", 32, " "),
    " ": ("Space", 32, " "),
    "PageUp": ("PageUp", 33, ""),
    "PageDown": ("PageDown", 34, ""),
    "End": ("End", 35, ""),
    "Home": ("Home", 36, ""),
    "ArrowLeft": ("ArrowLeft", 37, ""),
    "ArrowUp": ("ArrowUp", 38, ""),
    "ArrowRight": ("ArrowRight", 39, ""),
    "ArrowDown": ("ArrowDown", 40, ""),
    "Insert": ("Insert", 45, ""),
    "Delete": ("Delete", 46, ""),
}

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_WS_SUPPORTS_PROXY = "proxy" in inspect.signature(websockets.connect).parameters


def _ws_connect(url: str, **kwargs: Any):
    """Connect to a loopback WebSocket bypassing any system HTTP proxy."""
    opts: Dict[str, Any] = {
        "max_size": MAX_WS_PAYLOAD,
        "ping_interval": 20,
        "ping_timeout": 20,
        "compression": None,
        **kwargs,
    }
    if _WS_SUPPORTS_PROXY:
        opts.setdefault("proxy", None)
    return websockets.connect(url, **opts)


def _probe_devtools_version(ws_url: str, timeout: float = 5.0, proc: Any = None) -> Tuple[Optional[str], Optional[str]]:
    """Poll http://<host>:<port>/json/version until CDP HTTP responds with 200.

    Returns (webSocketDebuggerUrl_or_None, last_error_or_None).
    """
    parsed = urllib.parse.urlparse(ws_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port
    if not port:
        return None, None
    ver_url = f"http://{host}:{port}/json/version"
    deadline = time.monotonic() + timeout
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return None, f"process exited (code {proc.returncode})"
        try:
            with _NO_PROXY_OPENER.open(ver_url, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    dbg = data.get("webSocketDebuggerUrl")
                    return (str(dbg) if dbg else ws_url), None
                last_err = f"HTTP {resp.status}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(0.15)
    return None, last_err


# ---------------------------------------------------------------------------
# Built-in Lumen-inspired dark New Tab / Home page
# ---------------------------------------------------------------------------

def build_home_html(observatory_url: str = "http://127.0.0.1:7860/") -> str:
    safe_obs = observatory_url.replace('"', "%22").replace("<", "%3C").replace(">", "%3E")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sage Home</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  html,body{{height:100%;background:#14151a;color:#e6e8ef;
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Inter,sans-serif;
    display:flex;align-items:center;justify-content:center;overflow:hidden}}
  body::before{{content:'';position:fixed;inset:0;pointer-events:none;
    background:radial-gradient(ellipse 68% 55% at 50% 34%,rgba(104,148,220,.14),transparent 65%),
               radial-gradient(ellipse 46% 38% at 50% 68%,rgba(212,197,169,.07),transparent 70%)}}
  main{{position:relative;width:min(760px,90vw);display:flex;flex-direction:column;
    align-items:center;gap:28px;text-align:center}}
  .mark{{width:56px;height:56px;border-radius:50%;
    border:1.5px solid rgba(212,197,169,.5);display:grid;place-items:center;
    background:rgba(212,197,169,.06);box-shadow:0 0 32px rgba(104,148,220,.18)}}
  .mark-dot{{width:16px;height:16px;border-radius:50%;
    background:linear-gradient(135deg,#7aa2f7,#d4c5a9)}}
  .head h1{{font-size:28px;font-weight:500;letter-spacing:.36em;text-indent:.36em;color:#f3eee2}}
  .head p{{margin-top:8px;font-size:13px;letter-spacing:.12em;text-transform:uppercase;
    color:rgba(212,197,169,.62)}}
  form{{width:100%;display:flex;align-items:center;background:#1c1e26;
    border:1px solid rgba(212,197,169,.22);border-radius:999px;padding:6px 8px 6px 22px;
    box-shadow:0 14px 40px rgba(0,0,0,.38);transition:border-color .15s,box-shadow .15s}}
  form:focus-within{{border-color:rgba(122,162,247,.7);box-shadow:0 14px 44px rgba(104,148,220,.2)}}
  input{{flex:1;background:transparent;border:none;outline:none;color:#f4f5f8;font-size:16px;
    min-width:0}}
  input::placeholder{{color:rgba(230,232,239,.38)}}
  button{{border:none;background:rgba(212,197,169,.16);color:#f3eee2;font-size:13px;
    letter-spacing:.08em;text-transform:uppercase;padding:10px 20px;border-radius:999px;
    cursor:pointer;transition:background .15s}}
  button:hover{{background:rgba(122,162,247,.34)}}
  .tiles{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;width:100%;margin-top:4px}}
  a.tile{{display:flex;flex-direction:column;align-items:flex-start;gap:4px;
    padding:14px 18px;border-radius:12px;text-decoration:none;
    background:rgba(28,30,38,.86);border:1px solid rgba(255,255,255,.07);
    color:#e6e8ef;transition:transform .14s,border-color .14s,background .14s}}
  a.tile:hover{{transform:translateY(-2px);border-color:rgba(212,197,169,.38);
    background:rgba(36,39,50,.96)}}
  .t-name{{font-size:14px;font-weight:500;color:#f3eee2}}
  .t-host{{font-size:11px;color:rgba(230,232,239,.48);letter-spacing:.02em}}
  .foot{{font-size:11px;letter-spacing:.1em;text-transform:uppercase;
    color:rgba(230,232,239,.34);margin-top:8px}}
</style>
</head>
<body>
<main>
  <div class="mark"><div class="mark-dot"></div></div>
  <div class="head">
    <h1>SAGE</h1>
    <p>Isolated Command Center Browser</p>
  </div>
  <form id="sf" action="https://duckduckgo.com/" method="get">
    <input id="sq" name="q" type="text" autocomplete="off" autofocus
           placeholder="Search the web or enter an address…">
    <button type="submit">Go</button>
  </form>
  <div class="tiles">
    <a class="tile" href="https://duckduckgo.com/"><span class="t-name">DuckDuckGo</span><span class="t-host">duckduckgo.com</span></a>
    <a class="tile" href="https://en.wikipedia.org/"><span class="t-name">Wikipedia</span><span class="t-host">en.wikipedia.org</span></a>
    <a class="tile" href="https://github.com/flrtemis"><span class="t-name">GitHub</span><span class="t-host">github.com/flrtemis</span></a>
    <a class="tile" href="https://huggingface.co/ftrtemis"><span class="t-name">Hugging Face</span><span class="t-host">huggingface.co/ftrtemis</span></a>
    <a class="tile" href="https://arena.ai/"><span class="t-name">Arena</span><span class="t-host">arena.ai</span></a>
    <a class="tile" href="{safe_obs}"><span class="t-name">Observatory</span><span class="t-host">Local Neural-Sim</span></a>
  </div>
  <div class="foot">Separate profile · Dual visual &amp; semantic view · No external window</div>
</main>
<script>
document.getElementById('sf').addEventListener('submit', function(e) {{
  var v = (document.getElementById('sq').value || '').trim();
  if (!v) {{ e.preventDefault(); return; }}
  if (/^https?:\\/\\//i.test(v)) {{ e.preventDefault(); location.href = v; return; }}
  if (!/\\s/.test(v) && /^(localhost|\\d+\\.\\d+\\.\\d+\\.\\d+|[a-z0-9-]+\\.[a-z0-9.-]+)(:\\d+)?(\\/.*)?$/i.test(v)) {{
    e.preventDefault();
    var p = /^(localhost|127\\.)/i.test(v) ? 'http://' : 'https://';
    location.href = p + v;
  }}
}});
</script>
</body>
</html>"""


def home_data_url(observatory_url: str = "http://127.0.0.1:7860/") -> str:
    encoded = base64.b64encode(build_home_html(observatory_url).encode("utf-8")).decode("ascii")
    return f"data:text/html;charset=utf-8;base64,{encoded}"


# ---------------------------------------------------------------------------
# URL normalization & browser binary discovery
# ---------------------------------------------------------------------------

def normalize_url(raw: str) -> str:
    """Normalize omnibox input into a safe URL (http/https/sage://home/about:blank).

    Raises ValueError for blocked schemes (file://, javascript:, chrome://, edge://,
    data:, view-source:, etc.).
    """
    text = (raw or "").strip()
    if not text or text.lower() in ("home", HOME_URL, "about:newtab", "sage:home"):
        return HOME_URL
    if text.lower() == "about:blank":
        return "about:blank"

    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", text) and not re.match(
        r"^(localhost|[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+):\d{1,5}(?:/|\?|#|$)",
        text,
        re.IGNORECASE,
    ):
        parsed = urllib.parse.urlparse(text)
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_SCHEMES:
            raise ValueError(
                f"Blocked URL scheme '{scheme}:'. Only http://, https://, and {HOME_URL} are allowed."
            )
        if not parsed.netloc:
            raise ValueError("URL must include a hostname.")
        return text

    if " " not in text and "\t" not in text and _HOST_LIKE_RE.match(text):
        low = text.lower()
        scheme = "http" if (low.startswith("localhost") or low.startswith("127.")) else "https"
        return f"{scheme}://{text}"

    return f"https://duckduckgo.com/?q={urllib.parse.quote_plus(text)}"


def validate_external_upstream(raw: str) -> Optional[str]:
    """Validate optional SAGE_BROWSER_URL (strictly loopback http://)."""
    text = (raw or "").strip().rstrip("/")
    if not text:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme != "http":
        raise ValueError("SAGE_BROWSER_URL must use http:// on a loopback address.")
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("SAGE_BROWSER_URL must point to loopback (127.0.0.1, localhost, or ::1).")
    if parsed.port is None:
        raise ValueError("SAGE_BROWSER_URL must include an explicit port (e.g. http://127.0.0.1:9095).")
    return text


@dataclass(frozen=True)
class BrowserBinary:
    path: str
    kind: str
    name: str


def discover_browser(override_path: Optional[str] = None) -> Optional[BrowserBinary]:
    """Locate an installed Chromium-family browser supporting ``--headless=new``."""
    override = (override_path or os.environ.get("SAGE_BROWSER_BIN") or "").strip()
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return BrowserBinary(path=str(p), kind=_classify_binary(p.name), name=p.stem)
        found = shutil.which(override)
        if found:
            return BrowserBinary(path=found, kind=_classify_binary(Path(found).name), name=Path(found).stem)
        return None

    candidates: List[Tuple[str, str, str]] = []
    if sys.platform == "win32":
        pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        lad = os.environ.get("LOCALAPPDATA", "")
        for base in (pf86, pf, lad):
            if not base:
                continue
            candidates.append((os.path.join(base, r"Microsoft\Edge\Application\msedge.exe"), "msedge", "Microsoft Edge"))
        for base in (pf, pf86, lad):
            if not base:
                continue
            candidates.append((os.path.join(base, r"Google\Chrome\Application\chrome.exe"), "chrome", "Google Chrome"))
            candidates.append((os.path.join(base, r"BraveSoftware\Brave-Browser\Application\brave.exe"), "brave", "Brave"))
        for exe, kind, name in (("msedge", "msedge", "Microsoft Edge"), ("chrome", "chrome", "Google Chrome"), ("brave", "brave", "Brave")):
            found = shutil.which(exe)
            if found:
                candidates.append((found, kind, name))
    elif sys.platform == "darwin":
        candidates.extend([
            ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge", "msedge", "Microsoft Edge"),
            ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "chrome", "Google Chrome"),
            ("/Applications/Chromium.app/Contents/MacOS/Chromium", "chromium", "Chromium"),
            ("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser", "brave", "Brave"),
        ])
    else:
        for exe, kind, name in (
            ("microsoft-edge", "msedge", "Microsoft Edge"),
            ("microsoft-edge-stable", "msedge", "Microsoft Edge"),
            ("chromium", "chromium", "Chromium"),
            ("chromium-browser", "chromium", "Chromium"),
            ("google-chrome", "chrome", "Google Chrome"),
            ("google-chrome-stable", "chrome", "Google Chrome"),
            ("brave-browser", "brave", "Brave"),
        ):
            found = shutil.which(exe)
            if found:
                candidates.append((found, kind, name))

    for path_str, kind, name in candidates:
        if path_str and Path(path_str).is_file():
            return BrowserBinary(path=path_str, kind=kind, name=name)
    return None


def _classify_binary(filename: str) -> str:
    low = filename.lower()
    if "edge" in low:
        return "msedge"
    if "brave" in low:
        return "brave"
    if "chrome" in low:
        return "chrome"
    return "chromium"


def _attach_windows_job_object(proc: subprocess.Popen) -> Optional[int]:
    """Attach a child process to a Win32 Job Object so Windows kills it on parent exit."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # KILL_ON_JOB_CLOSE (0x2000) cleans up the browser tree if our process dies;
        # BREAKAWAY_OK (0x0800) permits Chromium/Edge sandbox & crashpad helpers that
        # explicitly spawn with CREATE_BREAKAWAY_FROM_JOB instead of failing access checks.
        info.BasicLimitInformation.LimitFlags = 0x00002000 | 0x00000800
        ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok or not kernel32.AssignProcessToJobObject(job, int(proc._handle)):  # type: ignore[attr-defined]
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_windows_job_object(handle: Optional[int]) -> None:
    if sys.platform != "win32" or not handle:
        return
    with suppress(Exception):
        import ctypes
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class StartRequest(BaseModel):
    url: Optional[str] = Field(default=None, max_length=4096)


class NavigateRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4096)


class ClickRequest(BaseModel):
    x: Optional[float] = Field(default=None, ge=0, le=MAX_WIDTH)
    y: Optional[float] = Field(default=None, ge=0, le=MAX_HEIGHT)
    element_id: Optional[int] = Field(default=None, ge=1, le=MAX_ELEMENTS * 10)
    button: str = Field(default="left", pattern="^(left|right|middle)$")
    click_count: int = Field(default=1, ge=1, le=3)
    modifiers: int = Field(default=0, ge=0, le=15)


class TypeRequest(BaseModel):
    text: str = Field(..., max_length=16_000)
    element_id: Optional[int] = Field(default=None, ge=1, le=MAX_ELEMENTS * 10)
    clear: bool = False
    submit: bool = False


class KeyRequest(BaseModel):
    key: str = Field(..., min_length=1, max_length=64)
    code: str = Field(default="", max_length=64)
    text: str = Field(default="", max_length=32)
    modifiers: int = Field(default=0, ge=0, le=15)
    event: str = Field(default="press", pattern="^(down|up|press)$")
    windows_virtual_key_code: Optional[int] = Field(default=None, ge=0, le=255)


class ScrollRequest(BaseModel):
    x: float = Field(default=640, ge=0, le=MAX_WIDTH)
    y: float = Field(default=360, ge=0, le=MAX_HEIGHT)
    delta_x: float = Field(default=0, ge=-10_000, le=10_000)
    delta_y: float = Field(default=420, ge=-10_000, le=10_000)


class MouseRequest(BaseModel):
    event: str = Field(..., pattern="^(move|down|up|wheel)$")
    x: float = Field(..., ge=0, le=MAX_WIDTH)
    y: float = Field(..., ge=0, le=MAX_HEIGHT)
    button: str = Field(default="none", pattern="^(none|left|right|middle)$")
    buttons: int = Field(default=0, ge=0, le=15)
    click_count: int = Field(default=1, ge=0, le=3)
    modifiers: int = Field(default=0, ge=0, le=15)
    delta_x: float = Field(default=0, ge=-10_000, le=10_000)
    delta_y: float = Field(default=0, ge=-10_000, le=10_000)


class ResizeRequest(BaseModel):
    width: int = Field(..., ge=MIN_WIDTH, le=MAX_WIDTH)
    height: int = Field(..., ge=MIN_HEIGHT, le=MAX_HEIGHT)


# ---------------------------------------------------------------------------
# In-page DOM extraction & single-tab scripts (executed via CDP)
# ---------------------------------------------------------------------------

_SINGLE_TAB_INIT_JS = r"""
(() => {
  try {
    const _origOpen = window.open;
    window.open = function(url) {
      if (typeof url === 'string' && /^https?:\/\//i.test(url)) {
        location.href = url;
        return window;
      }
      return _origOpen ? null : null;
    };
    document.addEventListener('click', (e) => {
      const a = e.target && e.target.closest ? e.target.closest('a[target="_blank"]') : null;
      if (a && a.href && /^https?:\/\//i.test(a.href)) {
        a.setAttribute('target', '_self');
      }
    }, true);
  } catch (_) {}
})();
"""

_EXTRACT_TEXT_JS = f"""
(() => {{
  const MAX_TEXT = {MAX_TEXT_CHARS};
  const MAX_EL = {MAX_ELEMENTS};
  document.querySelectorAll('[data-sage-id]').forEach(el => el.removeAttribute('data-sage-id'));
  const selector = [
    'a[href]', 'button', 'input:not([type="hidden"])', 'textarea', 'select',
    '[role="button"]', '[role="link"]', '[role="searchbox"]', '[role="textbox"]',
    '[role="tab"]', '[role="menuitem"]', '[contenteditable="true"]'
  ].join(',');
  const elements = [];
  let nextId = 1;
  const vw = window.innerWidth || {DEFAULT_WIDTH};
  const vh = window.innerHeight || {DEFAULT_HEIGHT};
  for (const el of document.querySelectorAll(selector)) {{
    if (elements.length >= MAX_EL) break;
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if (r.bottom < -40 || r.top > vh + 1200 || r.right < 0 || r.left > vw) continue;
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || (tag === 'a' ? 'link' : tag === 'button' ? 'button' : (el.type || tag));
    const rawLabel = (
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.getAttribute('title') ||
      el.innerText ||
      el.value ||
      el.getAttribute('name') ||
      ''
    ).replace(/\\s+/g, ' ').trim();
    const label = rawLabel.slice(0, 120);
    if (!label && tag === 'a') continue;
    const id = nextId++;
    el.setAttribute('data-sage-id', String(id));
    elements.push({{
      id,
      tag,
      role: String(role).slice(0, 32),
      label: label || ('<' + tag + '>'),
      value: (tag === 'input' || tag === 'textarea' || tag === 'select') ? String(el.value || '').slice(0, 120) : undefined,
      href: tag === 'a' ? String(el.href || '').slice(0, 400) : undefined,
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
      w: Math.round(r.width),
      h: Math.round(r.height),
      visible: r.bottom > 0 && r.top < vh,
    }});
  }}
  const rawText = (document.body ? (document.body.innerText || document.body.textContent || '') : '')
    .replace(/\\r/g, '')
    .replace(/[ \\t]+/g, ' ')
    .replace(/\\n{{3,}}/g, '\\n\\n')
    .trim();
  const root = document.documentElement;
  return {{
    title: String(document.title || '').slice(0, 240),
    url: String(location.href || ''),
    scroll_y: Math.round(window.scrollY || 0),
    scroll_height: Math.round((root && root.scrollHeight) || vh),
    viewport_width: vw,
    viewport_height: vh,
    truncated: rawText.length > MAX_TEXT,
    text: rawText.slice(0, MAX_TEXT),
    elements,
  }};
}})()
"""


# ---------------------------------------------------------------------------
# Subscriber queue helper (non-blocking fanout for /ws/browser)
# ---------------------------------------------------------------------------

class _StreamClient:
    def __init__(self) -> None:
        self.queue: "asyncio.Queue[Tuple[str, Any]]" = asyncio.Queue(maxsize=4)
        self.quality: int = 78
        self.every_nth: int = 1
        self.paused: bool = False

    def push_frame(self, data: bytes) -> None:
        if self.paused:
            return
        if self.queue.full():
            # Drop the oldest queued frame while preserving state messages where possible.
            kept: List[Tuple[str, Any]] = []
            dropped = False
            while not self.queue.empty():
                item = self.queue.get_nowait()
                if not dropped and item[0] == "frame":
                    dropped = True
                    continue
                kept.append(item)
            if not dropped and kept:
                kept.pop(0)
            for item in kept:
                self.queue.put_nowait(item)
        with suppress(asyncio.QueueFull):
            self.queue.put_nowait(("frame", data))

    def push_state(self, payload: str) -> None:
        if self.queue.full():
            with suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
        with suppress(asyncio.QueueFull):
            self.queue.put_nowait(("state", payload))


# ---------------------------------------------------------------------------
# Core SageBrowserManager
# ---------------------------------------------------------------------------

class SageBrowserManager:
    """Owns one isolated, windowless Chromium-family browser over CDP."""

    def __init__(
        self,
        *,
        data_dir_provider: Callable[[], Path],
        browser_path: Optional[str] = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        observatory_url: str = "http://127.0.0.1:7860/",
        mode: str = "embedded",
        process_launcher: Optional[Callable[[List[str], Path], Tuple[Any, str]]] = None,
    ) -> None:
        self._data_dir_provider = data_dir_provider
        self._browser_path = browser_path
        self._observatory_url = observatory_url
        self._mode = mode
        self._process_launcher = process_launcher
        self._home_data = home_data_url(observatory_url)

        self.width = max(MIN_WIDTH, min(MAX_WIDTH, int(width)))
        self.height = max(MIN_HEIGHT, min(MAX_HEIGHT, int(height)))

        self._lifecycle_lock = asyncio.Lock()
        self._proc: Any = None
        self._job_handle: Optional[int] = None
        self._binary: Optional[BrowserBinary] = None
        self._cdp_ws: Any = None
        self._reader_task: Optional[asyncio.Task] = None
        self._repaint_task: Optional[asyncio.Task] = None
        self._cmd_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._target_id: Optional[str] = None
        self._session_id: Optional[str] = None

        self._running = False
        self._loading = False
        self._url = HOME_URL
        self._title = "Sage Browser"
        self._can_go_back = False
        self._can_go_forward = False
        self._last_error: Optional[str] = None
        self._last_frame: Optional[bytes] = None
        self._last_frame_ts: float = 0.0
        self._frame_times: List[float] = []

        self._screencast_active = False
        self._screencast_quality = 78
        self._screencast_every_nth = 1
        self._clients: Set[_StreamClient] = set()
        self._stderr_tail: List[str] = []

        atexit.register(self.stop_sync)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def profile_dir(self) -> Path:
        base = self._data_dir_provider()
        return base / "sage_browser_profile"

    def _display_url(self, raw: str) -> str:
        if not raw or raw == self._home_data or raw.startswith("data:text/html;charset=utf-8;base64,"):
            return HOME_URL
        return raw

    def status(self, *, enabled: bool = True, reason: Optional[str] = None) -> Dict[str, Any]:
        if not enabled:
            return {
                "enabled": False,
                "available": False,
                "mode": self._mode,
                "engine": "none",
                "engine_name": "Local only",
                "running": False,
                "loading": False,
                "url": HOME_URL,
                "title": "Sage Browser",
                "can_go_back": False,
                "can_go_forward": False,
                "width": self.width,
                "height": self.height,
                "fps": 0.0,
                "clients": 0,
                "has_frame": False,
                "profile_dir": "",
                "last_error": None,
                "reason": reason,
            }

        binary = self._binary or discover_browser(self._browser_path)
        now = time.monotonic()
        recent = [t for t in self._frame_times if now - t <= 2.0]
        self._frame_times = recent
        fps = round(len(recent) / 2.0, 1) if self._running and self._screencast_active else 0.0

        available = bool(binary is not None or self._process_launcher is not None)
        out_reason = reason
        if enabled and not available and not out_reason:
            out_reason = (
                "No Edge or Chromium browser was found on this machine. "
                "Install Microsoft Edge / Chromium or set SAGE_BROWSER_BIN."
            )

        return {
            "enabled": bool(enabled),
            "available": available,
            "mode": self._mode,
            "engine": binary.kind if binary else ("custom" if self._process_launcher else "none"),
            "engine_name": f"{binary.name} (isolated)" if binary else ("Custom CDP" if self._process_launcher else "Unavailable"),
            "running": self._running,
            "loading": self._loading,
            "url": self._url,
            "title": self._title,
            "can_go_back": self._can_go_back,
            "can_go_forward": self._can_go_forward,
            "width": self.width,
            "height": self.height,
            "fps": fps,
            "clients": len(self._clients),
            "has_frame": self._last_frame is not None,
            "profile_dir": str(self.profile_dir) if enabled else "",
            "last_error": self._last_error if enabled else None,
            "reason": out_reason,
            "tools": tools_summary(include_paths=False) if enabled else {"ytdlp": False, "mpv": False, "ffmpeg": False, "lynx": False},
        }

    def broadcast_json(self, obj: Dict[str, Any]) -> None:
        if not self._clients:
            return
        payload = json.dumps(obj, allow_nan=False)
        for c in list(self._clients):
            c.push_state(payload)

    def _broadcast_state(self) -> None:
        if not self._clients:
            return
        payload = json.dumps({"type": "state", **self.status()}, allow_nan=False)
        for c in list(self._clients):
            c.push_state(payload)

    def _broadcast_frame(self, jpeg_bytes: bytes) -> None:
        self._last_frame = jpeg_bytes
        now = time.monotonic()
        self._last_frame_ts = now
        self._frame_times.append(now)
        if len(self._frame_times) > 120:
            self._frame_times = self._frame_times[-90:]
        for c in list(self._clients):
            c.push_frame(jpeg_bytes)

    def _build_launch_args(self, binary_path: str, profile: Path) -> List[str]:
        # Keep the flag set intentionally minimal: extra --disable-* flags caused
        # Edge to exit with 0x80000003 (STATUS_BREAKPOINT) on Windows right after
        # binding DevTools, whereas this minimal set connects cleanly in ~0.2s.
        # Viewport dimensions are applied via CDP Emulation.setDeviceMetricsOverride.
        args = [
            binary_path,
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if os.environ.get("SAGE_BROWSER_MUTE") == "1":
            args.append("--mute-audio")
        if os.environ.get("SAGE_BROWSER_SOFTWARE_GL") == "1":
            args.extend(["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--disable-gpu-sandbox"])
        if os.environ.get("SAGE_BROWSER_NO_SANDBOX") == "1":
            args.append("--no-sandbox")
        args.append("about:blank")
        return args

    def _spawn_process_blocking(self, args: List[str], profile: Path, timeout: float = 30.0) -> Tuple[subprocess.Popen, str]:
        profile.mkdir(parents=True, exist_ok=True)
        active_port_file = profile / "DevToolsActivePort"
        with suppress(OSError):
            active_port_file.unlink()
        launch_time = time.time()

        self._stderr_tail.clear()
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(args, **popen_kwargs)
        self._job_handle = _attach_windows_job_object(proc)

        found_ws: List[str] = []
        found_event = threading.Event()

        def _drain_stderr() -> None:
            stream = proc.stderr
            if stream is None:
                return
            try:
                for raw_line in iter(stream.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        self._stderr_tail.append(line)
                        if len(self._stderr_tail) > 40:
                            self._stderr_tail = self._stderr_tail[-30:]
                        m = _DEVTOOLS_RE.search(line)
                        if m and not found_ws:
                            found_ws.append(m.group(1))
                            found_event.set()
            except Exception:
                pass
            finally:
                with suppress(Exception):
                    stream.close()

        threading.Thread(target=_drain_stderr, name="sage-browser-stderr", daemon=True).start()

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if found_event.wait(timeout=0.15):
                return proc, found_ws[0]
            if proc.poll() is not None:
                tail = " | ".join(self._stderr_tail[-6:])
                self._terminate_proc_sync(proc)
                raise RuntimeError(f"Browser exited immediately (code {proc.returncode}). {tail}".strip())
            if active_port_file.is_file():
                try:
                    if active_port_file.stat().st_mtime >= launch_time - 1.0:
                        lines = active_port_file.read_text(encoding="utf-8", errors="replace").splitlines()
                        if len(lines) >= 2 and lines[0].strip().isdigit() and lines[1].strip().startswith("/"):
                            return proc, f"ws://127.0.0.1:{lines[0].strip()}{lines[1].strip()}"
                except OSError:
                    pass

        tail = " | ".join(self._stderr_tail[-6:])
        self._terminate_proc_sync(proc)
        raise RuntimeError(f"Timed out waiting for browser DevTools endpoint. {tail}".strip())

    def _terminate_proc_sync(self, proc: Any) -> None:
        if proc is None:
            return
        with suppress(Exception):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.5)
                except Exception:
                    if sys.platform == "win32" and getattr(proc, "pid", None):
                        with suppress(Exception):
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                                timeout=5,
                            )
                    with suppress(Exception):
                        proc.kill()
                        proc.wait(timeout=2.0)
        if self._job_handle is not None:
            _close_windows_job_object(self._job_handle)
            self._job_handle = None

    def stop_sync(self) -> None:
        proc = self._proc
        self._proc = None
        self._running = False
        self._screencast_active = False
        self._terminate_proc_sync(proc)

    async def start(self, initial_url: Optional[str] = None) -> Dict[str, Any]:
        target_url = normalize_url(initial_url) if initial_url is not None else self._url
        async with self._lifecycle_lock:
            if self._running and self._cdp_ws is not None and self._session_id:
                if initial_url is not None:
                    await self._navigate_locked(target_url)
                return self.status()

            self._last_error = None
            binary = discover_browser(self._browser_path)
            if binary is None and self._process_launcher is None:
                msg = "No Edge or Chromium browser found on this machine. Set SAGE_BROWSER_BIN to configure one."
                self._last_error = msg
                self._broadcast_state()
                raise RuntimeError(msg)
            self._binary = binary

            profile = self.profile_dir
            args = self._build_launch_args(binary.path if binary else "mock-browser", profile)
            try:
                if self._process_launcher is not None:
                    proc, ws_url = await asyncio.to_thread(self._process_launcher, args, profile)
                else:
                    proc, ws_url = await asyncio.to_thread(self._spawn_process_blocking, args, profile)
                self._proc = proc

                ver_err: Optional[str] = None
                if self._process_launcher is None:
                    ready_url, ver_err = await asyncio.to_thread(_probe_devtools_version, ws_url, 8.0, proc)
                    if ready_url:
                        ws_url = ready_url

                last_ws_exc: Optional[Exception] = None
                for attempt in range(4):
                    try:
                        self._cdp_ws = await _ws_connect(ws_url, open_timeout=8)
                        last_ws_exc = None
                        break
                    except Exception as exc:
                        last_ws_exc = exc
                        if proc is not None and proc.poll() is not None:
                            break
                        if attempt < 3:
                            await asyncio.sleep(0.35 * (attempt + 1))
                if last_ws_exc is not None:
                    rc = proc.poll() if proc is not None else None
                    cause = f" (cause: {last_ws_exc.__cause__!r})" if last_ws_exc.__cause__ else ""
                    ver_note = f" /json/version={ver_err!r}" if ver_err else " /json/version=ok"
                    tail = " | ".join(self._stderr_tail[-8:])
                    raise RuntimeError(
                        f"CDP handshake failed for {ws_url}: {type(last_ws_exc).__name__}: {last_ws_exc}{cause}; "
                        f"proc_rc={rc}{ver_note}; stderr={tail}"
                    ) from last_ws_exc

                self._reader_task = asyncio.create_task(self._cdp_reader_loop(), name="sage-browser-cdp")

                # Discover or create primary page target and attach with flatten=True.
                targets_res = await self._cdp("Target.getTargets")
                page_target = next(
                    (t for t in targets_res.get("targetInfos", []) if t.get("type") == "page"),
                    None,
                )
                if page_target is None:
                    created = await self._cdp("Target.createTarget", {"url": "about:blank"})
                    self._target_id = created["targetId"]
                else:
                    self._target_id = page_target["targetId"]

                with suppress(Exception):
                    await self._cdp("Target.setDiscoverTargets", {"discover": True})

                attached = await self._cdp(
                    "Target.attachToTarget",
                    {"targetId": self._target_id, "flatten": True},
                )
                self._session_id = attached["sessionId"]

                await self._page_cdp("Page.enable")
                with suppress(Exception):
                    await self._page_cdp("Runtime.enable")
                await self._page_cdp(
                    "Emulation.setDeviceMetricsOverride",
                    {
                        "width": self.width,
                        "height": self.height,
                        "deviceScaleFactor": 1,
                        "mobile": False,
                    },
                )
                with suppress(Exception):
                    await self._page_cdp("Page.addScriptToEvaluateOnNewDocument", {"source": _SINGLE_TAB_INIT_JS})

                self._running = True
                self._loading = False
                self._last_error = None
                self._broadcast_state()

                await self._sync_screencast()
                await self._navigate_locked(target_url)
                return self.status()
            except Exception as exc:
                self._last_error = str(exc)
                await self._cleanup_locked()
                self._broadcast_state()
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(f"Failed to start Sage's browser: {type(exc).__name__}: {exc}") from exc

    async def stop(self) -> Dict[str, Any]:
        async with self._lifecycle_lock:
            if self._cdp_ws is not None and self._running:
                with suppress(Exception):
                    await asyncio.wait_for(self._cdp("Browser.close"), timeout=1.5)
            await self._cleanup_locked()
            self._last_frame = None
            self._url = HOME_URL
            self._title = "Sage Browser"
            self._can_go_back = False
            self._can_go_forward = False
            self._loading = False
            self._broadcast_state()
            return self.status()

    async def _cleanup_locked(self) -> None:
        self._running = False
        self._loading = False
        self._screencast_active = False
        self._session_id = None
        self._target_id = None

        if self._repaint_task is not None:
            self._repaint_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._repaint_task
            self._repaint_task = None

        reader = self._reader_task
        self._reader_task = None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            with suppress(asyncio.CancelledError):
                await reader

        ws = self._cdp_ws
        self._cdp_ws = None
        if ws is not None:
            with suppress(Exception):
                await asyncio.wait_for(ws.close(), timeout=1.5)

        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError("Browser connection closed."))
        self._pending.clear()

        proc = self._proc
        self._proc = None
        if proc is not None:
            await asyncio.to_thread(self._terminate_proc_sync, proc)

    async def _cdp(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        session_id: Optional[str] = None,
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        ws = self._cdp_ws
        if ws is None:
            raise RuntimeError("Sage's browser is not running.")
        self._cmd_id += 1
        cid = self._cmd_id
        msg: Dict[str, Any] = {"id": cid, "method": method}
        if params:
            msg["params"] = params
        if session_id:
            msg["sessionId"] = session_id

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[cid] = fut
        try:
            await ws.send(json.dumps(msg))
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(cid, None)

    async def _page_cdp(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        if not self._session_id:
            raise RuntimeError("Sage's browser page session is not attached.")
        return await self._cdp(method, params, session_id=self._session_id, timeout=timeout)

    async def _cdp_reader_loop(self) -> None:
        ws = self._cdp_ws
        if ws is None:
            return
        try:
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if "id" in msg:
                    fut = self._pending.get(int(msg["id"]))
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            err = msg["error"]
                            fut.set_exception(RuntimeError(err.get("message", str(err)) if isinstance(err, dict) else str(err)))
                        else:
                            fut.set_result(msg.get("result") or {})
                    continue
                method = msg.get("method")
                params = msg.get("params") or {}
                if method:
                    self._handle_cdp_event(method, params, msg.get("sessionId"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._running:
                self._last_error = f"Browser disconnected: {exc}"
                asyncio.create_task(self._handle_unexpected_disconnect())

    async def _handle_unexpected_disconnect(self) -> None:
        async with self._lifecycle_lock:
            await self._cleanup_locked()
            self._broadcast_state()

    def _handle_cdp_event(self, method: str, params: Dict[str, Any], session_id: Optional[str]) -> None:
        if method == "Page.screencastFrame" and session_id == self._session_id:
            frame_sid = params.get("sessionId")
            b64 = params.get("data") or ""
            if b64:
                with suppress(Exception):
                    self._broadcast_frame(base64.b64decode(b64))
            if frame_sid is not None and self._session_id:
                asyncio.create_task(self._ack_screencast(int(frame_sid)))
        elif method == "Page.frameStartedLoading" and session_id == self._session_id:
            self._loading = True
            self._broadcast_state()
        elif method == "Page.frameStoppedLoading" and session_id == self._session_id:
            self._loading = False
            asyncio.create_task(self._refresh_nav_state())
            self._schedule_repaint_fallback(delay=0.25)
        elif method == "Page.frameNavigated" and session_id == self._session_id:
            frame = params.get("frame") or {}
            if not frame.get("parentId"):
                self._url = self._display_url(str(frame.get("url") or ""))
                if self._url == HOME_URL:
                    self._loading = False
                asyncio.create_task(self._refresh_nav_state())
        elif method == "Page.navigatedWithinDocument" and session_id == self._session_id:
            self._url = self._display_url(str(params.get("url") or ""))
            asyncio.create_task(self._refresh_nav_state())
        elif method == "Page.loadEventFired" and session_id == self._session_id:
            self._loading = False
            asyncio.create_task(self._refresh_nav_state())
            self._schedule_repaint_fallback(delay=0.25)
        elif method == "Page.windowOpen" and session_id == self._session_id:
            popup_url = str(params.get("url") or "")
            if popup_url.startswith(("http://", "https://")):
                asyncio.create_task(self.navigate(popup_url))
        elif method == "Target.targetCreated":
            info = params.get("targetInfo") or {}
            tid = info.get("targetId")
            if (
                self._target_id
                and tid
                and tid != self._target_id
                and info.get("type") == "page"
                and info.get("openerId") == self._target_id
            ):
                popup_url = str(info.get("url") or "")
                asyncio.create_task(self._redirect_popup(tid, popup_url))

    async def _redirect_popup(self, target_id: str, popup_url: str) -> None:
        with suppress(Exception):
            await self._cdp("Target.closeTarget", {"targetId": target_id}, timeout=5.0)
        if popup_url.startswith(("http://", "https://")):
            with suppress(Exception):
                await self.navigate(popup_url)

    async def _ack_screencast(self, frame_session_id: int) -> None:
        with suppress(Exception):
            await self._page_cdp("Page.screencastFrameAck", {"sessionId": frame_session_id}, timeout=5.0)

    async def _refresh_nav_state(self) -> None:
        if not self._running or not self._session_id:
            return
        with suppress(Exception):
            hist = await self._page_cdp("Page.getNavigationHistory", timeout=5.0)
            idx = int(hist.get("currentIndex", 0))
            entries = hist.get("entries") or []
            self._can_go_back = idx > 0
            self._can_go_forward = idx < len(entries) - 1
            if 0 <= idx < len(entries):
                entry = entries[idx]
                self._url = self._display_url(str(entry.get("url") or self._url))
                title = str(entry.get("title") or "").strip()
                if self._url == HOME_URL:
                    self._title = "Sage Home"
                elif title:
                    self._title = title[:200]
            self._broadcast_state()

    def _schedule_repaint_fallback(self, delay: float = 0.35) -> None:
        if not self._running or not self._clients:
            return
        if self._repaint_task is not None and not self._repaint_task.done():
            self._repaint_task.cancel()
        snapshot_ts = self._last_frame_ts

        async def _capture_if_stale() -> None:
            await asyncio.sleep(delay)
            if not self._running or not self._clients:
                return
            if self._last_frame_ts > snapshot_ts + 0.01:
                return
            with suppress(Exception):
                data = await self.screenshot(fmt="jpeg", quality=self._screencast_quality)
                if data:
                    self._broadcast_frame(data)

        self._repaint_task = asyncio.create_task(_capture_if_stale())

    async def _sync_screencast(self) -> None:
        if not self._running or not self._session_id:
            self._screencast_active = False
            return
        active_clients = [c for c in self._clients if not c.paused]
        if not active_clients:
            if self._screencast_active:
                self._screencast_active = False
                with suppress(Exception):
                    await self._page_cdp("Page.stopScreencast", timeout=5.0)
            return

        quality = max(c.quality for c in active_clients)
        every_nth = min(c.every_nth for c in active_clients)
        if (
            self._screencast_active
            and quality == self._screencast_quality
            and every_nth == self._screencast_every_nth
        ):
            return

        self._screencast_quality = quality
        self._screencast_every_nth = every_nth
        with suppress(Exception):
            await self._page_cdp(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": quality,
                    "maxWidth": self.width,
                    "maxHeight": self.height,
                    "everyNthFrame": every_nth,
                },
                timeout=8.0,
            )
            self._screencast_active = True
            self._schedule_repaint_fallback(delay=0.35)

    async def subscribe(self) -> _StreamClient:
        client = _StreamClient()
        self._clients.add(client)
        client.push_state(json.dumps({"type": "state", **self.status()}, allow_nan=False))
        if self._running and self._last_frame is not None:
            client.push_frame(self._last_frame)
        await self._sync_screencast()
        return client

    async def unsubscribe(self, client: _StreamClient) -> None:
        self._clients.discard(client)
        await self._sync_screencast()

    async def update_client_stream(
        self,
        client: _StreamClient,
        *,
        quality: Optional[int] = None,
        every_nth: Optional[int] = None,
        paused: Optional[bool] = None,
    ) -> None:
        if quality is not None:
            client.quality = max(35, min(95, int(quality)))
        if every_nth is not None:
            client.every_nth = max(1, min(15, int(every_nth)))
        if paused is not None:
            client.paused = bool(paused)
        await self._sync_screencast()

    async def _ensure_running(self) -> None:
        if not self._running or not self._session_id:
            await self.start()

    async def _navigate_locked(self, normalized: str) -> None:
        actual = self._home_data if normalized == HOME_URL else normalized
        previous_url = self._url
        self._url = normalized
        self._title = "Sage Home" if normalized == HOME_URL else normalized
        self._loading = True
        self._last_error = None
        self._broadcast_state()
        try:
            res = await self._page_cdp("Page.navigate", {"url": actual}, timeout=45.0)
        except asyncio.TimeoutError as exc:
            tail = " | ".join(self._stderr_tail[-6:])
            self._loading = False
            self._last_error = f"Navigation timed out for {normalized}"
            raise asyncio.TimeoutError(f"Page.navigate timed out for {normalized}; stderr={tail}") from exc
        if res.get("errorText") and res["errorText"] != "net::ERR_ABORTED":
            self._last_error = str(res["errorText"])
            self._loading = False
        elif normalized == HOME_URL:
            self._loading = False
        await self._refresh_nav_state()
        # Page.navigate's CDP reply can arrive before Chromium updates its history
        # (notably on Windows Edge). Do not let a stale history snapshot report the
        # previous page as the successful destination in this REST response.
        if self._url == previous_url and normalized != previous_url and not res.get("errorText"):
            self._url = normalized
            self._title = normalized
        self._schedule_repaint_fallback(delay=0.35)

    async def navigate(self, raw_url: str) -> Dict[str, Any]:
        normalized = normalize_url(raw_url)
        await self._ensure_running()
        await self._navigate_locked(normalized)
        return self.status()

    async def history_step(self, delta: int) -> Dict[str, Any]:
        await self._ensure_running()
        hist = await self._page_cdp("Page.getNavigationHistory", timeout=8.0)
        idx = int(hist.get("currentIndex", 0))
        entries = hist.get("entries") or []
        target = idx + delta
        if 0 <= target < len(entries):
            self._loading = True
            self._broadcast_state()
            await self._page_cdp("Page.navigateToHistoryEntry", {"entryId": entries[target]["id"]}, timeout=15.0)
            await self._refresh_nav_state()
            self._schedule_repaint_fallback(delay=0.35)
        return self.status()

    async def reload(self) -> Dict[str, Any]:
        await self._ensure_running()
        self._loading = True
        self._broadcast_state()
        await self._page_cdp("Page.reload", timeout=20.0)
        self._schedule_repaint_fallback(delay=0.35)
        return self.status()

    async def _resolve_element_center(self, element_id: int) -> Tuple[float, float]:
        expr = f"""(() => {{
          const el = document.querySelector('[data-sage-id="{int(element_id)}"]');
          if (!el) return null;
          el.scrollIntoView({{block: 'center', inline: 'center', behavior: 'instant'}});
          const r = el.getBoundingClientRect();
          return {{x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height}};
        }})()"""
        res = await self._page_cdp(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True},
            timeout=8.0,
        )
        val = (res.get("result") or {}).get("value")
        if not isinstance(val, dict):
            raise LookupError(f"Element id {element_id} not found. Call /api/browser/text to refresh element ids.")
        x = max(0.0, min(float(self.width - 1), float(val["x"])))
        y = max(0.0, min(float(self.height - 1), float(val["y"])))
        return x, y

    async def mouse(self, req: MouseRequest) -> None:
        if not self._running or not self._session_id:
            if req.event == "wheel":
                raise RuntimeError("Sage's browser is in standby. Start it first.")
            return
        x = max(0.0, min(float(self.width - 1), float(req.x)))
        y = max(0.0, min(float(self.height - 1), float(req.y)))
        if req.event == "wheel":
            await self._page_cdp(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseWheel",
                    "x": x,
                    "y": y,
                    "deltaX": float(req.delta_x),
                    "deltaY": float(req.delta_y),
                    "modifiers": req.modifiers,
                },
            )
            return
        cdp_type = {"move": "mouseMoved", "down": "mousePressed", "up": "mouseReleased"}[req.event]
        params: Dict[str, Any] = {
            "type": cdp_type,
            "x": x,
            "y": y,
            "button": req.button,
            "buttons": req.buttons,
            "modifiers": req.modifiers,
        }
        if cdp_type in ("mousePressed", "mouseReleased"):
            params["clickCount"] = max(1, req.click_count)
        await self._page_cdp("Input.dispatchMouseEvent", params)

    async def click(self, req: ClickRequest) -> Dict[str, Any]:
        await self._ensure_running()
        if req.element_id is not None:
            x, y = await self._resolve_element_center(req.element_id)
        elif req.x is not None and req.y is not None:
            x, y = float(req.x), float(req.y)
        else:
            raise ValueError("Provide either (x, y) or element_id.")
        btn_mask = {"left": 1, "right": 2, "middle": 4}.get(req.button, 1)
        await self.mouse(MouseRequest(event="move", x=x, y=y, modifiers=req.modifiers))
        await self.mouse(MouseRequest(event="down", x=x, y=y, button=req.button, buttons=btn_mask, click_count=req.click_count, modifiers=req.modifiers))
        await self.mouse(MouseRequest(event="up", x=x, y=y, button=req.button, buttons=0, click_count=req.click_count, modifiers=req.modifiers))
        self._schedule_repaint_fallback(delay=0.2)
        return {"ok": True, "x": round(x, 1), "y": round(y, 1)}

    async def key(self, req: KeyRequest) -> None:
        if not self._running or not self._session_id:
            return
        key_name = req.key
        spec = _SPECIAL_KEYS.get(key_name)
        code = req.code or (spec[0] if spec else (f"Key{key_name.upper()}" if len(key_name) == 1 and key_name.isalpha() else ""))
        vk = req.windows_virtual_key_code if req.windows_virtual_key_code is not None else (
            spec[1] if spec else (ord(key_name.upper()) if len(key_name) == 1 else 0)
        )
        text = req.text or (spec[2] if spec else (key_name if len(key_name) == 1 and not (req.modifiers & (2 | 4)) else ""))

        base: Dict[str, Any] = {
            "key": " " if key_name == "Space" else key_name,
            "modifiers": req.modifiers,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        if code:
            base["code"] = code

        if req.event in ("down", "press"):
            down_params = dict(base)
            if text:
                down_params["type"] = "keyDown"
                down_params["text"] = text
                down_params["unmodifiedText"] = text
            else:
                down_params["type"] = "rawKeyDown"
            await self._page_cdp("Input.dispatchKeyEvent", down_params)
        if req.event in ("up", "press"):
            up_params = dict(base)
            up_params["type"] = "keyUp"
            await self._page_cdp("Input.dispatchKeyEvent", up_params)

    async def insert_text(self, text: str) -> None:
        if not self._running or not self._session_id:
            return
        if text:
            await self._page_cdp("Input.insertText", {"text": text})
            self._schedule_repaint_fallback(delay=0.15)

    async def type_text(self, req: TypeRequest) -> Dict[str, Any]:
        await self._ensure_running()
        if req.element_id is not None:
            await self.click(ClickRequest(element_id=req.element_id))
        if req.clear:
            mod = 4 if sys.platform == "darwin" else 2  # Meta / Ctrl
            await self.key(KeyRequest(key="a", code="KeyA", modifiers=mod, event="press"))
            await self.key(KeyRequest(key="Backspace", event="press"))
        if req.text:
            await self.insert_text(req.text)
        if req.submit:
            await self.key(KeyRequest(key="Enter", event="press"))
        return {"ok": True, "length": len(req.text), "submitted": req.submit}

    async def resize(self, width: int, height: int) -> Dict[str, Any]:
        self.width = max(MIN_WIDTH, min(MAX_WIDTH, int(width)))
        self.height = max(MIN_HEIGHT, min(MAX_HEIGHT, int(height)))
        if self._running and self._session_id:
            await self._page_cdp(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": self.width,
                    "height": self.height,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            self._screencast_active = False
            await self._sync_screencast()
            self._schedule_repaint_fallback(delay=0.2)
            self._broadcast_state()
        return self.status()

    async def screenshot(self, *, fmt: str = "jpeg", quality: int = 85) -> bytes:
        if not self._running or not self._session_id:
            raise RuntimeError("Sage's browser is in standby. Call POST /api/browser/start or /navigate first.")
        params: Dict[str, Any] = {"format": fmt}
        if fmt == "jpeg":
            params["quality"] = max(25, min(100, int(quality)))
        try:
            res = await self._page_cdp("Page.captureScreenshot", params, timeout=30.0)
        except asyncio.TimeoutError as exc:
            tail = " | ".join(self._stderr_tail[-6:])
            raise asyncio.TimeoutError(f"Page.captureScreenshot timed out; stderr={tail}") from exc
        b64 = res.get("data") or ""
        return base64.b64decode(b64) if b64 else b""

    async def extract_text(self) -> Dict[str, Any]:
        if not self._running or not self._session_id:
            raise RuntimeError("Sage's browser is in standby. Call POST /api/browser/start or /navigate first.")
        try:
            res = await self._page_cdp(
                "Runtime.evaluate",
                {"expression": _EXTRACT_TEXT_JS, "returnByValue": True},
                timeout=25.0,
            )
        except asyncio.TimeoutError as exc:
            tail = " | ".join(self._stderr_tail[-6:])
            raise asyncio.TimeoutError(f"Runtime.evaluate (extract_text) timed out; stderr={tail}") from exc
        val = (res.get("result") or {}).get("value")
        if not isinstance(val, dict):
            return {
                "title": self._title,
                "url": self._url,
                "scroll_y": 0,
                "scroll_height": self.height,
                "viewport_width": self.width,
                "viewport_height": self.height,
                "truncated": False,
                "text": "",
                "elements": [],
            }
        val["url"] = self._display_url(str(val.get("url") or self._url))
        if val["url"] == HOME_URL and not val.get("title"):
            val["title"] = "Sage Home"
        return val


# ---------------------------------------------------------------------------
# FastAPI router (embedded manager OR optional loopback proxy)
# ---------------------------------------------------------------------------

def _proxy_http_sync(
    upstream: str,
    method: str,
    path: str,
    query: str,
    body: Optional[bytes],
    timeout: float = 30.0,
) -> Tuple[int, str, bytes]:
    url = f"{upstream}{path}"
    if query:
        url = f"{url}?{query}"
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "application/json")
            return resp.status, ctype, resp.read()
    except urllib.error.HTTPError as exc:
        ctype = exc.headers.get("Content-Type", "application/json") if exc.headers else "application/json"
        return exc.code, ctype, exc.read()


def create_browser_router(
    manager: SageBrowserManager,
    *,
    is_enabled: Callable[[], bool],
    is_request_allowed: Callable[[Request], bool],
    is_ws_allowed: Callable[[WebSocket], bool],
    upstream_url: Optional[str] = None,
) -> APIRouter:
    """Create ``/api/browser/*`` and ``/ws/browser`` routes."""
    router = APIRouter()
    upstream = validate_external_upstream(upstream_url or "")

    def _require_access(request: Request) -> None:
        if not is_enabled() or not is_request_allowed(request):
            raise HTTPException(
                status_code=403,
                detail="Sage's browser is restricted to local loopback sessions (127.0.0.1).",
            )

    async def _proxy(request: Request, subpath: str, method: str, payload: Optional[bytes] = None) -> Response:
        assert upstream is not None
        try:
            code, ctype, data = await asyncio.to_thread(
                _proxy_http_sync,
                upstream,
                method,
                subpath,
                request.url.query,
                payload,
            )
            return Response(content=data, status_code=code, media_type=ctype.split(";")[0].strip())
        except (urllib.error.URLError, OSError) as exc:
            raise HTTPException(status_code=503, detail=f"External Sage browser at {upstream} unreachable: {exc}")

    @router.get("/api/browser/status")
    async def browser_status(request: Request):
        if not is_enabled() or not is_request_allowed(request):
            return JSONResponse(manager.status(
                enabled=False,
                reason="Sage's browser activates automatically on local loopback sessions (127.0.0.1). Run Artemis.exe or python sage_browser.py locally.",
            ))
        if upstream is not None:
            try:
                code, _, data = await asyncio.to_thread(_proxy_http_sync, upstream, "GET", "/api/browser/status", "", None, 3.0)
                if code == 200:
                    obj = json.loads(data.decode("utf-8"))
                    obj["mode"] = "external"
                    obj["upstream"] = upstream
                    return JSONResponse(obj)
            except Exception:
                pass
            return JSONResponse({
                **manager.status(enabled=True),
                "available": False,
                "running": False,
                "mode": "external",
                "upstream": upstream,
                "engine": "external",
                "engine_name": f"External ({upstream})",
                "reason": f"External Sage browser service at {upstream} is offline. Start it with: python sage_browser.py",
            })
        return JSONResponse(manager.status(enabled=True))

    @router.post("/api/browser/start")
    async def browser_start(request: Request, body: Optional[StartRequest] = None):
        _require_access(request)
        if upstream is not None:
            raw = body.model_dump_json().encode("utf-8") if body else b"{}"
            return await _proxy(request, "/api/browser/start", "POST", raw)
        log_event("INFO", "web-browser", "Embedded browser start requested", details={"initial_url": (body.url or "")[:400] if body else ""})
        try:
            state = await manager.start(body.url if body else None)
            log_event("INFO", "web-browser", "Embedded browser started", details={"engine": state.get("engine_name"), "url": state.get("url")})
            return JSONResponse(state)
        except ValueError as exc:
            log_event("WARNING", "web-browser", "Browser start URL rejected", details={"error": exc})
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            log_exception("web-browser", "Embedded browser failed to start", exc, details={
                "binary": manager._binary.path if manager._binary else None,
                "stderr_tail": manager._stderr_tail[-12:],
                "profile_dir": manager.profile_dir,
            })
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/stop")
    async def browser_stop(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/stop", "POST", b"{}")
        return JSONResponse(await manager.stop())

    @router.post("/api/browser/navigate")
    async def browser_navigate(request: Request, body: NavigateRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/navigate", "POST", body.model_dump_json().encode("utf-8"))
        try:
            return JSONResponse(await manager.navigate(body.url))
        except ValueError as exc:
            log_event("WARNING", "web-browser", "Navigation URL rejected", details={"error": exc})
            raise HTTPException(status_code=400, detail=str(exc))
        except asyncio.TimeoutError as exc:
            log_exception("web-browser", "Navigation timed out", exc, details={"url": body.url[:400], "stderr_tail": manager._stderr_tail[-8:]})
            raise HTTPException(status_code=504, detail=str(exc) or "Sage's browser navigation timed out.")
        except RuntimeError as exc:
            log_exception("web-browser", "Navigation failed", exc, details={"url": body.url[:400], "stderr_tail": manager._stderr_tail[-8:]})
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/home")
    async def browser_home(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/home", "POST", b"{}")
        try:
            return JSONResponse(await manager.navigate(HOME_URL))
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc) or "Sage's browser home navigation timed out.")
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/back")
    async def browser_back(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/back", "POST", b"{}")
        try:
            return JSONResponse(await manager.history_step(-1))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/forward")
    async def browser_forward(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/forward", "POST", b"{}")
        try:
            return JSONResponse(await manager.history_step(1))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/reload")
    async def browser_reload(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/reload", "POST", b"{}")
        try:
            return JSONResponse(await manager.reload())
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/click")
    async def browser_click(request: Request, body: ClickRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/click", "POST", body.model_dump_json().encode("utf-8"))
        try:
            return JSONResponse(await manager.click(body))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/type")
    async def browser_type(request: Request, body: TypeRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/type", "POST", body.model_dump_json().encode("utf-8"))
        try:
            return JSONResponse(await manager.type_text(body))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/key")
    async def browser_key(request: Request, body: KeyRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/key", "POST", body.model_dump_json().encode("utf-8"))
        try:
            await manager.key(body)
            return JSONResponse({"ok": True})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/scroll")
    async def browser_scroll(request: Request, body: ScrollRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/scroll", "POST", body.model_dump_json().encode("utf-8"))
        try:
            await manager.mouse(MouseRequest(event="wheel", x=body.x, y=body.y, delta_x=body.delta_x, delta_y=body.delta_y))
            return JSONResponse({"ok": True})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/mouse")
    async def browser_mouse(request: Request, body: MouseRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/mouse", "POST", body.model_dump_json().encode("utf-8"))
        try:
            await manager.mouse(body)
            return JSONResponse({"ok": True})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.post("/api/browser/resize")
    async def browser_resize(request: Request, body: ResizeRequest):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/resize", "POST", body.model_dump_json().encode("utf-8"))
        try:
            return JSONResponse(await manager.resize(body.width, body.height))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.get("/api/browser/screenshot")
    async def browser_screenshot(
        request: Request,
        format: str = Query(default="jpeg", pattern="^(jpeg|png)$"),
        quality: int = Query(default=85, ge=25, le=100),
    ):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/screenshot", "GET")
        try:
            data = await manager.screenshot(fmt=format, quality=quality)
            return Response(
                content=data,
                media_type="image/png" if format == "png" else "image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc) or "Sage's browser screenshot timed out.")
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.get("/api/browser/text")
    async def browser_text(request: Request):
        _require_access(request)
        if upstream is not None:
            return await _proxy(request, "/api/browser/text", "GET")
        try:
            return JSONResponse(await manager.extract_text())
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc) or "Sage's browser text extraction timed out.")
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @router.websocket("/ws/browser")
    async def browser_ws(ws: WebSocket):
        if not is_enabled() or not is_ws_allowed(ws):
            await ws.close(code=1008)
            return
        await ws.accept()

        if upstream is not None:
            up_ws_url = upstream.replace("http://", "ws://", 1) + "/ws/browser"
            try:
                async with _ws_connect(up_ws_url, open_timeout=5) as up_ws:
                    async def _c2u() -> None:
                        while True:
                            txt = await ws.receive_text()
                            await up_ws.send(txt)

                    async def _u2c() -> None:
                        async for msg in up_ws:
                            if isinstance(msg, bytes):
                                await ws.send_bytes(msg)
                            else:
                                await ws.send_text(msg)

                    t1 = asyncio.create_task(_c2u())
                    t2 = asyncio.create_task(_u2c())
                    done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                    for t in pending:
                        t.cancel()
                    for t in done:
                        with suppress(Exception):
                            t.result()
            except Exception as exc:
                with suppress(Exception):
                    await ws.send_text(json.dumps({
                        "type": "state",
                        **manager.status(enabled=True),
                        "available": False,
                        "running": False,
                        "mode": "external",
                        "reason": f"External Sage browser unreachable: {exc}",
                    }))
                    await ws.close(code=1011)
            return

        client = await manager.subscribe()

        async def _sender() -> None:
            while True:
                kind, data = await client.queue.get()
                if kind == "frame":
                    await ws.send_bytes(data)
                else:
                    await ws.send_text(data)

        sender_task = asyncio.create_task(_sender())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                try:
                    if mtype == "mouse":
                        if manager.is_running:
                            await manager.mouse(MouseRequest(**{k: v for k, v in msg.items() if k != "type"}))
                    elif mtype == "key":
                        if manager.is_running:
                            await manager.key(KeyRequest(
                                key=str(msg.get("key") or ""),
                                code=str(msg.get("code") or ""),
                                text=str(msg.get("text") or ""),
                                modifiers=int(msg.get("modifiers") or 0),
                                event=str(msg.get("event") or "press"),
                                windows_virtual_key_code=msg.get("windowsVirtualKeyCode"),
                            ))
                    elif mtype == "insert_text":
                        if manager.is_running:
                            await manager.insert_text(str(msg.get("text") or "")[:16_000])
                    elif mtype == "navigate":
                        await manager.navigate(str(msg.get("url") or ""))
                    elif mtype == "action":
                        act = str(msg.get("action") or "")
                        if act == "start":
                            await manager.start(msg.get("url"))
                        elif act == "stop":
                            await manager.stop()
                        elif act == "back":
                            await manager.history_step(-1)
                        elif act == "forward":
                            await manager.history_step(1)
                        elif act == "reload":
                            await manager.reload()
                        elif act == "home":
                            await manager.navigate(HOME_URL)
                    elif mtype == "quality":
                        await manager.update_client_stream(
                            client,
                            quality=msg.get("quality"),
                            every_nth=msg.get("every_nth_frame"),
                            paused=msg.get("paused"),
                        )
                except Exception as exc:
                    client.push_state(json.dumps({"type": "error", "message": str(exc)}))
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            with suppress(asyncio.CancelledError):
                await sender_task
            await manager.unsubscribe(client)

    media_manager = SageMediaManager()
    register_channel_routes(
        router,
        media=media_manager,
        normalize_fn=normalize_url,
        is_enabled=is_enabled,
        is_request_allowed=is_request_allowed,
        require_access=_require_access,
        broadcast_fn=manager.broadcast_json,
    )

    return router


# ---------------------------------------------------------------------------
# Standalone CLI daemon (default 127.0.0.1:9095)
# ---------------------------------------------------------------------------

def _is_loopback_ws(ws: WebSocket, *, allow_remote: bool, allowed_origins: Set[str]) -> bool:
    origin = (ws.headers.get("origin") or "").strip().rstrip("/").lower()
    host_only = extract_host_only(ws.headers.get("host", ""))
    if origin:
        if origin in allowed_origins:
            return True
        parsed = urllib.parse.urlparse(origin)
        oh = (parsed.hostname or "").lower()
        if parsed.scheme in ("http", "https") and oh in ("127.0.0.1", "localhost", "::1") and host_only in LOOPBACK_HOSTS:
            return True
        if parsed.scheme in ("http", "https") and parsed.netloc.lower() == (ws.headers.get("host") or "").strip().lower():
            return True
        return False
    if allow_remote:
        return True
    client_host = (ws.client.host if ws.client else "") or ""
    return client_host.lower() in LOOPBACK_HOSTS


def create_standalone_app(
    *,
    data_dir: Path,
    browser_path: Optional[str] = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    allow_remote: bool = False,
    cors_origins: Optional[List[str]] = None,
    observatory_url: str = "http://127.0.0.1:7860/",
) -> FastAPI:
    allowed_origins = {o.strip().rstrip("/").lower() for o in (cors_origins or []) if o.strip()}
    manager = SageBrowserManager(
        data_dir_provider=lambda: data_dir,
        browser_path=browser_path,
        width=width,
        height=height,
        observatory_url=observatory_url,
        mode="standalone",
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await manager.stop()

    standalone = FastAPI(title="Sage Standalone Browser Service", version="1.0.0", lifespan=_lifespan)

    @standalone.middleware("http")
    async def _origin_guard(request: Request, call_next):
        origin = (request.headers.get("origin") or "").strip()
        norm = origin.rstrip("/").lower()
        host_hdr = (request.headers.get("host") or "").strip().lower()
        allowed = not origin or norm in allowed_origins
        if origin and not allowed:
            parsed = urllib.parse.urlparse(norm)
            if parsed.scheme in ("http", "https"):
                if parsed.netloc == host_hdr:
                    allowed = True
                elif (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1") and extract_host_only(host_hdr) in LOOPBACK_HOSTS:
                    allowed = True
        if request.method == "OPTIONS" and origin:
            if not allowed:
                return JSONResponse({"detail": "Cross-origin preflight blocked."}, status_code=403)
            return Response(status_code=204, headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
            })
        if origin and not allowed and request.method in ("POST", "PUT", "DELETE", "PATCH"):
            return JSONResponse({"detail": "Cross-origin request blocked."}, status_code=403)
        resp = await call_next(request)
        if origin and allowed:
            resp.headers["Access-Control-Allow-Origin"] = origin
        return resp

    def _req_allowed(request: Request) -> bool:
        if allow_remote:
            return True
        for hdr in ("x-forwarded-for", "x-forwarded-host", "forwarded"):
            if request.headers.get(hdr):
                return False
        client_host = (request.client.host if request.client else "") or ""
        return client_host.lower() in LOOPBACK_HOSTS

    @standalone.get("/health")
    async def health():
        return {"ok": True, **manager.status(enabled=True)}

    standalone.include_router(create_browser_router(
        manager,
        is_enabled=lambda: True,
        is_request_allowed=_req_allowed,
        is_ws_allowed=lambda ws: _is_loopback_ws(ws, allow_remote=allow_remote, allowed_origins=allowed_origins),
    ))
    return standalone


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sage standalone isolated browser service (CDP)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_STANDALONE_PORT, help=f"Bind port (default: {DEFAULT_STANDALONE_PORT}; 8000 is banned)")
    parser.add_argument("--data-dir", default=str(Path.home() / ".neural-sim"), help="Directory storing sage_browser_profile")
    parser.add_argument("--browser-path", default=None, help="Explicit path to Edge/Chrome/Chromium executable")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help=f"Viewport width (default: {DEFAULT_WIDTH})")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help=f"Viewport height (default: {DEFAULT_HEIGHT})")
    parser.add_argument("--observatory-url", default="http://127.0.0.1:7860/", help="Link target for Observatory tile on sage://home")
    parser.add_argument("--cors-origin", action="append", default=[], help="Extra allowed CORS origin (repeatable)")
    parser.add_argument("--allow-remote", action="store_true", help="Allow non-loopback clients when binding to 0.0.0.0")
    args = parser.parse_args(argv)
    if args.port in BANNED_PORTS:
        parser.error(f"Port {args.port} is banned (reserved/collides with PdaNet). Use another port such as {DEFAULT_STANDALONE_PORT}.")
    if not (1 <= args.port <= 65535):
        parser.error("Port must be between 1 and 65535.")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        parser.error("Binding to a non-loopback host requires --allow-remote.")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    import uvicorn

    args = parse_args(argv)
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost,172.16.0.0/12")
    app = create_standalone_app(
        data_dir=Path(args.data_dir).expanduser().resolve(),
        browser_path=args.browser_path,
        width=args.width,
        height=args.height,
        allow_remote=args.allow_remote,
        cors_origins=args.cors_origin,
        observatory_url=args.observatory_url,
    )
    print(f"[sage-browser] Listening on http://{args.host}:{args.port} (profile: {Path(args.data_dir) / 'sage_browser_profile'})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

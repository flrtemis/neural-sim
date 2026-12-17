"""
sage_monitor_channels.py — Zero-bloat MEDIA & READER channels for Sage's 3D wall monitor.

Complements ``sage_browser.py`` (the full Chromium/Edge CDP WEB channel) so Sage's
wall monitor behaves like a real multi-input display instead of spinning up a full
browser engine for every task:

  1. MEDIA channel (YouTube / direct URLs / local video & audio files):
     - Local files (mp4, webm, ogg, mov, mp3, wav, m4a, flac, etc.) stream via
       same-origin HTTP 206 Range requests (0 extra installs, instant seek).
     - Direct http(s):// media URLs proxy through the same-origin stream endpoint
       so Three.js ``VideoTexture``, ``ctx.drawImage`` still-frame snapshots for
       Sage, and Web Audio 3D spatial sound never hit CORS taint.
     - YouTube (and yt-dlp-supported URLs / ``ytsearch:`` queries) and HLS/DASH
       streams (``.m3u8`` / ``.mpd``) resolve dynamically using whichever optional
       tools are installed on the host: ``yt-dlp`` + ``ffmpeg`` (lossless ``-c copy``
       remux or H.264/AAC fragmented-MP4 transcode), ``mpv`` (encoding-mode pipe
       with ``ytdl_hook``), or direct progressive HTTP proxy — with first-chunk
       startup verification, server-side seek (``?t=``), automatic fallback across
       engines, and caption/transcript extraction for Sage.
     - 0 idle RAM: no browser engine or persistent player runs when idle.

  2. READER channel (``lynx`` or built-in stdlib HTML-to-text browser):
     - Uses ``lynx -dump`` when installed, or a clean stdlib ``html.parser`` reader
       natively on Windows/Linux/macOS with numbered clickable links.
     - Includes offline ``sage://home`` and ``sage://help`` pages.
     - Returns the exact same ``{title, url, text, elements, truncated}`` shape as
       the WEB channel so Sage (and the Sage View drawer) can read & navigate it
       immediately with <1 MB RAM.

Depends strictly on the Python standard library (plus FastAPI/Pydantic already used
by Neural-Sim). Does NOT import ``httpx``.
"""

from __future__ import annotations

import html
import importlib.util
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from diagnostics import log_event, log_exception

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_USER_AGENT = "SageMonitor/2.0 (+https://github.com/flrtemis/neural-sim)"

_DIRECT_VIDEO_EXTS = frozenset({".mp4", ".m4v", ".webm", ".ogv", ".mov"})
_DIRECT_AUDIO_EXTS = frozenset({".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".aac"})
_REMUX_VIDEO_EXTS = frozenset({
    ".mkv", ".avi", ".ts", ".m2ts", ".flv", ".wmv", ".wma",
    ".m4b", ".alac", ".aiff", ".mpg", ".mpeg", ".3gp", ".vob", ".rmvb",
})
_STREAM_MANIFEST_EXTS = frozenset({".m3u8", ".mpd"})
_ALL_MEDIA_EXTS = _DIRECT_VIDEO_EXTS | _DIRECT_AUDIO_EXTS | _REMUX_VIDEO_EXTS | _STREAM_MANIFEST_EXTS

_MANIFEST_MIMES = frozenset({
    "application/vnd.apple.mpegurl",
    "application/x-mpegurl",
    "audio/mpegurl",
    "audio/x-mpegurl",
    "application/dash+xml",
})

_MANIFEST_PROTOCOLS = frozenset({
    "m3u8", "m3u8_native", "m3u8_frag_urls",
    "http_dash_segments", "dash", "rtmp", "rtmps", "rtsp", "rtsps", "mms", "mmsh",
})

_YTDLP_HOST_RE = re.compile(
    r"(?:^|\.)(youtube\.com|youtu\.be|youtube-nocookie\.com|vimeo\.com|twitch\.tv|"
    r"soundcloud\.com|dailymotion\.com|bilibili\.com|bandcamp\.com|"
    r"rumble\.com|odysee\.com|kick\.com|mixcloud\.com|tiktok\.com)$",
    re.IGNORECASE,
)

_MEDIA_MODES = frozenset({
    "file", "remote", "ffmpeg_mux", "ffmpeg_remux", "ffmpeg_file", "ffmpeg_transcode", "mpv_pipe",
})
_ENGINE_PREFS = frozenset({"auto", "stream", "ffmpeg", "mpv"})

_MIME_OVERRIDES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".ogv": "video/ogg",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}

_MAX_READER_BYTES = 1_500_000
_MAX_READER_CHARS = 60_000
_MAX_READER_LINKS = 240
_MAX_TRANSCRIPT_BYTES = 800_000
_MAX_TRANSCRIPT_CHARS = 32_000
_MAX_MEDIA_ITEMS = 12
_MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
_STREAM_CHUNK = 65_536


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return host in _LOOPBACK_HOSTS


def _diagnostic_source(raw: str) -> str:
    """Keep media diagnostics useful without copying signed URL query tokens."""
    text = str(raw or "")[:4096]
    try:
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme in ("http", "https"):
            return f"{parsed.scheme}://{parsed.hostname or ''}{parsed.path[:220]}"
    except Exception:
        pass
    return Path(text.strip('"')).name[:220] or "(empty)"


def _open_url(req: urllib.request.Request, *, timeout: float = 12.0):
    """Open loopback URLs bypassing system proxy; external URLs follow system proxy."""
    if _is_loopback_url(req.full_url):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _win_no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _subprocess_env_for_url(url: str, tools: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    if _is_loopback_url(url):
        existing = env.get("NO_PROXY") or env.get("no_proxy") or ""
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for h in ("127.0.0.1", "localhost", "::1"):
            if h not in parts:
                parts.append(h)
        joined = ",".join(parts)
        env["NO_PROXY"] = joined
        env["no_proxy"] = joined
    if tools:
        extra_dirs: List[str] = []
        for key in ("ytdlp", "ffmpeg", "mpv"):
            ref = tools.get(key)
            if not ref or ref.endswith(" -m yt_dlp"):
                continue
            parent = str(Path(ref).parent)
            if parent and parent not in extra_dirs:
                extra_dirs.append(parent)
        if extra_dirs:
            cur_path = env.get("PATH") or ""
            sep = os.pathsep
            existing_parts = cur_path.split(sep) if cur_path else []
            prefix = [d for d in extra_dirs if d not in existing_parts]
            if prefix:
                env["PATH"] = sep.join(prefix + existing_parts)
    return env


_WINGET_PKG_PREFIXES = {
    "mpv": ("mpv", "shinchiro.mpv", "zhongfly.mpv", "stax76.mpv"),
    "yt-dlp": ("yt-dlp",),
    "ffmpeg": ("gyan.ffmpeg", "btbn.ffmpeg", "ffmpeg"),
    "lynx": ("lynx",),
}


def _app_search_dirs() -> List[Path]:
    """Check the folder containing Artemis.exe (or source repo) plus bin/ & tools/."""
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    return [d for d in (base, base / "tools", base / "bin") if d.is_dir()]


def _extra_win_search_dirs() -> List[Path]:
    if sys.platform != "win32":
        return []
    dirs: List[Path] = []
    lad = os.environ.get("LOCALAPPDATA", "")
    ad = os.environ.get("APPDATA", "")
    up = os.environ.get("USERPROFILE", "")
    pd = os.environ.get("PROGRAMDATA", "")
    pf = os.environ.get("PROGRAMFILES", "")
    if lad:
        dirs.extend([
            Path(lad) / "Microsoft" / "WinGet" / "Links",
            Path(lad) / "Programs" / "mpv.net",
            Path(lad) / "Programs" / "mpv",
        ])
        py_root = Path(lad) / "Programs" / "Python"
        if py_root.is_dir():
            with suppress(OSError):
                for child in sorted(py_root.iterdir(), reverse=True):
                    sc = child / "Scripts"
                    if sc.is_dir():
                        dirs.append(sc)
    if ad:
        py_user = Path(ad) / "Python"
        if py_user.is_dir():
            with suppress(OSError):
                for child in sorted(py_user.iterdir(), reverse=True):
                    sc = child / "Scripts"
                    if sc.is_dir():
                        dirs.append(sc)
    if pf:
        dirs.extend([
            Path(pf) / "mpv.net",
            Path(pf) / "mpv",
            Path(pf) / "ffmpeg" / "bin",
            Path(pf) / "yt-dlp",
        ])
    if up:
        dirs.extend([
            Path(up) / "scoop" / "shims",
            Path(up) / "scoop" / "apps" / "mpv" / "current",
            Path(up) / "scoop" / "apps" / "ffmpeg" / "current" / "bin",
            Path(up) / "scoop" / "apps" / "yt-dlp" / "current",
        ])
    if pd:
        dirs.append(Path(pd) / "chocolatey" / "bin")
    dirs.extend([Path(r"C:\mpv"), Path(r"C:\ffmpeg\bin"), Path(r"C:\yt-dlp")])
    return [d for d in dirs if d.is_dir()]


def _search_winget_packages(name: str, exe_name: str) -> Optional[str]:
    """Bounded shallow scan under WinGet\\Packages when a tool isn't in Links/PATH."""
    if sys.platform != "win32":
        return None
    lad = os.environ.get("LOCALAPPDATA", "")
    if not lad:
        return None
    pkgs = Path(lad) / "Microsoft" / "WinGet" / "Packages"
    if not pkgs.is_dir():
        return None
    prefixes = _WINGET_PKG_PREFIXES.get(name, (name.lower(),))
    try:
        for pkg in sorted(pkgs.iterdir(), reverse=True):
            if not pkg.is_dir():
                continue
            low = pkg.name.lower()
            if not any(low.startswith(p) for p in prefixes):
                continue
            for rel in (exe_name, f"bin/{exe_name}"):
                cand = pkg / rel
                if cand.is_file():
                    return str(cand)
            # One extra nested level for versioned zip folders (e.g. ffmpeg-7.x-full_build/bin)
            with suppress(OSError):
                for sub in pkg.iterdir():
                    if not sub.is_dir():
                        continue
                    for rel in (exe_name, f"bin/{exe_name}"):
                        cand = sub / rel
                        if cand.is_file():
                            return str(cand)
    except OSError:
        return None
    return None


def _prefer_exe_over_com(found: str, name: str) -> str:
    """On Windows, prefer mpv.exe over mpv.com so terminating the process reaps mpv directly."""
    if sys.platform == "win32" and name == "mpv" and found.lower().endswith(".com"):
        sib = Path(found).with_suffix(".exe")
        if sib.is_file():
            return str(sib)
    return found


def _find_cli(
    name: str,
    env_var: str,
    sibling_dirs: Optional[List[Path]] = None,
    *,
    app_dirs: Optional[List[Path]] = None,
    extra_win_dirs: Optional[List[Path]] = None,
) -> Optional[str]:
    override = (os.environ.get(env_var) or "").strip()
    if override and Path(override).is_file():
        return _prefer_exe_over_com(str(Path(override).resolve()), name)
    exe_name = f"{name}.exe" if sys.platform == "win32" else name
    for d in (app_dirs if app_dirs is not None else _app_search_dirs()):
        cand = d / exe_name
        if cand.is_file():
            return _prefer_exe_over_com(str(cand), name)
    found = shutil.which(name)
    if found:
        return _prefer_exe_over_com(found, name)
    win_dirs = extra_win_dirs if extra_win_dirs is not None else _extra_win_search_dirs()
    for d in list(sibling_dirs or []) + win_dirs:
        cand = d / exe_name
        if cand.is_file():
            return _prefer_exe_over_com(str(cand), name)
    return _search_winget_packages(name, exe_name)


_TOOLS_CACHE_TTL = 30.0
_tools_cache_lock = threading.Lock()
_tools_cache_key: Optional[Tuple[Any, ...]] = None
_tools_cache_ts: float = 0.0
_tools_cache_val: Optional[Dict[str, Optional[str]]] = None


def clear_tool_cache() -> None:
    """Invalidate the cached CLI tool discovery snapshot."""
    global _tools_cache_key, _tools_cache_ts, _tools_cache_val
    with _tools_cache_lock:
        _tools_cache_key = None
        _tools_cache_ts = 0.0
        _tools_cache_val = None


def discover_media_tools(*, refresh: bool = False) -> Dict[str, Optional[str]]:
    """Auto-detect optional companion CLI tools (mpv, yt-dlp, ffmpeg, lynx), cached briefly."""
    global _tools_cache_key, _tools_cache_ts, _tools_cache_val
    cache_key = (
        os.environ.get("SAGE_MPV_BIN", ""),
        os.environ.get("SAGE_YTDLP_BIN", ""),
        os.environ.get("SAGE_FFMPEG_BIN", ""),
        os.environ.get("SAGE_LYNX_BIN", ""),
        os.environ.get("PATH", ""),
        bool(getattr(sys, "frozen", False)),
        sys.platform,
    )
    now = time.monotonic()
    if not refresh:
        with _tools_cache_lock:
            if _tools_cache_val is not None and _tools_cache_key == cache_key and (now - _tools_cache_ts) < _TOOLS_CACHE_TTL:
                return dict(_tools_cache_val)

    app_dirs = _app_search_dirs()
    win_dirs = _extra_win_search_dirs()
    mpv = _find_cli("mpv", "SAGE_MPV_BIN", app_dirs=app_dirs, extra_win_dirs=win_dirs)
    mpv_dirs = [Path(mpv).parent] if mpv else []
    ffmpeg = _find_cli("ffmpeg", "SAGE_FFMPEG_BIN", sibling_dirs=mpv_dirs, app_dirs=app_dirs, extra_win_dirs=win_dirs)
    ffmpeg_dirs = [Path(ffmpeg).parent] if ffmpeg else []
    ytdlp = _find_cli("yt-dlp", "SAGE_YTDLP_BIN", sibling_dirs=mpv_dirs + ffmpeg_dirs, app_dirs=app_dirs, extra_win_dirs=win_dirs)
    if ytdlp is None and not getattr(sys, "frozen", False):
        with suppress(Exception):
            if importlib.util.find_spec("yt_dlp") is not None:
                ytdlp = f"{sys.executable} -m yt_dlp"
    lynx = _find_cli("lynx", "SAGE_LYNX_BIN", app_dirs=app_dirs, extra_win_dirs=win_dirs)
    result = {
        "ytdlp": ytdlp,
        "mpv": mpv,
        "ffmpeg": ffmpeg,
        "lynx": lynx,
    }
    with _tools_cache_lock:
        _tools_cache_key = cache_key
        _tools_cache_ts = time.monotonic()
        _tools_cache_val = dict(result)
    return result


def tools_summary(*, include_paths: bool = False) -> Dict[str, Any]:
    tools = discover_media_tools()
    out: Dict[str, Any] = {k: bool(v) for k, v in tools.items()}
    if include_paths:
        out["paths"] = tools
    return out


def _ytdlp_cmd_prefix(ytdlp_ref: str) -> List[str]:
    if ytdlp_ref.endswith(" -m yt_dlp") and not getattr(sys, "frozen", False):
        return [sys.executable, "-m", "yt_dlp"]
    return [ytdlp_ref]


def is_media_like_input(raw: str) -> bool:
    text = (raw or "").strip()
    if not text:
        return False
    low = text.lower()
    if low.startswith(("ytsearch:", "ytsearch1:", "scsearch:")):
        return True
    if low.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(text)
        host = (parsed.hostname or "").lower()
        if _YTDLP_HOST_RE.search(host):
            return True
        ext = Path(urllib.parse.unquote(parsed.path)).suffix.lower()
        return ext in _ALL_MEDIA_EXTS
    # Local file path hint
    if Path(text).suffix.lower() in _ALL_MEDIA_EXTS:
        return True
    return False


# ---------------------------------------------------------------------------
# Channel 2: READER (lynx + stdlib HTML-to-readable-text fallback)
# ---------------------------------------------------------------------------

class _ReadableHTMLParser(HTMLParser):
    """Lightweight HTML -> structured plain text + numbered links extractor."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe", "head", "canvas", "object"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "section", "article", "main", "header", "footer", "aside",
        "blockquote", "tr", "table", "ul", "ol", "dl", "dt", "dd", "hr",
    })
    _HEADING_TAGS = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### ", "h5": "##### ", "h6": "###### "}

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title_parts: List[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._in_pre = 0
        self._in_nav = 0
        self._chunks: List[str] = []
        self._link_href: Optional[str] = None
        self._link_buf: List[str] = []
        self.links: List[Dict[str, Any]] = []
        self._seen_urls: Dict[str, int] = {}

    def _ensure_blank_line(self) -> None:
        if not self._chunks:
            return
        tail = "".join(self._chunks[-3:])
        if tail.endswith("\n\n"):
            return
        if tail.endswith("\n"):
            self._chunks.append("\n")
        else:
            self._chunks.append("\n\n")

    def _ensure_newline(self) -> None:
        if not self._chunks:
            return
        if not self._chunks[-1].endswith("\n"):
            self._chunks.append("\n")

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
            return
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "nav":
            self._in_nav += 1
        if t in ("pre", "code") and t == "pre":
            self._ensure_blank_line()
            self._in_pre += 1
            self._chunks.append("    ")
            return
        if t in self._HEADING_TAGS:
            self._ensure_blank_line()
            self._chunks.append(self._HEADING_TAGS[t])
            return
        if t == "br":
            self._chunks.append("\n")
            return
        if t == "hr":
            self._ensure_blank_line()
            self._chunks.append("─" * 56 + "\n\n")
            return
        if t == "li":
            self._ensure_newline()
            self._chunks.append("  • ")
            return
        if t in ("td", "th"):
            if self._chunks and not self._chunks[-1].endswith(("\n", " ", "\t")):
                self._chunks.append("  |  ")
            return
        if t in self._BLOCK_TAGS:
            self._ensure_blank_line()
            return
        if t == "a" and self._link_href is None:
            href = ""
            for k, v in attrs:
                if k.lower() == "href" and v:
                    href = v.strip()
                    break
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
                resolved = urllib.parse.urljoin(self.base_url, href)
                parsed = urllib.parse.urlparse(resolved)
                if parsed.scheme.lower() in ("http", "https"):
                    self._link_href = resolved
                    self._link_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            return
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "nav" and self._in_nav > 0:
            self._in_nav -= 1
        if t == "pre" and self._in_pre > 0:
            self._in_pre -= 1
            self._ensure_blank_line()
            return
        if t == "a" and self._link_href is not None:
            label = re.sub(r"\s+", " ", "".join(self._link_buf)).strip()
            url = self._link_href
            self._link_href = None
            self._link_buf = []
            if not label:
                label = urllib.parse.urlparse(url).netloc or url
            if url in self._seen_urls:
                lid = self._seen_urls[url]
            elif len(self.links) < _MAX_READER_LINKS:
                lid = len(self.links) + 1
                self._seen_urls[url] = lid
                self.links.append({"id": lid, "label": label[:140], "url": url})
            else:
                lid = 0
            if lid:
                self._chunks.append(f"{label} [{lid}]")
            else:
                self._chunks.append(label)
            return
        if t in self._HEADING_TAGS or t in self._BLOCK_TAGS:
            self._ensure_blank_line()
        elif t == "li":
            self._ensure_newline()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._link_href is not None:
            self._link_buf.append(data)
            return
        if self._in_pre > 0:
            self._chunks.append(data.replace("\r\n", "\n").replace("\n", "\n    "))
            return
        cleaned = re.sub(r"[ \t\r\n]+", " ", data)
        if not cleaned:
            return
        if cleaned == " " and (not self._chunks or self._chunks[-1].endswith((" ", "\n"))):
            return
        if self._chunks and self._chunks[-1].endswith("\n"):
            cleaned = cleaned.lstrip(" ")
        self._chunks.append(cleaned)

    def render(self) -> Tuple[str, str]:
        title = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        raw = "".join(self._chunks)
        lines = [ln.rstrip() for ln in raw.splitlines()]
        out: List[str] = []
        blanks = 0
        for ln in lines:
            if not ln:
                blanks += 1
                if blanks <= 1 and out:
                    out.append("")
            else:
                blanks = 0
                out.append(ln)
        return title, "\n".join(out).strip()


def _reader_home_page(base_origin: str = "http://127.0.0.1:7860") -> Dict[str, Any]:
    origin = (base_origin or "http://127.0.0.1:7860").rstrip("/")
    links = [
        {"id": 1, "label": "Neural-Sim Observatory (/)", "url": f"{origin}/"},
        {"id": 2, "label": "Audio Dream Lab (/audio-dream-lab)", "url": f"{origin}/audio-dream-lab"},
        {"id": 3, "label": "Server Health JSON (/api/health)", "url": f"{origin}/api/health"},
    ]
    text = (
        "# SAGE MONITOR — READER CHANNEL\n\n"
        "Lightweight terminal/text browser built straight into the 3D Command Center.\n"
        "Zero browser processes, <1 MB RAM, and instant numbered links for Sage.\n\n"
        "## Three Switchable Inputs\n\n"
        "  • MEDIA  — Dynamically picks direct stream, yt-dlp + ffmpeg, or mpv\n"
        "             for YouTube, HLS/DASH, direct URLs, or local files (plus the\n"
        "             built-in 60 fps Test Signal with 3D spatial sound).\n"
        "  • READER — Uses lynx if installed, otherwise the built-in HTML reader.\n"
        "             Click any [N] link on screen, or press its number.\n"
        "  • WEB    — Full isolated Edge/Chromium engine (lazy-started only when\n"
        "             a page needs JavaScript or login).\n\n"
        "## Quick Local Pages\n\n"
        "  • Neural-Sim Observatory (/) [1]\n"
        "  • Audio Dream Lab (/audio-dream-lab) [2]\n"
        "  • Server Health JSON (/api/health) [3]\n\n"
        "## Controls\n\n"
        "  • Ctrl+L — Focus address bar (YouTube URLs auto-route to MEDIA)\n"
        "  • Wheel / ↑ ↓ / PgUp / PgDn — Scroll page\n"
        "  • Click a [N] link (or use Sage View drawer) — Follow link\n"
        "  • ESC — Step back from monitor\n"
    )
    return {
        "url": "sage://home",
        "title": "Sage Reader Home",
        "engine": "reader",
        "content_type": "text/plain",
        "text": text,
        "truncated": False,
        "links": links,
        "elements": [{"id": l["id"], "role": "link", "tag": "a", "label": l["label"], "url": l["url"]} for l in links],
        "fetched_at": time.time(),
    }


def _fetch_with_lynx(lynx_bin: str, url: str, width: int, timeout: float) -> Dict[str, Any]:
    cmd = [
        lynx_bin,
        "-dump",
        f"-width={max(60, min(140, int(width)))}",
        "-display_charset=utf-8",
        "-accept_all_cookies",
        "-connect_timeout=8",
        f"-read_timeout={max(4, int(timeout))}",
        "--",
        url,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        timeout=timeout + 2.0,
        env=_subprocess_env_for_url(url),
        creationflags=_win_no_window_flags(),
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"lynx exited {res.returncode}: {err[:200]}")

    out = res.stdout.decode("utf-8", errors="replace")
    body = out
    links: List[Dict[str, Any]] = []
    ref_split = re.split(r"\nReferences\s*\n\s*\n", out, maxsplit=1)
    if len(ref_split) == 2:
        body, refs = ref_split
        for ln in refs.splitlines():
            m = re.match(r"^\s*(\d+)\.\s+(https?://\S+)\s*$", ln)
            if m and len(links) < _MAX_READER_LINKS:
                lid = int(m.group(1))
                lurl = m.group(2)
                links.append({"id": lid, "label": lurl[:120], "url": lurl})

    body = body.strip()
    truncated = len(body) > _MAX_READER_CHARS
    if truncated:
        body = body[:_MAX_READER_CHARS]
    first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), url)
    return {
        "url": url,
        "title": first_line[:120],
        "engine": "lynx",
        "content_type": "text/plain",
        "text": body,
        "truncated": truncated,
        "links": links,
        "elements": [{"id": l["id"], "role": "link", "tag": "a", "label": l["label"], "url": l["url"]} for l in links],
        "fetched_at": time.time(),
    }


def fetch_reader_page(
    raw_url: str,
    *,
    normalize_fn: Callable[[str], str],
    base_origin: str = "http://127.0.0.1:7860",
    prefer_lynx: bool = True,
    width: int = 96,
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Fetch and convert a web page to clean readable text + numbered links."""
    stripped = (raw_url or "").strip()
    if not stripped or stripped.lower() in ("home", "sage://home", "sage://help", "about:blank", "about:newtab"):
        return _reader_home_page(base_origin)

    url = normalize_fn(stripped)
    if url in ("sage://home", "about:blank"):
        return _reader_home_page(base_origin)

    parsed = urllib.parse.urlparse(url)
    if _is_loopback_url(url) and parsed.path.startswith("/api/browser/"):
        raise ValueError("Refusing to fetch /api/browser/* recursively inside Reader.")

    if prefer_lynx:
        lynx_bin = discover_media_tools().get("lynx")
        if lynx_bin:
            with suppress(Exception):
                return _fetch_with_lynx(lynx_bin, url, width=width, timeout=timeout)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    try:
        with _open_url(req, timeout=timeout) as resp:
            final_url = resp.geturl() or url
            ctype = (resp.headers.get("Content-Type") or "text/html").split(";")[0].strip().lower()
            charset = resp.headers.get_content_charset() or "utf-8"
            raw_bytes = resp.read(_MAX_READER_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach {url}: {exc}") from exc

    size_truncated = len(raw_bytes) > _MAX_READER_BYTES
    if size_truncated:
        raw_bytes = raw_bytes[:_MAX_READER_BYTES]
    try:
        decoded = raw_bytes.decode(charset, errors="replace")
    except LookupError:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    links: List[Dict[str, Any]] = []
    if ctype == "application/json":
        try:
            text = json.dumps(json.loads(decoded), indent=2, ensure_ascii=False)
        except Exception:
            text = decoded
        title = parsed.path.rsplit("/", 1)[-1] or parsed.netloc
    elif "html" in ctype or "xml" in ctype:
        parser = _ReadableHTMLParser(final_url)
        parser.feed(decoded)
        parser.close()
        title, text = parser.render()
        links = parser.links
    else:
        title = parsed.path.rsplit("/", 1)[-1] or parsed.netloc
        text = decoded.replace("\r\n", "\n").strip()

    char_truncated = len(text) > _MAX_READER_CHARS
    if char_truncated:
        text = text[:_MAX_READER_CHARS]

    return {
        "url": final_url,
        "title": title or parsed.netloc or final_url,
        "engine": "reader",
        "content_type": ctype,
        "text": text,
        "truncated": bool(size_truncated or char_truncated),
        "links": links,
        "elements": [{"id": l["id"], "role": "link", "tag": "a", "label": l["label"], "url": l["url"]} for l in links],
        "fetched_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Channel 1: MEDIA (YouTube via yt-dlp, direct URLs, local Range streaming)
# ---------------------------------------------------------------------------

def _parse_vtt_to_text(raw: str) -> str:
    lines: List[str] = []
    prev = ""
    for ln in raw.replace("\r\n", "\n").splitlines():
        s = ln.strip()
        if not s or s == "WEBVTT" or s.startswith(("Kind:", "Language:", "NOTE")):
            continue
        if "-->" in s or re.fullmatch(r"\d+", s):
            continue
        s = re.sub(r"<[^>]+>", "", s)
        s = html.unescape(s).strip()
        s = re.sub(r"\s+", " ", s)
        if not s or s == prev:
            continue
        prev = s
        lines.append(s)
    return "\n".join(lines)


def _extract_transcript_from_ytdlp(info: Dict[str, Any]) -> str:
    """Best-effort plain-text caption fetch from yt-dlp JSON metadata."""
    for bucket_name in ("subtitles", "automatic_captions"):
        bucket = info.get(bucket_name)
        if not isinstance(bucket, dict) or not bucket:
            continue
        lang_key = None
        for pref in ("en", "en-US", "en-GB", "en-orig"):
            if pref in bucket and bucket[pref]:
                lang_key = pref
                break
        if lang_key is None:
            lang_key = next((k for k, v in bucket.items() if str(k).startswith("en") and v), None)
        if lang_key is None:
            lang_key = next((k for k, v in bucket.items() if v), None)
        if not lang_key:
            continue
        tracks = bucket[lang_key]
        if not isinstance(tracks, list):
            continue
        chosen = None
        for ext_pref in ("vtt", "json3", "srv1", "ttml"):
            chosen = next((t for t in tracks if isinstance(t, dict) and t.get("ext") == ext_pref and t.get("url")), None)
            if chosen:
                break
        if not chosen or not chosen.get("url"):
            continue
        try:
            req = urllib.request.Request(str(chosen["url"]), headers={"User-Agent": _USER_AGENT})
            with _open_url(req, timeout=5.0) as resp:
                data = resp.read(_MAX_TRANSCRIPT_BYTES).decode("utf-8", errors="replace")
            if chosen.get("ext") == "json3":
                obj = json.loads(data)
                parts: List[str] = []
                for ev in obj.get("events", []):
                    segs = ev.get("segs") or []
                    seg_txt = "".join(str(s.get("utf8") or "") for s in segs).strip()
                    if seg_txt:
                        parts.append(re.sub(r"\s+", " ", seg_txt))
                txt = "\n".join(parts)
            else:
                txt = _parse_vtt_to_text(data)
            if txt:
                return txt[:_MAX_TRANSCRIPT_CHARS]
        except Exception:
            continue
    return ""


def _guess_mime(path_or_url: str, fallback: str = "application/octet-stream") -> str:
    ext = Path(urllib.parse.unquote(urllib.parse.urlparse(path_or_url).path)).suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(f"file{ext}")
    return guessed or fallback


def _parse_range_header(header: Optional[str], total: int) -> Optional[Tuple[int, int]]:
    if not header or total <= 0:
        return None
    m = re.match(r"^\s*bytes=(\d*)-(\d*)\s*$", header)
    if not m:
        return None
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(0, total - suffix)
        end = total - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else total - 1
    if start >= total or start > end:
        return None
    end = min(end, total - 1)
    return start, end


class NotMediaError(RuntimeError):
    """Raised when a URL points to non-media content (e.g. a regular HTML page)."""


def _is_manifest_url_or_proto(url: str, protocol: str = "") -> bool:
    proto = (protocol or "").strip().lower()
    if proto in _MANIFEST_PROTOCOLS or "m3u8" in proto or proto.startswith(("rtmp", "rtsp", "mms")):
        return True
    try:
        ext = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).suffix.lower()
    except Exception:
        ext = ""
    return ext in _STREAM_MANIFEST_EXTS


def _clean_headers(raw: Any) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and k.strip() and "\r" not in k and "\n" not in k and "\r" not in v and "\n" not in v
    }


def _format_ffmpeg_headers(headers: Dict[str, str]) -> str:
    """Format HTTP headers as CRLF-terminated lines for FFmpeg's -headers option."""
    lines: List[str] = []
    for k, v in headers.items():
        if k.lower() in ("host", "range", "accept-encoding", "user-agent"):
            continue
        lines.append(f"{k}: {v}\r\n")
    return "".join(lines)


def _codec_pair_container(vcodec: str, acodec: str) -> Optional[str]:
    """Return 'mp4' or 'webm' if the codec pair remuxes cleanly for browsers via -c copy."""
    v = (vcodec or "").lower()
    a = (acodec or "").lower()
    is_h264 = v.startswith(("avc1", "avc3", "h264"))
    is_vp = v.startswith(("vp9", "vp09", "vp8"))
    is_aac_mp3 = a in ("", "none") or a.startswith(("mp4a", "aac", "mp3"))
    is_opus_vorbis = a in ("", "none") or a.startswith(("opus", "vorbis"))
    if is_h264 and is_aac_mp3:
        return "mp4"
    if is_vp and is_opus_vorbis:
        return "webm"
    return None


def _is_browser_safe_single(vcodec: str, acodec: str, ext: str) -> bool:
    v = (vcodec or "").lower()
    a = (acodec or "").lower()
    e = (ext or "").lower()
    if e not in (_DIRECT_VIDEO_EXTS | _DIRECT_AUDIO_EXTS):
        return False
    # If yt-dlp omits codec strings ("none" or ""), trust the container extension first.
    v_ok = v in ("", "none") or v.startswith(("avc1", "avc3", "h264", "vp9", "vp09", "vp8", "av01", "theora"))
    a_ok = a in ("", "none") or a.startswith(("mp4a", "aac", "mp3", "opus", "vorbis", "flac", "pcm"))
    return v_ok and a_ok


def _engine_label_for_mode(mode: str, *, resolved_via_ytdlp: bool = False) -> str:
    if mode == "mpv_pipe":
        return "yt-dlp+mpv" if resolved_via_ytdlp else "mpv"
    if mode == "ffmpeg_mux":
        return "yt-dlp+ffmpeg" if resolved_via_ytdlp else "ffmpeg"
    if mode == "ffmpeg_remux":
        return "yt-dlp+ffmpeg" if resolved_via_ytdlp else "ffmpeg"
    if mode == "ffmpeg_transcode":
        return "ffmpeg (transcode)"
    if mode == "ffmpeg_file":
        return "ffmpeg"
    if mode == "file":
        return "file"
    if mode == "remote":
        return "yt-dlp" if resolved_via_ytdlp else "stream"
    return mode


def _normalize_engine_pref(raw: Optional[str]) -> str:
    val = (raw or os.environ.get("SAGE_MEDIA_ENGINE") or "auto").strip().lower()
    return val if val in _ENGINE_PREFS else "auto"


def _build_ffmpeg_cmd(
    ffmpeg_bin: str,
    item: "MediaItem",
    mode: str,
    *,
    start_sec: float = 0.0,
) -> Tuple[List[str], str]:
    """Construct an FFmpeg command streaming fragmented MP4 or WebM to pipe:1."""
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin"]

    def _add_http_input(url: str, headers: Dict[str, str]) -> None:
        is_http = url.lower().startswith(("http://", "https://"))
        if is_http:
            if not _is_manifest_url_or_proto(url, item.protocol):
                cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "3"])
            ua = headers.get("User-Agent") or _USER_AGENT
            cmd.extend(["-user_agent", ua])
            hdr_blob = _format_ffmpeg_headers(headers)
            if hdr_blob:
                cmd.extend(["-headers", hdr_blob])
        if start_sec > 0:
            cmd.extend(["-ss", f"{start_sec:.2f}"])
        cmd.extend(["-i", url])

    if mode == "ffmpeg_mux" and item.remote_url and item.remote_audio_url:
        _add_http_input(str(item.remote_url), item.http_headers)
        _add_http_input(str(item.remote_audio_url), item.audio_http_headers or item.http_headers)
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0?", "-c", "copy"])
        if item.mime == "video/webm":
            cmd.extend(["-f", "webm", "pipe:1"])
            return cmd, "video/webm"
        cmd.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"])
        return cmd, "video/mp4"

    if mode == "ffmpeg_file" and item.file_path is not None:
        if start_sec > 0:
            cmd.extend(["-ss", f"{start_sec:.2f}"])
        cmd.extend(["-i", str(item.file_path)])
        if item.is_audio_only:
            cmd.extend(["-vn", "-c:a", "aac", "-b:a", "128k"])
        else:
            cmd.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "128k"])
        cmd.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"])
        return cmd, "audio/mp4" if item.is_audio_only else "video/mp4"

    if mode == "ffmpeg_remux":
        src = str(item.remote_url or item.file_path or item.source_url)
        if item.file_path is not None and not item.remote_url:
            if start_sec > 0:
                cmd.extend(["-ss", f"{start_sec:.2f}"])
            cmd.extend(["-i", src])
        else:
            _add_http_input(src, item.http_headers)
        cmd.extend(["-c", "copy"])
        if item.mime == "video/webm" and not _is_manifest_url_or_proto(src, item.protocol):
            cmd.extend(["-f", "webm", "pipe:1"])
            return cmd, "video/webm"
        cmd.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"])
        return cmd, "audio/mp4" if item.is_audio_only else "video/mp4"

    # mode == "ffmpeg_transcode": universal browser-safe H.264 + AAC fragmented MP4
    if item.remote_url and item.remote_audio_url:
        _add_http_input(str(item.remote_url), item.http_headers)
        _add_http_input(str(item.remote_audio_url), item.audio_http_headers or item.http_headers)
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0?"])
    else:
        src = str(item.remote_url or item.file_path or item.source_url)
        if item.file_path is not None and not item.remote_url:
            if start_sec > 0:
                cmd.extend(["-ss", f"{start_sec:.2f}"])
            cmd.extend(["-i", src])
        else:
            _add_http_input(src, item.http_headers)
    if item.is_audio_only:
        cmd.extend(["-vn", "-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.extend([
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        ])
    cmd.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"])
    return cmd, "audio/mp4" if item.is_audio_only else "video/mp4"


def _mpv_quote_val(value: str) -> str:
    """Use mpv fixed-length quoting only when a suboption value contains special delimiters."""
    if any(ch in value for ch in (",", '"', "'", "[", "]", " ")):
        raw_len = len(value.encode("utf-8"))
        return f"%{raw_len}%{value}"
    return value


def _build_mpv_pipe_cmd(
    mpv_bin: str,
    item: "MediaItem",
    *,
    log_path: str,
    start_sec: float = 0.0,
    ytdlp_bin: Optional[str] = None,
) -> Tuple[List[str], str]:
    """Construct an mpv encoding-mode command streaming fragmented MP4 to stdout."""
    cmd = [
        mpv_bin,
        "--no-config",
        "--no-terminal",
        "--really-quiet",
        "--no-osc",
        "--no-osd-bar",
        "--no-sub",
        "--hwdec=no",
        "--of=mp4",
        "--ofopts-add=movflags=frag_keyframe+empty_moov+default_base_moof",
        "--oac=aac",
        "--oacopts-add=b=128k",
        f"--log-file={log_path}",
    ]
    if item.is_audio_only:
        cmd.append("--no-video")
        out_mime = "audio/mp4"
    else:
        cmd.extend([
            "--ovc=libx264",
            "--ovcopts-add=preset=ultrafast",
            "--ovcopts-add=tune=zerolatency",
            "--ovcopts-add=crf=23",
            "--vf=format=yuv420p",
        ])
        out_mime = "video/mp4"

    if start_sec > 0:
        cmd.append(f"--start={start_sec:.2f}")

    # Prefer original page URL (via ytdl_hook) for yt-dlp sites/split streams so mpv
    # handles adaptive video+audio, fresh headers, and manifests directly.
    if item.file_path is not None:
        source = str(item.file_path)
    elif item.remote_audio_url or item.resolved_via_ytdlp or is_media_like_input(item.source_url):
        source = str(item.source_url)
    else:
        source = str(item.remote_url or item.source_url)

    is_direct_url = bool(item.file_path is not None or (
        source.lower().startswith(("http://", "https://"))
        and not _YTDLP_HOST_RE.search((urllib.parse.urlparse(source).hostname or "").lower())
        and not item.resolved_via_ytdlp
    ))
    if not is_direct_url:
        cmd.append("--ytdl=yes")
        cmd.append("--ytdl-format=bestvideo[height<=1080]+bestaudio/best")
        if ytdlp_bin and not ytdlp_bin.endswith(" -m yt_dlp"):
            cmd.append(f"--script-opts-add=ytdl_hook-ytdl_path={_mpv_quote_val(ytdlp_bin)}")

    ua = item.http_headers.get("User-Agent")
    if ua and item.file_path is None:
        cmd.append(f"--user-agent={ua}")
    hdr_fields = [
        f"{k}: {v}"
        for k, v in item.http_headers.items()
        if k.lower() not in ("host", "range", "accept-encoding", "user-agent")
    ]
    if hdr_fields and item.file_path is None and is_direct_url:
        cmd.append(f"--http-header-fields-add={_mpv_quote_val(','.join(hdr_fields))}")

    cmd.extend(["--o=-", "--", source])
    return cmd, out_mime


def _tail_text(raw: str, max_chars: int = 320) -> str:
    lines = [ln.strip() for ln in (raw or "").replace("\r", "\n").splitlines() if ln.strip()]
    if not lines:
        return ""
    joined = " | ".join(lines[-4:])
    return joined[-max_chars:]


def _spawn_and_peek_stream(
    cmd: List[str],
    *,
    env: Dict[str, str],
    label: str,
    startup_timeout: float = 18.0,
    log_path: Optional[str] = None,
) -> Tuple[subprocess.Popen, bytes]:
    """Spawn a streaming subprocess and wait for its first output chunk before returning 200."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            creationflags=_win_no_window_flags(),
        )
    except OSError as exc:
        log_exception("media-subprocess", f"{label} could not start", exc, details={"command": cmd[:6]})
        raise RuntimeError(f"{label} could not start: {exc}") from exc

    stderr_chunks: List[bytes] = []
    stderr_len = 0
    proc._sage_stderr_chunks = stderr_chunks

    def _drain_stderr() -> None:
        nonlocal stderr_len
        if proc.stderr is None:
            return
        with suppress(Exception):
            while True:
                buf = proc.stderr.read(2048)
                if not buf:
                    break
                if stderr_len < 16_384:
                    stderr_chunks.append(buf)
                    stderr_len += len(buf)

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    proc._sage_stderr_thread = err_thread
    err_thread.start()

    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        with suppress(Exception):
            proc.kill()

    timer = threading.Timer(startup_timeout, _on_timeout)
    timer.daemon = True
    timer.start()
    first = b""
    try:
        assert proc.stdout is not None
        first = proc.stdout.read(min(_STREAM_CHUNK, 16_384))
    except Exception as exc:
        timer.cancel()
        log_exception("media-subprocess", f"{label} stdout read failed", exc, details={"exit_code": proc.poll()})
        with suppress(Exception):
            proc.kill()
        with suppress(Exception):
            proc.wait(timeout=2.0)
        raise RuntimeError(f"{label} stream read failed: {exc}") from exc
    finally:
        timer.cancel()

    if not first:
        with suppress(Exception):
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2.0)
        err_thread.join(timeout=1.0)
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        detail = _tail_text(stderr_text)
        player_log_tail = ""
        if log_path and Path(log_path).is_file():
            with suppress(OSError):
                log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
                player_log_tail = log_txt[-6000:]
                if not detail:
                    err_lines = [ln for ln in log_txt.splitlines() if "error" in ln.lower() or "fail" in ln.lower() or "ytdl" in ln.lower()]
                    detail = _tail_text("\n".join(err_lines) if err_lines else log_txt)
        log_event("ERROR", "media-subprocess", f"{label} produced no initial media bytes", details={
            "exit_code": proc.poll(), "timed_out": timed_out, "timeout_seconds": startup_timeout,
            "stderr_tail": stderr_text[-6000:], "player_log_tail": player_log_tail,
        })
        if timed_out:
            msg = f"{label} timed out after {int(startup_timeout)}s with no output"
            if detail:
                msg = f"{msg} ({detail})"
            raise RuntimeError(msg)
        rc = proc.poll()
        if detail:
            raise RuntimeError(f"{label} exited ({rc}): {detail}")
        raise RuntimeError(f"{label} exited ({rc}) without producing any media bytes")

    return proc, first


@dataclass
class MediaItem:
    token: str
    kind: str  # "file" | "remote" | "ffmpeg_mux" | "ffmpeg_remux" | "ffmpeg_file" | "ffmpeg_transcode" | "mpv_pipe"
    source_url: str
    title: str
    mime: str
    is_audio_only: bool = False
    engine: str = "stream"
    file_path: Optional[Path] = None
    remote_url: Optional[str] = None
    remote_audio_url: Optional[str] = None
    http_headers: Dict[str, str] = field(default_factory=dict)
    audio_http_headers: Dict[str, str] = field(default_factory=dict)
    vcodec: str = ""
    acodec: str = ""
    protocol: str = ""
    resolved_via_ytdlp: bool = False
    preferred_engine: str = "auto"
    fallback_modes: List[str] = field(default_factory=list)
    fallback_idx: int = 0
    last_error: str = ""
    uploader: str = ""
    duration: Optional[float] = None
    thumbnail: str = ""
    description: str = ""
    transcript: str = ""
    chapters: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def seekable(self) -> bool:
        return self.kind in ("file", "remote")

    def to_public(self) -> Dict[str, Any]:
        remaining = max(0, len(self.fallback_modes) - self.fallback_idx)
        return {
            "token": self.token,
            "kind": self.kind,
            "engine": self.engine,
            "preferred_engine": self.preferred_engine,
            "seekable": self.seekable,
            "has_fallback": remaining > 0,
            "fallback_remaining": remaining,
            "last_error": self.last_error,
            "source_url": self.source_url,
            "stream_url": f"/api/browser/media/stream?token={urllib.parse.quote(self.token)}",
            "title": self.title,
            "mime": self.mime,
            "is_audio_only": self.is_audio_only,
            "uploader": self.uploader,
            "duration": self.duration,
            "thumbnail": self.thumbnail,
            "has_transcript": bool(self.transcript),
            "transcript_chars": len(self.transcript),
            "chapters": self.chapters[:60],
        }


class SageMediaManager:
    """Stateless-when-idle resolver & same-origin streamer for Sage's MEDIA channel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, MediaItem]" = OrderedDict()
        self._active_token: Optional[str] = None
        self._playback: Dict[str, Any] = {
            "playing": False,
            "current_time": 0.0,
            "duration": 0.0,
            "muted": False,
            "volume": 0.75,
            "spatial": True,
            "updated_at": 0.0,
        }
        self._snapshot: Optional[bytes] = None
        self._snapshot_ts: float = 0.0
        self._active_procs: Set[subprocess.Popen] = set()

    def _track_proc(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._active_procs.add(proc)

    def _untrack_proc(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._active_procs.discard(proc)

    def _stop_active_procs(self) -> None:
        with self._lock:
            procs = list(self._active_procs)
            self._active_procs.clear()
        for proc in procs:
            with suppress(Exception):
                if proc.poll() is None:
                    proc.kill()
            with suppress(Exception):
                proc.wait(timeout=1.0)

    def _register(self, item: MediaItem) -> MediaItem:
        self._stop_active_procs()
        with self._lock:
            self._items[item.token] = item
            self._items.move_to_end(item.token)
            while len(self._items) > _MAX_MEDIA_ITEMS:
                self._items.popitem(last=False)
            self._active_token = item.token
            self._playback.update({
                "playing": True,
                "current_time": 0.0,
                "duration": float(item.duration or 0.0),
                "updated_at": time.time(),
            })
        return item

    def get_item(self, token: str) -> Optional[MediaItem]:
        with self._lock:
            return self._items.get(token)

    def active_item(self) -> Optional[MediaItem]:
        with self._lock:
            if not self._active_token:
                return None
            return self._items.get(self._active_token)

    def clear_active(self) -> Dict[str, Any]:
        self._stop_active_procs()
        with self._lock:
            self._active_token = None
            self._playback["playing"] = False
            self._playback["current_time"] = 0.0
            self._playback["updated_at"] = time.time()
            self._snapshot = None
        return self.state()

    def advance_fallback(self, token: str, reason: str = "") -> Tuple[bool, Optional[MediaItem]]:
        """Switch a registered MediaItem to its next available fallback playback mode."""
        with self._lock:
            item = self._items.get(token)
            if item is None:
                return False, None
            if reason and reason not in item.last_error:
                item.last_error = f"{item.last_error} | {reason}".strip(" |")
            if item.fallback_idx >= len(item.fallback_modes):
                return False, item
            next_mode = item.fallback_modes[item.fallback_idx]
            item.fallback_idx += 1
            item.kind = next_mode
            item.engine = _engine_label_for_mode(next_mode, resolved_via_ytdlp=item.resolved_via_ytdlp)
            if next_mode in ("ffmpeg_transcode", "mpv_pipe", "ffmpeg_file"):
                item.mime = "audio/mp4" if item.is_audio_only else "video/mp4"
            elif next_mode in ("ffmpeg_mux", "ffmpeg_remux") and item.mime != "video/webm":
                item.mime = "audio/mp4" if item.is_audio_only else "video/mp4"
            return True, item

    def update_playback(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k in ("playing", "current_time", "duration", "muted", "volume", "spatial"):
                if k in patch and patch[k] is not None:
                    self._playback[k] = patch[k]
            self._playback["updated_at"] = time.time()
        return self.state()

    def set_snapshot(self, jpeg_bytes: bytes) -> None:
        if len(jpeg_bytes) > _MAX_SNAPSHOT_BYTES:
            raise ValueError("Snapshot exceeds 4 MB limit.")
        with self._lock:
            self._snapshot = jpeg_bytes
            self._snapshot_ts = time.time()

    def get_snapshot(self) -> Optional[bytes]:
        with self._lock:
            return self._snapshot

    def state(self, *, enabled: bool = True) -> Dict[str, Any]:
        item = self.active_item() if enabled else None
        with self._lock:
            pb = dict(self._playback)
            has_snap = self._snapshot is not None
        return {
            "enabled": bool(enabled),
            "tools": tools_summary(include_paths=False) if enabled else {"ytdlp": False, "mpv": False, "ffmpeg": False, "lynx": False},
            "active": item.to_public() if item else None,
            "playback": pb,
            "has_snapshot": has_snap if enabled else False,
        }

    def text_view(self) -> Dict[str, Any]:
        item = self.active_item()
        if item is None:
            return {
                "title": "Media Standby",
                "url": "sage://media",
                "engine": "media",
                "text": "No media loaded on Sage's wall monitor. Call POST /api/browser/media/load with a YouTube URL, direct media URL, or local file path.",
                "truncated": False,
                "elements": [],
            }
        with self._lock:
            cur = float(self._playback.get("current_time") or 0.0)
            dur = float(self._playback.get("duration") or item.duration or 0.0)
            playing = bool(self._playback.get("playing"))

        header = [f"# {item.title}"]
        meta = []
        if item.uploader:
            meta.append(item.uploader)
        meta.append("Playing" if playing else "Paused")
        if dur > 0:
            meta.append(f"{int(cur // 60)}:{int(cur % 60):02d} / {int(dur // 60)}:{int(dur % 60):02d}")
        meta.append(f"engine={item.engine}")
        header.append(" · ".join(meta))

        if item.chapters:
            header.append("\n## Chapters")
            for idx, ch in enumerate(item.chapters[:40], 1):
                st = float(ch.get("start_time") or 0.0)
                header.append(f"  [{idx}] {int(st // 60)}:{int(st % 60):02d} — {ch.get('title') or 'Chapter'}")

        if item.transcript:
            header.append("\n## Transcript / Captions\n")
            header.append(item.transcript)
        elif item.description:
            header.append("\n## Description\n")
            header.append(item.description[:4000])
        else:
            header.append("\n(No transcript or captions available for this item.)")

        elements = [
            {
                "id": idx,
                "role": "chapter",
                "tag": "button",
                "label": f"{int(float(ch.get('start_time') or 0) // 60)}:{int(float(ch.get('start_time') or 0) % 60):02d} {ch.get('title') or 'Chapter'}",
                "seek": float(ch.get("start_time") or 0.0),
            }
            for idx, ch in enumerate(item.chapters[:40], 1)
        ]
        return {
            "title": item.title,
            "url": item.source_url,
            "engine": item.engine,
            "text": "\n".join(header),
            "truncated": len(item.transcript) >= _MAX_TRANSCRIPT_CHARS,
            "elements": elements,
        }

    @staticmethod
    def _filter_modes(modes: List[str], tools: Dict[str, Optional[str]]) -> List[str]:
        out: List[str] = []
        for m in modes:
            if m in out:
                continue
            if m.startswith("ffmpeg_") and not tools.get("ffmpeg"):
                continue
            if m == "mpv_pipe" and not tools.get("mpv"):
                continue
            out.append(m)
        return out

    @classmethod
    def _apply_engine_pref(
        cls,
        primary: str,
        fallbacks: List[str],
        tools: Dict[str, Optional[str]],
        engine_pref: str,
        *,
        can_use_mpv: bool = True,
        can_use_ffmpeg: bool = True,
        can_use_direct: bool = True,
    ) -> Tuple[str, List[str]]:
        pool = cls._filter_modes([primary] + fallbacks, tools)
        if not can_use_mpv:
            pool = [m for m in pool if m != "mpv_pipe"]
        if not can_use_ffmpeg:
            pool = [m for m in pool if not m.startswith("ffmpeg_")]
        if not can_use_direct:
            pool = [m for m in pool if m not in ("file", "remote")]

        def _promote(predicate: Callable[[str], bool]) -> None:
            front = [m for m in pool if predicate(m)]
            rest = [m for m in pool if not predicate(m)]
            pool[:] = front + rest

        if engine_pref == "mpv":
            if can_use_mpv and tools.get("mpv") and "mpv_pipe" not in pool:
                pool.insert(0, "mpv_pipe")
            else:
                _promote(lambda m: m == "mpv_pipe")
        elif engine_pref == "ffmpeg":
            _promote(lambda m: m.startswith("ffmpeg_"))
        elif engine_pref == "stream":
            _promote(lambda m: m in ("file", "remote"))

        if not pool:
            return primary, []
        return pool[0], pool[1:]

    @staticmethod
    def _missing_media_tools_msg(context: str) -> str:
        return (
            f"{context} (install yt-dlp + ffmpeg or mpv, or drop their .exe files next to Artemis.exe — "
            "or switch to the Web tab to open it in Edge)."
        )

    def _make_mpv_fallback_item(
        self,
        *,
        source_url: str,
        title: str,
        engine_pref: str,
        reason: str = "",
        is_audio_only: bool = False,
        file_path: Optional[Path] = None,
        remote_url: Optional[str] = None,
        http_headers: Optional[Dict[str, str]] = None,
    ) -> MediaItem:
        return MediaItem(
            token=secrets.token_urlsafe(18),
            kind="mpv_pipe",
            source_url=source_url,
            title=title[:200],
            mime="audio/mp4" if is_audio_only else "video/mp4",
            is_audio_only=is_audio_only,
            engine="mpv",
            file_path=file_path,
            remote_url=remote_url,
            http_headers=dict(http_headers or {}),
            preferred_engine=engine_pref,
            last_error=reason,
        )

    def load_blocking(
        self,
        raw_url: str,
        *,
        fetch_transcript: bool = True,
        engine: str = "auto",
    ) -> Dict[str, Any]:
        target = (raw_url or "").strip()
        if not target:
            raise ValueError("Media URL or file path is required.")

        engine_pref = _normalize_engine_pref(engine)
        tools = discover_media_tools()

        low = target.lower()
        if re.match(
            r"^(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be|vimeo\.com|twitch\.tv|"
            r"soundcloud\.com|dailymotion\.com|bilibili\.com|bandcamp\.com|"
            r"rumble\.com|odysee\.com|kick\.com|mixcloud\.com|tiktok\.com)(?:/|$)",
            low,
        ):
            target = f"https://{target}"
            low = target.lower()

        if low.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(target)
            if not parsed.netloc:
                raise ValueError("Media URL must include a hostname.")
            host = (parsed.hostname or "").lower()
            ext = Path(urllib.parse.unquote(parsed.path)).suffix.lower()
            is_known_site = bool(_YTDLP_HOST_RE.search(host))

            # Explicit HLS/DASH manifests
            if not is_known_site and ext in _STREAM_MANIFEST_EXTS:
                primary, fbs = self._apply_engine_pref(
                    "ffmpeg_remux", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref, can_use_direct=False
                )
                if primary not in self._filter_modes([primary], tools):
                    if tools.get("ytdlp"):
                        return self._register(
                            self._resolve_ytdlp(target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=tools)
                        ).to_public()
                    raise RuntimeError(self._missing_media_tools_msg(f"Playing {ext} streams needs ffmpeg or mpv"))
                item = MediaItem(
                    token=secrets.token_urlsafe(18),
                    kind=primary,
                    source_url=target,
                    title=Path(urllib.parse.unquote(parsed.path)).name or host,
                    mime="video/mp4",
                    is_audio_only=False,
                    engine=_engine_label_for_mode(primary),
                    remote_url=target,
                    protocol="m3u8" if ext == ".m3u8" else "dash",
                    preferred_engine=engine_pref,
                    fallback_modes=fbs,
                )
                return self._register(item).to_public()

            # Explicit non-browser container URLs (e.g. .mkv, .ts, .flv)
            if not is_known_site and ext in _REMUX_VIDEO_EXTS:
                primary, fbs = self._apply_engine_pref(
                    "ffmpeg_remux", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref, can_use_direct=False
                )
                if primary not in self._filter_modes([primary], tools):
                    raise RuntimeError(self._missing_media_tools_msg(f"Playing {ext} URLs needs ffmpeg or mpv"))
                is_audio = ext in (".wma", ".m4b", ".alac", ".aiff")
                item = MediaItem(
                    token=secrets.token_urlsafe(18),
                    kind=primary,
                    source_url=target,
                    title=Path(urllib.parse.unquote(parsed.path)).name or host,
                    mime="audio/mp4" if is_audio else "video/mp4",
                    is_audio_only=is_audio,
                    engine=_engine_label_for_mode(primary),
                    remote_url=target,
                    preferred_engine=engine_pref,
                    fallback_modes=fbs,
                )
                return self._register(item).to_public()

            # Direct browser-playable extension URLs
            if not is_known_site and ext in (_DIRECT_VIDEO_EXTS | _DIRECT_AUDIO_EXTS):
                is_audio = ext in _DIRECT_AUDIO_EXTS
                mime = _guess_mime(target, "audio/mp4" if is_audio else "video/mp4")
                primary, fbs = self._apply_engine_pref(
                    "remote", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref
                )
                item = MediaItem(
                    token=secrets.token_urlsafe(18),
                    kind=primary,
                    source_url=target,
                    title=Path(urllib.parse.unquote(parsed.path)).name or host,
                    mime=mime if primary == "remote" else ("audio/mp4" if is_audio else "video/mp4"),
                    is_audio_only=is_audio,
                    engine=_engine_label_for_mode(primary),
                    remote_url=target,
                    preferred_engine=engine_pref,
                    fallback_modes=fbs,
                )
                return self._register(item).to_public()

            # Unknown http(s) URL: probe Content-Type before invoking yt-dlp
            if not is_known_site:
                probed = self._probe_remote_mime(target)
                if probed in _MANIFEST_MIMES:
                    primary, fbs = self._apply_engine_pref(
                        "ffmpeg_remux", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref, can_use_direct=False
                    )
                    if primary not in self._filter_modes([primary], tools):
                        raise RuntimeError(self._missing_media_tools_msg("Playing HLS/DASH streams needs ffmpeg or mpv"))
                    item = MediaItem(
                        token=secrets.token_urlsafe(18),
                        kind=primary,
                        source_url=target,
                        title=Path(urllib.parse.unquote(parsed.path)).name or host,
                        mime="video/mp4",
                        is_audio_only=False,
                        engine=_engine_label_for_mode(primary),
                        remote_url=target,
                        protocol="dash" if "dash" in probed else "m3u8",
                        preferred_engine=engine_pref,
                        fallback_modes=fbs,
                    )
                    return self._register(item).to_public()
                if probed and probed.startswith(("video/", "audio/")):
                    is_audio = probed.startswith("audio/")
                    primary, fbs = self._apply_engine_pref(
                        "remote", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref
                    )
                    item = MediaItem(
                        token=secrets.token_urlsafe(18),
                        kind=primary,
                        source_url=target,
                        title=Path(urllib.parse.unquote(parsed.path)).name or host,
                        mime=probed if primary == "remote" else ("audio/mp4" if is_audio else "video/mp4"),
                        is_audio_only=is_audio,
                        engine=_engine_label_for_mode(primary),
                        remote_url=target,
                        preferred_engine=engine_pref,
                        fallback_modes=fbs,
                    )
                    return self._register(item).to_public()

                # Try yt-dlp for generic pages that embed supported video (e.g. news/blogs);
                # if unavailable or unsupported HTML, tell the client this isn't direct media.
                if tools.get("ytdlp"):
                    try:
                        return self._register(
                            self._resolve_ytdlp(target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=tools)
                        ).to_public()
                    except RuntimeError as exc:
                        if "unsupported url" in str(exc).lower() or (probed and "html" in probed):
                            raise NotMediaError("No playable media stream found at this URL.") from exc
                        raise
                raise NotMediaError("No direct media stream found at this URL.")

            # Known video/audio site (YouTube, Vimeo, Twitch, etc.)
            return self._register(
                self._load_media_site(target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=tools)
            ).to_public()

        if low.startswith(("ytsearch:", "ytsearch1:", "scsearch:")):
            return self._register(
                self._load_media_site(target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=tools)
            ).to_public()

        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]{1,}:", target) and not re.match(r"^[a-zA-Z]:[\\/]", target):
            scheme = target.split(":", 1)[0]
            raise ValueError(f"Blocked media scheme '{scheme}:'. Use http(s)://, ytsearch:, or a local media file path.")

        # Local media file path (loopback-only caller)
        path = Path(target.strip('"')).expanduser()
        if not path.is_file():
            raise ValueError(f"Local media file not found: {path.name or target}")
        ext = path.suffix.lower()
        if ext not in _ALL_MEDIA_EXTS:
            raise ValueError(f"Unsupported media file type '{ext}'.")
        resolved = path.resolve()
        is_audio = ext in _DIRECT_AUDIO_EXTS or ext in (".wma", ".m4b", ".alac", ".aiff")
        if ext in (_REMUX_VIDEO_EXTS | _STREAM_MANIFEST_EXTS):
            primary, fbs = self._apply_engine_pref(
                "ffmpeg_file", ["ffmpeg_transcode", "mpv_pipe"], tools, engine_pref, can_use_direct=False
            )
            if primary not in self._filter_modes([primary], tools):
                raise RuntimeError(self._missing_media_tools_msg(f"Playing {ext} files needs ffmpeg or mpv"))
            item = MediaItem(
                token=secrets.token_urlsafe(18),
                kind=primary,
                source_url=str(resolved),
                title=resolved.stem,
                mime="audio/mp4" if is_audio else "video/mp4",
                is_audio_only=is_audio,
                engine=_engine_label_for_mode(primary),
                file_path=resolved,
                preferred_engine=engine_pref,
                fallback_modes=fbs,
            )
        else:
            native_mime = _guess_mime(str(resolved), "application/octet-stream")
            primary, fbs = self._apply_engine_pref(
                "file", ["ffmpeg_file", "ffmpeg_transcode", "mpv_pipe"], tools, engine_pref
            )
            item = MediaItem(
                token=secrets.token_urlsafe(18),
                kind=primary,
                source_url=str(resolved),
                title=resolved.stem,
                mime=native_mime if primary == "file" else ("audio/mp4" if is_audio else "video/mp4"),
                is_audio_only=is_audio,
                engine=_engine_label_for_mode(primary),
                file_path=resolved,
                preferred_engine=engine_pref,
                fallback_modes=fbs,
            )
        return self._register(item).to_public()

    def _load_media_site(
        self,
        target: str,
        *,
        fetch_transcript: bool,
        engine_pref: str,
        tools: Dict[str, Optional[str]],
    ) -> MediaItem:
        ytdlp = tools.get("ytdlp")
        mpv = tools.get("mpv")
        if ytdlp:
            try:
                return self._resolve_ytdlp(target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=tools)
            except RuntimeError as exc:
                if mpv:
                    return self._make_mpv_fallback_item(
                        source_url=target,
                        title=target,
                        engine_pref=engine_pref,
                        reason=f"yt-dlp fallback: {exc}",
                    )
                raise
        if mpv:
            # mpv may still resolve via its own bundled/configured ytdl_hook; if not,
            # the first-chunk peek reports mpv's exact log error cleanly.
            return self._make_mpv_fallback_item(
                source_url=target,
                title=target,
                engine_pref=engine_pref,
            )
        # Re-probe once in case the user just dropped yt-dlp/mpv beside Artemis.exe.
        clear_tool_cache()
        refreshed = discover_media_tools()
        if refreshed.get("ytdlp") or refreshed.get("mpv"):
            return self._load_media_site(
                target, fetch_transcript=fetch_transcript, engine_pref=engine_pref, tools=refreshed
            )
        raise RuntimeError(
            self._missing_media_tools_msg("YouTube / video-site playback on Media needs yt-dlp (plus ffmpeg or mpv)")
        )

    def _probe_remote_mime(self, url: str) -> Optional[str]:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": _USER_AGENT, "Range": "bytes=0-0"},
                method="GET",
            )
            with _open_url(req, timeout=5.0) as resp:
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                return ctype or None
        except Exception:
            pass
        return None

    def _resolve_ytdlp(
        self,
        target: str,
        *,
        fetch_transcript: bool,
        engine_pref: str = "auto",
        tools: Optional[Dict[str, Optional[str]]] = None,
    ) -> MediaItem:
        tools = tools if tools is not None else discover_media_tools()
        ytdlp = tools.get("ytdlp")
        ffmpeg = tools.get("ffmpeg")
        if not ytdlp:
            raise RuntimeError(
                self._missing_media_tools_msg("YouTube / video-site resolution needs yt-dlp")
            )

        no_hls = "[protocol!=m3u8][protocol!=m3u8_native][protocol!=http_dash_segments]"
        if ffmpeg and engine_pref != "stream":
            fmt = (
                f"bestvideo[ext=mp4][vcodec^=avc1][height<=1080]{no_hls}+bestaudio[ext=m4a]{no_hls}/"
                f"bestvideo[vcodec^=vp9][height<=1080]{no_hls}+bestaudio[acodec^=opus]{no_hls}/"
                f"best[ext=mp4][vcodec!=none][acodec!=none]{no_hls}/"
                f"best[ext=webm][vcodec!=none][acodec!=none]{no_hls}/"
                f"best[vcodec!=none][acodec!=none]/"
                f"bestvideo[height<=1080]+bestaudio/"
                "best"
            )
        else:
            fmt = (
                f"best[ext=mp4][vcodec!=none][acodec!=none]{no_hls}/"
                f"best[ext=webm][vcodec!=none][acodec!=none]{no_hls}/"
                f"best[vcodec!=none][acodec!=none]{no_hls}/"
                "best[vcodec!=none][acodec!=none]/"
                "bestvideo[height<=1080]+bestaudio/"
                "best"
            )
        cmd = _ytdlp_cmd_prefix(ytdlp) + [
            "-J",
            "--no-playlist",
            "--no-warnings",
            "--format",
            fmt,
        ]
        if ffmpeg:
            cmd.extend(["--ffmpeg-location", str(Path(ffmpeg).parent)])
        cmd.append(target)

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=30.0,
                env=_subprocess_env_for_url(target, tools),
                creationflags=_win_no_window_flags(),
            )
        except subprocess.TimeoutExpired as exc:
            log_exception("yt-dlp", "Extractor timed out", exc, details={"source": _diagnostic_source(target), "timeout_seconds": 30})
            raise RuntimeError("yt-dlp timed out resolving that media URL.") from exc
        except OSError as exc:
            log_exception("yt-dlp", "Extractor could not start", exc, details={"source": _diagnostic_source(target), "executable": ytdlp})
            raise RuntimeError(f"Could not execute yt-dlp: {exc}") from exc

        stderr_text = res.stderr.decode("utf-8", errors="replace")
        if stderr_text.strip():
            log_event("WARNING" if res.returncode else "INFO", "yt-dlp", "Extractor emitted stderr", details={
                "source": _diagnostic_source(target), "exit_code": res.returncode,
                "stderr": stderr_text[-6000:],
            })
        if res.returncode != 0:
            tail = _tail_text(stderr_text, max_chars=1200)
            log_event("ERROR", "yt-dlp", "Extractor exited unsuccessfully", details={
                "source": _diagnostic_source(target), "exit_code": res.returncode, "stderr_tail": tail,
            })
            raise RuntimeError(f"yt-dlp failed: {tail or f'exit code {res.returncode}'}")

        try:
            info = json.loads(res.stdout.decode("utf-8", errors="replace"))
        except ValueError as exc:
            raise RuntimeError("yt-dlp returned invalid JSON.") from exc

        if info.get("_type") == "playlist" and info.get("entries"):
            info = next((e for e in info["entries"] if e), info)

        title = str(info.get("title") or target)[:200]
        uploader = str(info.get("uploader") or info.get("channel") or "")[:120]
        duration = info.get("duration")
        dur_f = float(duration) if isinstance(duration, (int, float)) and duration >= 0 else None
        thumb = str(info.get("thumbnail") or "")
        desc = str(info.get("description") or "")[:5000]
        chapters = [
            {"title": str(c.get("title") or ""), "start_time": float(c.get("start_time") or 0.0)}
            for c in (info.get("chapters") or [])
            if isinstance(c, dict)
        ][:60]
        page_url = str(info.get("webpage_url") or target)
        transcript = _extract_transcript_from_ytdlp(info) if fetch_transcript else ""
        top_hdrs = _clean_headers(info.get("http_headers"))

        def _finish(
            *,
            primary: str,
            fallbacks: List[str],
            mime: str,
            is_audio: bool,
            remote_url: Optional[str] = None,
            remote_audio_url: Optional[str] = None,
            hdrs: Optional[Dict[str, str]] = None,
            audio_hdrs: Optional[Dict[str, str]] = None,
            vcodec: str = "",
            acodec: str = "",
            protocol: str = "",
            can_use_direct: bool = True,
        ) -> MediaItem:
            chosen, rem = self._apply_engine_pref(
                primary, fallbacks, tools, engine_pref, can_use_direct=can_use_direct
            )
            if chosen in ("ffmpeg_transcode", "mpv_pipe", "ffmpeg_file"):
                out_mime = "audio/mp4" if is_audio else "video/mp4"
            elif chosen == "ffmpeg_remux" and _is_manifest_url_or_proto(str(remote_url or page_url), protocol):
                out_mime = "audio/mp4" if is_audio else "video/mp4"
            else:
                out_mime = mime
            return MediaItem(
                token=secrets.token_urlsafe(18),
                kind=chosen,
                source_url=page_url,
                title=title,
                mime=out_mime,
                is_audio_only=is_audio,
                engine=_engine_label_for_mode(chosen, resolved_via_ytdlp=True),
                remote_url=remote_url,
                remote_audio_url=remote_audio_url,
                http_headers=dict(hdrs if hdrs is not None else top_hdrs),
                audio_http_headers=dict(audio_hdrs or {}),
                vcodec=vcodec,
                acodec=acodec,
                protocol=protocol,
                resolved_via_ytdlp=True,
                preferred_engine=engine_pref,
                fallback_modes=rem,
                uploader=uploader,
                duration=dur_f,
                thumbnail=thumb,
                description=desc,
                transcript=transcript,
                chapters=chapters,
            )

        req_fmts = info.get("requested_formats")
        direct_url = info.get("url")
        if direct_url and isinstance(direct_url, str):
            ext = f".{info.get('ext') or 'mp4'}".lower()
            vcodec = str(info.get("vcodec") or "")
            acodec = str(info.get("acodec") or "")
            protocol = str(info.get("protocol") or "")
            is_audio = (vcodec == "none") or (ext in _DIRECT_AUDIO_EXTS)
            is_manifest = _is_manifest_url_or_proto(direct_url, protocol)

            if is_manifest:
                # Never raw-proxy an m3u8/DASH manifest to HTML5 <video> labeled video/mp4.
                if ffmpeg or tools.get("mpv"):
                    return _finish(
                        primary="ffmpeg_remux" if ffmpeg else "mpv_pipe",
                        fallbacks=["ffmpeg_transcode", "mpv_pipe"],
                        mime="audio/mp4" if is_audio else "video/mp4",
                        is_audio=is_audio,
                        remote_url=direct_url,
                        vcodec=vcodec,
                        acodec=acodec,
                        protocol=protocol,
                        can_use_direct=False,
                    )
                raise RuntimeError(
                    self._missing_media_tools_msg("This stream is HLS/DASH and needs ffmpeg or mpv to play on the wall")
                )

            native_mime = _MIME_OVERRIDES.get(ext, "audio/mp4" if is_audio else "video/mp4")
            if _is_browser_safe_single(vcodec, acodec, ext):
                return _finish(
                    primary="remote",
                    fallbacks=["ffmpeg_transcode", "mpv_pipe"],
                    mime=native_mime,
                    is_audio=is_audio,
                    remote_url=direct_url,
                    vcodec=vcodec,
                    acodec=acodec,
                    protocol=protocol,
                )
            if ffmpeg or tools.get("mpv"):
                return _finish(
                    primary="ffmpeg_transcode" if ffmpeg else "mpv_pipe",
                    fallbacks=["mpv_pipe", "remote"],
                    mime=native_mime,
                    is_audio=is_audio,
                    remote_url=direct_url,
                    vcodec=vcodec,
                    acodec=acodec,
                    protocol=protocol,
                )
            return _finish(
                primary="remote",
                fallbacks=[],
                mime=native_mime,
                is_audio=is_audio,
                remote_url=direct_url,
                vcodec=vcodec,
                acodec=acodec,
                protocol=protocol,
            )

        if isinstance(req_fmts, list) and len(req_fmts) >= 2:
            vf = req_fmts[0] if isinstance(req_fmts[0], dict) else {}
            af = req_fmts[1] if isinstance(req_fmts[1], dict) else {}
            v_url = str(vf.get("url") or "")
            a_url = str(af.get("url") or "")
            vcodec = str(vf.get("vcodec") or "")
            acodec = str(af.get("acodec") or "")
            protocol = str(vf.get("protocol") or af.get("protocol") or "")
            v_hdrs = _clean_headers(vf.get("http_headers")) or top_hdrs
            a_hdrs = _clean_headers(af.get("http_headers")) or v_hdrs
            if v_url and a_url and ffmpeg:
                container = _codec_pair_container(vcodec, acodec)
                if container is not None:
                    return _finish(
                        primary="ffmpeg_mux",
                        fallbacks=["ffmpeg_transcode", "mpv_pipe"],
                        mime="video/webm" if container == "webm" else "video/mp4",
                        is_audio=False,
                        remote_url=v_url,
                        remote_audio_url=a_url,
                        hdrs=v_hdrs,
                        audio_hdrs=a_hdrs,
                        vcodec=vcodec,
                        acodec=acodec,
                        protocol=protocol,
                        can_use_direct=False,
                    )
                return _finish(
                    primary="ffmpeg_transcode",
                    fallbacks=["mpv_pipe"],
                    mime="video/mp4",
                    is_audio=False,
                    remote_url=v_url,
                    remote_audio_url=a_url,
                    hdrs=v_hdrs,
                    audio_hdrs=a_hdrs,
                    vcodec=vcodec,
                    acodec=acodec,
                    protocol=protocol,
                    can_use_direct=False,
                )

            # Fall back to best single non-manifest muxed format in formats[] if ffmpeg is absent
            for f in reversed(info.get("formats") or []):
                if not isinstance(f, dict) or not f.get("url"):
                    continue
                if f.get("vcodec") in (None, "none") or f.get("acodec") in (None, "none"):
                    continue
                f_url = str(f["url"])
                f_proto = str(f.get("protocol") or "")
                if _is_manifest_url_or_proto(f_url, f_proto):
                    continue
                ext = f".{f.get('ext') or 'mp4'}".lower()
                f_hdrs = _clean_headers(f.get("http_headers")) or top_hdrs
                return _finish(
                    primary="remote",
                    fallbacks=["mpv_pipe"],
                    mime=_MIME_OVERRIDES.get(ext, "video/mp4"),
                    is_audio=False,
                    remote_url=f_url,
                    hdrs=f_hdrs,
                    vcodec=str(f.get("vcodec") or ""),
                    acodec=str(f.get("acodec") or ""),
                    protocol=f_proto,
                )

            if tools.get("mpv"):
                return _finish(
                    primary="mpv_pipe",
                    fallbacks=[],
                    mime="video/mp4",
                    is_audio=False,
                    remote_url=v_url or None,
                    remote_audio_url=a_url or None,
                    hdrs=v_hdrs,
                    audio_hdrs=a_hdrs,
                    vcodec=vcodec,
                    acodec=acodec,
                    protocol=protocol,
                    can_use_direct=False,
                )
            raise RuntimeError(
                self._missing_media_tools_msg("This video only offers split audio/video streams and needs ffmpeg or mpv")
            )

        if tools.get("mpv"):
            return _finish(
                primary="mpv_pipe",
                fallbacks=[],
                mime="video/mp4",
                is_audio=False,
                can_use_direct=False,
            )
        raise RuntimeError("yt-dlp did not return a playable stream URL for this item.")

    def _build_remote_response(self, item: MediaItem, range_header: Optional[str]) -> Response:
        assert item.remote_url
        hdrs = {"User-Agent": _USER_AGENT, **item.http_headers}
        hdrs.pop("Host", None)
        hdrs["Accept-Encoding"] = "identity"
        if range_header:
            hdrs["Range"] = range_header
        req = urllib.request.Request(item.remote_url, headers=hdrs)
        try:
            resp = _open_url(req, timeout=15.0)
        except urllib.error.HTTPError as exc:
            raise HTTPException(
                status_code=exc.code if exc.code in (403, 404, 410, 416) else 502,
                detail=f"Upstream media HTTP {exc.code}",
            ) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise HTTPException(status_code=502, detail=f"Upstream media unreachable: {exc}") from exc

        out_headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
        for h in ("Content-Length", "Content-Range"):
            val = resp.headers.get(h)
            if val:
                out_headers[h] = val
        ctype = (resp.headers.get("Content-Type") or item.mime).split(";")[0].strip()

        def _iter_remote() -> Iterator[bytes]:
            try:
                while True:
                    chunk = resp.read(_STREAM_CHUNK)
                    if not chunk:
                        break
                    yield chunk
            finally:
                with suppress(Exception):
                    resp.close()

        return StreamingResponse(_iter_remote(), status_code=resp.status, media_type=ctype or item.mime, headers=out_headers)

    def _build_subprocess_response(
        self,
        item: MediaItem,
        mode: str,
        tools: Dict[str, Optional[str]],
        *,
        start_sec: float = 0.0,
    ) -> Response:
        log_path: Optional[str] = None
        if mode == "mpv_pipe":
            mpv_bin = tools.get("mpv")
            if not mpv_bin:
                raise RuntimeError("mpv is not installed.")
            fd, log_path = tempfile.mkstemp(prefix="sage-mpv-", suffix=".log")
            os.close(fd)
            cmd, out_mime = _build_mpv_pipe_cmd(
                mpv_bin,
                item,
                log_path=log_path,
                start_sec=start_sec,
                ytdlp_bin=tools.get("ytdlp"),
            )
            label = "mpv"
            startup_timeout = 24.0
        else:
            ffmpeg_bin = tools.get("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg is not installed.")
            cmd, out_mime = _build_ffmpeg_cmd(ffmpeg_bin, item, mode, start_sec=start_sec)
            label = "ffmpeg"
            startup_timeout = 18.0

        env = _subprocess_env_for_url(item.remote_url or item.source_url, tools)
        try:
            proc, first = _spawn_and_peek_stream(
                cmd,
                env=env,
                label=label,
                startup_timeout=startup_timeout,
                log_path=log_path,
            )
        except Exception:
            if log_path:
                with suppress(OSError):
                    os.unlink(log_path)
            raise

        self._track_proc(proc)
        item.kind = mode
        item.engine = _engine_label_for_mode(mode, resolved_via_ytdlp=item.resolved_via_ytdlp)
        item.mime = out_mime
        log_event("INFO", "media-subprocess", "Media engine produced initial bytes", details={
            "source": _diagnostic_source(item.source_url), "engine": item.engine,
            "mode": mode, "first_chunk_bytes": len(first),
        })

        def _iter_proc() -> Iterator[bytes]:
            natural_eof = False
            try:
                yield first
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(_STREAM_CHUNK)
                    if not chunk:
                        natural_eof = True
                        break
                    yield chunk
            finally:
                process_had_exited = proc.poll() is not None
                with suppress(Exception):
                    if proc.poll() is None:
                        proc.kill()
                with suppress(Exception):
                    proc.wait(timeout=2.0)
                err_thread = getattr(proc, "_sage_stderr_thread", None)
                if err_thread is not None:
                    err_thread.join(timeout=0.5)
                rc = proc.poll()
                stderr_buf = b"".join(getattr(proc, "_sage_stderr_chunks", []))
                if rc not in (None, 0) and (natural_eof or process_had_exited):
                    log_event("ERROR", "media-subprocess", f"{label} exited during playback", details={
                        "source": _diagnostic_source(item.source_url), "engine": item.engine,
                        "exit_code": rc, "stderr_tail": stderr_buf.decode("utf-8", errors="replace")[-6000:],
                    })
                self._untrack_proc(proc)
                if log_path:
                    with suppress(OSError):
                        os.unlink(log_path)

        return StreamingResponse(
            _iter_proc(),
            status_code=200,
            media_type=out_mime,
            headers={"Cache-Control": "no-store", "X-Sage-Engine": item.engine},
        )

    def build_stream_response(
        self,
        item: MediaItem,
        range_header: Optional[str],
        *,
        mode_override: Optional[str] = None,
        start_sec: float = 0.0,
    ) -> Response:
        if mode_override and mode_override in _MEDIA_MODES:
            active_mode = mode_override
            modes = [active_mode]
        else:
            active_mode = item.kind
            modes = [active_mode] + [m for m in item.fallback_modes[item.fallback_idx:] if m != active_mode]

        if modes[0] == "file" and item.file_path is not None:
            path = item.file_path
            if not path.is_file():
                raise HTTPException(status_code=404, detail="Media file no longer exists.")
            total = path.stat().st_size
            rng = _parse_range_header(range_header, total)
            if range_header and rng is None:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
            start, end = rng if rng is not None else (0, max(0, total - 1))
            length = max(0, end - start + 1) if total > 0 else 0

            def _iter_file() -> Iterator[bytes]:
                rem = length
                with open(path, "rb") as fh:
                    if start:
                        fh.seek(start)
                    while rem > 0:
                        chunk = fh.read(min(_STREAM_CHUNK, rem))
                        if not chunk:
                            break
                        rem -= len(chunk)
                        yield chunk

            headers = {
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Cache-Control": "no-store",
                "X-Sage-Engine": item.engine,
            }
            if rng is not None:
                headers["Content-Range"] = f"bytes {start}-{end}/{total}"
                return StreamingResponse(_iter_file(), status_code=206, media_type=item.mime, headers=headers)
            return StreamingResponse(_iter_file(), status_code=200, media_type=item.mime, headers=headers)

        tools = discover_media_tools()
        errors: List[str] = []
        prior_err = item.last_error.strip()
        last_status = 502
        for idx, mode in enumerate(modes):
            try:
                if mode == "remote" and item.remote_url:
                    resp = self._build_remote_response(item, range_header)
                    item.kind = "remote"
                    item.engine = _engine_label_for_mode("remote", resolved_via_ytdlp=item.resolved_via_ytdlp)
                    if idx > 0 and not mode_override:
                        with self._lock:
                            item.fallback_idx = min(len(item.fallback_modes), item.fallback_idx + idx)
                            if errors:
                                item.last_error = " | ".join(errors)
                    return resp
                if mode in ("ffmpeg_mux", "ffmpeg_remux", "ffmpeg_file", "ffmpeg_transcode", "mpv_pipe"):
                    resp = self._build_subprocess_response(item, mode, tools, start_sec=start_sec)
                    if idx > 0 and not mode_override:
                        with self._lock:
                            item.fallback_idx = min(len(item.fallback_modes), item.fallback_idx + idx)
                            if errors:
                                item.last_error = " | ".join(errors)
                    return resp
            except HTTPException as exc:
                last_status = exc.status_code
                errors.append(str(exc.detail))
                log_event("ERROR", "media-stream", "Playback engine failed", details={
                    "source": _diagnostic_source(item.source_url), "engine": mode,
                    "status": exc.status_code, "error": exc.detail,
                })
                # Don't retry Range-unsatisfiable 416 via transcode/mpv.
                if exc.status_code == 416:
                    raise
            except RuntimeError as exc:
                last_status = 502
                errors.append(str(exc))
                log_exception("media-stream", "Playback engine failed before streaming", exc, details={
                    "source": _diagnostic_source(item.source_url), "engine": mode,
                })

        if prior_err and prior_err not in errors:
            errors.insert(0, prior_err)
        summary = " | ".join(errors) if errors else "Unsupported media item."
        log_event("ERROR", "media-stream", "All playback routes failed", details={
            "source": _diagnostic_source(item.source_url), "attempted_modes": modes,
            "http_status": last_status, "errors": errors, "prior_error": prior_err,
        })
        with self._lock:
            item.last_error = summary
            if not mode_override:
                item.fallback_idx = len(item.fallback_modes)
        raise HTTPException(status_code=last_status if errors else 400, detail=summary)


# ---------------------------------------------------------------------------
# FastAPI router registration (mounted inside sage_browser.create_browser_router)
# ---------------------------------------------------------------------------

class ReaderRequest(BaseModel):
    url: str = Field(default="sage://home", max_length=4096)
    prefer_lynx: bool = True
    width: int = Field(default=96, ge=60, le=140)
    broadcast: bool = True


class MediaLoadRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4096)
    fetch_transcript: bool = True
    broadcast: bool = True
    engine: str = Field(default="auto", pattern="^(auto|stream|ffmpeg|mpv)$")


class MediaFallbackRequest(BaseModel):
    token: str = Field(..., min_length=8, max_length=128)
    reason: str = Field(default="", max_length=500)


class MediaStatePatch(BaseModel):
    playing: Optional[bool] = None
    current_time: Optional[float] = Field(default=None, ge=0.0)
    duration: Optional[float] = Field(default=None, ge=0.0)
    muted: Optional[bool] = None
    volume: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    spatial: Optional[bool] = None


class MediaControlRequest(BaseModel):
    action: str = Field(..., pattern="^(play|pause|toggle|seek|mute|unmute|volume|stop)$")
    value: Optional[float] = None


def register_channel_routes(
    router: APIRouter,
    *,
    media: SageMediaManager,
    normalize_fn: Callable[[str], str],
    is_enabled: Callable[[], bool],
    is_request_allowed: Callable[[Request], bool],
    require_access: Callable[[Request], None],
    broadcast_fn: Callable[[Dict[str, Any]], None],
) -> None:
    """Attach /api/browser/reader and /api/browser/media/* endpoints to ``router``."""
    import asyncio

    @router.post("/api/browser/reader")
    async def browser_reader(request: Request, body: ReaderRequest):
        require_access(request)
        origin = f"{request.url.scheme}://{request.headers.get('host') or '127.0.0.1:7860'}"
        try:
            page = await asyncio.to_thread(
                fetch_reader_page,
                body.url,
                normalize_fn=normalize_fn,
                base_origin=origin,
                prefer_lynx=body.prefer_lynx,
                width=body.width,
            )
        except ValueError as exc:
            log_event("WARNING", "reader", "Reader rejected URL", details={"url": _diagnostic_source(body.url), "error": exc})
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            log_exception("reader", "Reader fetch failed", exc, details={"url": _diagnostic_source(body.url)})
            raise HTTPException(status_code=502, detail=str(exc))
        if body.broadcast:
            broadcast_fn({"type": "reader_page", "page": page})
        return JSONResponse(page)

    @router.get("/api/browser/media/status")
    async def media_status(request: Request):
        if not is_enabled() or not is_request_allowed(request):
            return JSONResponse(media.state(enabled=False))
        return JSONResponse(media.state(enabled=True))

    @router.post("/api/browser/media/load")
    async def media_load(request: Request, body: MediaLoadRequest):
        require_access(request)
        log_event("INFO", "media", "Media load requested", details={
            "source": _diagnostic_source(body.url), "engine_preference": body.engine,
            "fetch_transcript": body.fetch_transcript,
        })
        try:
            item_pub = await asyncio.to_thread(
                media.load_blocking,
                body.url,
                fetch_transcript=body.fetch_transcript,
                engine=body.engine,
            )
        except ValueError as exc:
            log_event("WARNING", "media", "Media URL rejected", details={"source": _diagnostic_source(body.url), "error": exc})
            raise HTTPException(status_code=400, detail=str(exc))
        except NotMediaError as exc:
            log_event("WARNING", "media", "Input is not playable media", details={"source": _diagnostic_source(body.url), "error": exc})
            raise HTTPException(status_code=415, detail=str(exc))
        except RuntimeError as exc:
            log_exception("media", "Media resolution failed", exc, details={"source": _diagnostic_source(body.url), "engine_preference": body.engine})
            raise HTTPException(status_code=503, detail=str(exc))
        log_event("INFO", "media", "Media resolved", details={
            "source": _diagnostic_source(body.url), "title": item_pub.get("title"),
            "engine": item_pub.get("engine"), "mode": item_pub.get("kind"),
            "fallback_remaining": item_pub.get("fallback_remaining"),
        })
        payload = {"item": item_pub, "state": media.state(enabled=True)}
        if body.broadcast:
            broadcast_fn({"type": "media_load", "item": item_pub})
        return JSONResponse(payload)

    @router.post("/api/browser/media/fallback")
    async def media_fallback(request: Request, body: MediaFallbackRequest):
        require_access(request)
        ok, item = media.advance_fallback(body.token, reason=body.reason)
        if item is None:
            raise HTTPException(status_code=404, detail="Unknown or expired media token.")
        if not ok:
            return JSONResponse(
                {"ok": False, "item": item.to_public(), "detail": item.last_error or "No fallback media engine remaining."},
                status_code=409,
            )
        return JSONResponse({"ok": True, "item": item.to_public()})

    @router.post("/api/browser/media/stop")
    async def media_stop(request: Request):
        require_access(request)
        st = media.clear_active()
        broadcast_fn({"type": "media_control", "action": "stop"})
        return JSONResponse(st)

    @router.post("/api/browser/media/state")
    async def media_state_update(request: Request, body: MediaStatePatch):
        require_access(request)
        return JSONResponse(media.update_playback(body.model_dump(exclude_none=True)))

    @router.post("/api/browser/media/control")
    async def media_control(request: Request, body: MediaControlRequest):
        require_access(request)
        if body.action == "stop":
            st = media.clear_active()
        else:
            st = media.state(enabled=True)
        broadcast_fn({"type": "media_control", "action": body.action, "value": body.value})
        return JSONResponse({"ok": True, "action": body.action, "state": st})

    @router.get("/api/browser/media/text")
    async def media_text(request: Request):
        require_access(request)
        return JSONResponse(media.text_view())

    @router.post("/api/browser/media/snapshot")
    async def media_snapshot_upload(request: Request):
        require_access(request)
        raw = await request.body()
        if not raw or raw[:3] != b"\xff\xd8\xff":
            raise HTTPException(status_code=400, detail="Expected raw JPEG image body.")
        try:
            media.set_snapshot(raw)
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        return JSONResponse({"ok": True, "bytes": len(raw)})

    @router.get("/api/browser/media/snapshot")
    async def media_snapshot_get(request: Request):
        require_access(request)
        snap = media.get_snapshot()
        if not snap:
            raise HTTPException(status_code=404, detail="No media snapshot captured yet.")
        return Response(content=snap, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.get("/api/browser/media/stream")
    async def media_stream(
        request: Request,
        token: str = Query(..., min_length=8, max_length=128),
        t: float = Query(default=0.0, ge=0.0, le=86400.0),
        mode: Optional[str] = Query(default=None),
    ):
        require_access(request)
        item = media.get_item(token)
        if item is None:
            raise HTTPException(status_code=404, detail="Unknown or expired media token.")
        if mode is not None and mode not in _MEDIA_MODES:
            raise HTTPException(status_code=400, detail=f"Unsupported stream mode '{mode}'.")
        return await asyncio.to_thread(
            media.build_stream_response,
            item,
            request.headers.get("range"),
            mode_override=mode,
            start_sec=t,
        )

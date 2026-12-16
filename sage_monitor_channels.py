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
     - YouTube (and yt-dlp-supported URLs / ``ytsearch:`` queries) resolve via
       optional auto-detected ``yt-dlp`` (plus optional ``ffmpeg`` remuxing for
       split adaptive streams or MKV/AVI), and extract readable captions/transcripts
       so Sage can read a video without processing 60 fps.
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
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_USER_AGENT = "SageMonitor/2.0 (+https://github.com/flrtemis/neural-sim)"

_DIRECT_VIDEO_EXTS = frozenset({".mp4", ".m4v", ".webm", ".ogv", ".mov"})
_DIRECT_AUDIO_EXTS = frozenset({".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".aac"})
_REMUX_VIDEO_EXTS = frozenset({".mkv", ".avi", ".ts", ".m2ts", ".flv"})
_ALL_MEDIA_EXTS = _DIRECT_VIDEO_EXTS | _DIRECT_AUDIO_EXTS | _REMUX_VIDEO_EXTS

_YTDLP_HOST_RE = re.compile(
    r"(?:^|\.)(youtube\.com|youtu\.be|youtube-nocookie\.com|vimeo\.com|twitch\.tv|soundcloud\.com|dailymotion\.com|bilibili\.com|bandcamp\.com)$",
    re.IGNORECASE,
)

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


def _open_url(req: urllib.request.Request, *, timeout: float = 12.0):
    """Open loopback URLs bypassing system proxy; external URLs follow system proxy."""
    if _is_loopback_url(req.full_url):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _win_no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _subprocess_env_for_url(url: str) -> Dict[str, str]:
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
    return env


def _extra_win_search_dirs() -> List[Path]:
    if sys.platform != "win32":
        return []
    dirs: List[Path] = []
    lad = os.environ.get("LOCALAPPDATA", "")
    up = os.environ.get("USERPROFILE", "")
    pd = os.environ.get("PROGRAMDATA", "")
    if lad:
        dirs.append(Path(lad) / "Microsoft" / "WinGet" / "Links")
    if up:
        dirs.append(Path(up) / "scoop" / "shims")
    if pd:
        dirs.append(Path(pd) / "chocolatey" / "bin")
    dirs.extend([Path(r"C:\mpv"), Path(r"C:\ffmpeg\bin")])
    return [d for d in dirs if d.is_dir()]


def _find_cli(name: str, env_var: str, sibling_dirs: Optional[List[Path]] = None) -> Optional[str]:
    override = (os.environ.get(env_var) or "").strip()
    if override and Path(override).is_file():
        return str(Path(override).resolve())
    found = shutil.which(name)
    if found:
        return found
    exe_name = f"{name}.exe" if sys.platform == "win32" else name
    for d in list(sibling_dirs or []) + _extra_win_search_dirs():
        cand = d / exe_name
        if cand.is_file():
            return str(cand)
    return None


def discover_media_tools() -> Dict[str, Optional[str]]:
    """Auto-detect optional companion CLI tools (mpv, yt-dlp, ffmpeg, lynx)."""
    mpv = _find_cli("mpv", "SAGE_MPV_BIN")
    mpv_dirs = [Path(mpv).parent] if mpv else []
    ytdlp = _find_cli("yt-dlp", "SAGE_YTDLP_BIN", sibling_dirs=mpv_dirs)
    if ytdlp is None and not getattr(sys, "frozen", False):
        with suppress(Exception):
            if importlib.util.find_spec("yt_dlp") is not None:
                ytdlp = f"{sys.executable} -m yt_dlp"
    ffmpeg = _find_cli("ffmpeg", "SAGE_FFMPEG_BIN", sibling_dirs=mpv_dirs)
    lynx = _find_cli("lynx", "SAGE_LYNX_BIN")
    return {
        "ytdlp": ytdlp,
        "mpv": mpv,
        "ffmpeg": ffmpeg,
        "lynx": lynx,
    }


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
        "  • MEDIA  — YouTube (via yt-dlp), direct video/audio URLs, local files,\n"
        "             or the built-in 60 fps Test Signal with 3D spatial sound.\n"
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


@dataclass
class MediaItem:
    token: str
    kind: str  # "file" | "remote" | "ffmpeg_mux" | "ffmpeg_file"
    source_url: str
    title: str
    mime: str
    is_audio_only: bool = False
    engine: str = "stream"
    file_path: Optional[Path] = None
    remote_url: Optional[str] = None
    remote_audio_url: Optional[str] = None
    http_headers: Dict[str, str] = field(default_factory=dict)
    uploader: str = ""
    duration: Optional[float] = None
    thumbnail: str = ""
    description: str = ""
    transcript: str = ""
    chapters: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_public(self) -> Dict[str, Any]:
        return {
            "token": self.token,
            "kind": self.kind,
            "engine": self.engine,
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

    def _register(self, item: MediaItem) -> MediaItem:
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
        with self._lock:
            self._active_token = None
            self._playback["playing"] = False
            self._playback["current_time"] = 0.0
            self._playback["updated_at"] = time.time()
            self._snapshot = None
        return self.state()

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

    def load_blocking(self, raw_url: str, *, fetch_transcript: bool = True) -> Dict[str, Any]:
        target = (raw_url or "").strip()
        if not target:
            raise ValueError("Media URL or file path is required.")

        low = target.lower()
        if re.match(r"^(?:www\.|m\.)?(?:youtube\.com|youtu\.be|vimeo\.com|twitch\.tv|soundcloud\.com)/", low):
            target = f"https://{target}"
            low = target.lower()
        if low.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(target)
            if not parsed.netloc:
                raise ValueError("Media URL must include a hostname.")
            host = (parsed.hostname or "").lower()
            ext = Path(urllib.parse.unquote(parsed.path)).suffix.lower()
            if _YTDLP_HOST_RE.search(host) or ext not in (_DIRECT_VIDEO_EXTS | _DIRECT_AUDIO_EXTS):
                # Check if direct video/audio via extension first; otherwise use yt-dlp if installed
                # or probe Content-Type via HEAD/Range.
                if not _YTDLP_HOST_RE.search(host):
                    probed = self._probe_direct_media_mime(target)
                    if probed:
                        is_audio = probed.startswith("audio/")
                        item = MediaItem(
                            token=secrets.token_urlsafe(18),
                            kind="remote",
                            source_url=target,
                            title=Path(urllib.parse.unquote(parsed.path)).name or host,
                            mime=probed,
                            is_audio_only=is_audio,
                            engine="stream",
                            remote_url=target,
                        )
                        return self._register(item).to_public()
                return self._resolve_ytdlp(target, fetch_transcript=fetch_transcript).to_public()

            mime = _guess_mime(target, "video/mp4")
            item = MediaItem(
                token=secrets.token_urlsafe(18),
                kind="remote",
                source_url=target,
                title=Path(urllib.parse.unquote(parsed.path)).name or host,
                mime=mime,
                is_audio_only=ext in _DIRECT_AUDIO_EXTS,
                engine="stream",
                remote_url=target,
            )
            return self._register(item).to_public()

        if low.startswith(("ytsearch:", "ytsearch1:", "scsearch:")):
            return self._resolve_ytdlp(target, fetch_transcript=fetch_transcript).to_public()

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
        if ext in _REMUX_VIDEO_EXTS:
            tools = discover_media_tools()
            if not tools.get("ffmpeg"):
                raise RuntimeError(f"Playing {ext} files requires ffmpeg (not found). Convert to .mp4/.webm or install ffmpeg.")
            item = MediaItem(
                token=secrets.token_urlsafe(18),
                kind="ffmpeg_file",
                source_url=str(resolved),
                title=resolved.stem,
                mime="video/mp4",
                is_audio_only=False,
                engine="ffmpeg",
                file_path=resolved,
            )
        else:
            item = MediaItem(
                token=secrets.token_urlsafe(18),
                kind="file",
                source_url=str(resolved),
                title=resolved.stem,
                mime=_guess_mime(str(resolved), "application/octet-stream"),
                is_audio_only=ext in _DIRECT_AUDIO_EXTS,
                engine="file",
                file_path=resolved,
            )
        return self._register(item).to_public()

    def _probe_direct_media_mime(self, url: str) -> Optional[str]:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": _USER_AGENT, "Range": "bytes=0-0"},
                method="GET",
            )
            with _open_url(req, timeout=5.0) as resp:
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype.startswith(("video/", "audio/")):
                    return ctype
        except Exception:
            pass
        return None

    def _resolve_ytdlp(self, target: str, *, fetch_transcript: bool) -> MediaItem:
        tools = discover_media_tools()
        ytdlp = tools.get("ytdlp")
        if not ytdlp:
            raise RuntimeError(
                "YouTube / video-site resolution needs yt-dlp (not found on this PC). "
                "Install it once with: winget install yt-dlp.yt-dlp   (or: pip install yt-dlp). "
                "Local .mp4/.webm/.mp3/.wav files and Test Signal work right away with zero installs."
            )

        fmt = (
            "best[ext=mp4][vcodec!=none][acodec!=none]/"
            "best[ext=webm][vcodec!=none][acodec!=none]/"
            "best[vcodec!=none][acodec!=none]/"
            "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
            "best"
        )
        cmd = _ytdlp_cmd_prefix(ytdlp) + [
            "-J",
            "--no-playlist",
            "--no-warnings",
            "--format",
            fmt,
            target,
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=22.0,
                env=_subprocess_env_for_url(target),
                creationflags=_win_no_window_flags(),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("yt-dlp timed out resolving that media URL.") from exc
        except OSError as exc:
            raise RuntimeError(f"Could not execute yt-dlp: {exc}") from exc

        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip().splitlines()
            tail = err[-1] if err else f"exit code {res.returncode}"
            raise RuntimeError(f"yt-dlp failed: {tail[:260]}")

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

        req_fmts = info.get("requested_formats")
        direct_url = info.get("url")
        if direct_url and isinstance(direct_url, str):
            ext = f".{info.get('ext') or 'mp4'}".lower()
            vcodec = str(info.get("vcodec") or "")
            is_audio = (vcodec == "none") or (ext in _DIRECT_AUDIO_EXTS)
            hdrs = {str(k): str(v) for k, v in (info.get("http_headers") or {}).items() if isinstance(k, str) and isinstance(v, str)}
            return MediaItem(
                token=secrets.token_urlsafe(18),
                kind="remote",
                source_url=page_url,
                title=title,
                mime=_MIME_OVERRIDES.get(ext, "audio/mp4" if is_audio else "video/mp4"),
                is_audio_only=is_audio,
                engine="yt-dlp",
                remote_url=direct_url,
                http_headers=hdrs,
                uploader=uploader,
                duration=dur_f,
                thumbnail=thumb,
                description=desc,
                transcript=transcript,
                chapters=chapters,
            )

        if isinstance(req_fmts, list) and len(req_fmts) >= 2:
            v_url = str(req_fmts[0].get("url") or "")
            a_url = str(req_fmts[1].get("url") or "")
            if v_url and a_url and tools.get("ffmpeg"):
                hdrs = {str(k): str(v) for k, v in (req_fmts[0].get("http_headers") or {}).items() if isinstance(k, str) and isinstance(v, str)}
                return MediaItem(
                    token=secrets.token_urlsafe(18),
                    kind="ffmpeg_mux",
                    source_url=page_url,
                    title=title,
                    mime="video/mp4",
                    is_audio_only=False,
                    engine="yt-dlp+ffmpeg",
                    remote_url=v_url,
                    remote_audio_url=a_url,
                    http_headers=hdrs,
                    uploader=uploader,
                    duration=dur_f,
                    thumbnail=thumb,
                    description=desc,
                    transcript=transcript,
                    chapters=chapters,
                )
            # Fall back to best single muxed format in formats[] if ffmpeg is absent
            for f in reversed(info.get("formats") or []):
                if not isinstance(f, dict) or not f.get("url"):
                    continue
                if f.get("vcodec") not in (None, "none") and f.get("acodec") not in (None, "none"):
                    ext = f".{f.get('ext') or 'mp4'}".lower()
                    return MediaItem(
                        token=secrets.token_urlsafe(18),
                        kind="remote",
                        source_url=page_url,
                        title=title,
                        mime=_MIME_OVERRIDES.get(ext, "video/mp4"),
                        is_audio_only=False,
                        engine="yt-dlp",
                        remote_url=str(f["url"]),
                        uploader=uploader,
                        duration=dur_f,
                        thumbnail=thumb,
                        description=desc,
                        transcript=transcript,
                        chapters=chapters,
                    )
            raise RuntimeError("This video only offers split audio/video streams; install ffmpeg so Sage can mux them.")

        raise RuntimeError("yt-dlp did not return a playable stream URL for this item.")

    def build_stream_response(self, item: MediaItem, range_header: Optional[str]) -> Response:
        if item.kind == "file" and item.file_path is not None:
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
            }
            if rng is not None:
                headers["Content-Range"] = f"bytes {start}-{end}/{total}"
                return StreamingResponse(_iter_file(), status_code=206, media_type=item.mime, headers=headers)
            return StreamingResponse(_iter_file(), status_code=200, media_type=item.mime, headers=headers)

        if item.kind == "remote" and item.remote_url:
            hdrs = {"User-Agent": _USER_AGENT, **item.http_headers}
            # Avoid forwarding Range/Host/Accept-Encoding surprises
            hdrs.pop("Host", None)
            hdrs["Accept-Encoding"] = "identity"
            if range_header:
                hdrs["Range"] = range_header
            req = urllib.request.Request(item.remote_url, headers=hdrs)
            try:
                resp = _open_url(req, timeout=15.0)
            except urllib.error.HTTPError as exc:
                raise HTTPException(status_code=exc.code if exc.code in (403, 404, 410, 416) else 502, detail=f"Upstream media HTTP {exc.code}") from exc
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

        if item.kind in ("ffmpeg_mux", "ffmpeg_file"):
            ffmpeg = discover_media_tools().get("ffmpeg")
            if not ffmpeg:
                raise HTTPException(status_code=503, detail="ffmpeg is required to stream this item.")
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
            if item.kind == "ffmpeg_mux":
                ua = item.http_headers.get("User-Agent")
                if ua:
                    cmd.extend(["-user_agent", ua])
                cmd.extend(["-i", str(item.remote_url)])
                if ua:
                    cmd.extend(["-user_agent", ua])
                cmd.extend(["-i", str(item.remote_audio_url), "-c", "copy"])
            else:
                cmd.extend(["-i", str(item.file_path), "-c:v", "copy", "-c:a", "aac"])
            cmd.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"])

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=_win_no_window_flags(),
            )

            def _iter_ffmpeg() -> Iterator[bytes]:
                try:
                    assert proc.stdout is not None
                    while True:
                        chunk = proc.stdout.read(_STREAM_CHUNK)
                        if not chunk:
                            break
                        yield chunk
                finally:
                    with suppress(Exception):
                        proc.kill()
                    with suppress(Exception):
                        proc.wait(timeout=2.0)

            return StreamingResponse(_iter_ffmpeg(), status_code=200, media_type="video/mp4", headers={"Cache-Control": "no-store"})

        raise HTTPException(status_code=400, detail="Unsupported media item.")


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
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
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
        try:
            item_pub = await asyncio.to_thread(media.load_blocking, body.url, fetch_transcript=body.fetch_transcript)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        payload = {"item": item_pub, "state": media.state(enabled=True)}
        if body.broadcast:
            broadcast_fn({"type": "media_load", "item": item_pub})
        return JSONResponse(payload)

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
    async def media_stream(request: Request, token: str = Query(..., min_length=8, max_length=128)):
        require_access(request)
        item = media.get_item(token)
        if item is None:
            raise HTTPException(status_code=404, detail="Unknown or expired media token.")
        return await asyncio.to_thread(media.build_stream_response, item, request.headers.get("range"))

"""
galaxy_local.py — Loopback-only native OS folder scanner & picker for File Galaxy.

Strictly gated to local loopback sessions (127.0.0.1 / ::1 / localhost).
On Windows 10/11, opens the modern Explorer folder picker directly via Win32 COM
(IFileOpenDialog + ctypes) on a dedicated STA thread — avoiding PowerShell startup
latency and AV/EDR PowerShell flags — with a graceful fallback only if COM fails.
"""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient", "testserver"})
NATIVE_SCAN_SYSTEM_SKIP = frozenset({
    "node_modules", ".git", ".hg", ".svn", "__pycache__", ".venv", ".venv-build",
    "venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".npm",
    ".next", ".nuxt", ".turbo", ".parcel-cache", "$recycle.bin",
    "system volume information", "winsxs", "recovery", "perflogs",
})

MAX_SCANNED_ROOTS = 64
_scanned_roots: "OrderedDict[str, Path]" = OrderedDict()
_scanned_roots_lock = threading.Lock()


class GalaxyScanRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=2048)
    max_stars: int = Field(default=750_000, ge=1, le=1_500_000)
    chunk_size: int = Field(default=4_000, ge=100, le=20_000)
    skip_system: bool = False
    seed: Optional[int] = None


def extract_host_only(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end > 0 else raw
    if ":" in raw:
        return raw.split(":", 1)[0]
    return raw


def is_local_scan_enabled(bind_host: str) -> bool:
    if os.environ.get("NEURAL_SIM_LOCAL_SCAN") == "1":
        return True
    return (bind_host or "").strip().lower() in ("127.0.0.1", "::1", "localhost")


def is_loopback_request(request: Request) -> bool:
    """Return True only for direct (non-proxied) loopback HTTP requests."""
    for hdr in ("x-forwarded-for", "x-forwarded-host", "forwarded"):
        if request.headers.get(hdr):
            return False
    client_host = (request.client.host if request.client else "") or ""
    if client_host.lower() not in LOOPBACK_HOSTS:
        return False
    host_only = extract_host_only(request.headers.get("host", ""))
    if host_only and host_only not in LOOPBACK_HOSTS:
        return False
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        try:
            parsed = urlparse(origin)
            o_host = (parsed.hostname or "").lower()
            if parsed.scheme not in ("http", "https") or o_host not in ("127.0.0.1", "::1", "localhost"):
                return False
        except ValueError:
            return False
    return True


def register_scanned_root(root: Path) -> str:
    resolved = root.resolve()
    with _scanned_roots_lock:
        for rid, existing in _scanned_roots.items():
            if existing == resolved:
                _scanned_roots.move_to_end(rid)
                return rid
        rid = uuid.uuid4().hex[:16]
        _scanned_roots[rid] = resolved
        while len(_scanned_roots) > MAX_SCANNED_ROOTS:
            _scanned_roots.popitem(last=False)
        return rid


def resolve_local_file(root_id: str, rel: str) -> Tuple[Path, str]:
    """Validate and resolve a relative file inside a previously scanned root."""
    with _scanned_roots_lock:
        root = _scanned_roots.get(root_id)
    if root is None:
        raise HTTPException(status_code=404, detail="Scanned root not found or expired.")
    clean_rel = rel.replace("\\", "/")
    if clean_rel.startswith("/") or ".." in clean_rel.split("/") or "\x00" in clean_rel:
        raise HTTPException(status_code=403, detail="Invalid relative file path.")
    try:
        candidate = root / clean_rel
        # Reject symlinks whose target escapes the scanned root.
        target = candidate.resolve(strict=True)
        if not target.is_relative_to(root):
            raise HTTPException(status_code=403, detail="Path escapes scanned folder.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"Cannot access file: {exc}") from exc

    mime, _ = mimetypes.guess_type(str(target), strict=False)
    if not mime:
        mime = {
            ".webp": "image/webp",
            ".avif": "image/avif",
            ".flac": "audio/flac",
            ".opus": "audio/opus",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
        }.get(target.suffix.lower(), "application/octet-stream")
    return target, mime


def list_quick_paths(exe_dir: Path) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    seen: set = set()

    def _add(label: str, path_obj: Path) -> None:
        try:
            s = str(path_obj)
            if s.lower() in seen:
                return
            if path_obj.is_dir():
                seen.add(s.lower())
                out.append({"label": label, "path": s})
        except OSError:
            pass

    if sys.platform == "win32":
        try:
            import ctypes
            mask = int(ctypes.windll.kernel32.GetLogicalDrives())
            for i in range(26):
                if mask & (1 << i):
                    letter = chr(ord("A") + i)
                    _add(f"{letter}:\\", Path(f"{letter}:\\"))
        except Exception:
            pass

    try:
        home = Path.home()
        _add("Home", home)
        for name in ("Desktop", "Documents", "Downloads"):
            _add(name, home / name)
    except Exception:
        pass
    _add("App Folder", exe_dir)
    return out


# ---------------------------------------------------------------------------
# Native OS folder picker (Win32 COM IFileOpenDialog via ctypes on Windows)
# ---------------------------------------------------------------------------

def _win32_com_folder_dialog(
    *,
    title: str = "Choose a folder to stream into File Galaxy (100% local)",
    probe_only: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Open the modern Windows Explorer folder picker via COM IFileOpenDialog.

    Returns ``(com_ok, selected_path)``. When ``com_ok`` is True and
    ``selected_path`` is None, the user cancelled (or ``probe_only=True``).
    When ``com_ok`` is False, callers may fall back to another mechanism.
    """
    if sys.platform != "win32":
        return False, None

    import ctypes
    from ctypes import POINTER, Structure, byref, c_uint, c_ulong, c_void_p, c_wchar_p, c_ushort, c_ubyte, cast

    class GUID(Structure):
        _fields_ = [
            ("Data1", c_ulong),
            ("Data2", c_ushort),
            ("Data3", c_ushort),
            ("Data4", c_ubyte * 8),
        ]

    # CLSID_FileOpenDialog = {DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}
    clsid_fod = GUID(0xDC1C5A9C, 0xE88A, 0x4DDE, (c_ubyte * 8)(0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7))
    # IID_IFileOpenDialog = {D57C7288-D4AD-4768-BE02-9D969532D960}
    iid_fod = GUID(0xD57C7288, 0xD4AD, 0x4768, (c_ubyte * 8)(0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60))

    COINIT_APARTMENTTHREADED = 0x2
    COINIT_DISABLE_OLE1DDE = 0x4
    CLSCTX_INPROC_SERVER = 0x1
    FOS_PICKFOLDERS = 0x00000020
    FOS_FORCEFILESYSTEM = 0x00000040
    FOS_PATHMUSTEXIST = 0x00000800
    SIGDN_FILESYSPATH = 0x80058000
    HRESULT_CANCELLED = -2147023673  # 0x800704C7
    HRESULT_TYPE = ctypes.c_long

    def _vtable(ptr_val: int):
        return cast(ptr_val, POINTER(POINTER(c_void_p)))[0]

    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.argtypes = [c_void_p, c_ulong]
    ole32.CoInitializeEx.restype = HRESULT_TYPE
    ole32.CoCreateInstance.argtypes = [POINTER(GUID), c_void_p, c_ulong, POINTER(GUID), POINTER(c_void_p)]
    ole32.CoCreateInstance.restype = HRESULT_TYPE
    ole32.CoTaskMemFree.argtypes = [c_void_p]
    ole32.CoTaskMemFree.restype = None
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None

    hr_init = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)
    need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE
    if hr_init < 0 and hr_init != -2147417850:  # RPC_E_CHANGED_MODE
        return False, None

    dlg_ptr = c_void_p()
    item_ptr = c_void_p()
    name_ptr = c_void_p()
    try:
        hr = ole32.CoCreateInstance(byref(clsid_fod), None, CLSCTX_INPROC_SERVER, byref(iid_fod), byref(dlg_ptr))
        if hr < 0 or not dlg_ptr.value:
            return False, None

        vt = _vtable(dlg_ptr.value)
        fn_show = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, c_void_p)
        fn_set_opts = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, c_uint)
        fn_get_opts = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, POINTER(c_uint))
        fn_set_title = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, c_wchar_p)
        fn_get_result = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, POINTER(c_void_p))

        opts = c_uint(0)
        if fn_get_opts(vt[10])(dlg_ptr, byref(opts)) < 0:
            return False, None
        new_opts = opts.value | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST
        if fn_set_opts(vt[9])(dlg_ptr, new_opts) < 0:
            return False, None
        fn_set_title(vt[17])(dlg_ptr, title)

        if probe_only:
            return True, None

        owner = None
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = c_void_p
            owner = user32.GetForegroundWindow()
        except Exception:
            owner = None

        hr_show = fn_show(vt[3])(dlg_ptr, owner)
        if hr_show == HRESULT_CANCELLED:
            return True, None
        if hr_show < 0:
            return False, None

        if fn_get_result(vt[20])(dlg_ptr, byref(item_ptr)) < 0 or not item_ptr.value:
            return True, None

        ivt = _vtable(item_ptr.value)
        fn_get_name = ctypes.WINFUNCTYPE(HRESULT_TYPE, c_void_p, c_uint, POINTER(c_void_p))
        if fn_get_name(ivt[5])(item_ptr, SIGDN_FILESYSPATH, byref(name_ptr)) < 0 or not name_ptr.value:
            return True, None
        return True, ctypes.wstring_at(name_ptr.value)
    except Exception:
        return False, None
    finally:
        if name_ptr.value:
            try:
                ole32.CoTaskMemFree(name_ptr)
            except Exception:
                pass
        if item_ptr.value:
            try:
                ivt = _vtable(item_ptr.value)
                ctypes.WINFUNCTYPE(c_ulong, c_void_p)(ivt[2])(item_ptr)
            except Exception:
                pass
        if dlg_ptr.value:
            try:
                vt = _vtable(dlg_ptr.value)
                ctypes.WINFUNCTYPE(c_ulong, c_void_p)(vt[2])(dlg_ptr)
            except Exception:
                pass
        if need_uninit:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def probe_win32_folder_dialog() -> bool:
    """Verify IFileOpenDialog COM instantiation on a dedicated STA thread (no UI)."""
    if sys.platform != "win32":
        return False
    box: Dict[str, bool] = {"ok": False}

    def _run():
        ok, _ = _win32_com_folder_dialog(probe_only=True)
        box["ok"] = ok

    t = threading.Thread(target=_run, name="win32-com-probe", daemon=True)
    t.start()
    t.join(timeout=10.0)
    return box["ok"]


def can_pick_folder_native() -> bool:
    if sys.platform == "win32":
        return True
    if sys.platform == "darwin":
        return bool(shutil.which("osascript"))
    return bool(shutil.which("zenity") or shutil.which("kdialog"))


def open_native_folder_dialog() -> Optional[str]:
    if sys.platform == "win32":
        box: Dict[str, object] = {"ok": False, "path": None}

        def _run():
            ok, path = _win32_com_folder_dialog(probe_only=False)
            box["ok"] = ok
            box["path"] = path

        # Dedicated STA thread guarantees clean COM apartment lifetime.
        t = threading.Thread(target=_run, name="win32-folder-dialog", daemon=True)
        t.start()
        t.join(timeout=300.0)
        if box["ok"]:
            return str(box["path"]) if box["path"] else None

        # Rare fallback if COM is unavailable in a locked-down environment.
        ps = shutil.which("powershell.exe") or shutil.which("powershell")
        if not ps:
            return None
        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; $f.TopMost = $true; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$d.Description = 'Choose a folder to stream into File Galaxy (100% local)'; "
            "$d.ShowNewFolderButton = $false; "
            "if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) { "
            "[Console]::Out.Write($d.SelectedPath) }; "
            "$d.Dispose(); $f.Dispose()"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            creationflags=creationflags,
        )
        chosen = (res.stdout or "").strip()
        return chosen or None

    if sys.platform == "darwin":
        res = subprocess.run(
            ["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose a folder for File Galaxy")'],
            capture_output=True,
            text=True,
            timeout=180,
        )
        chosen = (res.stdout or "").strip()
        return chosen or None

    zenity = shutil.which("zenity")
    if zenity:
        res = subprocess.run(
            [zenity, "--file-selection", "--directory", "--title=Choose a folder for File Galaxy"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        chosen = (res.stdout or "").strip()
        return chosen or None

    kdialog = shutil.which("kdialog")
    if kdialog:
        res = subprocess.run(
            [kdialog, "--getexistingdirectory", str(Path.home())],
            capture_output=True,
            text=True,
            timeout=180,
        )
        chosen = (res.stdout or "").strip()
        return chosen or None
    return None


def scan_dir_worker(
    root: Path,
    root_id: str,
    max_stars: int,
    chunk_size: int,
    skip_system: bool,
    seed: Optional[int],
    out_q: "queue.Queue[Optional[bytes]]",
    stop_event: threading.Event,
) -> None:
    t0 = time.monotonic()
    rng = random.Random(seed)
    root_name = root.name or str(root).rstrip("\\/") or "Drive"

    def _emit(obj: dict) -> bool:
        line = (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
        while not stop_event.is_set():
            try:
                out_q.put(line, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    try:
        if not _emit({
            "t": "meta",
            "root_id": root_id,
            "root_name": root_name,
            "max_stars": max_stars,
        }):
            return

        stack: List[tuple[str, str]] = [(str(root), "")]
        appends: List[list] = []
        replacements: List[list] = []
        total_seen = 0
        total_bytes = 0
        kept = 0
        skipped_dirs = 0
        last_flush = time.monotonic()
        last_reported_seen = 0

        while stack and not stop_event.is_set():
            cur_abs, cur_rel = stack.pop()
            try:
                it = os.scandir(cur_abs)
            except OSError:
                skipped_dirs += 1
                continue
            try:
                with it:
                    subdirs: List[tuple[str, str]] = []
                    for entry in it:
                        if stop_event.is_set():
                            break
                        name = entry.name
                        try:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except OSError:
                            skipped_dirs += 1
                            continue
                        if is_dir:
                            if skip_system and name.lower() in NATIVE_SCAN_SYSTEM_SKIP:
                                continue
                            next_rel = f"{cur_rel}/{name}" if cur_rel else name
                            subdirs.append((entry.path, next_rel))
                            continue
                        try:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            size = int(st.st_size) if st.st_size > 0 else 0
                            mtime_ms = int(st.st_mtime_ns // 1_000_000) if st.st_mtime_ns > 0 else 0
                        except OSError:
                            continue

                        total_seen += 1
                        total_bytes += size

                        if kept < max_stars:
                            rel_posix = f"{cur_rel}/{name}" if cur_rel else name
                            try:
                                rel_posix.encode("utf-8")
                            except UnicodeEncodeError:
                                continue
                            appends.append([rel_posix, size, mtime_ms])
                            kept += 1
                        else:
                            # Vitter's Algorithm R reservoir sampling
                            slot = rng.randrange(total_seen)
                            if slot < max_stars:
                                rel_posix = f"{cur_rel}/{name}" if cur_rel else name
                                try:
                                    rel_posix.encode("utf-8")
                                except UnicodeEncodeError:
                                    continue
                                replacements.append([slot, rel_posix, size, mtime_ms])

                        pending = len(appends) + len(replacements)
                        now = time.monotonic()
                        if pending >= chunk_size or (now - last_flush >= 0.18 and (pending > 0 or total_seen != last_reported_seen)):
                            if not _emit({
                                "t": "c",
                                "a": appends,
                                "r": replacements,
                                "seen": total_seen,
                                "bytes": total_bytes,
                                "skipped": skipped_dirs,
                            }):
                                return
                            appends = []
                            replacements = []
                            last_flush = now
                            last_reported_seen = total_seen
                    if subdirs:
                        subdirs.reverse()
                        stack.extend(subdirs)
            except OSError:
                skipped_dirs += 1

        if not stop_event.is_set() and (appends or replacements):
            if not _emit({
                "t": "c",
                "a": appends,
                "r": replacements,
                "seen": total_seen,
                "bytes": total_bytes,
                "skipped": skipped_dirs,
            }):
                return
        if not stop_event.is_set():
            _emit({
                "t": "done",
                "seen": total_seen,
                "bytes": total_bytes,
                "kept": kept,
                "skipped": skipped_dirs,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            })
    except Exception as exc:
        if not stop_event.is_set():
            _emit({"t": "err", "message": str(exc)})
    finally:
        while True:
            try:
                out_q.put(None, timeout=0.1)
                break
            except queue.Full:
                if stop_event.is_set():
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        pass

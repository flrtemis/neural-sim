"""Append-only, single-file diagnostics for the Artemis desktop/server process.

Console output is mirrored to the selected log file as it is written, while
``log_event`` adds timestamped structured records for exceptions and client errors.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Optional

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SECRET_QUERY_RE = re.compile(r"(?i)([?&][a-z0-9_.-]+=)[^&#\s\"'<>]*")
_lock = threading.RLock()
_path: Optional[Path] = None
_original_stdout = None
_original_stderr = None


def _redact(value: Any, limit: int = 6000) -> str:
    text = str(value or "")
    text = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
    return text[:limit]


class _Tee:
    """Mirror stdout/stderr to their original stream and the active file immediately."""
    def __init__(self, original):
        self._original = original

    @property
    def encoding(self):
        return getattr(self._original, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self._original, "errors", "replace")

    def isatty(self):
        return bool(getattr(self._original, "isatty", lambda: False)())

    def fileno(self):
        return self._original.fileno()

    def writable(self):
        return True

    def write(self, value):
        if not isinstance(value, str):
            value = str(value)
        written = self._original.write(value)
        self.flush()
        clean = _ANSI_RE.sub("", value)
        if clean:
            _append(_redact(clean, limit=1_000_000))
        return len(value) if written is None else written

    def flush(self):
        try:
            self._original.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._original, name)


def _append(text: str) -> None:
    with _lock:
        path = _path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", errors="replace") as fh:
                fh.write(text)
                fh.flush()
        except OSError:
            # Diagnostics must never crash or stall the application.
            pass


def configure_diagnostics(path: os.PathLike[str] | str) -> Path:
    """Start console mirroring or move the existing session log to its final location."""
    global _path, _original_stdout, _original_stderr
    target = Path(path).expanduser().resolve()
    with _lock:
        previous = _path
        if previous == target:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        if previous is not None and previous.is_file() and previous != target:
            try:
                old_text = previous.read_text(encoding="utf-8", errors="replace")
                if old_text:
                    with target.open("a", encoding="utf-8", errors="replace") as fh:
                        fh.write("\n--- Earlier startup output ---\n")
                        fh.write(old_text)
                        fh.flush()
                previous.unlink(missing_ok=True)
            except OSError:
                pass
        _path = target
        if _original_stdout is None:
            _original_stdout, _original_stderr = sys.stdout, sys.stderr
            sys.stdout = _Tee(_original_stdout)
            sys.stderr = _Tee(_original_stderr)
        logger = logging.getLogger("artemis")
        if not any(getattr(h, "_artemis_diagnostics", False) for h in logger.handlers):
            handler = logging.StreamHandler(sys.stderr)
            handler._artemis_diagnostics = True  # type: ignore[attr-defined]
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        return target


def diagnostics_path() -> Optional[Path]:
    return _path


def read_diagnostics_tail(*, max_lines: int = 100, max_bytes: int = 80_000) -> str:
    """Read a bounded tail for local operator/Sage inspection without exposing full history."""
    path = _path
    if path is None or not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max(1, min(int(max_bytes), 80_000))))
            data = fh.read()
        lines = data.decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max(1, min(int(max_lines), 200)):])
    except OSError:
        return ""


def log_event(level: str, component: str, message: str, *, details: Any = None) -> None:
    """Write an immediate, timestamped diagnostic line; values are bounded/redacted."""
    record = {
        "component": _redact(component, 80),
        "message": _redact(message, 3000),
    }
    if details is not None:
        try:
            packed = json.dumps(details, ensure_ascii=False, default=str, separators=(",", ":"))
        except Exception:
            packed = str(details)
        record["details"] = _redact(packed, 6000)
    getattr(logging.getLogger("artemis"), str(level or "INFO").upper().lower(), logging.getLogger("artemis").info)(
        "%s", json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    )


def log_exception(component: str, message: str, exc: BaseException, *, details: Any = None) -> None:
    extra = dict(details) if isinstance(details, dict) else ({"context": details} if details is not None else {})
    extra["exception"] = f"{type(exc).__name__}: {_redact(exc, 2500)}"
    extra["traceback"] = _redact("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), 8000)
    log_event("ERROR", component, message, details=extra)


def record_client_error(payload: dict) -> None:
    """Record a bounded browser-side exception/console error from the local UI."""
    level = str(payload.get("level") or "ERROR").upper()
    if level not in {"ERROR", "WARNING"}:
        level = "ERROR"
    log_event(level, f"browser:{_redact(payload.get('source') or 'client', 80)}", payload.get("message") or "Client error", details={
        "url": _redact(payload.get("url") or "", 500),
        "stack": _redact(payload.get("stack") or "", 4000),
        "line": payload.get("line"),
        "column": payload.get("column"),
        "user_agent": _redact(payload.get("user_agent") or "", 300),
    })

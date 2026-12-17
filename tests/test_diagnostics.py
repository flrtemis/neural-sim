from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import diagnostics


def test_diagnostic_events_append_immediately_and_redact_signed_query(tmp_path: Path, monkeypatch):
    target = tmp_path / "artemis-diagnostics.log"
    monkeypatch.setattr(diagnostics, "_path", target)
    logger = logging.getLogger("artemis")
    stream = io.StringIO()
    handler = logging.StreamHandler(diagnostics._Tee(stream))
    old_propagate = logger.propagate
    logger.propagate = False
    logger.addHandler(handler)
    try:
        diagnostics.log_event(
            "ERROR",
            "media-stream",
            "Playback failed for https://cdn.example/video?token=secret-value",
            details={"stderr": "HTTP 403", "source": "https://cdn.example/video?sig=secret-signature"},
        )
        text = target.read_text(encoding="utf-8")
        assert "Playback failed" in text
        assert "HTTP 403" in text
        assert "[REDACTED]" in text
        assert "secret-value" not in text
        assert "secret-signature" not in text
        assert len(diagnostics.read_diagnostics_tail(max_lines=1).splitlines()) == 1
        assert diagnostics.read_diagnostics_tail(max_lines=1).endswith("}")
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.propagate = old_propagate


def test_console_tee_preserves_console_and_flushes_log_per_write(tmp_path: Path, monkeypatch):
    target = tmp_path / "artemis-diagnostics.log"
    monkeypatch.setattr(diagnostics, "_path", target)
    console = io.StringIO()
    tee = diagnostics._Tee(console)
    tee.write("yt-dlp: ERROR: video unavailable\n")
    assert console.getvalue() == "yt-dlp: ERROR: video unavailable\n"
    assert target.read_text(encoding="utf-8") == "yt-dlp: ERROR: video unavailable\n"

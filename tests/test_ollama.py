from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server


def test_ollama_local_urls_reject_nonlocal_hosts(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "https://example.com:11434")
    monkeypatch.setattr(server, "_wsl_ollama_ips", lambda: [])
    urls = server._local_ollama_urls()
    assert "http://example.com:11434" not in urls
    assert urls == ["http://127.0.0.1:11434", "http://localhost:11434"]


def test_ollama_models_requires_loopback_and_returns_model_names(monkeypatch):
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    monkeypatch.setattr(server, "_find_ollama", lambda: ("http://127.0.0.1:11434", ["llama3.2:latest", "qwen3:8b"], None))
    with TestClient(server.app) as client:
        response = client.get("/api/ollama/models")
        assert response.status_code == 200
        assert response.json() == {"models": ["llama3.2:latest", "qwen3:8b"], "available": True}
        blocked = client.get("/api/ollama/models", headers={"Origin": "https://untrusted.example"})
        assert blocked.status_code == 403
        blocked_start = client.post("/api/ollama/start", headers={"Origin": "https://untrusted.example"})
        assert blocked_start.status_code == 403


def test_ollama_chat_timeout_defaults_to_five_minutes_and_can_be_overridden(monkeypatch):
    monkeypatch.delenv("ARTEMIS_OLLAMA_CHAT_TIMEOUT", raising=False)
    assert server._ollama_chat_timeout_seconds() == 300.0
    monkeypatch.setenv("ARTEMIS_OLLAMA_CHAT_TIMEOUT", "420")
    assert server._ollama_chat_timeout_seconds() == 420.0
    monkeypatch.setenv("ARTEMIS_OLLAMA_CHAT_TIMEOUT", "9999")
    assert server._ollama_chat_timeout_seconds() == 1800.0


def test_ollama_chat_validates_model_and_sends_messages(monkeypatch):
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    monkeypatch.setattr(server, "_find_ollama", lambda: ("http://127.0.0.1:11434", ["qwen3:8b"], None))
    calls = []

    def fake_request(url, payload=None, *, timeout=8.0):
        calls.append((url, payload, timeout))
        return {"message": {"content": "Hello from Ollama."}}

    monkeypatch.setattr(server, "_ollama_request_json", fake_request)
    chat_messages = [
        {"role": "system", "content": "Answer as a concise coding assistant."},
        {"role": "user", "content": "Hello"},
    ]
    with TestClient(server.app) as client:
        ok = client.post("/api/ollama/chat", json={"model": "qwen3:8b", "messages": chat_messages})
        assert ok.status_code == 200 and ok.json() == {"response": "Hello from Ollama."}
        assert calls[0][0] == "http://127.0.0.1:11434/api/chat"
        assert calls[0][1]["messages"] == chat_messages
        assert calls[0][1]["stream"] is False
        assert calls[0][2] == 300.0
        bad = client.post("/api/ollama/chat", json={"model": "missing", "messages": [{"role": "user", "content": "Hello"}]})
        assert bad.status_code == 400


def test_ollama_launcher_explains_windows_only_on_non_windows(monkeypatch):
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    monkeypatch.setattr(server.sys, "platform", "linux")
    with TestClient(server.app) as client:
        response = client.post("/api/ollama/start")
        assert response.status_code == 501
        assert "Windows" in response.json()["detail"]
        exit_response = client.post("/api/ollama/exit")
        assert exit_response.status_code == 501


def test_ollama_start_and_exit_invoke_only_the_bundled_batch(monkeypatch):
    script = ROOT / "scripts" / "LINUXcmdGUIshutdown.bat"
    calls = []

    class FakeProcess:
        pid = 4321
        def poll(self):
            return None

    def fake_popen(args, **kwargs):
        calls.append((args, kwargs))
        return FakeProcess()

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(server.sys, "platform", "win32")
    monkeypatch.setattr(server, "_ollama_script_path", lambda: script)
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(server.subprocess, "run", fake_run)
    monkeypatch.setattr(server, "_ollama_start_proc", None)
    assert server._launch_ollama_script("start") == 4321
    assert calls[0][0][-2:] == [str(script), "--start"]
    assert calls[0][1]["creationflags"] == getattr(server.subprocess, "CREATE_NEW_CONSOLE", 0)
    assert server._launch_ollama_script("exit") == 0
    assert calls[1][0][-2:] == [str(script), "--exit"]
    assert calls[1][1]["timeout"] == 30


def test_tts_python_finds_forge_venv_on_desktop(monkeypatch, tmp_path):
    home = tmp_path / "Users" / "l3ung"
    voice_dir = home / "forge" / "voices" / "my-voice"
    voice_dir.mkdir(parents=True)
    python = home / "Desktop" / "forge" / ".venv" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(server.Path, "home", lambda: home)
    monkeypatch.setattr(server.sys, "platform", "win32")
    monkeypatch.delenv("ARTEMIS_TTS_PYTHON", raising=False)
    monkeypatch.delenv("FORGE_PY", raising=False)
    assert server._tts_python_executable(voice_dir) == python


def test_tts_script_finds_myvoice_bat_helper(monkeypatch, tmp_path):
    home = tmp_path / "Users" / "l3ung"
    helper = home / "Desktop" / "forge" / "use-my-voice" / "speak.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    monkeypatch.setattr(server.Path, "home", lambda: home)
    monkeypatch.delenv("ARTEMIS_TTS_SCRIPT", raising=False)
    assert server._tts_speak_script() == helper


def test_ollama_tts_returns_local_wav_and_rejects_foreign_origin(monkeypatch):
    monkeypatch.setattr(server, "_bind_host", "127.0.0.1")
    monkeypatch.setattr(server, "_tts_synthesize", lambda text: b"RIFFlocal-wav")
    with TestClient(server.app) as client:
        response = client.post("/api/ollama/tts", json={"text": "A local voice reply."})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        assert response.content == b"RIFFlocal-wav"
        bad = client.post(
            "/api/ollama/tts", json={"text": "hello"},
            headers={"Origin": "https://untrusted.example"},
        )
        assert bad.status_code == 403
        empty = client.post("/api/ollama/tts", json={"text": "   "})
        assert empty.status_code == 400


def test_ollama_system_prompt_field_is_model_scoped_and_sent_to_chat():
    html = (ROOT / "dashboard_3d.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "js" / "ollama_ui.js").read_text(encoding="utf-8")
    assert 'id="ollama-system-prompt"' in html
    assert "SYSTEM_PROMPTS_KEY" in js and "systemPrompts[selected]" in js
    assert "{ role: 'system', content: systemPrompt }" in js
    assert "messages: chatMessages" in js


def test_ollama_output_uses_local_xtts_and_is_bundled():
    html = (ROOT / "dashboard_3d.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "js" / "ollama_ui.js").read_text(encoding="utf-8")
    spec = (ROOT / "neural_sim.spec").read_text(encoding="utf-8")
    assert "fetch('/api/ollama/tts'" in js
    assert "window.speechSynthesis.speak" not in js
    assert "local FORGE XTTS voice" in html
    assert "local_tts_worker.py" in spec and "artemis_speak.py" in spec
    assert (ROOT / "scripts" / "local_tts_worker.py").is_file()
    assert (ROOT / "scripts" / "artemis_speak.py").is_file()


def test_ollama_button_and_batch_assets_are_included():
    html = (ROOT / "dashboard_3d.html").read_text(encoding="utf-8")
    spec = (ROOT / "neural_sim.spec").read_text(encoding="utf-8")
    launcher = (ROOT / "scripts" / "LINUXcmdGUIshutdown.bat").read_text(encoding="utf-8")
    shutdown = (ROOT / "scripts" / "wslshutdown.bat").read_text(encoding="utf-8")
    assert 'onclick="openOllamaMenu()">◉ Ollama</button>' in html
    assert 'id="ollama-exit"' in html and 'id="ollama-close"' in html
    assert 'id="ollama-voice-dock"' in html
    assert 'LINUXcmdGUIshutdown.bat' in spec and 'wslshutdown.bat' in spec
    assert "--start" in launcher and "--exit" in launcher
    assert "wsl.exe --shutdown" in shutdown

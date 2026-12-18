"""Private loopback worker for Artemis's external FORGE/XTTS Python environment.

Artemis.exe intentionally excludes PyTorch and Coqui-TTS. This tiny worker is
started with FORGE's Python, loads the user's model once on first use, and
returns WAV bytes only to the authenticated Artemis backend.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import secrets
import threading
import wave

ROOT = Path(__file__).resolve().parent
VOICE = None
VOICE_LOCK = threading.Lock()


def synthesize(text: str, voice_dir: str, speak_script: str) -> bytes:
    global VOICE
    if not isinstance(text, str) or not text.strip() or len(text) > 24_000:
        raise ValueError("Enter between 1 and 24,000 characters.")
    with VOICE_LOCK:
        if VOICE is None:
            helper = Path(speak_script).resolve()
            spec = importlib.util.spec_from_file_location("artemis_speak", helper)
            if spec is None or spec.loader is None:
                raise RuntimeError("The configured XTTS helper could not be loaded.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            voice_spec = module.find_voice(voice_dir)
            module.check_voice(voice_spec)
            # Older copies of speak.py call self.log only on the raw-checkpoint
            # fallback without initializing it on the instance.
            if not hasattr(module.Voice, "log"):
                module.Voice.log = print
            VOICE = (module, module.Voice(voice_spec))
        module, voice = VOICE
        chunks = module.split_sentences(text, max_chars=350)
        if not chunks:
            raise ValueError("There is no speakable text in the reply.")
        frames = []
        sample_rate = 24_000
        for chunk in chunks:
            blob = voice.say(chunk)
            with wave.open(io.BytesIO(blob), "rb") as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise RuntimeError("XTTS returned an unsupported WAV format.")
                sample_rate = wav.getframerate()
                frames.append(wav.readframes(wav.getnframes()))
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            for frame in frames:
                wav.writeframes(frame)
        return output.getvalue()


def make_handler(token: str, voice_dir: str, speak_script: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            # Never log the user's text or the local authorization token.
            return

        def _send(self, code: int, data: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            host = self.headers.get("Host", "")
            expected_host = f"127.0.0.1:{self.server.server_port}"
            return (host == expected_host
                    and secrets.compare_digest(self.headers.get("X-Voice-Token", ""), token))

        def do_GET(self):
            if self.path != "/health" or not self._authorized():
                return self._send(403, b'{"error":"Forbidden"}', "application/json")
            return self._send(200, b'{"status":"ready"}', "application/json")

        def do_POST(self):
            if self.path != "/api/tts" or not self._authorized():
                return self._send(403, b'{"error":"Forbidden"}', "application/json")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 96_000:
                    return self._send(413, b'{"error":"Request too large"}', "application/json")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                audio = synthesize(payload.get("text"), voice_dir, speak_script)
                return self._send(200, audio, "audio/wav")
            except (Exception, SystemExit) as exc:
                detail = json.dumps({"error": str(exc)[:1000]}).encode("utf-8")
                return self._send(400, detail, "application/json; charset=utf-8")

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--voice-dir", required=True)
    parser.add_argument("--speak-script", required=True)
    args = parser.parse_args()
    token = os.environ.get("ARTEMIS_TTS_WORKER_TOKEN", "")
    if len(token) < 32:
        raise SystemExit("Missing local worker authorization token.")
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_handler(token, args.voice_dir, args.speak_script),
    )
    server.daemon_threads = True
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

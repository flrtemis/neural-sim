"""
launch.py — Unified entry point for Neural-Sim v2 Observatory.

Usage:
    # Default: instant pure-NumPy causal Transformer + 1,090-neuron Bio Cortex (CPU / HF Spaces)
    python launch.py

    # Choose built-in Transformer size preset (nano | micro | mini)
    python launch.py --preset mini --port 7860

    # Full GPU / HuggingFace LoRA mode (requires requirements-gpu.txt)
    python launch.py --backend torch --model /path/to/Qwen3-8B

    # Dashboard + Bio Cortex only
    python launch.py --no-model
"""

from __future__ import annotations

import argparse
import importlib
import multiprocessing
import os
import platform
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Optional, Tuple

import diagnostics

VERSION = "3.0.0"
IS_FROZEN = bool(getattr(sys, "frozen", False))
ROOT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)).resolve()
EXE_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else ROOT_DIR
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on legacy Windows console codepages (cp437/cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _resolve_config_path(raw: str) -> Tuple[Optional[Path], bool]:
    """Return (path, is_external) for config.yaml lookup."""
    cfg_path = Path(raw)
    if cfg_path.is_absolute():
        return (cfg_path if cfg_path.exists() else None), True
    for candidate in (Path.cwd() / cfg_path, EXE_DIR / cfg_path):
        if candidate.is_file():
            is_ext = candidate.resolve() != (ROOT_DIR / cfg_path).resolve()
            return candidate.resolve(), is_ext
    bundled = ROOT_DIR / cfg_path
    if bundled.is_file():
        return bundled.resolve(), False
    return None, False


def _probe_port_free(host: str, port: int) -> bool:
    """Return True if a TCP socket can bind to (host, port)."""
    bind_host = "0.0.0.0" if host in ("", "0.0.0.0") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            elif os.name != "nt" and hasattr(socket, "SO_REUSEADDR"):
                # Match Uvicorn on POSIX: ignore stale TIME_WAIT sockets while
                # still failing with EADDRINUSE if another process is LISTENing.
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((bind_host, int(port)))
            return True
    except OSError:
        return False


def _probe_existing_neural_sim(host: str, port: int, timeout: float = 0.4) -> Optional[dict]:
    """Return /api/health JSON if an existing Neural-Sim instance owns host:port."""
    import json
    import urllib.error
    import urllib.request

    display = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{display}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("status") == "ok" and "ws_clients" in data and "version" in data:
                return data
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return None


def resolve_listen_port(
    host: str,
    requested_port: int,
    *,
    explicit: bool = False,
    open_browser: bool = False,
    max_scan: int = 20,
) -> Tuple[int, Optional[str]]:
    """Choose a usable TCP port before launching Uvicorn.

    Returns ``(port, existing_url)``. If ``existing_url`` is non-None, another
    Neural-Sim instance is already running there and the caller should open it
    instead of launching a duplicate server.
    """
    if _probe_port_free(host, requested_port):
        return requested_port, None

    if not explicit:
        existing = _probe_existing_neural_sim(host, requested_port)
        display = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        if existing is not None and open_browser:
            return requested_port, f"http://{display}:{requested_port}"
        for cand in range(requested_port + 1, requested_port + 1 + max_scan):
            if _probe_port_free(host, cand):
                return cand, None
        raise RuntimeError(
            f"Ports {requested_port}–{requested_port + max_scan} are all in use. "
            "Close an existing app or pass --port <number>."
        )

    raise RuntimeError(
        f"Port {requested_port} is already in use on {host}. "
        "Close the app using it, or launch Neural-Sim with --port <other_port> (e.g. --port 7861)."
    )


def _open_browser_when_ready(host: str, port: int, instance_id: str = "", timeout: float = 30.0) -> None:
    """Open the user's browser only once OUR specific Neural-Sim instance answers /api/health."""
    url = f"http://{host}:{port}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = _probe_existing_neural_sim(host, port, timeout=0.35)
        if info is not None and (not instance_id or info.get("instance_id") == instance_id):
            webbrowser.open(url)
            return
        time.sleep(0.15)


def _set_console_title(title: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except Exception:
            pass


def require_module(name: str, purpose: str, install_hint: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing dependency '{name}' required to {purpose}. Install with: {install_hint}"
        ) from exc


def running_in_wsl() -> bool:
    if sys.platform != "linux":
        return False
    release = platform.release().lower()
    return "microsoft" in release or "wsl" in release or bool(os.getenv("WSL_DISTRO_NAME"))


def normalize_model_paths(config: dict) -> None:
    if not running_in_wsl():
        return
    import re
    for key in ("path", "alt_path"):
        raw = config.get("model", {}).get(key, "") or ""
        m = re.match(r"^//wsl\$/[^/]+(.+)$", raw)
        if m:
            config["model"][key] = m.group(1)


def main() -> None:
    _configure_stdio()
    diagnostics.configure_diagnostics(Path.home() / ".neural-sim" / "artemis-diagnostics.log")

    parser = argparse.ArgumentParser(description="ARTEMIS v3 — 3D Command Center & Neural-Sim Observatory")
    parser.add_argument("--version", action="version", version=f"ARTEMIS {VERSION} (Neural-Sim)")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default=None)
    parser.add_argument("--preset", choices=["nano", "micro", "mini"], default=None)
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model directory or ID (torch backend)")
    parser.add_argument("--host", type=str, default=None, help="Bind address (default: 127.0.0.1 in standalone exe, else config)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory for saved experiments & checkpoints (default: ~/.neural-sim)")
    parser.add_argument("--cors-origin", action="append", default=[], help="Allow an explicit external browser origin (repeatable)")
    parser.add_argument("--no-model", action="store_true", help="Start with Bio Cortex only (no AI trainer)")
    parser.add_argument("--browser", dest="open_browser", action="store_true", default=None, help="Open the Observatory in your default browser on start")
    parser.add_argument("--no-browser", dest="open_browser", action="store_false", help="Do not automatically open a browser window")
    args = parser.parse_args()

    # Keep corporate HTTP proxies from hijacking loopback /api/health probes.
    no_proxy = os.environ.get("NO_PROXY", "")
    if "127.0.0.1" not in no_proxy:
        os.environ["NO_PROXY"] = f"{no_proxy},127.0.0.1,localhost".strip(",")

    if args.open_browser is None:
        env_no_browser = os.getenv("NEURAL_SIM_NO_BROWSER", "").strip().lower() in ("1", "true", "yes")
        open_browser = IS_FROZEN and not env_no_browser
    else:
        open_browser = bool(args.open_browser)

    try:
        _run(args, open_browser)
    except KeyboardInterrupt:
        pass
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0 and IS_FROZEN and open_browser and sys.stdin is not None and sys.stdin.isatty():
            try:
                input("\nNeural-Sim stopped unexpectedly. Press Enter to exit...")
            except EOFError:
                pass
        raise
    except Exception as exc:
        diagnostics.log_exception("launcher", "Fatal startup/runtime exception", exc)
        traceback.print_exc()
        if IS_FROZEN and open_browser and sys.stdin is not None and sys.stdin.isatty():
            try:
                input("\nNeural-Sim stopped due to an error. Press Enter to exit...")
            except EOFError:
                pass
        sys.exit(1)


def _run(args: argparse.Namespace, open_browser: bool) -> None:
    yaml = require_module("yaml", "load config.yaml", "pip install -r requirements.txt")
    uvicorn = require_module("uvicorn", "serve the dashboard", "pip install -r requirements.txt")

    cfg_path, cfg_is_external = _resolve_config_path(args.config)
    if cfg_path is None and args.config != "config.yaml":
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config: dict = {}
    if cfg_path is not None:
        with open(cfg_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    config.setdefault("server", {})
    config.setdefault("runtime", {})
    config.setdefault("model", {})

    if args.model:
        config["model"]["path"] = args.model
    if args.preset:
        config["runtime"]["default_preset"] = args.preset
    if args.backend:
        config["runtime"]["backend"] = args.backend

    env_host = os.getenv("HOST")
    if args.host:
        host = args.host
    elif env_host:
        host = env_host
    elif IS_FROZEN and not cfg_is_external:
        # Keep double-clicked standalone executable private/local (no firewall prompt).
        # Pass --host 0.0.0.0, set HOST=0.0.0.0, or place a config.yaml beside the exe to expose it.
        host = "127.0.0.1"
    else:
        host = config["server"].get("host", "0.0.0.0")
    if args.data_dir:
        config["server"]["data_dir"] = args.data_dir
    from persistence import resolve_data_dir
    data_dir = resolve_data_dir(
        config_data_dir=str(config["server"].get("data_dir", "") or ""),
        exe_dir=EXE_DIR,
        is_frozen=IS_FROZEN,
    )
    diagnostics_path = diagnostics.configure_diagnostics(data_dir / "artemis-diagnostics.log")
    diagnostics.log_event("INFO", "startup", "Diagnostic capture active", details={"log_file": diagnostics_path})
    if args.cors_origin:
        existing_cors = list(config["server"].get("cors_origins") or [])
        config["server"]["cors_origins"] = existing_cors + list(args.cors_origin)

    port_explicit = bool(args.port is not None or os.getenv("PORT"))
    requested_port = int(args.port or os.getenv("PORT") or config["server"].get("port", 7860))
    port, existing_url = resolve_listen_port(
        host, requested_port, explicit=port_explicit, open_browser=open_browser
    )
    if existing_url is not None:
        print(f"Neural-Sim is already running at {existing_url} — opening in your browser.")
        webbrowser.open(existing_url)
        return
    if port != requested_port:
        print(f"Note: Port {requested_port} is in use by another app — using port {port} instead.")
    normalize_model_paths(config)

    backend = str(config["runtime"].get("backend", "auto")).lower()
    if args.model and backend == "auto":
        backend = "torch"

    has_torch = False
    gpu_label = "None (CPU)"
    try:
        import torch
        has_torch = True
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram = getattr(props, "total_memory", 0) / 1024 / 1024
            gpu_label = f"{torch.cuda.get_device_name(0)} ({vram:.0f} MB)"
    except ModuleNotFoundError:
        pass

    if backend == "auto":
        backend = "torch" if (has_torch and config["model"].get("path")) else "numpy"

    if backend == "torch" and IS_FROZEN and not has_torch:
        raise RuntimeError(
            "This standalone executable bundles the CPU/NumPy v2 engine without PyTorch/CUDA. "
            "For --backend torch, run from source after: pip install -r requirements-gpu.txt"
        )

    print("=" * 64)
    print(f"  ARTEMIS v{VERSION} — 3D Command Center & Neural-Sim Observatory")
    print("=" * 64)
    print(f"  Device  : {gpu_label}")
    print(f"  Backend : {'bio-only' if args.no_model else backend}")

    from bio_model import IzhikevichNetwork
    from metrics import MetricComputer
    from neuro_bridge import NeuroBridge
    from self_modify import SelfModificationEngine
    from server import app, get_data_dir, get_instance_id, set_components, set_runtime_host, set_shutdown_callback

    set_runtime_host(host, gpu_label=gpu_label, cors_origins=config["server"].get("cors_origins"))

    bio_model = IzhikevichNetwork(config)
    bio_model.warmup(200)
    print(f"  Bio     : {bio_model.n:,} neurons ({bio_model.n_exc} exc / {bio_model.n_inh} inh + thal/cereb)")

    bridge = NeuroBridge(config)
    trainer = None
    self_modify = None
    metric_computer = MetricComputer(None, config)

    if args.no_model:
        print("  AI      : Disabled (--no-model)")
    elif backend == "torch":
        model_path = config["model"].get("path") or config["model"].get("alt_path")
        if not model_path:
            raise RuntimeError("PyTorch backend requires --model /path/to/model (or a HuggingFace model ID).")
        require_module("torch", "run PyTorch backend", "pip install -r requirements-gpu.txt")
        from hooks import HookManager
        from model_loader import get_embedding_layer, load_model
        from trainer import Trainer

        print(f"  AI      : Loading {model_path} ...")
        model, tokenizer, _ = load_model(config)
        hooks = HookManager(model)
        metric_computer = MetricComputer(model, config)
        emb = get_embedding_layer(model)
        if emb is not None:
            metric_computer.set_initial_embedding(emb)
        trainer = Trainer(model, tokenizer, hooks, metric_computer, config)
        self_modify = SelfModificationEngine(model, tokenizer, trainer, config, hooks)
    else:
        from micro_transformer import NumpyTrainer

        preset = config["runtime"].get("default_preset", "micro")
        trainer = NumpyTrainer(config, preset=preset)
        tot, trn = trainer.model.param_count()
        c = trainer.model.cfg
        print(
            f"  AI      : CPU Micro-Model Lab [{preset}] {c.n_layers}L×{c.d_model}D×{c.n_heads}H "
            f"({tot:,} params, scratch weights, LoRA r={c.lora_rank})"
        )
        print("            (3D File Galaxy uses your GPU; for GPU LLM fine-tuning, run from source with --backend torch)")
        self_modify = SelfModificationEngine(trainer.model, trainer.tokenizer, trainer, config)

    set_components(trainer, bio_model, self_modify, metric_computer, config, bridge=bridge)

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    _set_console_title(f"ARTEMIS v{VERSION} — http://{display_host}:{port} (close to stop)")
    print(f"  URL     : http://{display_host}:{port}")
    if host != display_host:
        print(f"  Bind    : {host}:{port}")
    print(f"  3D Lab  : http://{display_host}:{port}/3d")
    print(f"  Audio   : http://{display_host}:{port}/audio-dream-lab")
    print(f"  Data    : {get_data_dir()}")
    print(f"  Logs    : {diagnostics.diagnostics_path()}")
    if IS_FROZEN and host == "127.0.0.1":
        print("  Tip     : Pass --host 0.0.0.0 to accept LAN/WSL connections (or --cors-origin <url>)")
    print("  Stop    : Press Ctrl+C, click Quit in the web bar, or close this window")
    print("=" * 64)

    if open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(display_host, port, get_instance_id()),
            daemon=True,
        ).start()

    run_kwargs: dict = {"host": host, "port": port, "log_level": "info"}
    if sys.stderr is None or sys.stdout is None:
        run_kwargs["log_config"] = None
    uv_config = uvicorn.Config(app, **run_kwargs)
    uv_server = uvicorn.Server(uv_config)
    set_shutdown_callback(lambda: setattr(uv_server, "should_exit", True))
    uv_server.run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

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

VERSION = "2.0.0"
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


def _open_browser_when_ready(host: str, port: int, timeout: float = 30.0) -> None:
    url = f"http://{host}:{port}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.15)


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

    parser = argparse.ArgumentParser(description="Neural-Sim v2 — Coupled Bio-Digital Mind Observatory")
    parser.add_argument("--version", action="version", version=f"Neural-Sim {VERSION}")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default=None)
    parser.add_argument("--preset", choices=["nano", "micro", "mini"], default=None)
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model directory or ID (torch backend)")
    parser.add_argument("--host", type=str, default=None, help="Bind address (default: 127.0.0.1 in standalone exe, else config)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--no-model", action="store_true", help="Start with Bio Cortex only (no AI trainer)")
    parser.add_argument("--browser", dest="open_browser", action="store_true", default=None, help="Open the Observatory in your default browser on start")
    parser.add_argument("--no-browser", dest="open_browser", action="store_false", help="Do not automatically open a browser window")
    args = parser.parse_args()

    if args.open_browser is None:
        env_no_browser = os.getenv("NEURAL_SIM_NO_BROWSER", "").strip().lower() in ("1", "true", "yes")
        open_browser = IS_FROZEN and not env_no_browser
    else:
        open_browser = bool(args.open_browser)

    try:
        _run(args, open_browser)
    except KeyboardInterrupt:
        pass
    except Exception:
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
    port = int(args.port or os.getenv("PORT") or config["server"].get("port", 7860))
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
    print(f"  NEURAL-SIM v{VERSION} — Coupled Bio-Digital Mind Observatory")
    print("=" * 64)
    print(f"  Device  : {gpu_label}")
    print(f"  Backend : {'bio-only' if args.no_model else backend}")

    from bio_model import IzhikevichNetwork
    from metrics import MetricComputer
    from neuro_bridge import NeuroBridge
    from self_modify import SelfModificationEngine
    from server import app, set_components, set_runtime_host

    set_runtime_host(host, gpu_label=gpu_label)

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
        print(f"  AI      : Pure-NumPy Transformer [{preset}] {c.n_layers}L×{c.d_model}D×{c.n_heads}H ({tot:,} params, LoRA r={c.lora_rank})")
        self_modify = SelfModificationEngine(trainer.model, trainer.tokenizer, trainer, config)

    set_components(trainer, bio_model, self_modify, metric_computer, config, bridge=bridge)

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    print(f"  URL     : http://{display_host}:{port}")
    if host != display_host:
        print(f"  Bind    : {host}:{port}")
    print(f"  3D Lab  : http://{display_host}:{port}/3d")
    print(f"  Audio   : http://{display_host}:{port}/audio-dream-lab")
    if IS_FROZEN and host == "127.0.0.1":
        print("  Tip     : Pass --host 0.0.0.0 to accept LAN/WSL connections")
    print("  Stop    : Press Ctrl+C (or close this window)")
    print("=" * 64)

    if open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(display_host, port),
            daemon=True,
        ).start()

    run_kwargs: dict = {"host": host, "port": port, "log_level": "info"}
    if sys.stderr is None or sys.stdout is None:
        run_kwargs["log_config"] = None
    uvicorn.run(app, **run_kwargs)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

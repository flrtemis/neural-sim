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
import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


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
    parser = argparse.ArgumentParser(description="Neural-Sim v2 — Coupled Bio-Digital Mind Observatory")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default=None)
    parser.add_argument("--preset", choices=["nano", "micro", "mini"], default=None)
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model directory or ID (torch backend)")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--no-model", action="store_true", help="Start with Bio Cortex only (no AI trainer)")
    args = parser.parse_args()

    yaml = require_module("yaml", "load config.yaml", "pip install -r requirements.txt")
    uvicorn = require_module("uvicorn", "serve the dashboard", "pip install -r requirements.txt")

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path
    config: dict = {}
    if cfg_path.exists():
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

    host = args.host or os.getenv("HOST") or config["server"].get("host", "0.0.0.0")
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

    print("=" * 64)
    print("  NEURAL-SIM v2 — Coupled Bio-Digital Mind Observatory")
    print("=" * 64)
    print(f"  Device  : {gpu_label}")
    print(f"  Backend : {'bio-only' if args.no_model else backend}")

    from bio_model import IzhikevichNetwork
    from metrics import MetricComputer
    from neuro_bridge import NeuroBridge
    from self_modify import SelfModificationEngine
    from server import app, set_components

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

    print(f"  URL     : http://{host}:{port}")
    print(f"  3D Lab  : http://{host}:{port}/3d")
    print(f"  Audio   : http://{host}:{port}/audio-dream-lab")
    print("=" * 64)

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

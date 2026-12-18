"""
server.py — Unified FastAPI + WebSocket server for Neural-Sim v2.

Serves:
  - /                 -> Walkable 3D ARTEMIS Command Center (dashboard_3d.html)
  - /3d               -> Alias for / (dashboard_3d.html)
  - /dashboard_3d.html-> Alias for / (used by Audio Dream Lab footer link)
  - /observatory      -> Classic 2D Neural-Sim v2 Dual-Brain Observatory (static/index.html)
  - /audio-dream-lab  -> Audio Dream Lab (audio_dream_lab.html)
  - /worlds/*         -> Optional drop-in 3D WorldCell packs (GLB/glTF/KTX2/HDR/JSON)
  - /static/*         -> Modular frontend CSS/JS & vendored Three.js
  - /api/*            -> Training, inference, interpretability, bio interventions,
                         bridge coupling, self-modification, dataset analysis,
                         checkpoints, and experiment recording
  - /ws               -> Real-time multiplexed WebSocket telemetry & control
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import secrets
import socket
import urllib.error
import urllib.request
import math
import mimetypes
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure browser-required MIME types override broken OS registries (e.g. Windows
# sometimes maps .js to text/plain, which blocks <script type="module">).
for _ext, _mime in (
    (".js", "text/javascript"),
    (".mjs", "text/javascript"),
    (".css", "text/css"),
    (".svg", "image/svg+xml"),
    (".wasm", "application/wasm"),
    (".glb", "model/gltf-binary"),
    (".gltf", "model/gltf+json"),
    (".ktx2", "image/ktx2"),
    (".hdr", "application/octet-stream"),
    (".bin", "application/octet-stream"),
):
    mimetypes.add_type(_mime, _ext, strict=True)

IS_FROZEN = bool(getattr(sys, "frozen", False))
ROOT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)).resolve()
EXE_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else ROOT_DIR
STATIC_DIR = ROOT_DIR / "static"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bio_model import IzhikevichNetwork
from corpora import CORPORA, SAMPLE_DATASETS, list_corpora, list_sample_datasets
from dataset_analyzer import DatasetAnalyzer
from galaxy_local import (
    LOOPBACK_HOSTS,
    GalaxyScanRequest,
    can_pick_folder_native,
    extract_host_only,
    is_local_scan_enabled,
    is_loopback_request,
    list_quick_paths,
    open_native_folder_dialog,
    register_scanned_root,
    resolve_local_file,
    scan_dir_worker,
)
from metrics import MetricComputer, bio_to_dict, sanitize_json
from micro_transformer import NumpyTrainer
from neuro_bridge import NeuroBridge
from persistence import (
    MAX_CHECKPOINT_B64_BYTES,
    MAX_EXPERIMENTS,
    MAX_EXPERIMENTS_BYTES,
    get_saved_checkpoint_info,
    load_experiments,
    load_last_checkpoint,
    resolve_data_dir,
    save_experiments,
    save_last_checkpoint,
)
from sage_browser import SageBrowserManager, create_browser_router
from self_modify import SelfModificationEngine
from diagnostics import configure_diagnostics, diagnostics_path, log_event, log_exception, read_diagnostics_tail, record_client_error


# ---------------------------------------------------------------------------
# Runtime globals (may be injected by launch.py or initialized in lifespan)
# ---------------------------------------------------------------------------

_trainer: Any = None
_bio_model: Optional[IzhikevichNetwork] = None
_self_modify: Optional[SelfModificationEngine] = None
_metric_computer: Optional[MetricComputer] = None
_bridge: Optional[NeuroBridge] = None
_config: dict = {}
_initialized: bool = False

_ws_clients: List[WebSocket] = []
_last_ai_metrics: dict = {}
_last_bio_metrics: dict = {}
_last_bridge_state: dict = {}
_active_train_text: str = ""
_active_train_task: Optional[asyncio.Task] = None
_ambient_task: Optional[asyncio.Task] = None
_bio_lock = asyncio.Lock()
_experiments: List[dict] = []
_audio_drive: Optional[Dict[str, float]] = None
_AUDIO_DRIVE_TTL = 1.5
_bind_host: str = os.environ.get("HOST", "127.0.0.1")
_runtime_gpu_label: str = "None (CPU)"
_instance_id: str = uuid.uuid4().hex[:16]
_data_dir: Optional[Path] = None
_data_dir_lock = threading.Lock()
_extra_cors_origins: List[str] = []
_shutdown_callback: Optional[Callable[[], None]] = None
_ollama_start_proc: Optional[subprocess.Popen] = None
_ollama_start_lock = threading.Lock()
_ollama_wsl_ip_cache: tuple[float, list[str]] = (0.0, [])
_ollama_discovery_lock = threading.Lock()
_tts_worker_proc: Optional[subprocess.Popen] = None
_tts_worker_port: Optional[int] = None
_tts_worker_token: Optional[str] = None
_tts_worker_lock = threading.Lock()


def get_instance_id() -> str:
    return _instance_id


def set_shutdown_callback(fn: Optional[Callable[[], None]]) -> None:
    global _shutdown_callback
    _shutdown_callback = fn


def set_cors_origins(origins: List[str]) -> None:
    global _extra_cors_origins
    cleaned: List[str] = []
    for o in origins or []:
        s = str(o or "").strip().rstrip("/").lower()
        if s.startswith(("http://", "https://")) and s not in cleaned:
            cleaned.append(s)
    _extra_cors_origins = cleaned


def set_runtime_host(host: str, gpu_label: Optional[str] = None, cors_origins: Optional[List[str]] = None) -> None:
    """Record the bound listen host, optional GPU label, and explicit CORS allowlist."""
    global _bind_host, _runtime_gpu_label
    _bind_host = str(host or "127.0.0.1").strip()
    if gpu_label is not None:
        _runtime_gpu_label = str(gpu_label)
    if cors_origins is not None:
        set_cors_origins(cors_origins)


def get_data_dir(force_refresh: bool = False) -> Path:
    global _data_dir
    cfg_dir = str((_config.get("server") or {}).get("data_dir", "") or "")
    env_dir = (os.environ.get("NEURAL_SIM_DATA_DIR") or "").strip()
    with _data_dir_lock:
        if force_refresh or _data_dir is None or (env_dir and _data_dir != Path(env_dir).expanduser().resolve()):
            _data_dir = resolve_data_dir(config_data_dir=cfg_dir, exe_dir=EXE_DIR, is_frozen=IS_FROZEN)
        return _data_dir


def reload_persistence() -> Path:
    """Reload persisted experiments from the resolved local data directory."""
    global _experiments
    dd = get_data_dir(force_refresh=True)
    _experiments = load_experiments(dd)
    return dd


def _auto_save_enabled() -> bool:
    return bool((_config.get("server") or {}).get("auto_save_checkpoint", True))


def _save_current_checkpoint_to_disk() -> Optional[dict]:
    if not isinstance(_trainer, NumpyTrainer) or _trainer.state.step <= 0:
        return None
    try:
        payload = _trainer.model.export_checkpoint_b64()
        payload["step"] = _trainer.state.step
        payload["loss"] = _trainer.state.total_loss
        return save_last_checkpoint(get_data_dir(), payload)
    except Exception:
        return None


def _allowed_cors_origins() -> set[str]:
    out = set(_extra_cors_origins)
    for item in (_config.get("server") or {}).get("cors_origins") or []:
        s = str(item or "").strip().rstrip("/").lower()
        if s.startswith(("http://", "https://")):
            out.add(s)
    env_raw = os.environ.get("NEURAL_SIM_CORS_ORIGINS", "")
    for item in env_raw.split(","):
        s = item.strip().rstrip("/").lower()
        if s.startswith(("http://", "https://")):
            out.add(s)
    return out


def _is_origin_allowed(origin: str, host_header: str) -> bool:
    """Allow same-origin, loopback-to-loopback, or explicitly allowlisted origins only."""
    raw = (origin or "").strip()
    if not raw:
        return True  # Non-browser HTTP client (curl, TestClient, etc.)
    norm = raw.rstrip("/").lower()
    if norm in _allowed_cors_origins():
        return True
    try:
        parsed = urlparse(norm)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    o_host = parsed.hostname.lower()
    o_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    h_raw = (host_header or "").strip().lower()
    h_host = extract_host_only(h_raw)
    h_port: Optional[int] = None
    if h_raw.startswith("[") and "]:" in h_raw:
        try:
            h_port = int(h_raw.rsplit("]:", 1)[1])
        except ValueError:
            h_port = None
    elif not h_raw.startswith("[") and ":" in h_raw:
        try:
            h_port = int(h_raw.rsplit(":", 1)[1])
        except ValueError:
            h_port = None

    # Same-origin (covers reverse-proxied preview hosts like https://7860-xxx.e2b.app)
    if h_host and o_host == h_host and (h_port is None or h_port == o_port):
        return True
    # Loopback-to-loopback (e.g. localhost:7860 <-> 127.0.0.1:7860 or another local app port)
    local_names = ("127.0.0.1", "::1", "localhost")
    if o_host in local_names and (not h_host or h_host in local_names or h_host in ("testclient", "testserver")):
        return True
    return False


def _clamp01(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return max(0.0, min(1.0, f))


def _current_audio_drive():
    """Return optional transient (mod_delta, lobe_drive) from recent client scalar features."""
    global _audio_drive
    d = _audio_drive
    if not d:
        return None
    if time.monotonic() - d["ts"] > _AUDIO_DRIVE_TTL:
        _audio_drive = None
        return None
    e = d["energy"]
    lo = d["low"]
    mid = d["mid"]
    hi = d["high"]
    flux = d["flux"]
    act = d["activation"]
    lobe_drive = {
        "temporal": 0.45 * lo + 0.35 * mid + 0.25 * act,
        "thalamus": 0.45 * e + 0.20 * flux,
        "limbic": 0.55 * act + 0.15 * lo,
        "frontal": 0.35 * flux + 0.25 * hi,
        "parietal": 0.30 * mid + 0.15 * e,
        "occipital": 0.28 * hi + 0.15 * flux,
        "cerebellum": 0.38 * lo + 0.15 * act,
    }
    mod_delta = {
        "dopamine": 0.14 * act,
        "acetylcholine": 0.16 * flux + 0.08 * mid,
        "norepinephrine": 0.16 * e + 0.10 * flux,
        "serotonin": 0.08 * (1.0 - flux) * e,
    }
    return mod_delta, lobe_drive


def _load_default_config(path: Optional[Path] = None) -> dict:
    candidates = [path] if path else [EXE_DIR / "config.yaml", ROOT_DIR / "config.yaml"]
    for cfg_path in candidates:
        if cfg_path and cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    return {}


def set_components(
    trainer,
    bio_model,
    self_modify_engine,
    metric_computer,
    config: dict,
    bridge: Optional[NeuroBridge] = None,
) -> None:
    global _trainer, _bio_model, _self_modify, _metric_computer, _config, _bridge, _last_bio_metrics, _last_bridge_state, _initialized
    _initialized = True
    _trainer = trainer
    _bio_model = bio_model
    _self_modify = self_modify_engine
    _metric_computer = metric_computer or MetricComputer(None, config)
    _config = config or {}
    _bridge = bridge or NeuroBridge(_config)
    if _trainer is not None and hasattr(_trainer, "bio_gains_provider"):
        _trainer.bio_gains_provider = lambda: (
            _bridge.compute_bio_to_ai(_last_bio_metrics)
            if _bridge is not None else {"lr_mult": 1.0, "noise_mult": 1.0, "sam_mult": 1.0, "ewc_mult": 1.0}
        )
    if _bio_model is not None and not _last_bio_metrics:
        m = _bio_model.simulate_step(compute_full_metrics=True)
        if m is not None:
            _last_bio_metrics = bio_to_dict(m)
    if _bridge is not None:
        _last_bridge_state = dict(_bridge.last_state)


def ensure_default_components() -> None:
    """Initialize the pure-NumPy Transformer + Bio Cortex stack if not already configured."""
    if _initialized:
        return
    cfg = _config or _load_default_config()
    preset = cfg.get("runtime", {}).get("default_preset", "micro")
    trainer = NumpyTrainer(cfg, preset=preset)
    bio = IzhikevichNetwork(cfg)
    bio.warmup(200)
    bridge = NeuroBridge(cfg)
    sm = SelfModificationEngine(trainer.model, trainer.tokenizer, trainer, cfg)
    mc = MetricComputer(None, cfg)
    set_components(trainer, bio, sm, mc, cfg, bridge=bridge)


# ---------------------------------------------------------------------------
# Strict JSON helpers
# ---------------------------------------------------------------------------

def _safe_json_response(payload: Any, status_code: int = 200) -> Response:
    body = json.dumps(sanitize_json(payload), allow_nan=False)
    return Response(content=body, media_type="application/json", status_code=status_code)


async def _broadcast(message: dict) -> None:
    if not _ws_clients:
        return
    text = json.dumps(sanitize_json(message), allow_nan=False)
    dead: List[WebSocket] = []
    for ws in list(_ws_clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in _ws_clients:
            _ws_clients.remove(ws)


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class TrainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=250_000)
    num_steps: Optional[int] = Field(default=None, ge=1, le=5000)


class QuickDemoRequest(BaseModel):
    corpus_id: str = "neuro_ai"
    num_steps: int = Field(default=180, ge=10, le=2000)


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_tokens: int = Field(default=100, ge=1, le=240)
    temperature: Optional[float] = Field(default=None, ge=0.01, le=2.5)
    top_k: int = Field(default=24, ge=1, le=256)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)


class InspectRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=512)
    max_tokens: int = Field(default=36, ge=2, le=96)


class AblateRequest(BaseModel):
    layer: int = Field(..., ge=0)
    head: int = Field(..., ge=0)
    ablated: bool


class LandscapeRequest(BaseModel):
    text: Optional[str] = None
    grid_size: int = Field(default=11, ge=5, le=17)
    radius: float = Field(default=0.28, ge=0.02, le=2.0)


class ParamUpdate(BaseModel):
    name: str
    value: float


class BatchParamUpdate(BaseModel):
    params: Dict[str, float]


class PresetRequest(BaseModel):
    preset: str


class LoraModeRequest(BaseModel):
    lora_only: bool


class PruneRequest(BaseModel):
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class EwcSnapshotRequest(BaseModel):
    text: Optional[str] = None
    n_samples: int = Field(default=4, ge=1, le=16)


class SleepConsolidateRequest(BaseModel):
    ai_steps: int = Field(default=8, ge=0, le=40)
    bio_steps: int = Field(default=80, ge=10, le=500)


class StimulateRequest(BaseModel):
    target: str = "frontal"
    amplitude: float = Field(default=22.0, ge=-40.0, le=60.0)
    duration_steps: int = Field(default=25, ge=1, le=500)
    frequency_hz: float = Field(default=0.0, ge=0.0, le=120.0)
    layer: str = "all"


class LesionRequest(BaseModel):
    lobe: str
    lesioned: bool


class PharmacologyRequest(BaseModel):
    modulator: str
    value: Optional[float] = None
    locked: bool = True


class ReceptorsRequest(BaseModel):
    ampa: Optional[float] = None
    nmda: Optional[float] = None
    gaba: Optional[float] = None


class BridgeRequest(BaseModel):
    mode: Optional[str] = None
    strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SelfModifyConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    eval_every: Optional[int] = Field(default=None, ge=5, le=1000)
    strategy: Optional[str] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=0.95)
    rollback_threshold: Optional[float] = Field(default=None, ge=1.02, le=3.0)


class ApplyParamsRequest(BaseModel):
    params: Dict[str, float]
    reason: str = "Applied configuration"


class ExperimentSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    notes: str = Field(default="", max_length=1000)
    series: Dict[str, List[float]] = Field(default_factory=dict)
    meta: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Ambient idle bio ticker (polite: only runs while >= 1 WS client connected)
# ---------------------------------------------------------------------------

def _step_bio_sync(ext_current: Optional[np.ndarray] = None, subticks: int = 4) -> dict:
    assert _bio_model is not None
    for _ in range(max(1, subticks - 1)):
        _bio_model.simulate_step(ext_current, compute_full_metrics=False)
    m = _bio_model.simulate_step(ext_current, compute_full_metrics=True)
    return bio_to_dict(m) if m is not None else {}


async def _ambient_bio_loop() -> None:
    hz = float(_config.get("server", {}).get("ambient_bio_hz", 8.0))
    interval = 1.0 / max(1.0, min(20.0, hz))
    loop = asyncio.get_running_loop()
    global _last_bio_metrics, _last_bridge_state
    while True:
        try:
            await asyncio.sleep(interval)
            if not _ws_clients or _bio_model is None:
                continue
            if _trainer is not None and _trainer.state.running and not _trainer.state.paused:
                continue
            audio = _current_audio_drive()
            if audio is not None:
                a_mod, a_lobes = audio
                a_curr = _bio_model.encode_lobe_drive(a_lobes) * 0.85
                async with _bio_lock:
                    _bio_model.set_external_modulation(**a_mod)
                    bio_dict = await loop.run_in_executor(None, _step_bio_sync, a_curr, 4)
            else:
                async with _bio_lock:
                    _bio_model.set_external_modulation(0.0, 0.0, 0.0, 0.0)
                    bio_dict = await loop.run_in_executor(None, _step_bio_sync, None, 4)
            _last_bio_metrics = bio_dict
            if _bridge is not None:
                gains = _bridge.compute_bio_to_ai(bio_dict)
                zero_mod = {"dopamine": 0.0, "acetylcholine": 0.0, "norepinephrine": 0.0, "serotonin": 0.0}
                _last_bridge_state = _bridge.update_telemetry(_last_ai_metrics or {}, bio_dict, zero_mod, {}, gains)
            await _broadcast({
                "type": "metrics",
                "ai": _last_ai_metrics,
                "bio": bio_dict,
                "bridge": _last_bridge_state,
                "step": int(_trainer.state.step) if _trainer else 0,
                "ambient": True,
                "timestamp": time.time(),
            })
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(0.5)


# ---------------------------------------------------------------------------
# FastAPI lifespan & app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ambient_task
    ensure_default_components()
    reload_persistence()
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        configure_diagnostics(get_data_dir() / "artemis-diagnostics.log")
    _ambient_task = asyncio.create_task(_ambient_bio_loop())
    log_event("INFO", "startup", "ARTEMIS Command Center ready", details={"version": "3.0.0", "log_file": diagnostics_path()})
    print("[server] Neural-Sim v2 Observatory ready")
    try:
        yield
    finally:
        print("[server] Shutting down...")
        if _ambient_task is not None:
            _ambient_task.cancel()
        if _trainer is not None:
            _trainer.stop()
        if _sage_browser is not None:
            await _sage_browser.stop()
        await asyncio.to_thread(_stop_tts_worker)
        if _auto_save_enabled():
            _save_current_checkpoint_to_disk()


app = FastAPI(title="ARTEMIS Command Center · Neural-Sim Observatory", version="3.0.0", lifespan=lifespan)

_sage_browser = SageBrowserManager(
    data_dir_provider=get_data_dir,
    mode="embedded",
)


@app.middleware("http")
async def _origin_and_cors_middleware(request: Request, call_next):
    origin = (request.headers.get("origin") or "").strip()
    host_header = request.headers.get("host", "")
    allowed = _is_origin_allowed(origin, host_header)

    if request.method == "OPTIONS" and origin:
        if not allowed:
            log_event("WARNING", "http", "Cross-origin preflight rejected", details={"method": request.method, "path": request.url.path})
            return JSONResponse({"detail": "Cross-origin preflight blocked."}, status_code=403)
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, PATCH, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
                "Vary": "Origin",
            },
        )

    if origin and not allowed and request.method in ("POST", "PUT", "DELETE", "PATCH"):
        log_event("WARNING", "http", "Cross-origin request rejected", details={"method": request.method, "path": request.url.path})
        return JSONResponse(
            {
                "detail": (
                    "Cross-origin request blocked. Pass --cors-origin <url> or set "
                    "NEURAL_SIM_CORS_ORIGINS to allow an external frontend."
                )
            },
            status_code=403,
        )

    try:
        response = await call_next(request)
    except Exception as exc:
        log_exception("http", "Unhandled request exception", exc, details={"method": request.method, "path": request.url.path})
        raise
    if response.status_code >= 400 and not request.url.path.startswith("/static/"):
        log_event(
            "WARNING" if response.status_code < 500 else "ERROR",
            "http",
            "Request returned an error status",
            details={"method": request.method, "path": request.url.path, "status": response.status_code},
        )
    if origin and allowed:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    path = request.url.path
    if path.startswith(("/static/js/", "/static/css/")) and "cache-control" not in response.headers:
        # Still allows ETag/304 reuse while avoiding stale heuristic caching after edits.
        response.headers["Cache-Control"] = "no-cache"
    elif path in ("/", "/3d", "/dashboard_3d.html", "/observatory", "/observatory.html"):
        response.headers.setdefault("Cache-Control", "no-cache")
        response.headers.setdefault("Permissions-Policy", "gamepad=*")
    return response

@app.get("/api/diagnostics")
async def diagnostics_info(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Diagnostic logs are restricted to local loopback sessions.")
    path = diagnostics_path() or (get_data_dir() / "artemis-diagnostics.log")
    return _safe_json_response({"path": str(path), "download_url": "/api/diagnostics/download"})


@app.get("/api/diagnostics/recent")
async def diagnostics_recent(request: Request, lines: int = Query(default=100, ge=1, le=200)):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Diagnostic logs are restricted to local loopback sessions.")
    return _safe_json_response({"lines": read_diagnostics_tail(max_lines=lines), "log_file": "artemis-diagnostics.log"})


@app.get("/api/diagnostics/download")
async def diagnostics_download(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Diagnostic logs are restricted to local loopback sessions.")
    path = diagnostics_path() or (get_data_dir() / "artemis-diagnostics.log")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Diagnostic log is not available yet.")
    return FileResponse(str(path), media_type="text/plain; charset=utf-8", filename="artemis-diagnostics.log", headers={"Cache-Control": "no-store"})


@app.post("/api/diagnostics/event")
async def diagnostics_event(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Diagnostic reporting is restricted to local loopback sessions.")
    try:
        if int(request.headers.get("content-length", "0") or "0") > 16_384:
            raise HTTPException(status_code=413, detail="Diagnostic event is too large.")
        payload = await request.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Expected a JSON diagnostic event.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Expected a JSON object diagnostic event.")
    record_client_error(payload)
    return _safe_json_response({"ok": True})


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    p = ROOT_DIR / "dashboard_3d.html"
    if p.exists():
        return FileResponse(str(p))
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"error": "Dashboard not found"}, status_code=404)


@app.get("/observatory")
@app.get("/observatory.html")
async def observatory():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    raise HTTPException(404, "Observatory not found")


@app.get("/3d")
@app.get("/dashboard_3d.html")
async def dashboard_3d():
    p = ROOT_DIR / "dashboard_3d.html"
    if p.exists():
        return FileResponse(str(p))
    raise HTTPException(404, "dashboard_3d.html not found")


@app.get("/audio-dream-lab")
@app.get("/audio_dream_lab.html")
async def audio_dream_lab():
    p = ROOT_DIR / "audio_dream_lab.html"
    if p.exists():
        return FileResponse(str(p))
    raise HTTPException(404, "audio_dream_lab.html not found")


@app.get("/session_validation.js")
async def session_validation_js():
    p = ROOT_DIR / "session_validation.js"
    if p.exists():
        return FileResponse(str(p), media_type="application/javascript")
    raise HTTPException(404, "session_validation.js not found")


@app.get("/assets/{asset_name:path}")
async def optional_asset(asset_name: str):
    """Serve optional user-supplied assets placed in an adjacent assets/ folder."""
    for base in (Path.cwd() / "assets", EXE_DIR / "assets", ROOT_DIR / "assets"):
        if not base.is_dir():
            continue
        try:
            root_res = base.resolve()
            target = (root_res / asset_name).resolve()
        except OSError:
            continue
        if target.is_relative_to(root_res) and target.is_file():
            return FileResponse(str(target))
    raise HTTPException(404, "Asset not found")


_OLLAMA_DISTRO = "Ubuntu-24.04"


def _wsl_ollama_ips() -> list[str]:
    """Cache WSL's private address briefly so model-list polling stays lightweight."""
    global _ollama_wsl_ip_cache
    with _ollama_discovery_lock:
        cached_at, cached_ips = _ollama_wsl_ip_cache
        cache_age = time.monotonic() - cached_at
        if cached_ips and cache_age < 20:
            return list(cached_ips)
        if not cached_ips and cache_age < 2:
            return []
        ips: list[str] = []
        if sys.platform == "win32":
            try:
                result = subprocess.run(
                    ["wsl.exe", "--distribution", _OLLAMA_DISTRO, "--exec", "hostname", "-I"],
                    capture_output=True, text=True, timeout=2.5, check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                for address in result.stdout.split():
                    try:
                        ip = ipaddress.ip_address(address)
                    except ValueError:
                        continue
                    if ip.version == 4 and (ip.is_private or ip.is_link_local):
                        ips.append(str(ip))
            except (OSError, subprocess.SubprocessError):
                pass
        _ollama_wsl_ip_cache = (time.monotonic(), ips)
        return list(ips)


def _local_ollama_urls() -> list[str]:
    """Return local Ollama API candidates; never accepts a URL from the browser."""
    candidates: list[str] = []
    configured = os.environ.get("OLLAMA_HOST", "").strip()
    if configured:
        raw = configured if "://" in configured else f"http://{configured}"
        parsed = urlparse(raw)
        host = (parsed.hostname or "").strip("[]").lower()
        try:
            ip = ipaddress.ip_address(host)
            local = ip.is_private or ip.is_loopback or ip.is_link_local
        except ValueError:
            local = host == "localhost"
        try:
            port = parsed.port or 11434
        except ValueError:
            port = 0
        if parsed.scheme == "http" and not parsed.username and not parsed.password and local and 1 <= port <= 65535:
            connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "::1") else host
            formatted_host = f"[{connect_host}]" if ":" in connect_host else connect_host
            candidates.append(f"http://{formatted_host}:{port}")
    candidates.extend(("http://127.0.0.1:11434", "http://localhost:11434"))
    candidates.extend(f"http://{ip}:11434" for ip in _wsl_ollama_ips())
    return list(dict.fromkeys(candidates))


def _ollama_chat_timeout_seconds() -> float:
    """Allow enough time for Ollama's first request to load a large model."""
    try:
        seconds = int(os.environ.get("ARTEMIS_OLLAMA_CHAT_TIMEOUT", "300"))
    except (TypeError, ValueError):
        seconds = 300
    return float(max(30, min(seconds, 1800)))


def _ollama_request_json(url: str, payload: Optional[dict] = None, *, timeout: float = 8.0) -> dict:
    import urllib.request

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {}, method="POST" if data else "GET")
    # Ollama candidates are deliberately restricted to loopback/private hosts;
    # bypass configured corporate proxies so local WSL requests stay local.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        parsed = json.loads(response.read(4_000_000).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Ollama returned an unexpected response")
    return parsed


def _find_ollama() -> tuple[Optional[str], list[str], Optional[str]]:
    last_error = "Ollama is not reachable. Start the Ollama WSL service and try again."
    for base in _local_ollama_urls():
        try:
            data = _ollama_request_json(f"{base}/api/tags", timeout=2.5)
            records = data.get("models", [])
            if not isinstance(records, list):
                continue
            names = sorted({
                name for item in records if isinstance(item, dict)
                if (name := str(item.get("name", "")).strip()) and len(name) <= 200
            })[:100]
            return base, names, None
        except Exception as exc:
            last_error = f"Ollama at {base} did not answer: {type(exc).__name__}"
    return None, [], last_error


def _tts_voice_dir() -> Path:
    configured = (os.environ.get("ARTEMIS_TTS_VOICE") or os.environ.get("FORGE_VOICE")
                  or os.environ.get("MYVOICE"))
    return Path(os.path.expandvars(os.path.expanduser(configured))).resolve() if configured else (Path.home() / "forge" / "voices" / "my-voice").resolve()


def _tts_python_executable(voice_dir: Path) -> Path:
    configured = os.environ.get("ARTEMIS_TTS_PYTHON") or os.environ.get("FORGE_PY")
    candidates = [Path(os.path.expandvars(os.path.expanduser(configured.strip().strip('"'))))] if configured else []
    forge_roots = [Path.home() / "Desktop" / "forge", voice_dir.parent.parent, Path.home() / "forge"]
    # The model may be exported under ~/forge while FORGE itself (and its
    # virtualenv) lives under ~/Desktop/forge; the supplied say.bat checks the
    # latter via its sibling ..\\.venv path.
    forge_roots = list(dict.fromkeys(forge_roots))
    for forge_root in forge_roots:
        if sys.platform == "win32":
            candidates.append(forge_root / ".venv" / "Scripts" / "python.exe")
        else:
            candidates.append(forge_root / ".venv" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find FORGE's TTS Python environment. Set ARTEMIS_TTS_PYTHON "
        "to the Python executable that has torch and coqui-TTS installed. "
        f"Checked: {searched}."
    )


def _tts_worker_script() -> Path:
    for candidate in (ROOT_DIR / "scripts" / "local_tts_worker.py", EXE_DIR / "scripts" / "local_tts_worker.py"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("The bundled local XTTS worker was not found.")


def _tts_speak_script() -> Path:
    configured = os.environ.get("ARTEMIS_TTS_SCRIPT")
    candidates = [Path(os.path.expandvars(os.path.expanduser(configured.strip().strip('"'))))] if configured else []
    candidates.extend((
        Path.home() / "Desktop" / "forge" / "use-my-voice" / "speak.py",
        Path.home() / "forge" / "use-my-voice" / "speak.py",
        ROOT_DIR / "scripts" / "artemis_speak.py",
        EXE_DIR / "scripts" / "artemis_speak.py",
    ))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("Could not find the user's speak.py helper or Artemis's bundled XTTS helper.")


def _tts_worker_request(method: str, path: str, payload: Optional[dict] = None, *, timeout: float = 8.0) -> bytes:
    if _tts_worker_port is None or _tts_worker_token is None:
        raise RuntimeError("The local XTTS worker is not running.")
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{_tts_worker_port}{path}", data=body,
        headers={"Host": f"127.0.0.1:{_tts_worker_port}", "X-Voice-Token": _tts_worker_token,
                 **({"Content-Type": "application/json"} if body is not None else {})}, method=method,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return response.read(32_000_000)


def _start_tts_worker() -> None:
    global _tts_worker_proc, _tts_worker_port, _tts_worker_token
    with _tts_worker_lock:
        if _tts_worker_proc is not None and _tts_worker_proc.poll() is None:
            return
        _tts_worker_proc = None
        _tts_worker_port = None
        _tts_worker_token = None
        voice_dir = _tts_voice_dir()
        if not voice_dir.is_dir():
            raise FileNotFoundError(
                f"Your XTTS voice folder was not found: {voice_dir}. Set ARTEMIS_TTS_VOICE to its folder."
            )
        python = _tts_python_executable(voice_dir)
        script = _tts_worker_script()
        speak_script = _tts_speak_script()
        token = secrets.token_urlsafe(32)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        env["ARTEMIS_TTS_WORKER_TOKEN"] = token
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            [str(python), "-u", str(script), "--port", str(port), "--voice-dir", str(voice_dir), "--speak-script", str(speak_script)],
            cwd=str(script.parent), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=creationflags, close_fds=True,
        )
        _tts_worker_proc, _tts_worker_port, _tts_worker_token = proc, port, token
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                _stop_tts_worker()
                raise RuntimeError("The local XTTS worker exited before it was ready. Check the Forge Python environment.")
            try:
                _tts_worker_request("GET", "/health", timeout=0.5)
                return
            except Exception:
                time.sleep(0.1)
        _stop_tts_worker()
        raise RuntimeError("The local XTTS worker did not start in time.")


def _stop_tts_worker() -> None:
    global _tts_worker_proc, _tts_worker_port, _tts_worker_token
    proc = _tts_worker_proc
    _tts_worker_proc = None
    _tts_worker_port = None
    _tts_worker_token = None
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def _tts_synthesize(text: str) -> bytes:
    if not isinstance(text, str) or not text.strip() or len(text) > 24_000:
        raise ValueError("TTS requires a non-empty reply under 24,000 characters.")
    if _tts_worker_proc is None or _tts_worker_proc.poll() is not None:
        _start_tts_worker()
    try:
        return _tts_worker_request("POST", "/api/tts", {"text": text}, timeout=240.0)
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read(4_000_000).decode("utf-8")).get("error", "Local XTTS synthesis failed.")
        except Exception:
            detail = "Local XTTS synthesis failed."
        raise RuntimeError(str(detail)[:1000]) from exc


def _ollama_script_path() -> Path:
    filename = "LINUXcmdGUIshutdown.bat"
    for candidate in (ROOT_DIR / filename, ROOT_DIR / "scripts" / filename, EXE_DIR / filename):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Bundled {filename} was not found")


def _launch_ollama_script(mode: str) -> int:
    global _ollama_start_proc
    if sys.platform != "win32":
        raise RuntimeError("The Ollama WSL launcher is available in the Windows Artemis build only.")
    script = _ollama_script_path()
    if mode == "start":
        with _ollama_start_lock:
            if _ollama_start_proc is not None and _ollama_start_proc.poll() is None:
                return int(_ollama_start_proc.pid)
            _ollama_start_proc = subprocess.Popen(
                ["cmd.exe", "/d", "/c", "call", str(script), "--start"],
                cwd=str(script.parent),
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                close_fds=True,
            )
            return int(_ollama_start_proc.pid)
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "call", str(script), "--exit"],
        cwd=str(script.parent), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=30, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True,
    )
    if result.returncode:
        raise OSError(f"WSL shutdown script returned exit code {result.returncode}")
    return 0


@app.post("/api/ollama/start")
async def ollama_start(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Ollama process control is restricted to local loopback sessions.")
    try:
        pid = await asyncio.to_thread(_launch_ollama_script, "start")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except OSError as exc:
        log_exception("ollama", "Could not launch WSL Ollama script", exc)
        raise HTTPException(status_code=500, detail="Could not start the Ollama WSL launcher.") from exc
    log_event("INFO", "ollama", "WSL Ollama launcher requested", details={"pid": pid})
    return _safe_json_response({"status": "starting", "pid": pid})


@app.post("/api/ollama/exit")
async def ollama_exit(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Ollama process control is restricted to local loopback sessions.")
    try:
        await asyncio.to_thread(_launch_ollama_script, "exit")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="The WSL shutdown command did not finish within 30 seconds.") from exc
    except OSError as exc:
        log_exception("ollama", "Could not request WSL shutdown", exc)
        raise HTTPException(status_code=500, detail="Could not run the WSL shutdown sequence.") from exc
    log_event("INFO", "ollama", "WSL shutdown requested from Ollama menu")
    return _safe_json_response({"status": "shutdown-requested"})


@app.get("/api/ollama/models")
async def ollama_models(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Ollama discovery is restricted to local loopback sessions.")
    base, names, error = await asyncio.to_thread(_find_ollama)
    if error:
        return _safe_json_response({"models": [], "error": error, "available": False})
    return _safe_json_response({"models": names, "available": True})


@app.post("/api/ollama/chat")
async def ollama_chat(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Ollama chat is restricted to local loopback sessions.")
    try:
        if int(request.headers.get("content-length", "0") or "0") > 96_000:
            raise HTTPException(status_code=413, detail="Ollama chat request is too large.")
        raw_body = await request.body()
        if len(raw_body) > 96_000:
            raise HTTPException(status_code=413, detail="Ollama chat request is too large.")
        payload = json.loads(raw_body.decode("utf-8"))
        model = str(payload.get("model", "")).strip()
        messages = payload.get("messages")
        if not model or len(model) > 200 or not isinstance(messages, list) or not 1 <= len(messages) <= 41:
            raise HTTPException(status_code=400, detail="A model and 1–41 chat messages are required.")
        clean_messages = []
        total_chars = 0
        for item in messages:
            if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
                raise HTTPException(status_code=400, detail="Invalid Ollama chat message.")
            content = item.get("content")
            if not isinstance(content, str) or len(content) > 12_000:
                raise HTTPException(status_code=400, detail="Ollama chat messages must be text under 12,000 characters.")
            total_chars += len(content)
            clean_messages.append({"role": item["role"], "content": content})
        if total_chars > 80_000:
            raise HTTPException(status_code=413, detail="Ollama conversation is too large.")
    except HTTPException:
        raise
    except (ValueError, AttributeError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid Ollama chat request.") from exc
    base, names, error = await asyncio.to_thread(_find_ollama)
    if not base:
        raise HTTPException(status_code=503, detail=error or "Ollama is unavailable.")
    if model not in names:
        raise HTTPException(status_code=400, detail="The selected Ollama model is not available.")
    try:
        result = await asyncio.to_thread(
            _ollama_request_json, f"{base}/api/chat",
            {"model": model, "messages": clean_messages, "stream": False},
            timeout=_ollama_chat_timeout_seconds(),
        )
        message = result.get("message")
        content = message.get("content", "") if isinstance(message, dict) else ""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty response")
        if len(content) > 24_000:
            content = content[:24_000] + "\n[Reply truncated to keep the voice session responsive.]"
        return _safe_json_response({"response": content})
    except Exception as exc:
        log_exception("ollama", "Local chat request failed", exc, details={"model": model})
        raise HTTPException(status_code=502, detail="The selected Ollama model did not complete the chat request.") from exc


@app.post("/api/ollama/tts")
async def ollama_tts(request: Request):
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Local XTTS synthesis is restricted to loopback sessions.")
    try:
        if int(request.headers.get("content-length", "0") or "0") > 96_000:
            raise HTTPException(status_code=413, detail="TTS request is too large.")
        raw_body = await request.body()
        if len(raw_body) > 96_000:
            raise HTTPException(status_code=413, detail="TTS request is too large.")
        payload = json.loads(raw_body.decode("utf-8"))
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip() or len(text) > 24_000:
            raise HTTPException(status_code=400, detail="TTS requires a non-empty reply under 24,000 characters.")
        audio = await asyncio.to_thread(_tts_synthesize, text)
        return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
    except HTTPException:
        raise
    except Exception as exc:
        log_exception("ollama", "Local XTTS synthesis failed", exc)
        raise HTTPException(status_code=502, detail=str(exc)[:1000] or "The local XTTS voice could not synthesize this reply.") from exc


_WORLD_CELL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
_WORLD_BUILTIN_CELLS = (
    "central-atrium",
    "neural-observatory",
    "common-ground",
    "makers-garage",
    "acoustic-sanctuary",
    "ops-vault",
    "observatory-deck",
)
_WORLD_ALLOWED_EXTS = frozenset({
    ".glb", ".gltf", ".bin", ".ktx2", ".hdr", ".json",
    ".png", ".jpg", ".jpeg", ".webp", ".mp3", ".ogg", ".wav",
})
_WORLD_BINARY_EXTS = frozenset({".glb", ".bin", ".ktx2", ".hdr"})


def _world_search_roots() -> list[Path]:
    seen: set[Path] = set()
    roots: list[Path] = []
    env_dir = (os.environ.get("ARTEMIS_WORLDS_DIR") or "").strip()
    candidates = ([Path(env_dir)] if env_dir else []) + [
        Path.cwd() / "worlds",
        EXE_DIR / "worlds",
        ROOT_DIR / "worlds",
    ]
    for base in candidates:
        try:
            res = base.resolve()
        except OSError:
            continue
        if res not in seen and res.is_dir():
            seen.add(res)
            roots.append(res)
    return roots


@app.get("/api/worlds")
async def list_worlds():
    """List installed drop-in 3D WorldCell packs (privacy-safe: no host paths)."""
    cells: dict[str, dict] = {
        cid: {
            "id": cid,
            "builtin": True,
            "has_model": False,
            "model_url": None,
            "model_bytes": 0,
            "has_manifest": False,
            "manifest_url": None,
            "keep_procedural_fallback": False,
            "has_env": False,
            "env_url": None,
            "has_preview": False,
            "preview_url": None,
        }
        for cid in _WORLD_BUILTIN_CELLS
    }
    # A cell pack is resolved from the first root that contains it. Do not mix a
    # user's scene.glb with a later root's cell.json; that can silently apply a
    # bundled demo manifest to (and unexpectedly overlay) the user's replacement.
    resolved_cells: set[str] = set()
    for root_res in _world_search_roots():
        try:
            entries = sorted(root_res.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            cid = entry.name
            if cid in resolved_cells or not entry.is_dir() or not _WORLD_CELL_ID_RE.match(cid):
                continue
            try:
                entry_res = entry.resolve()
                if not entry_res.is_relative_to(root_res):
                    continue
            except OSError:
                continue
            manifest_path = entry_res / "cell.json"
            model_path = next((entry_res / name for name in ("scene.glb", "scene.gltf") if (entry_res / name).is_file()), None)
            env_path = entry_res / "env.hdr"
            preview_path = next((entry_res / name for name in ("preview.webp", "preview.jpg", "preview.png") if (entry_res / name).is_file()), None)
            has_manifest = manifest_path.is_file()
            is_builtin = cid in cells
            if not (has_manifest or model_path or env_path.is_file() or preview_path):
                continue
            if not is_builtin and not has_manifest:
                continue
            rec = cells.get(cid)
            if rec is None:
                rec = {
                    "id": cid, "builtin": False, "has_model": False, "model_url": None,
                    "model_bytes": 0, "has_manifest": False, "manifest_url": None,
                    "keep_procedural_fallback": False, "has_env": False, "env_url": None,
                    "has_preview": False, "preview_url": None,
                }
                cells[cid] = rec
            resolved_cells.add(cid)
            if has_manifest:
                rec["has_manifest"] = True
                rec["manifest_url"] = f"/worlds/{cid}/cell.json"
                try:
                    if manifest_path.stat().st_size <= 65_536:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        rec["keep_procedural_fallback"] = bool(manifest.get("keepProceduralFallback", False)) if isinstance(manifest, dict) else False
                except (OSError, UnicodeError, json.JSONDecodeError):
                    rec["keep_procedural_fallback"] = False
            if model_path:
                rec["has_model"] = True
                rec["model_url"] = f"/worlds/{cid}/{model_path.name}"
                try:
                    rec["model_bytes"] = model_path.stat().st_size
                except OSError:
                    rec["model_bytes"] = 0
            if env_path.is_file():
                rec["has_env"] = True
                rec["env_url"] = f"/worlds/{cid}/env.hdr"
            if preview_path:
                rec["has_preview"] = True
                rec["preview_url"] = f"/worlds/{cid}/{preview_path.name}"
    ordered = [cells[cid] for cid in _WORLD_BUILTIN_CELLS] + [
        rec for cid, rec in sorted(cells.items()) if cid not in _WORLD_BUILTIN_CELLS
    ]
    return _safe_json_response({
        "status": "ok",
        "version": 3,
        "cells": ordered,
        "installed_models": sum(1 for c in ordered if c["has_model"]),
    })


@app.get("/worlds/{rel_path:path}")
async def serve_world_asset(rel_path: str):
    """Serve optional drop-in 3D WorldCell assets (GLB/glTF/KTX2/HDR/JSON)."""
    parts = PurePosixPath(rel_path).parts
    if not parts or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        raise HTTPException(404, "World asset not found")
    if len(parts) < 2 or not _WORLD_CELL_ID_RE.match(parts[0]):
        raise HTTPException(404, "World asset not found")
    ext = PurePosixPath(parts[-1]).suffix.lower()
    if ext not in _WORLD_ALLOWED_EXTS:
        raise HTTPException(404, "World asset not found")
    for root_res in _world_search_roots():
        try:
            target = (root_res.joinpath(*parts)).resolve()
        except OSError:
            continue
        if target.is_relative_to(root_res) and target.is_file():
            cache = "public, max-age=3600" if ext in _WORLD_BINARY_EXTS else "no-cache"
            return FileResponse(str(target), headers={"Cache-Control": cache})
    raise HTTPException(404, "World asset not found")


_GALAXY_SKIP_DIRS = frozenset({
    ".git", ".venv", ".venv-build", "venv", "env", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", ".cache",
})
_GALAXY_SOURCE_META = {
    "engine":   ("Python Engine",   "#4dff88"),
    "frontend": ("Web UI & 3D",     "#4d8dff"),
    "docs":     ("Docs & Notes",    "#ffd080"),
    "config":   ("Config & Build",  "#ff8c4d"),
    "tests":    ("Tests & Scripts", "#50e3c2"),
    "runtime":  ("Bundled Runtime", "#c04dff"),
}
_galaxy_cache: Dict[int, dict] = {}


def _classify_galaxy_file(rel_posix: str, ext: str) -> str:
    low = rel_posix.lower()
    if low.startswith(("static/",)) or ext in (".html", ".htm", ".css", ".js", ".mjs", ".svg", ".wasm"):
        return "frontend"
    if low.startswith(("tests/", "scripts/")) or ext in (".bat", ".sh", ".cjs"):
        return "tests"
    if ext in (".md", ".txt", ".rst") or low.endswith("license"):
        return "docs"
    if ext in (".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".spec") or low in (".gitignore",):
        return "config"
    if ext == ".py" and "/" not in low:
        return "engine"
    if IS_FROZEN:
        return "runtime"
    if ext == ".py":
        return "engine"
    return "runtime"


def _build_local_galaxy(max_files: int) -> dict:
    """Build a deterministic 3D file catalogue from ROOT_DIR (app/workspace files only)."""
    cached = _galaxy_cache.get(max_files)
    if cached is not None:
        return cached

    files: List[dict] = []
    counts: Dict[str, int] = {}
    total_indexed = 0
    root_str = str(ROOT_DIR)

    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _GALAXY_SKIP_DIRS)
        rel_dir = os.path.relpath(dirpath, root_str).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            rel_posix = f"{rel_dir}/{fname}" if rel_dir else fname
            if rel_posix.startswith("..") or "/../" in rel_posix:
                continue
            total_indexed += 1
            if len(files) >= max_files:
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                st = os.stat(full_path)
                size = int(st.st_size)
                mtime_ms = int(st.st_mtime * 1000)
            except OSError:
                size = 0
                mtime_ms = 0
            _, ext = os.path.splitext(fname)
            ext = ext.lower()
            src = _classify_galaxy_file(rel_posix, ext)
            counts[src] = counts.get(src, 0) + 1

            # Deterministic directory-clustered coordinates for the 4-arm spiral remap
            dh = hashlib.sha256(f"{src}:{rel_dir}".encode("utf-8", errors="replace")).digest()
            fh = hashlib.sha256(rel_posix.encode("utf-8", errors="replace")).digest()
            bx = int.from_bytes(dh[0:4], "big") / 0xFFFFFFFF
            by = int.from_bytes(dh[4:8], "big") / 0xFFFFFFFF
            bz = int.from_bytes(dh[8:12], "big") / 0xFFFFFFFF
            jx = (int.from_bytes(fh[0:4], "big") / 0xFFFFFFFF - 0.5) * 0.22
            jy = (int.from_bytes(fh[4:8], "big") / 0xFFFFFFFF - 0.5) * 0.35
            jz = (int.from_bytes(fh[8:12], "big") / 0xFFFFFFFF - 0.5) * 0.22

            entry = {
                "n": fname,
                "p": rel_posix,
                "ext": ext,
                "src": src,
                "s": size,
                "x": round(bx + jx, 5),
                "y": round(by + jy, 5),
                "z": round(bz + jz, 5),
            }
            if mtime_ms > 0:
                entry["m"] = mtime_ms
            files.append(entry)

    sources = {}
    for key, (label, color) in _GALAXY_SOURCE_META.items():
        if counts.get(key, 0) > 0:
            sources[key] = {
                "label": label,
                "color": color,
                "sampled_files": counts[key],
            }

    payload = {
        "meta": {
            "total_indexed": total_indexed,
            "sampled_files": len(files),
            "origin": "Neural-Sim bundled files" if IS_FROZEN else "Neural-Sim workspace",
            "sources": sources,
        },
        "files": files,
    }
    _galaxy_cache[max_files] = payload
    return payload


def _serve_galaxy(filename: str, max_files: int) -> Response:
    for base in (Path.cwd(), EXE_DIR, ROOT_DIR):
        candidate = base / filename
        if candidate.is_file():
            return FileResponse(str(candidate), media_type="application/json")
    return _safe_json_response(_build_local_galaxy(max_files))


@app.get("/galaxy_5k.json")
async def galaxy_5k_json():
    return _serve_galaxy("galaxy_5k.json", 5_000)


@app.get("/galaxy_25k.json")
async def galaxy_25k_json():
    return _serve_galaxy("galaxy_25k.json", 25_000)


# ---------------------------------------------------------------------------
# Optional loopback-only native OS chunked folder scanner (File Galaxy v3)
# Implementation lives in galaxy_local.py; wrappers here bind to _bind_host.
# ---------------------------------------------------------------------------

def _local_scan_enabled() -> bool:
    return is_local_scan_enabled(_bind_host)


def _is_loopback_request(request: Request) -> bool:
    return is_loopback_request(request)


def _browser_ws_allowed(ws: WebSocket) -> bool:
    for hdr in ("x-forwarded-for", "x-forwarded-host", "forwarded"):
        if ws.headers.get(hdr):
            return False
    client_host = (ws.client.host if ws.client else "") or ""
    if client_host.lower() not in LOOPBACK_HOSTS:
        return False
    host_hdr = ws.headers.get("host", "")
    host_only = extract_host_only(host_hdr)
    if host_only and host_only not in LOOPBACK_HOSTS:
        return False
    origin = (ws.headers.get("origin") or "").strip()
    if origin and not _is_origin_allowed(origin, host_hdr):
        return False
    return True


app.include_router(create_browser_router(
    _sage_browser,
    is_enabled=_local_scan_enabled,
    is_request_allowed=_is_loopback_request,
    is_ws_allowed=_browser_ws_allowed,
    upstream_url=os.environ.get("SAGE_BROWSER_URL", ""),
))


def _require_local_scan(request: Request) -> None:
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(
            status_code=403,
            detail="Native local folder scanning is restricted to local loopback sessions (127.0.0.1).",
        )


@app.get("/api/galaxy/capabilities")
async def galaxy_capabilities(request: Request):
    allowed = _local_scan_enabled() and _is_loopback_request(request)
    if not allowed:
        return _safe_json_response({
            "local_scan": False,
            "pick_folder": False,
            "frozen": IS_FROZEN,
            "max_stars_limit": 1_500_000,
            "quick_paths": [],
            "reason": "Native local drive streaming activates automatically when running Artemis.exe locally on 127.0.0.1.",
        })
    return _safe_json_response({
        "local_scan": True,
        "pick_folder": can_pick_folder_native(),
        "platform": sys.platform,
        "cpu_count": os.cpu_count() or 1,
        "frozen": IS_FROZEN,
        "python_engine": getattr(_trainer, "backend_name", "pytorch-hf") if _trainer else "none",
        "python_gpu": _runtime_gpu_label,
        "max_stars_limit": 1_500_000,
        "quick_paths": list_quick_paths(EXE_DIR),
    })


@app.post("/api/galaxy/pick-folder")
async def galaxy_pick_folder(request: Request):
    _require_local_scan(request)
    if not can_pick_folder_native():
        raise HTTPException(status_code=501, detail="Native folder dialog is not available on this OS; paste a folder path instead.")
    try:
        chosen = await asyncio.to_thread(open_native_folder_dialog)
    except subprocess.TimeoutExpired:
        return _safe_json_response({"status": "cancelled", "path": None})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder picker: {exc}") from exc
    if not chosen:
        return _safe_json_response({"status": "cancelled", "path": None})
    return _safe_json_response({"status": "ok", "path": chosen})


@app.post("/api/galaxy/scan-stream")
async def galaxy_scan_stream(req: GalaxyScanRequest, request: Request):
    _require_local_scan(request)
    try:
        root = Path(req.path).expanduser().resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid folder path: {exc}") from exc
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=400, detail="Folder not found or not a directory.")

    root_id = register_scanned_root(root)
    out_q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=12)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=scan_dir_worker,
        args=(root, root_id, req.max_stars, req.chunk_size, req.skip_system, req.seed, out_q, stop_event),
        name=f"galaxy-scan-{root_id[:6]}",
        daemon=True,
    )
    worker.start()

    async def _stream():
        try:
            while True:
                if await request.is_disconnected():
                    stop_event.set()
                    break
                try:
                    item = await asyncio.to_thread(out_q.get, True, 0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                yield item
        finally:
            stop_event.set()

    return StreamingResponse(
        _stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/api/galaxy/local-file")
async def galaxy_local_file(
    request: Request,
    root_id: str = Query(..., min_length=4, max_length=64),
    rel: str = Query(..., min_length=1, max_length=4096),
    max_bytes: Optional[int] = Query(default=None, ge=1, le=65_536),
):
    _require_local_scan(request)
    target, mime = resolve_local_file(root_id, rel)
    if max_bytes is not None:
        try:
            with open(target, "rb") as fh:
                chunk = fh.read(int(max_bytes))
        except OSError as exc:
            raise HTTPException(status_code=404, detail=f"Cannot read file: {exc}") from exc
        return Response(
            content=chunk,
            media_type="application/octet-stream",
            headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": "inline", "Cache-Control": "no-store"},
        )
    return FileResponse(
        str(target),
        media_type=mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# Status, health, corpora
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return _safe_json_response({
        "status": "ok",
        "version": "3.0.0",
        "instance_id": _instance_id,
        "backend": getattr(_trainer, "backend_name", "pytorch-hf") if _trainer else "none",
        "ws_clients": len(_ws_clients),
        "training_running": bool(_trainer.state.running) if _trainer else False,
        "bio_step": _bio_model.step if _bio_model else 0,
    })


@app.post("/api/shutdown")
async def request_shutdown(request: Request):
    """Gracefully stop a local loopback Neural-Sim server (used by standalone exe UI)."""
    if not _local_scan_enabled() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Shutdown is restricted to local loopback sessions (127.0.0.1).")
    if _trainer is not None:
        _trainer.stop()
    saved = _save_current_checkpoint_to_disk() if _auto_save_enabled() else None

    def _trigger_exit():
        time.sleep(0.25)
        if _shutdown_callback is not None:
            _shutdown_callback()
        else:
            os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=_trigger_exit, name="neural-sim-shutdown", daemon=True).start()
    return _safe_json_response({"status": "shutting_down", "saved_checkpoint": saved})


@app.get("/api/status")
async def status():
    state = _trainer.get_state() if _trainer else {}
    gpu_info: dict = {}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "name": torch.cuda.get_device_name(0),
                "memory_allocated_mb": round(torch.cuda.memory_allocated() / 1024 / 1024),
                "memory_reserved_mb": round(torch.cuda.memory_reserved() / 1024 / 1024),
                "memory_total_mb": round(getattr(props, "total_memory", 0) / 1024 / 1024),
            }
    except ModuleNotFoundError:
        pass
    return _safe_json_response({
        "status": "ok",
        "training": state,
        "bio": _bio_model.get_state() if _bio_model else {},
        "bridge": _bridge.last_state if _bridge else {},
        "gpu": gpu_info,
        "self_modify_enabled": _self_modify.enabled if _self_modify else False,
        "self_modify_history_count": len(_self_modify.history) if _self_modify else 0,
        "self_modify": _self_modify.get_optimization_state() if _self_modify else {},
        "ws_clients": len(_ws_clients),
        "is_frozen": IS_FROZEN,
        "python_gpu": _runtime_gpu_label,
        "data_dir": str(get_data_dir()),
        "saved_checkpoint": get_saved_checkpoint_info(get_data_dir()),
        "can_shutdown": _local_scan_enabled(),
    })


@app.get("/api/corpora")
async def get_corpora():
    return _safe_json_response({
        "corpora": list_corpora(),
        "sample_datasets": list_sample_datasets(),
    })


@app.get("/api/sample-dataset/{filename}")
async def get_sample_dataset(filename: str):
    ds = SAMPLE_DATASETS.get(filename)
    if not ds:
        raise HTTPException(404, f"Unknown sample dataset '{filename}'")
    return _safe_json_response(ds)


# ---------------------------------------------------------------------------
# Training & model endpoints
# ---------------------------------------------------------------------------

def _start_train_task(text: str, num_steps: Optional[int]) -> None:
    global _active_train_task, _active_train_text
    if not _trainer:
        raise HTTPException(503, "Trainer not initialized")
    if _trainer.state.running:
        raise HTTPException(409, "Training already running")
    _active_train_text = text
    _active_train_task = asyncio.create_task(_training_loop(text, num_steps))


@app.post("/api/train")
async def start_training(req: TrainRequest):
    _start_train_task(req.text, req.num_steps)
    return _safe_json_response({"status": "training_started", "text_length": len(req.text)})


@app.post("/api/train/quick-demo")
async def start_quick_demo(req: QuickDemoRequest):
    corpus = CORPORA.get(req.corpus_id) or CORPORA["neuro_ai"]
    if _trainer and _trainer.state.running:
        _trainer.stop()
        await asyncio.sleep(0.08)
    _start_train_task(corpus["text"], req.num_steps)
    return _safe_json_response({
        "status": "training_started",
        "corpus_id": req.corpus_id,
        "title": corpus["title"],
        "num_steps": req.num_steps,
    })


@app.post("/api/train/pause")
async def pause_training():
    if _trainer:
        _trainer.pause()
        await _broadcast({"type": "train_state", "action": "paused"})
    return _safe_json_response({"status": "paused"})


@app.post("/api/train/resume")
async def resume_training():
    if _trainer:
        _trainer.resume()
        await _broadcast({"type": "train_state", "action": "resumed"})
    return _safe_json_response({"status": "resumed"})


@app.post("/api/train/stop")
async def stop_training():
    if _trainer:
        _trainer.stop()
        await _broadcast({"type": "train_state", "action": "stopped"})
    return _safe_json_response({"status": "stopped"})


@app.post("/api/model/preset")
async def switch_model_preset(req: PresetRequest):
    global _last_ai_metrics
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Preset switching is available only on the built-in NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before switching model presets.")
    try:
        state = _trainer.reset(req.preset)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    _last_ai_metrics = {}
    if _self_modify:
        _self_modify.model = _trainer.model
        _self_modify.reset()
    await _broadcast({"type": "model_reset", "state": state})
    return _safe_json_response({"status": "ok", "state": state})


@app.post("/api/model/reset")
async def reset_model():
    global _last_ai_metrics
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Model reset is supported on the built-in NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before resetting weights.")
    state = _trainer.reset()
    _last_ai_metrics = {}
    if _self_modify:
        _self_modify.model = _trainer.model
        _self_modify.reset()
    if _bridge:
        _bridge.reset()
    await _broadcast({"type": "model_reset", "state": state})
    return _safe_json_response({"status": "ok", "state": state})


@app.post("/api/model/lora-mode")
async def set_lora_mode(req: LoraModeRequest):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "LoRA-only toggle is available on the built-in NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before toggling LoRA-only mode.")
    state = _trainer.set_lora_only(req.lora_only)
    return _safe_json_response({"status": "ok", "state": state})


@app.post("/api/model/prune")
async def prune_model_lora(req: PruneRequest):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "LoRA magnitude pruning is supported on the built-in NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before pruning LoRA weights.")
    async with _trainer._inference_lock:
        res = _trainer.prune_lora(req.threshold)
    res["state"] = _trainer.get_state()
    return _safe_json_response(res)


@app.post("/api/model/ewc-snapshot")
async def ewc_snapshot(req: EwcSnapshotRequest):
    if isinstance(_trainer, NumpyTrainer):
        res = await asyncio.get_running_loop().run_in_executor(
            None, lambda: _trainer.snapshot_ewc(req.text, n_samples=req.n_samples)
        )
        return _safe_json_response(res)
    if _trainer and hasattr(_trainer, "compute_fisher") and req.text:
        await asyncio.get_running_loop().run_in_executor(None, _trainer.compute_fisher, req.text)
        return _safe_json_response({"status": "ok"})
    raise HTTPException(400, "Provide text or train first to compute an EWC Fisher snapshot.")


@app.post("/api/model/sleep-consolidate")
async def sleep_consolidate(req: SleepConsolidateRequest):
    """Trigger coordinated NREM slow-wave sleep replay across BOTH brains."""
    bio_info = {}
    if _bio_model:
        async with _bio_lock:
            bio_info = _bio_model.trigger_sleep_cycle(req.bio_steps)
    await _broadcast({"type": "bio_event", "event": "sleep_start", **bio_info})
    ai_info = {"steps": 0}
    if isinstance(_trainer, NumpyTrainer) and req.ai_steps > 0 and not _trainer.state.running:
        _trainer.on_metrics = _make_metrics_callback(_active_train_text or CORPORA["neuro_ai"]["text"])
        ai_info = await _trainer.sleep_consolidate(req.ai_steps)
    return _safe_json_response({"status": "ok", "bio": bio_info, "ai": ai_info})


# ---------------------------------------------------------------------------
# Inference & mechanistic interpretability
# ---------------------------------------------------------------------------

@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not _trainer:
        raise HTTPException(503, "Model not initialized")
    if isinstance(_trainer, NumpyTrainer):
        result = await _trainer.infer(
            req.prompt, max_tokens=req.max_tokens, temperature=req.temperature, top_k=req.top_k, top_p=req.top_p
        )
        # Pulse bio cortex with the generated prompt/response tokens
        if _bio_model is not None:
            tids = _trainer.tokenizer.encode(req.prompt + result.get("text", ""))[:32]
            curr = _bio_model.encode_text_to_current(tids)
            async with _bio_lock:
                _bio_model.simulate_step(curr, compute_full_metrics=False)
        return _safe_json_response(result)
    result = await _trainer.infer(req.prompt, req.max_tokens)
    return _safe_json_response({
        "text": result.get("text", ""),
        "attention_layers": len(result.get("attention_data", [])),
    })


@app.post("/api/inspect")
async def inspect_prompt(req: InspectRequest):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Attention & Logit Lens inspection requires the NumPy Transformer backend.")
    res = await _trainer.inspect_prompt(req.text, max_tokens=req.max_tokens)
    return _safe_json_response(res)


@app.post("/api/ablate")
async def ablate_head(req: AblateRequest):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Live head ablation requires the NumPy Transformer backend.")
    try:
        mask = _trainer.set_ablation(req.layer, req.head, req.ablated)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _safe_json_response({"status": "ok", "ablation_mask": mask})


@app.post("/api/ablate/clear")
async def clear_ablations():
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Live head ablation requires the NumPy Transformer backend.")
    return _safe_json_response({"status": "ok", "ablation_mask": _trainer.clear_ablations()})


@app.post("/api/landscape")
async def loss_landscape(req: LandscapeRequest):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "2D loss landscape requires the NumPy Transformer backend.")
    res = await _trainer.compute_landscape(req.text, grid_size=req.grid_size, radius=req.radius)
    return _safe_json_response(res)


@app.get("/api/checkpoint/export")
async def export_checkpoint():
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Checkpoint export requires the NumPy Transformer backend.")
    async with _trainer._inference_lock:
        payload = _trainer.model.export_checkpoint_b64()
        payload["step"] = _trainer.state.step
        payload["loss"] = _trainer.state.total_loss
        payload["exported_at"] = time.time()
    return _safe_json_response(payload)


@app.get("/api/checkpoint/saved")
async def checkpoint_saved_info():
    dd = get_data_dir()
    return _safe_json_response({"data_dir": str(dd), "saved": get_saved_checkpoint_info(dd)})


@app.post("/api/checkpoint/save-local")
async def checkpoint_save_local():
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Local checkpoint saving requires the NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before saving a local checkpoint.")
    async with _trainer._inference_lock:
        payload = _trainer.model.export_checkpoint_b64()
        payload["step"] = _trainer.state.step
        payload["loss"] = _trainer.state.total_loss
    meta = save_last_checkpoint(get_data_dir(), payload)
    return _safe_json_response({"status": "ok", "saved": meta})


@app.post("/api/checkpoint/restore")
async def checkpoint_restore_local():
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Local checkpoint restore requires the NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before restoring a checkpoint.")
    try:
        payload, meta = load_last_checkpoint(get_data_dir())
        preset = payload.get("preset")
        async with _trainer._inference_lock:
            if preset and preset != _trainer.preset_name:
                _trainer._build_model(preset)
            _trainer.model.load_checkpoint_b64(payload)
            _trainer._ema_params = {k: v.copy() for k, v in _trainer.model.params.items()}
            _trainer.state.step = int(payload.get("step", 0))
            _trainer.state.total_loss = float(payload.get("loss", 0.0))
        if _self_modify:
            _self_modify.model = _trainer.model
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"Could not restore checkpoint: {exc}") from exc
    return _safe_json_response({"status": "ok", "saved": meta, "state": _trainer.get_state()})


@app.post("/api/checkpoint/import")
async def import_checkpoint(request: Request):
    if not isinstance(_trainer, NumpyTrainer):
        raise HTTPException(400, "Checkpoint import requires the NumPy Transformer backend.")
    if _trainer.state.running:
        raise HTTPException(409, "Stop training before importing a checkpoint.")
    max_body = MAX_CHECKPOINT_B64_BYTES + 65_536
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > max_body:
        raise HTTPException(413, f"Checkpoint upload exceeds {MAX_CHECKPOINT_B64_BYTES // (1024 * 1024)} MiB limit.")
    chunks: List[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_body:
            raise HTTPException(413, f"Checkpoint upload exceeds {MAX_CHECKPOINT_B64_BYTES // (1024 * 1024)} MiB limit.")
        chunks.append(chunk)
    try:
        payload = json.loads(b"".join(chunks).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Checkpoint JSON must be an object.")
    except Exception as exc:
        raise HTTPException(400, f"Invalid checkpoint JSON: {exc}") from exc
    preset = payload.get("preset")
    try:
        async with _trainer._inference_lock:
            if preset and preset != _trainer.preset_name:
                _trainer._build_model(preset)
            _trainer.model.load_checkpoint_b64(payload)
            _trainer._ema_params = {k: v.copy() for k, v in _trainer.model.params.items()}
            _trainer.state.step = int(payload.get("step", 0))
            _trainer.state.total_loss = float(payload.get("loss", 0.0))
        if _self_modify:
            _self_modify.model = _trainer.model
    except Exception as exc:
        raise HTTPException(400, f"Invalid checkpoint: {exc}") from exc
    return _safe_json_response({"status": "ok", "state": _trainer.get_state()})


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

@app.post("/api/param")
async def update_param(req: ParamUpdate):
    if not _trainer:
        raise HTTPException(503, "Trainer not initialized")
    res = _trainer.update_param(req.name, req.value)
    applied = True if res is None else bool(res)
    if applied:
        await _broadcast({"type": "param_updated", "name": req.name, "value": req.value})
    return _safe_json_response({
        "status": "updated" if applied else "ignored",
        "applied": applied,
        "param": req.name,
        "value": req.value,
        "unsupported_params": list(getattr(_trainer, "UNSUPPORTED_PARAMS", ())),
    })


@app.post("/api/params/batch")
async def update_params_batch(req: BatchParamUpdate):
    if not _trainer:
        raise HTTPException(503, "Trainer not initialized")
    ignored: List[str] = []
    for k, v in req.params.items():
        res = _trainer.update_param(k, v)
        if res is False:
            ignored.append(k)
    return _safe_json_response({"status": "updated", "ignored": ignored, "state": _trainer.get_state()})


# ---------------------------------------------------------------------------
# Biological cortex interventions
# ---------------------------------------------------------------------------

@app.get("/api/bio/state")
async def bio_state():
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    return _safe_json_response(_bio_model.get_state())


@app.get("/api/bio/positions")
async def bio_positions():
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    return _safe_json_response({"positions": _bio_model.get_brain_positions()})


@app.post("/api/bio/stimulate")
async def bio_stimulate(req: StimulateRequest):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    try:
        async with _bio_lock:
            stim = _bio_model.stimulate(
                target=req.target,
                amplitude=req.amplitude,
                duration_steps=req.duration_steps,
                frequency_hz=req.frequency_hz,
                layer=req.layer,
            )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await _broadcast({"type": "bio_event", "event": "stimulate", **stim})
    return _safe_json_response({"status": "ok", "stimulus": stim})


@app.post("/api/bio/lesion")
async def bio_lesion(req: LesionRequest):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    try:
        async with _bio_lock:
            lesioned = _bio_model.set_lesion(req.lobe, req.lesioned)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await _broadcast({"type": "bio_event", "event": "lesion", "lobe": req.lobe, "lesioned": req.lesioned, "lesioned_lobes": lesioned})
    return _safe_json_response({"status": "ok", "lesioned_lobes": lesioned})


@app.post("/api/bio/preset")
async def bio_preset(req: PresetRequest):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    try:
        async with _bio_lock:
            st = _bio_model.apply_preset(req.preset)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await _broadcast({"type": "bio_event", "event": "preset", "preset": req.preset, "state": st})
    return _safe_json_response({"status": "ok", "state": st})


@app.post("/api/bio/pharmacology")
async def bio_pharmacology(req: PharmacologyRequest):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    try:
        async with _bio_lock:
            st = _bio_model.set_pharmacology(req.modulator, req.value, locked=req.locked)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _safe_json_response({"status": "ok", "state": st})


@app.post("/api/bio/receptors")
async def bio_receptors(req: ReceptorsRequest):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    async with _bio_lock:
        gains = _bio_model.set_receptor_gains(ampa=req.ampa, nmda=req.nmda, gaba=req.gaba)
    return _safe_json_response({"status": "ok", "receptor_gains": gains})


@app.post("/api/bio/sleep")
async def bio_sleep(duration_steps: int = 80):
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    async with _bio_lock:
        info = _bio_model.trigger_sleep_cycle(duration_steps)
    await _broadcast({"type": "bio_event", "event": "sleep_start", **info})
    return _safe_json_response({"status": "ok", **info})


@app.post("/api/bio/reset")
async def bio_reset():
    global _last_bio_metrics
    if not _bio_model:
        raise HTTPException(503, "Bio model not initialized")
    loop = asyncio.get_running_loop()
    async with _bio_lock:
        await loop.run_in_executor(None, lambda: _bio_model.reset(warmup=True))
        m = await loop.run_in_executor(None, _bio_model.simulate_step, None, True)
        _last_bio_metrics = bio_to_dict(m) if m else {}
    return _safe_json_response({"status": "ok", "state": _bio_model.get_state()})


# ---------------------------------------------------------------------------
# Neuro-Bridge coupling
# ---------------------------------------------------------------------------

@app.get("/api/bridge")
async def get_bridge():
    if not _bridge:
        raise HTTPException(503, "Bridge not initialized")
    return _safe_json_response(_bridge.last_state)


@app.post("/api/bridge")
async def configure_bridge(req: BridgeRequest):
    if not _bridge:
        raise HTTPException(503, "Bridge not initialized")
    try:
        st = _bridge.configure(mode=req.mode, strength=req.strength)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await _broadcast({"type": "bridge_updated", "bridge": st})
    return _safe_json_response(st)


# ---------------------------------------------------------------------------
# Self-modification & meta-optimization
# ---------------------------------------------------------------------------

def _mod_event_payload(mod) -> dict:
    return {
        "type": "self_modify_event",
        "parameter": mod.parameter,
        "old_value": mod.old_value,
        "new_value": mod.new_value,
        "reason": mod.reason,
        "step": mod.step,
        "confidence": getattr(mod, "confidence", 0.5),
        "expected_improvement": getattr(mod, "expected_improvement", 0.0),
        "source": getattr(mod, "source", "hybrid"),
        "rolled_back": getattr(mod, "rolled_back", False),
        "timestamp": mod.timestamp,
    }


@app.post("/api/self_modify")
async def trigger_self_modify():
    if not _self_modify or not _trainer:
        raise HTTPException(503, "Self-modification engine not initialized")
    ai = _last_ai_metrics or {
        "step": _trainer.state.step,
        "loss": _trainer.state.total_loss,
        "forgetting_score": _trainer.get_state().get("forgetting_score", 0.0),
    }
    mod = await _self_modify.evaluate(ai, _last_bio_metrics or {})
    if mod is not None:
        ev = _mod_event_payload(mod)
        await _broadcast(ev)
        return _safe_json_response({"status": "modified", "modification": ev, "state": _self_modify.get_optimization_state()})
    return _safe_json_response({"status": "no_change", "state": _self_modify.get_optimization_state()})


@app.post("/api/self_modify/config")
async def config_self_modify(req: SelfModifyConfigRequest):
    if not _self_modify:
        raise HTTPException(503, "Self-modification engine not initialized")
    try:
        st = _self_modify.configure(
            enabled=req.enabled,
            eval_every=req.eval_every,
            strategy=req.strategy,
            confidence_threshold=req.confidence_threshold,
            rollback_threshold=req.rollback_threshold,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _safe_json_response(st)


@app.get("/api/self_modify/history")
async def self_modify_history():
    return _safe_json_response({"history": _self_modify.get_history() if _self_modify else []})


@app.get("/api/self_modify/state")
async def self_modify_state():
    return _safe_json_response(_self_modify.get_optimization_state() if _self_modify else {})


@app.post("/api/self_modify/rollback")
async def self_modify_rollback():
    if not _self_modify:
        raise HTTPException(503, "Self-modification engine not initialized")
    mod = _self_modify.rollback()
    if mod is None:
        raise HTTPException(400, "No rollback checkpoint available.")
    ev = _mod_event_payload(mod)
    await _broadcast(ev)
    return _safe_json_response({"status": "rolled_back", "modification": ev, "state": _self_modify.get_optimization_state()})


@app.post("/api/self_modify/apply")
async def self_modify_apply(req: ApplyParamsRequest):
    if not _self_modify:
        raise HTTPException(503, "Self-modification engine not initialized")
    mod = _self_modify.apply_params(req.params, reason=req.reason)
    if mod is not None:
        await _broadcast(_mod_event_payload(mod))
    return _safe_json_response({"status": "ok", "training": _trainer.get_state() if _trainer else {}})


@app.post("/api/self_modify/reset")
async def self_modify_reset():
    if not _self_modify:
        raise HTTPException(503, "Self-modification engine not initialized")
    _self_modify.reset()
    return _safe_json_response({"status": "ok", "state": _self_modify.get_optimization_state()})


# ---------------------------------------------------------------------------
# Dataset Cognitive Analyzer
# ---------------------------------------------------------------------------

def _extract_trainable_text(raw: bytes, filename: str) -> str:
    txt = raw.decode("utf-8", errors="replace")
    return txt[:40_000]


@app.post("/api/analyze-dataset")
async def analyze_dataset(file: UploadFile = File(...), max_frames: int = 120):
    max_bytes = int(_config.get("server", {}).get("max_upload_bytes", 10 * 1024 * 1024))
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, f"File exceeds {max_bytes // (1024 * 1024)} MiB upload limit.")
    filename = file.filename or "dataset.txt"
    frames: List[dict] = []

    async def collect(json_str: str):
        obj = json.loads(json_str)
        if obj.get("type") == "cognitive_frame":
            frames.append(obj)

    analyzer = DatasetAnalyzer()
    await analyzer.analyze(content, filename, collect, delay_scale=0.0, max_frames=int(np.clip(max_frames, 20, 400)))
    summary = analyzer.get_summary()
    if frames:
        await _broadcast(frames[-1])
    await _broadcast({"type": "analysis_complete", "filename": filename, "summary": summary})
    return _safe_json_response({
        "status": "ok",
        "filename": filename,
        "frames": frames,
        "summary": summary,
        "frame_count": len(frames),
        "trainable_preview": _extract_trainable_text(content, filename)[:2000],
        "trainable_text": _extract_trainable_text(content, filename),
    })


@app.post("/api/analyze-dataset-stream")
async def analyze_dataset_stream(file: UploadFile = File(...)):
    max_bytes = int(_config.get("server", {}).get("max_upload_bytes", 10 * 1024 * 1024))
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, "File too large.")
    filename = file.filename or "dataset.txt"

    async def event_gen():
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def push(s: str):
            await queue.put(s)

        async def run():
            try:
                analyzer = DatasetAnalyzer()
                await analyzer.analyze(content, filename, push, delay_scale=0.3, max_frames=160)
            finally:
                await queue.put(None)

        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {item}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Experiments (persisted atomically to disk in data_dir/experiments.json)
# ---------------------------------------------------------------------------

@app.get("/api/experiments")
async def list_experiments():
    return _safe_json_response({"experiments": _experiments, "data_dir": str(get_data_dir())})


@app.post("/api/experiments")
async def save_experiment(req: ExperimentSaveRequest, request: Request):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_EXPERIMENTS_BYTES:
        raise HTTPException(413, "Experiment payload exceeds 2 MiB limit.")
    exp = {
        "id": str(uuid.uuid4())[:8],
        "name": req.name,
        "notes": req.notes,
        "created_at": time.time(),
        "series": sanitize_json(req.series),
        "meta": sanitize_json(req.meta),
    }
    candidate = [exp] + _experiments[: MAX_EXPERIMENTS - 1]
    try:
        save_experiments(get_data_dir(), candidate)
    except ValueError as exc:
        raise HTTPException(413, str(exc)) from exc
    _experiments[:] = candidate
    return _safe_json_response({"status": "ok", "experiment": exp, "persisted": True})


@app.delete("/api/experiments/{exp_id}")
async def delete_experiment(exp_id: str):
    global _experiments
    updated = [e for e in _experiments if e["id"] != exp_id]
    if len(updated) == len(_experiments):
        raise HTTPException(404, "Experiment not found")
    _experiments = updated
    try:
        save_experiments(get_data_dir(), _experiments)
    except OSError:
        pass
    return _safe_json_response({"status": "deleted", "id": exp_id})


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    origin = (ws.headers.get("origin") or "").strip()
    if origin and not _is_origin_allowed(origin, ws.headers.get("host", "")):
        await ws.close(code=1008)
        return
    await ws.accept()
    _ws_clients.append(ws)
    try:
        dd = get_data_dir()
        # Send immediate initial snapshot so the dashboard paints alive on frame 1
        await ws.send_text(json.dumps(sanitize_json({
            "type": "hello",
            "training": _trainer.get_state() if _trainer else {},
            "bio_state": _bio_model.get_state() if _bio_model else {},
            "ai": _last_ai_metrics,
            "bio": _last_bio_metrics,
            "bridge": _last_bridge_state,
            "self_modify": _self_modify.get_optimization_state() if _self_modify else {},
            "history": _self_modify.get_history()[-30:] if _self_modify else [],
            "runtime": {
                "is_frozen": IS_FROZEN,
                "python_gpu": _runtime_gpu_label,
                "data_dir": str(dd),
                "saved_checkpoint": get_saved_checkpoint_info(dd),
                "can_shutdown": _local_scan_enabled(),
            },
        }), allow_nan=False))

        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
                await _handle_ws_message(ws, msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "error", "message": "Invalid JSON"}))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        if ws in _ws_clients:
            _ws_clients.remove(ws)
        if not _ws_clients:
            global _audio_drive
            _audio_drive = None


async def _handle_ws_message(ws: WebSocket, msg: dict) -> None:
    msg_type = msg.get("type")
    if msg_type == "ping":
        await ws.send_text(json.dumps({"type": "pong", "t": time.time()}))
    elif msg_type == "set_param" and _trainer:
        _trainer.update_param(str(msg["name"]), float(msg["value"]))
        await _broadcast({"type": "param_updated", "name": msg["name"], "value": msg["value"]})
    elif msg_type == "chat" and _trainer:
        res = await _trainer.infer(str(msg.get("prompt", "")), int(msg.get("max_tokens", 100)))
        await ws.send_text(json.dumps(sanitize_json({"type": "chat_response", **res}), allow_nan=False))
    elif msg_type == "train_data" and _trainer and not _trainer.state.running:
        text = str(msg.get("text", ""))
        if 0 < len(text) <= 250_000:
            _start_train_task(text, msg.get("num_steps"))
    elif msg_type == "train_control" and _trainer:
        action = msg.get("action")
        if action == "pause":
            _trainer.pause()
        elif action == "resume":
            _trainer.resume()
        elif action == "stop":
            _trainer.stop()
        await _broadcast({"type": "train_state", "action": action})
    elif msg_type == "stimulate" and _bio_model:
        try:
            async with _bio_lock:
                stim = _bio_model.stimulate(
                    target=str(msg.get("target", "frontal")),
                    amplitude=float(msg.get("amplitude", 22.0)),
                    duration_steps=int(msg.get("duration_steps", 25)),
                    frequency_hz=float(msg.get("frequency_hz", 0.0)),
                    layer=str(msg.get("layer", "all")),
                )
            await _broadcast({"type": "bio_event", "event": "stimulate", **stim})
        except ValueError:
            pass
    elif msg_type == "audio_features":
        global _audio_drive
        if msg.get("active") is False:
            _audio_drive = None
        else:
            _audio_drive = {
                "ts": time.monotonic(),
                "energy": _clamp01(msg.get("energy", 0.0)),
                "low": _clamp01(msg.get("low", 0.0)),
                "mid": _clamp01(msg.get("mid", 0.0)),
                "high": _clamp01(msg.get("high", 0.0)),
                "flux": _clamp01(msg.get("flux", 0.0)),
                "activation": _clamp01(msg.get("activation", 0.0)),
            }
    elif msg_type == "request_self_modify" and _self_modify and _trainer:
        ai = _last_ai_metrics or {"step": _trainer.state.step, "loss": _trainer.state.total_loss}
        mod = await _self_modify.evaluate(ai, _last_bio_metrics or {})
        if mod is not None:
            await _broadcast(_mod_event_payload(mod))
        else:
            await ws.send_text(json.dumps({"type": "status", "message": "Self-modify: no adjustment needed"}))


# ---------------------------------------------------------------------------
# Coupled training loop callback
# ---------------------------------------------------------------------------

def _make_metrics_callback(text: str):
    loop = asyncio.get_running_loop()

    async def on_metrics(ai_metrics: dict, step: int):
        global _last_ai_metrics, _last_bio_metrics, _last_bridge_state
        _last_ai_metrics = ai_metrics

        bio_dict: dict = _last_bio_metrics
        if _bio_model is not None:
            mod_drive, lobe_drive = (
                _bridge.compute_ai_to_bio(ai_metrics)
                if _bridge is not None
                else ({"dopamine": 0.0, "acetylcholine": 0.0, "norepinephrine": 0.0, "serotonin": 0.0}, {})
            )
            token_ids = []
            if _trainer and _trainer.tokenizer:
                offset = (step * 11) % max(1, len(text))
                enc = _trainer.tokenizer(text[offset:offset + 120] or text[:120], truncation=True, max_length=40)
                token_ids = enc["input_ids"]
            tok_curr = _bio_model.encode_text_to_current(token_ids)
            lobe_curr = _bio_model.encode_lobe_drive(lobe_drive)
            total_curr = tok_curr * 0.55 + lobe_curr * 0.65
            audio = _current_audio_drive()
            if audio is not None:
                a_mod, a_lobes = audio
                total_curr = total_curr + _bio_model.encode_lobe_drive(a_lobes) * 0.55
                mod_drive = {k: float(mod_drive.get(k, 0.0)) + a_mod.get(k, 0.0) for k in ("dopamine", "acetylcholine", "norepinephrine", "serotonin")}
            async with _bio_lock:
                _bio_model.set_external_modulation(**mod_drive)
                bio_dict = await loop.run_in_executor(None, _step_bio_sync, total_curr, 5)
            _last_bio_metrics = bio_dict
            if _bridge is not None:
                gains = _bridge.compute_bio_to_ai(bio_dict)
                _last_bridge_state = _bridge.update_telemetry(ai_metrics, bio_dict, mod_drive, lobe_drive, gains)

        # Prompt rollback monitor & scheduled autonomous self-modification
        opt_state = None
        if _self_modify is not None:
            rb = _self_modify.observe_loss(ai_metrics.get("loss", 0.0))
            if rb is not None:
                await _broadcast(_mod_event_payload(rb))
                opt_state = _self_modify.get_optimization_state()
            elif _self_modify.should_evaluate(step):
                mod = await _self_modify.evaluate(ai_metrics, bio_dict)
                if mod is not None:
                    await _broadcast(_mod_event_payload(mod))
                    if _bio_model is not None:
                        async with _bio_lock:
                            _bio_model.stimulate("thalamus", amplitude=14.0, duration_steps=10)
                opt_state = _self_modify.get_optimization_state()

        payload: dict = {
            "type": "metrics",
            "ai": ai_metrics,
            "bio": bio_dict,
            "bridge": _last_bridge_state,
            "step": step,
            "ambient": False,
            "timestamp": time.time(),
        }
        if opt_state is not None:
            payload["self_modify"] = opt_state
        await _broadcast(payload)

    return on_metrics


async def _training_loop(text: str, num_steps: Optional[int] = None) -> None:
    if not _trainer:
        return
    _trainer.on_metrics = _make_metrics_callback(text)
    await _broadcast({"type": "train_state", "action": "started"})
    try:
        await _trainer.train_on_text(text, num_steps)
    except Exception as exc:
        await _broadcast({"type": "error", "message": f"Training error: {exc}"})
    finally:
        saved = _save_current_checkpoint_to_disk() if _auto_save_enabled() else None
        await _broadcast({"type": "train_state", "action": "completed", "saved_checkpoint": saved})

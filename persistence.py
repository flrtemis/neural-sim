"""
persistence.py — Atomic local disk persistence for Neural-Sim v2.

Stores saved experiment curves (experiments.json) and the latest trained
micro-Transformer checkpoint (last_checkpoint.npz + last_checkpoint.json)
in a user-writable directory so closing NeuralSim.exe does not lose work.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_EXPERIMENTS = 32
MAX_EXPERIMENTS_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_CHECKPOINT_B64_BYTES = 32 * 1024 * 1024  # 32 MiB encoded JSON payload
MAX_CHECKPOINT_UNCOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MiB zip-bomb guard


def resolve_data_dir(
    *,
    config_data_dir: str = "",
    exe_dir: Optional[Path] = None,
    is_frozen: bool = False,
) -> Path:
    """Resolve and create a user-writable directory for local Neural-Sim state.

    Precedence:
      1. NEURAL_SIM_DATA_DIR environment variable
      2. Explicit config.yaml ``server.data_dir``
      3. Portable folder ``<exe_dir>/neural_sim_data`` if the user already created it
      4. ``~/.neural-sim`` (avoids polluting Downloads or read-only Program Files)
    """
    candidates: List[Path] = []
    env_dir = (os.environ.get("NEURAL_SIM_DATA_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    cfg_dir = (config_data_dir or "").strip()
    if cfg_dir:
        p = Path(cfg_dir).expanduser()
        if not p.is_absolute() and exe_dir is not None:
            p = exe_dir / p
        candidates.append(p)
    if exe_dir is not None:
        portable = exe_dir / "neural_sim_data"
        if portable.is_dir():
            candidates.append(portable)
    candidates.append(Path.home() / ".neural-sim")
    if exe_dir is not None and not is_frozen:
        candidates.append(exe_dir / ".neural_sim_data")

    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.mkdir(parents=True, exist_ok=True)
            probe = resolved / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return resolved
        except OSError:
            continue

    # Last-resort fallback (system temp dir)
    import tempfile
    fallback = Path(tempfile.gettempdir()) / "neural-sim-data"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_experiments(data_dir: Path) -> List[dict]:
    """Load saved experiments from disk safely (returns [] on missing/corrupt)."""
    path = data_dir / "experiments.json"
    if not path.is_file():
        return []
    try:
        if path.stat().st_size > MAX_EXPERIMENTS_BYTES:
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    out: List[dict] = []
    for item in raw[:MAX_EXPERIMENTS]:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(item.get("name"), str):
            out.append(item)
    return out


def save_experiments(data_dir: Path, experiments: List[dict]) -> None:
    """Persist up to MAX_EXPERIMENTS entries atomically to experiments.json."""
    encoded = json.dumps(experiments[:MAX_EXPERIMENTS], ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_EXPERIMENTS_BYTES:
        raise ValueError(f"Experiments file exceeds {MAX_EXPERIMENTS_BYTES // (1024 * 1024)} MiB limit.")
    _atomic_write_bytes(data_dir / "experiments.json", encoded)


def validate_npz_bytes(raw: bytes, max_uncompressed: int = MAX_CHECKPOINT_UNCOMPRESSED_BYTES) -> None:
    """Reject malformed archives or zip-bomb .npz payloads before calling np.load."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            total = 0
            for info in zf.infolist():
                if info.file_size < 0 or info.file_size > max_uncompressed:
                    raise ValueError("Checkpoint archive entry exceeds safety size limit.")
                total += info.file_size
                if total > max_uncompressed:
                    raise ValueError(
                        f"Checkpoint uncompressed size exceeds {max_uncompressed // (1024 * 1024)} MiB limit."
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError("Checkpoint is not a valid compressed .npz archive.") from exc


def save_last_checkpoint(data_dir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save a NumPy checkpoint payload (from export_checkpoint_b64) to disk."""
    b64 = payload.get("weights_npz_b64")
    if not isinstance(b64, str) or not b64:
        raise ValueError("Missing weights_npz_b64.")
    raw = base64.b64decode(b64, validate=True)
    validate_npz_bytes(raw)
    meta = {
        "preset": str(payload.get("preset", "micro")),
        "lora_only": bool(payload.get("lora_only", False)),
        "n_layers": int(payload.get("n_layers", 0)),
        "d_model": int(payload.get("d_model", 0)),
        "n_heads": int(payload.get("n_heads", 0)),
        "d_ff": int(payload.get("d_ff", 0)),
        "lora_rank": int(payload.get("lora_rank", 0)),
        "step": int(payload.get("step", 0)),
        "loss": float(payload.get("loss", 0.0)),
        "bytes": len(raw),
        "saved_at": time.time(),
    }
    _atomic_write_bytes(data_dir / "last_checkpoint.npz", raw)
    _atomic_write_bytes(
        data_dir / "last_checkpoint.json",
        json.dumps(meta, ensure_ascii=True, allow_nan=False).encode("utf-8"),
    )
    return meta


def get_saved_checkpoint_info(data_dir: Path) -> Optional[Dict[str, Any]]:
    """Return metadata for the saved last checkpoint, or None if absent/invalid."""
    meta_path = data_dir / "last_checkpoint.json"
    npz_path = data_dir / "last_checkpoint.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None
        meta["bytes"] = int(npz_path.stat().st_size)
        return meta
    except (OSError, ValueError):
        return None


def load_last_checkpoint(data_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load the saved checkpoint as a payload compatible with load_checkpoint_b64."""
    meta = get_saved_checkpoint_info(data_dir)
    if meta is None:
        raise FileNotFoundError("No saved checkpoint found.")
    npz_path = data_dir / "last_checkpoint.npz"
    if npz_path.stat().st_size > MAX_CHECKPOINT_B64_BYTES:
        raise ValueError("Saved checkpoint exceeds safety size limit.")
    raw = npz_path.read_bytes()
    validate_npz_bytes(raw)
    payload = dict(meta)
    payload["weights_npz_b64"] = base64.b64encode(raw).decode("ascii")
    return payload, meta

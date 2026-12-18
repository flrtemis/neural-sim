# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 6 specification for a standalone single-file Artemis.exe executable.

Build locally on Windows:
    scripts\build_windows.bat
or manually:
    pyinstaller --clean --noconfirm neural_sim.spec
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "config.yaml"), "."),
    (str(ROOT / "index.html"), "."),
    (str(ROOT / "audio_dream_lab.html"), "."),
    (str(ROOT / "scripts" / "LINUXcmdGUIshutdown.bat"), "."),
    (str(ROOT / "scripts" / "wslshutdown.bat"), "."),
    (str(ROOT / "scripts" / "local_tts_worker.py"), "scripts"),
    (str(ROOT / "scripts" / "artemis_speak.py"), "scripts"),
    (str(ROOT / "session_validation.js"), "."),
    (str(ROOT / "dashboard_3d.html"), "."),
    (str(ROOT / "static"), "static"),
    (str(ROOT / "worlds"), "worlds"),
]

for pkg in ("fastapi", "uvicorn", "starlette", "pydantic", "pydantic-core", "websockets", "numpy", "pyyaml"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

_SKIP_PREFIXES = (
    "uvicorn.loops.uvloop",
    "uvicorn.supervisors.watchfiles",
    "uvicorn.supervisors.watchgod",
    "uvicorn.protocols.http.httptools",
    "uvicorn.protocols.websockets.wsproto",
    "anyio._backends._trio",
    "websockets.legacy.client",
    "websockets.sync",
    "websockets.cli",
    "websockets.__main__",
)


def _keep(name: str) -> bool:
    return not any(name == p or name.startswith(p + ".") for p in _SKIP_PREFIXES)


hiddenimports = [
    "yaml",
    "email.mime.text",
    "email.mime.multipart",
    "bio_model",
    "corpora",
    "diagnostics",
    "dataset_analyzer",
    "galaxy_local",
    "metrics",
    "micro_transformer",
    "neuro_bridge",
    "persistence",
    "sage_browser",
    "sage_monitor_channels",
    "self_modify",
    "server",
]

for mod in (
    "uvicorn",
    "websockets",
    "anyio",
    "h11",
    "starlette",
    "fastapi",
    "pydantic",
    "pydantic_core",
    "python_multipart",
    "multipart",
):
    try:
        hiddenimports += collect_submodules(mod, filter=_keep)
    except Exception:
        pass

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "peft",
    "accelerate",
    "bitsandbytes",
    "scipy",
    "pandas",
    "matplotlib",
    "tkinter",
    "_tkinter",
    "PIL",
    "cv2",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "httpx",
    "watchfiles",
    "uvloop",
    "httptools",
    "trio",
]

a = Analysis(
    [str(ROOT / "launch.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

import os

ICON_PATH = ROOT / "static" / "icons" / "neuralsim.ico"
VERSION_FILE = ROOT / "scripts" / "windows_version_info.txt"
ONEDIR = os.environ.get("NEURAL_SIM_ONEDIR", "").strip() == "1"

pyz = PYZ(a.pure)

if ONEDIR:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="Artemis",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
        icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
        version=str(VERSION_FILE) if VERSION_FILE.is_file() else None,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="Artemis",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="Artemis",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,  # Avoid UPX packing (reduces antivirus false positives & startup overhead)
        upx_exclude=[],
        runtime_tmpdir=None,
        console=True,
        icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
        version=str(VERSION_FILE) if VERSION_FILE.is_file() else None,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )

@echo off
setlocal enabledelayedexpansion

REM Build a standalone single-file Windows executable (dist\NeuralSim.exe)
REM Requires: Python 3.11+ on PATH (free, open-source tools only).

cd /d "%~dp0\.."

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Install Python 3.11+ from https://www.python.org/
    exit /b 1
)

if not exist ".venv-build\Scripts\python.exe" (
    echo [1/4] Creating build virtual environment in .venv-build ...
    python -m venv .venv-build
    if errorlevel 1 exit /b 1
)

echo [2/4] Installing runtime dependencies and PyInstaller ...
".venv-build\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv-build\Scripts\python.exe" -m pip install -r requirements.txt "pyinstaller>=6.10,<7"
if errorlevel 1 exit /b 1

echo [3/4] Building dist\NeuralSim.exe ...
".venv-build\Scripts\pyinstaller.exe" --clean --noconfirm neural_sim.spec
if errorlevel 1 exit /b 1

echo [4/4] Writing SHA-256 checksum ...
".venv-build\Scripts\python.exe" -c "import hashlib, pathlib; p = pathlib.Path('dist/NeuralSim.exe'); h = hashlib.sha256(p.read_bytes()).hexdigest(); pathlib.Path('dist/NeuralSim.exe.sha256').write_text(f'{h}  NeuralSim.exe\n', encoding='utf-8'); print(f'{h}  NeuralSim.exe ({p.stat().st_size:,} bytes)')"
if errorlevel 1 exit /b 1

echo.
echo Build complete: %CD%\dist\NeuralSim.exe
echo Double-click NeuralSim.exe to launch, or run:
echo   dist\NeuralSim.exe --no-browser --host 0.0.0.0 --port 7860
endlocal

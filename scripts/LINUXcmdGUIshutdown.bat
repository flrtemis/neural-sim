@echo off
setlocal

REM Artemis Ollama integration modes. Double-clicking without an argument retains
REM the original interactive desktop behavior; Artemis uses --start / --exit.
if /i "%~1"=="--start" goto start_ollama
if /i "%~1"=="--exit" goto exit_ollama

wsl.exe --distribution Ubuntu-24.04 --cd /home/l3ung
set /p choice="Do you want to shut down WSL? (y/n): "
if /i "%choice%"=="y" (
    call "%~dp0wslshutdown.bat"
) else (
    echo Shutdown cancelled. WSL background engine remains active.
)
pause
exit /b

:start_ollama
REM Open the user's normal interactive Ubuntu shell in a visible console. Any
REM Ollama startup configured in that distro's login environment is preserved.
wsl.exe --distribution Ubuntu-24.04 --cd /home/l3ung
exit /b %errorlevel%

:exit_ollama
call "%~dp0wslshutdown.bat"
exit /b %errorlevel%

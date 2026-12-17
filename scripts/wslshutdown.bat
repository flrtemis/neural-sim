@echo off
REM Explicit user-requested WSL shutdown path, invoked by LINUXcmdGUIshutdown.bat.
wsl.exe --shutdown
exit /b %errorlevel%

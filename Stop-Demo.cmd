@echo off
rem Double-click to stop the viewer and beam services started by Start-Demo.cmd.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1" -Stop
echo.
pause

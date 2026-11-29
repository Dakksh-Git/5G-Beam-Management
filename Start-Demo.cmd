@echo off
rem Double-click to start the live demo: the viewer (8791) and both beam services (S9 on 8000, S31 on 8001),
rem then open it as a tab in Chrome. Stop everything with Stop-Demo.cmd.
cd /d "%~dp0"
title 5G beam management demo
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1"
if errorlevel 1 (
  echo.
  echo The demo did not start. See the message above; docs\v2\DEMO_RUNBOOK.md lists the fixes.
) else (
  echo.
  echo Demo is live in Chrome. The services keep running after this window closes.
  echo If the page looks out of date, press Ctrl+F5 in Chrome.
)
echo.
pause

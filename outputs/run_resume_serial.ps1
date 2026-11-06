Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\resume_serial.log"
# 2026-11-07 03:06: an NVIDIA driver reset (nvlddmkm event 153) with 8 GPU jobs killed every CUDA process.
# Max 3 GPU jobs from now on; this chain runs the interrupted work one at a time (all resumable).
Add-Content $log "== serial resume $(Get-Date -Format s)"
& powershell -NoProfile -ExecutionPolicy Bypass -File outputs\run_s31_v2g_a.ps1
& powershell -NoProfile -ExecutionPolicy Bypass -File outputs\run_s31_v2g_b.ps1
Add-Content $log "S31_V2G_DONE $(Get-Date -Format s)"
& powershell -NoProfile -ExecutionPolicy Bypass -File outputs\run_s31_case2.ps1
Add-Content $log "S31_CASE2_DONE $(Get-Date -Format s)"
& powershell -NoProfile -ExecutionPolicy Bypass -File outputs\run_s9_v2g.ps1
Add-Content $log "RESUME_SERIAL_EXIT $(Get-Date -Format s)"

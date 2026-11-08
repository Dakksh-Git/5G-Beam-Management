# Resume E1 after the 20:59 crash (registry changed under a running process). Finished units are skipped.
Set-Location C:\5G-Beam-Management
$env:PYTHONPATH = "src;scripts"; $env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "4"
$env:BEAMMGMT_DATA_ROOT = "C:\5G-Beam-Management\data\raw"
$log = "outputs\v2\e1\logs\e1_resume.log"
Add-Content -Encoding utf8 $log "E1_RESUME_START $(Get-Date -Format s)"
& .\.venv\Scripts\python.exe scripts\v2_run_e1.py --device cuda 2>&1 | Out-File -Append -Encoding utf8 $log
Add-Content -Encoding utf8 $log "E1_EXIT $LASTEXITCODE $(Get-Date -Format s)"

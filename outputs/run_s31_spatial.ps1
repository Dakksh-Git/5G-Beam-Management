Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:CUDA_VISIBLE_DEVICES = ""
$log = "outputs\s31_spatial.log"
Add-Content $log "== S31 BM-Case1 (CPU, 4 threads) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval_spatial.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv --results outputs/crossval_s31/spatial_results.jsonl *>> $log
Add-Content $log "S31_SPATIAL_EXIT $LASTEXITCODE $(Get-Date -Format s)"

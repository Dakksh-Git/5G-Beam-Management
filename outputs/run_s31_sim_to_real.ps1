Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_sim_to_real.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
Add-Content $log "== DT31 -> S31 sim-to-real (tf_beam lstm_beam, h1 h5, 3 seeds) $(Get-Date -Format s)"
& $py scripts\sim_to_real.py *>> $log
Add-Content $log "S31_S2R_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\sim_to_real.py --summarize *>> $log

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_cross_scenario.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
Add-Content $log "== S31 cross-scenario (train S9 -> test S31; beam-only tf_beam lstm_beam, h1 h5, 3 seeds; zero-shot, flip check, fine-tune, S9 reverse-pass augmentation) $(Get-Date -Format s)"
& $py scripts\cross_scenario.py --configs tf_beam lstm_beam --horizons 1 5 --seeds 3 --reverse-aug --results outputs/crossval_s31/cross_scenario.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_xs --log-dir outputs/crossval_s31/logs_xs *>> $log
Add-Content $log "S31_XS_EXIT $LASTEXITCODE $(Get-Date -Format s)"

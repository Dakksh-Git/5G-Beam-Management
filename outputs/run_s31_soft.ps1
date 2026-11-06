Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_soft.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
Add-Content $log "== S31 soft-label CV (tau 1 dB) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py @sc --configs tf_gps tf_all tf_beam lstm_all lstm_beam --soft-tau-db 1.0 --label-suffix _soft1db --results outputs/crossval_s31/results_soft.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_SOFT_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

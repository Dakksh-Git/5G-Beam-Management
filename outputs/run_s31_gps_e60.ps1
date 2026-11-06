Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_gps_e60.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
# control for the twin fine-tune (30 twin + 30 real epochs): GPS from scratch, 60 real epochs
Add-Content $log "== S31 tf_gps 60-epoch control $(Get-Date -Format s)"
& $py scripts\crossval.py @sc --configs tf_gps --epochs 60 --label-suffix _e60 --results outputs/crossval_s31/results_e60.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_GPS_E60_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc --label-suffix _e60 --configs tf_gps --results outputs/crossval_s31/results_e60.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_e60 *>> $log
Add-Content $log "S31_GPS_E60_EXIT $LASTEXITCODE $(Get-Date -Format s)"

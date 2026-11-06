Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_v2g_a.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$img = @()
# v2 + nested cosine epoch-budget selection (10/20/40/80 on the inner split, refit on all training passes)
Add-Content $log "== S31 v2g tf_gps tf_beam lstm_beam $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @img --recipe v2 --budget-grid 10 20 40 80 --configs tf_gps tf_beam lstm_beam --label-suffix _v2g --results outputs/crossval_s31/results_v2g_a.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --log-dir outputs/crossval_s31/logs_v2 *>> $log
Add-Content $log "S31_V2G_a_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix _v2g --configs tf_gps tf_beam lstm_beam --results outputs/crossval_s31/results_v2g_a.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --out outputs/crossval_s31/rescored_v2g_a *>> $log
Add-Content $log "S31_V2G_a_EXIT $LASTEXITCODE $(Get-Date -Format s)"

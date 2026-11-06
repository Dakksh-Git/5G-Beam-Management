Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_v2g_b.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$img = @('--image-suffix-per-fold','_camprob_oof_fold')
# v2 + nested cosine epoch-budget selection (10/20/40/80 on the inner split, refit on all training passes)
Add-Content $log "== S31 v2g tf_image tf_all lstm_all $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @img --recipe v2 --budget-grid 10 20 40 80 --configs tf_image tf_all lstm_all --label-suffix _camprob_v2g --results outputs/crossval_s31/results_v2g_b.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --log-dir outputs/crossval_s31/logs_v2 *>> $log
Add-Content $log "S31_V2G_b_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix _camprob_v2g --configs tf_image tf_all lstm_all --results outputs/crossval_s31/results_v2g_b.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --out outputs/crossval_s31/rescored_v2g_b *>> $log
Add-Content $log "S31_V2G_b_EXIT $LASTEXITCODE $(Get-Date -Format s)"

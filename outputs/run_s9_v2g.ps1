Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s9_v2g.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario9','--csv-name','scenario9.csv')
$img = @('--image-suffix-per-fold','_camprob_oof_fold')
$c = @('--recipe','v2','--budget-grid','10','20','40','80','--checkpoint-dir','outputs/crossval/checkpoints_v2','--log-dir','outputs/crossval/logs_v2')
Add-Content $log "== S9 v2g $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @c --configs tf_gps tf_beam lstm_beam --label-suffix _v2g --results outputs/crossval/results_v2g_a.jsonl *>> $log
& $py scripts\rescore_checkpoints.py @sc --recipe v2 --label-suffix _v2g --configs tf_gps tf_beam lstm_beam --results outputs/crossval/results_v2g_a.jsonl --checkpoint-dir outputs/crossval/checkpoints_v2 --out outputs/crossval/rescored_v2g_a *>> $log
& $py scripts\crossval.py @sc @img @c --configs tf_image tf_all lstm_all --label-suffix _camprob_v2g --results outputs/crossval/results_v2g_b.jsonl *>> $log
& $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix _camprob_v2g --configs tf_image tf_all lstm_all --results outputs/crossval/results_v2g_b.jsonl --checkpoint-dir outputs/crossval/checkpoints_v2 --out outputs/crossval/rescored_v2g_b *>> $log
Add-Content $log "S9_V2G_EXIT $LASTEXITCODE $(Get-Date -Format s)"

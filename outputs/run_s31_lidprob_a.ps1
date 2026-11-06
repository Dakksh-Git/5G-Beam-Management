Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_lidprob_a.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
Add-Content $log "== S31 CV lidprob (LiDAR-only, beam+GPS+LiDAR) $(Get-Date -Format s)"
& $py scripts\crossval.py @sc --image-suffix-per-fold _lidprob_oof_fold --label-suffix _lidprob --configs tf_image tf_all --results outputs/crossval_s31/results_lidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_LIDPROB_A_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _lidprob_oof_fold --label-suffix _lidprob --configs tf_image tf_all --results outputs/crossval_s31/results_lidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_lidprob *>> $log
Add-Content $log "S31_LIDPROB_A_EXIT $LASTEXITCODE $(Get-Date -Format s)"

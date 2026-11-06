Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_lidprob_b.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
Add-Content $log "== S31 CV lidprob (camera+LiDAR log-probs) $(Get-Date -Format s)"
& $py scripts\crossval.py @sc --image-suffix-per-fold _camlidprob_oof_fold --label-suffix _camlidprob --configs tf_all tf_image lstm_all --results outputs/crossval_s31/results_camlidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_LIDPROB_B_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _camlidprob_oof_fold --label-suffix _camlidprob --configs tf_all tf_image lstm_all --results outputs/crossval_s31/results_camlidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_camlidprob *>> $log
Add-Content $log "S31_LIDPROB_B_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_camprob_lidar.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
Add-Content $log "== S31 crossval camprob + LiDAR $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py @sc --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --configs tf_all_lidar tf_image_lidar --results outputs/crossval_s31/results_camprob_lidar.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_CAMPROB_LIDAR_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --results outputs/crossval_s31/results_camprob_lidar.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_camprob_lidar *>> $log
Add-Content $log "S31_CAMPROB_LIDAR_RESCORE_EXIT $LASTEXITCODE $(Get-Date -Format s)"

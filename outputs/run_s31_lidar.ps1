Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_lidar.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
# Wait for the S31 image fine-tunes to finish: LiDAR CV beside them doubles their epoch time.
# Read errors (file busy) must never end the wait early, hence try/catch and an explicit flag.
$ready = $false
while (-not $ready) {
    try { $ready = ((Get-Content outputs\s31_camera_chain.log -Raw -ErrorAction Stop) -replace "`0", "") -match "S31_OOF_FT_EXIT" } catch { $ready = $false }
    if (-not $ready) { Start-Sleep -Seconds 60 }
}
Add-Content $log "== S31 LiDAR CV (polar BEV residual maps, frozen camera) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py @sc --configs tf_lidar lstm_lidar tf_beam_lidar tf_all_lidar lstm_all_lidar tf_image_lidar --results outputs/crossval_s31/results_lidar.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_LIDAR_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

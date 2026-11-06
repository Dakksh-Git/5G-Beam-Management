Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_lidprob_chain.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"

# 1. cross-fitted LiDAR log-probs (small CNN, ~15 min; light enough to share the GPU)
Add-Content $log "== S31 LiDAR cross-fitted log-probs $(Get-Date -Format s)"
Push-Location scripts
& $py make_lidarprob_features.py --scenario-dir ../data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv --cache-dir ../data/processed/deepsense6g --ckpt-dir ../outputs/crossval_s31/lidprob_ckpt --log ../outputs/crossval_s31/lidprob_oof.jsonl *>> ..\$log
Add-Content ..\$log "S31_LIDPROB_BUILD_EXIT $LASTEXITCODE $(Get-Date -Format s)"
Pop-Location

# 2. leakage probe: the gap (B - held-out) must be about 0, as for camprob
& $py scripts\probe_image_features.py @sc --variants _lidprob_oof_fold _camprob_oof_fold *> outputs\probe_s31_lidprob.log
Add-Content $log "S31_LIDPROB_PROBE_EXIT $LASTEXITCODE $(Get-Date -Format s)"

# 3. wait for the camprob + LiDAR-map CV (and its rescoring) to free the GPU
$ready = $false
while (-not $ready) {
    try { $ready = ((Get-Content outputs\s31_camprob_lidar.log -Raw -ErrorAction Stop) -replace "`0", "") -match "S31_CAMPROB_LIDAR_RESCORE_EXIT" } catch { $ready = $false }
    if (-not $ready) { Start-Sleep -Seconds 60 }
}

# 4. CV: LiDAR-only, beam+GPS+LiDAR, and camera+LiDAR (both cross-fitted)
$common = @('--results','outputs/crossval_s31/results_lidprob.jsonl','--checkpoint-dir','outputs/crossval_s31/checkpoints','--log-dir','outputs/crossval_s31/logs')
Add-Content $log "== S31 CV lidprob $(Get-Date -Format s)"
& $py scripts\crossval.py @sc --image-suffix-per-fold _lidprob_oof_fold --label-suffix _lidprob --configs tf_image tf_all @common *>> $log
Add-Content $log "S31_LIDPROB_CV1_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\crossval.py @sc --image-suffix-per-fold _camlidprob_oof_fold --label-suffix _camlidprob --configs tf_all tf_image lstm_all @common *>> $log
Add-Content $log "S31_LIDPROB_CV2_EXIT $LASTEXITCODE $(Get-Date -Format s)"

# 5. rescore both (dB loss with the S31 floor, link-frame stratum)
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _lidprob_oof_fold --label-suffix _lidprob --configs tf_image tf_all --results outputs/crossval_s31/results_lidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_lidprob *>> $log
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _camlidprob_oof_fold --label-suffix _camlidprob --configs tf_all tf_image lstm_all --results outputs/crossval_s31/results_lidprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_camlidprob *>> $log
Add-Content $log "S31_LIDPROB_CHAIN_EXIT $LASTEXITCODE $(Get-Date -Format s)"

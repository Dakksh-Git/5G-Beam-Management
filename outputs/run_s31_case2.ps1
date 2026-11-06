Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_case2.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$out = @('--results','outputs/crossval_s31/case2_results.jsonl','--checkpoint-dir','outputs/crossval_s31/checkpoints_case2','--log-dir','outputs/crossval_s31/logs_case2')
$img = @('--image-suffix-per-fold','_camprob_oof_fold')

# BM-Case2 (docs/AUDIT_20261106.md finding 8): Set B L1-RSRP history instead of the true past best beams.
# Protocol v2: 5 folds x 3 seeds, early stopping on an inner 15% pass split, grad clip 1.0, pre-LN + token norm.
# Resumable: finished (config, horizon, fold, seed) lines in case2_results.jsonl are skipped.
foreach ($k in 8, 16) {
    Add-Content $log "== S31 case2 K=$k inputs rsrp rsrp_gps rsrp_gps_cam h1 h5 $(Get-Date -Format s)"
    & $py scripts\crossval_case2.py @sc @out @img --sizes $k --inputs rsrp rsrp_gps rsrp_gps_cam --horizons 1 5 *>> $log
    Add-Content $log "S31_CASE2_K${k}_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}

# closed-loop table (Set B + top-M, M = 1, 2, 4) vs baselines and the earlier true-history overhead files
Add-Content $log "== S31 case2 closed-loop summary $(Get-Date -Format s)"
& $py scripts\crossval_case2.py @out --summarize --closed-loop-out outputs/crossval_s31/case2_closed_loop.json --compare outputs/crossval_s31/overhead_base.json outputs/crossval_s31/overhead_camprob.json *>> $log
Add-Content $log "S31_CASE2_EXIT $LASTEXITCODE $(Get-Date -Format s)"

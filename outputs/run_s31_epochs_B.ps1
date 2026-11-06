Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_epochs_B.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
while (-not (((Get-Content outputs/s31_s2r_e60.log -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match "S31_S2R_E60_EXIT")) { Start-Sleep -Seconds 60 }
# epoch-budget check: tf_gps gained +1.3 pts from 30 -> 60 epochs; does the S31 ranking hold?
foreach ($run in @(@("tf_image","_camprob_oof_fold","_camprob_e60",60), @("lstm_all","_camprob_oof_fold","_camprob_e60",60), @("tf_gps","","_e120",120))) {
    $cfg, $img, $lab, $ep = $run
    $imgArg = @(); if ($img) { $imgArg = @('--image-suffix-per-fold', $img) }
    Add-Content $log "== $cfg$lab $ep epochs $(Get-Date -Format s)"
    & $py scripts\crossval.py @sc @imgArg --configs $cfg --epochs $ep --label-suffix $lab --results outputs/crossval_s31/results_epochs_B.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
    & $py scripts\rescore_checkpoints.py @sc @imgArg --label-suffix $lab --configs $cfg --results outputs/crossval_s31/results_epochs_B.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out "outputs/crossval_s31/rescored_$cfg$lab" *>> $log
    Add-Content $log "RUN_DONE $cfg$lab $LASTEXITCODE $(Get-Date -Format s)"
}
Add-Content $log "S31_EPOCHS_B_EXIT $(Get-Date -Format s)"

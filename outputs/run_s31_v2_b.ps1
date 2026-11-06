Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_v2_b.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$img = @('--image-suffix-per-fold','_camprob_oof_fold')
while (-not (((Get-Content outputs/s31_epochs_A.log -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match "S31_EPOCHS_A_EXIT")) { Start-Sleep -Seconds 60 }
# protocol v2 (docs/AUDIT_20261106.md): early stopping on an inner pass split, causal geometry GPS, pre-LN
Add-Content $log "== S31 v2 tf_all tf_image lstm_all tf_beam_image $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @img --recipe v2 --configs tf_all tf_image lstm_all tf_beam_image --label-suffix _camprob_v2 --results outputs/crossval_s31/results_v2_b.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --log-dir outputs/crossval_s31/logs_v2 *>> $log
Add-Content $log "S31_V2_b_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix _camprob_v2 --configs tf_all tf_image lstm_all tf_beam_image --results outputs/crossval_s31/results_v2_b.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints_v2 --out outputs/crossval_s31/rescored_v2_b *>> $log
Add-Content $log "S31_V2_b_EXIT $LASTEXITCODE $(Get-Date -Format s)"

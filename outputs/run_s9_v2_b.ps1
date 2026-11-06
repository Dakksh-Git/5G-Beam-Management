Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s9_v2_b.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario9','--csv-name','scenario9.csv')
$img = @('--image-suffix-per-fold','_camprob_oof_fold')
# protocol v2 on Scenario 9 (the S9 camera claim was made against the v1, badly scaled GPS model)
Add-Content $log "== S9 v2 tf_all tf_image lstm_all tf_beam_image $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @img --recipe v2 --configs tf_all tf_image lstm_all tf_beam_image --label-suffix _camprob_v2 --results outputs/crossval/results_recipe2_b.jsonl --checkpoint-dir outputs/crossval/checkpoints_v2 --log-dir outputs/crossval/logs_v2 *>> $log
Add-Content $log "S9_V2_b_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix _camprob_v2 --configs tf_all tf_image lstm_all tf_beam_image --results outputs/crossval/results_recipe2_b.jsonl --checkpoint-dir outputs/crossval/checkpoints_v2 --out outputs/crossval/rescored_recipe2_b *>> $log
Add-Content $log "S9_V2_b_EXIT $LASTEXITCODE $(Get-Date -Format s)"

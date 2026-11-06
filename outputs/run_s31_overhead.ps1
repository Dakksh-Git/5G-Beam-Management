Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"
$log = "outputs\s31_overhead.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv','--checkpoints','outputs/crossval_s31/checkpoints','--link-db','3')
Add-Content $log "== S31 overhead curves $(Get-Date -Format s)"
& $py scripts\overhead_curve.py @sc --configs tf_gps tf_beam tf_all lstm_all --out outputs/crossval_s31/overhead_base.json *>> $log
& $py scripts\overhead_curve.py @sc --configs tf_all tf_image lstm_all --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --out outputs/crossval_s31/overhead_camprob.json *>> $log
& $py scripts\overhead_curve.py @sc --configs tf_all --image-suffix-per-fold _camlidprob_oof_fold --label-suffix _camlidprob --out outputs/crossval_s31/overhead_camlidprob.json *>> $log
Add-Content $log "S31_OVERHEAD_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_v2_ablate.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv','--image-suffix-per-fold','_camprob_oof_fold')
$c = @('--checkpoint-dir','outputs/crossval_s31/checkpoints_v2','--log-dir','outputs/crossval_s31/logs_v2','--configs','tf_image')
# camera-only fell 48.1 -> 46.4 under v2: v2 training with the v1 architecture, and v1 training with the v2 architecture
Add-Content $log "== tf_image camprob ablations $(Get-Date -Format s)"
& $py scripts\crossval.py @sc @c --recipe v2 --arch v1 --label-suffix _camprob_v2trainv1arch --results outputs/crossval_s31/results_v2_ablate.jsonl *>> $log
& $py scripts\crossval.py @sc @c --recipe v1 --arch v2 --label-suffix _camprob_v1trainv2arch --results outputs/crossval_s31/results_v2_ablate.jsonl *>> $log
Add-Content $log "S31_V2_ABLATE_EXIT $LASTEXITCODE $(Get-Date -Format s)"

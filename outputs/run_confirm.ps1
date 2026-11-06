Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\confirm.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# Pre-registered confirmatory runs (docs/PREREGISTRATION_S32_S34.md): frozen v2g recipe on the untouched
# S32, S33, S34. One GPU slot: starts when the serial resume chain ends (max 3 GPU jobs).
function Wait-Marker($file, $marker) {
    while (-not (((Get-Content $file -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match $marker)) { Start-Sleep -Seconds 120 }
}
Wait-Marker "outputs/resume_serial.log" "RESUME_SERIAL_EXIT"
# S31 BM-Case2 K = 16 per-frame files (re-scored from checkpoints) for the pass-level tables
& $py scripts\crossval_case2.py --sizes 16 --frames-dir outputs/crossval_s31/frames_case2 --compare *>> $log
Add-Content $log "S31_CASE2_FRAMES_EXIT $LASTEXITCODE $(Get-Date -Format s)"
$scen = @{ '32' = 'scenario32_dev.csv'; '33' = 'scenario33_dev.csv'; '34' = 'scenario34.csv' }
$grid = @('--recipe','v2','--budget-grid','5','10','20','40','80')
function Part($n, $part) {
    $sc = @('--scenario-dir',"data/raw/deepsense6g/scenario$n",'--csv-name',$scen[$n])
    $d = "outputs/crossval_s$n"
    if ($part -eq 'a') { $cfg = @('tf_gps','tf_beam','lstm_beam'); $suf = '_conf'; $img = @() }
    else { $cfg = @('tf_image','tf_all','lstm_all'); $suf = '_camprob_conf'; $img = @('--image-suffix-per-fold','_camprob_oof_fold') }
    Add-Content $log "== S$n part $part $(Get-Date -Format s)"
    & $py scripts\crossval.py @sc @img @grid --configs @cfg --label-suffix $suf --results "$d/results_conf_$part.jsonl" --checkpoint-dir "$d/checkpoints_conf" --log-dir "$d/logs_conf" *>> $log
    Add-Content $log "S${n}_CONF_${part}_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\rescore_checkpoints.py @sc @img --recipe v2 --label-suffix $suf --configs @cfg --results "$d/results_conf_$part.jsonl" --checkpoint-dir "$d/checkpoints_conf" --out "$d/rescored_conf_$part" *>> $log
    Add-Content $log "S${n}_CONF_${part}_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
function CameraParts($n) {
    $sc = @('--scenario-dir',"data/raw/deepsense6g/scenario$n",'--csv-name',$scen[$n])
    $d = "outputs/crossval_s$n"
    Part $n 'b'
    Add-Content $log "== S$n BM-Case2 $(Get-Date -Format s)"
    & $py scripts\crossval_case2.py @sc --results "$d/case2_results.jsonl" --checkpoint-dir "$d/checkpoints_case2" --log-dir "$d/logs_case2" --sizes 8 16 --inputs rsrp rsrp_gps rsrp_gps_cam --horizons 1 5 --frames-dir "$d/frames_case2" --closed-loop-out "$d/case2_closed_loop.json" --compare *>> $log
    Add-Content $log "S${n}_CASE2_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\confirmatory_analysis.py --scenario $n *>> $log
    Add-Content $log "S${n}_ANALYSIS_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
# beam/GPS models need no camera features: all three scenarios first
foreach ($n in '34','33','32') { Part $n 'a' }
Wait-Marker "outputs/s3234_camera.log" "S34_CAMPROB_EXIT 0"
CameraParts '34'
Wait-Marker "outputs/s3234_camera.log" "S33_CAMPROB_EXIT 0"
CameraParts '33'
Wait-Marker "outputs/s32_camera.log" "S32_CAMPROB_EXIT 0"
# run_s3234_camera.ps1 rewrites S32's features when it reaches S32; wait for it so no file is read mid-write
Wait-Marker "outputs/s3234_camera.log" "S3234_CAMERA_EXIT"
CameraParts '32'
& $py scripts\confirmatory_analysis.py --combine 32 33 34 *>> $log
Add-Content $log "CONFIRM_EXIT $LASTEXITCODE $(Get-Date -Format s)"

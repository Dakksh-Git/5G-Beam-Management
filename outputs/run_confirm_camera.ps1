Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\confirm.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# Camera half of run_confirm.ps1 (part a for 34/33/32 already finished in that script, which was stopped
# while idle). Same commands and settings; only the order changes: each scenario runs as soon as its
# camera features exist (S34, then S32, then S33) instead of the fixed order 34 -> 33 -> 32.
$scen = @{ '32' = 'scenario32_dev.csv'; '33' = 'scenario33_dev.csv'; '34' = 'scenario34.csv' }
$grid = @('--recipe','v2','--budget-grid','5','10','20','40','80')
function LogText($file) { ((Get-Content $file -Raw -ErrorAction SilentlyContinue) -replace "`0", "") }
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
    Get-FileHash "data/processed/deepsense6g/scenario${n}_resnet18_w16_camprob*_oof_fold*.npy" | ForEach-Object { "$($_.Hash) $(Split-Path $_.Path -Leaf)" } | Set-Content "$d/camprob_hashes_used.txt"
    Part $n 'b'
    Add-Content $log "== S$n BM-Case2 $(Get-Date -Format s)"
    & $py scripts\crossval_case2.py @sc --results "$d/case2_results.jsonl" --checkpoint-dir "$d/checkpoints_case2" --log-dir "$d/logs_case2" --sizes 8 16 --inputs rsrp rsrp_gps rsrp_gps_cam --horizons 1 5 --frames-dir "$d/frames_case2" --closed-loop-out "$d/case2_closed_loop.json" --compare *>> $log
    Add-Content $log "S${n}_CASE2_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\confirmatory_analysis.py --scenario $n *>> $log
    Add-Content $log "S${n}_ANALYSIS_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
function Ready($n) {
    $big = LogText "outputs/s3234_camera.log"
    if ($n -ne '32') { return $big -match "S${n}_CAMPROB_EXIT 0" }
    # run_s3234_camera.ps1 re-derives S32's features (identical numpy output) when it reaches S32:
    # start S32 only before that chain reaches S32 or after it has finished, never while it writes
    return ((LogText "outputs/s32_camera.log") -match "S32_CAMPROB_EXIT 0") -and ((-not ($big -match "== S32 inner fine-tunes")) -or ($big -match "S3234_CAMERA_EXIT"))
}
Add-Content $log "== camera parts, reordered (run_confirm_camera.ps1) $(Get-Date -Format s)"
$todo = [System.Collections.ArrayList]@('34','32','33')
while ($todo.Count -gt 0) {
    $next = $todo | Where-Object { Ready $_ } | Select-Object -First 1
    if ($next) { CameraParts $next; $todo.Remove($next) } else { Start-Sleep -Seconds 120 }
}
& $py scripts\confirmatory_analysis.py --combine 32 33 34 *>> $log
Add-Content $log "CONFIRM_EXIT $LASTEXITCODE $(Get-Date -Format s)"
# S32 features were rewritten by run_s3234_camera.ps1 after use: check they are byte-identical
while (-not ((LogText "outputs/s3234_camera.log") -match "S3234_CAMERA_EXIT")) { Start-Sleep -Seconds 120 }
$now = Get-FileHash "data/processed/deepsense6g/scenario32_resnet18_w16_camprob*_oof_fold*.npy" | ForEach-Object { "$($_.Hash) $(Split-Path $_.Path -Leaf)" }
$same = ((Get-Content "outputs/crossval_s32/camprob_hashes_used.txt") -join "`n") -eq ($now -join "`n")
Add-Content $log "S32_CAMPROB_REWRITE_IDENTICAL $same $(Get-Date -Format s)"

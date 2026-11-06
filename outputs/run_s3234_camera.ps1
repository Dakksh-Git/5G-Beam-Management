Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\s3234_camera.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# wait for the S9 v2 chains (commit memory hit 1.3 GB with 8 jobs)
while (-not ((((Get-Content outputs/s9_v2_a.log -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match "S9_V2_a_EXIT") -and (((Get-Content outputs/s9_v2_b.log -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match "S9_V2_b_EXIT"))) { Start-Sleep -Seconds 120 }
# confirmatory scenarios: cross-fitted camera log-probs (same pipeline as S31), recipe-independent
foreach ($s in @(@('34','scenario34.csv'), @('33','scenario33_dev.csv'), @('32','scenario32_dev.csv'))) {
    $n, $csv = $s
    $sc = @('--scenario-dir',"data/raw/deepsense6g/scenario$n",'--csv-name',$csv)
    Add-Content $log "== S$n inner fine-tunes $(Get-Date -Format s)"
    & $py scripts\finetune_image_backbone_oof.py @sc --logits-only --num-workers 2 --ckpt-dir "outputs/crossval_s$n/oof_ckpt" --log "outputs/crossval_s$n/finetune_oof.jsonl" *>> $log
    Add-Content $log "S${n}_OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\make_camprob_features.py @sc --ckpt-dir "outputs/crossval_s$n/oof_ckpt" *>> $log
    Add-Content $log "S${n}_CAMPROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\probe_image_features.py @sc --variants _camprob_oof_fold _camprobm_oof_fold *> "outputs\probe_s${n}_camprob.log"
    Add-Content $log "S${n}_PROBE_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
Add-Content $log "S3234_CAMERA_EXIT $(Get-Date -Format s)"


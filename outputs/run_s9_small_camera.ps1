Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\s9_small.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# Exploratory S9 small-data camera test: cross-fitted camera fine-tune on N training passes per fold
# (N = 12 ~ S32, 25 ~ S34, 50), same settings as the confirmatory camera. ONE image fine-tune at a time.
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario9','--csv-name','scenario9.csv')
foreach ($n in @('12','25','50')) {
    $d = "outputs/s9_small/n$n"
    Add-Content $log "== S9 n$n inner fine-tunes $(Get-Date -Format s)"
    & $py scripts\finetune_image_backbone_oof.py @sc --logits-only --num-workers 2 --train-passes $n --feature-tag "_n$n" --ckpt-dir "$d/oof_ckpt" --log "$d/finetune_oof.jsonl" *>> $log
    Add-Content $log "S9N${n}_OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\make_camprob_features.py @sc --train-passes $n --feature-tag "_n$n" --ckpt-dir "$d/oof_ckpt" *>> $log
    Add-Content $log "S9N${n}_CAMPROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
Add-Content $log "S9_SMALL_CAMERA_EXIT $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s32_camera.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# S32 camera cross-fitting in parallel with run_s3234_camera.ps1 (which does S34 -> S33 -> S32 and
# skips finished inner runs, so it only re-derives S32's features when it gets there, ~a day later).
# Takes the GPU slot of the DT31 v2 run (max 3 GPU jobs), then re-runs that launcher to fill the
# arms lost in the 03:06 driver reset (sim_to_real.py resumes).
while (-not (((Get-Content outputs/s31_s2r_v2.log -Raw -ErrorAction SilentlyContinue) -replace "`0", "") -match "S31_S2R_V2_EXIT")) { Start-Sleep -Seconds 120 }
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario32','--csv-name','scenario32_dev.csv')
Add-Content $log "== S32 inner fine-tunes $(Get-Date -Format s)"
& $py scripts\finetune_image_backbone_oof.py @sc --logits-only --num-workers 2 --ckpt-dir "outputs/crossval_s32/oof_ckpt" --log "outputs/crossval_s32/finetune_oof.jsonl" *>> $log
Add-Content $log "S32_OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\make_camprob_features.py @sc --ckpt-dir "outputs/crossval_s32/oof_ckpt" *>> $log
Add-Content $log "S32_CAMPROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
Add-Content $log "== DT31 v2 fill-in $(Get-Date -Format s)"
& powershell -NoProfile -ExecutionPolicy Bypass -File outputs\run_s31_s2r_v2.ps1
Add-Content $log "S32_CAMERA_CHAIN_EXIT $(Get-Date -Format s)"

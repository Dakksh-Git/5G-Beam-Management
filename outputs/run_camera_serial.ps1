Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# Camera cross-fitting one scenario at a time: two 960x540 ResNet-18 fine-tunes overflow the 8 GB of VRAM
# (WDDM paged 3-6 GB/s over PCIe at 31 W). run_s3234_camera.ps1 finishes S34 (fine-tune, features,
# probe); this script then stops it as it starts S33 (nothing of S33 is saved yet) and runs S32 (resumes
# its finished inner runs) and then S33, with the same commands and the same log markers that
# run_confirm_camera.ps1 waits for. "== S32 inner fine-tunes" never goes to s3234_camera.log.
function LogText($file) { ((Get-Content $file -Raw -ErrorAction SilentlyContinue) -replace "`0", "") }
$big = "outputs\s3234_camera.log"
while (-not ((LogText $big) -match "S34_PROBE_EXIT")) { Start-Sleep -Seconds 5 }
$chain = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_s3234_camera\.ps1' }
foreach ($c in $chain) { taskkill /PID $c.ProcessId /T /F | Out-Null }
Add-Content $big "run_s3234_camera.ps1 stopped at the start of S33; S32 then S33 continue in run_camera_serial.ps1 $(Get-Date -Format s)"
function Camera($n, $csv, $log, $header) {
    $sc = @('--scenario-dir',"data/raw/deepsense6g/scenario$n",'--csv-name',$csv)
    Add-Content $log "$header $(Get-Date -Format s)"
    & $py scripts\finetune_image_backbone_oof.py @sc --logits-only --num-workers 2 --ckpt-dir "outputs/crossval_s$n/oof_ckpt" --log "outputs/crossval_s$n/finetune_oof.jsonl" *>> $log
    Add-Content $log "S${n}_OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\make_camprob_features.py @sc --ckpt-dir "outputs/crossval_s$n/oof_ckpt" *>> $log
    Add-Content $log "S${n}_CAMPROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\probe_image_features.py @sc --variants _camprob_oof_fold _camprobm_oof_fold *> "outputs\probe_s${n}_camprob.log"
    Add-Content $log "S${n}_PROBE_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
Camera '32' 'scenario32_dev.csv' 'outputs\s32_camera.log' '== S32 inner fine-tunes (resumed, serial)'
Camera '33' 'scenario33_dev.csv' $big '== S33 inner fine-tunes'
Add-Content $big "S3234_CAMERA_EXIT $(Get-Date -Format s)"

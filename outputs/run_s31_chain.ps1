Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\s31_chain.log"
Add-Content $log "S31 chain queued $(Get-Date -Format s); waiting for OOF_CV_EXIT and S31 radar extraction"
while (-not ((Test-Path outputs\oof_chain.log) -and (Select-String -Path outputs\oof_chain.log -Pattern "OOF_CV_EXIT|OOF_FT_EXIT [1-9]" -Quiet))) { Start-Sleep -Seconds 60 }
while (-not ((Test-Path outputs\extract_radar_s31.log) -and (Select-String -Path outputs\extract_radar_s31.log -Pattern "EXIT 0" -Quiet))) { Start-Sleep -Seconds 60 }

Add-Content $log "== S31 frozen image features $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\extract_image_features.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv *>> $log
Add-Content $log "S31_IMG_EXIT $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { exit 1 }

Add-Content $log "== S31 crossval $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv `
    --results outputs/crossval_s31/results.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs `
    --configs lstm_beam tf_beam tf_gps lstm_image tf_image tf_beam_image lstm_all tf_all lstm_radar tf_radar tf_beam_radar tf_all_radar lstm_all_radar *>> $log
Add-Content $log "S31_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path outputs\crossval_radar_run.log -Pattern "RADAR_CV_EXIT" -Quiet)) { Start-Sleep -Seconds 60 }
& .venv\Scripts\python.exe scripts\crossval.py --configs tf_beam lstm_beam tf_all lstm_all --soft-tau-db 1.0 --label-suffix _soft1db *> outputs\crossval_soft_run.log
Add-Content outputs\crossval_soft_run.log "SOFT_CV_EXIT $LASTEXITCODE"

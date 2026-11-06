Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\oof_chain.log"
Add-Content $log "OOF chain queued $(Get-Date -Format s); waiting for SOFT_CV_EXIT"
while (-not ((Test-Path outputs\crossval_soft_run.log) -and (Select-String -Path outputs\crossval_soft_run.log -Pattern "SOFT_CV_EXIT" -Quiet))) { Start-Sleep -Seconds 60 }

Add-Content $log "== finetune_image_backbone_oof start $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\finetune_image_backbone_oof.py *>> $log
Add-Content $log "OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
if ($LASTEXITCODE -ne 0) { exit 1 }

Add-Content $log "== probe start $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\probe_image_features.py --variants _ft_fold _oof_fold *> outputs\probe_oof.log
Add-Content $log "PROBE_EXIT $LASTEXITCODE"

Add-Content $log "== crossval (oof features) start $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _oof_fold --label-suffix _oof --configs lstm_image tf_image tf_beam_image lstm_all tf_all lstm_all_radar tf_all_radar *>> $log
Add-Content $log "OOF_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

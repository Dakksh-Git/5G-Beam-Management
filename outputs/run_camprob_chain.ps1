Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\camprob_chain.log"
Add-Content $log "requeued $(Get-Date -Format s): camprob only (camprobm now runs in parallel, outputs/camprobm_chain.log); waiting for S31_CV_EXIT"
while (-not (Select-String -Path outputs\s31_chain.log -Pattern "S31_CV_EXIT" -Quiet)) { Start-Sleep 30 }
Add-Content $log "== crossval camprob (mean of inner backbones on validation) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --configs lstm_image tf_image tf_beam_image lstm_all tf_all lstm_all_radar tf_all_radar *>> $log
Add-Content $log "CAMPROB_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\camprob_a.log"
Add-Content $log "queued $(Get-Date -Format s); waiting for S31_CV_EXIT"
while (-not (Select-String -Path outputs\s31_chain.log -Pattern "S31_CV_EXIT" -Quiet)) { Start-Sleep 20 }
Add-Content $log "== crossval camprob half A $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --configs lstm_image tf_image tf_beam_image lstm_all --results outputs/crossval/results_camprob_a.jsonl *>> $log
Add-Content $log "CAMPROB_A_EXIT $LASTEXITCODE $(Get-Date -Format s)"

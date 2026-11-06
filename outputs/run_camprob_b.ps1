Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\camprob_b.log"
Add-Content $log "queued $(Get-Date -Format s); waiting for CAMPROBM_CV_EXIT"
while (-not (Select-String -Path outputs\camprobm_chain.log -Pattern "CAMPROBM_CV_EXIT" -Quiet -Encoding Unicode) -and -not (Select-String -Path outputs\camprobm_chain.log -Pattern "CAMPROBM_CV_EXIT" -Quiet)) { Start-Sleep 20 }
Add-Content $log "== crossval camprob half B $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --configs tf_all lstm_all_radar tf_all_radar --results outputs/crossval/results_camprob_b.jsonl *>> $log
Add-Content $log "CAMPROB_B_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\camprobm_chain.log"
Add-Content $log "== crossval camprobm (pass-matched inner backbone on validation), parallel run, own results file $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _camprobm_oof_fold --label-suffix _camprobm --configs lstm_image tf_image tf_all --results outputs/crossval/results_camprobm.jsonl *>> $log
Add-Content $log "CAMPROBM_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\oof_chain.log"
$s31 = "outputs\s31_chain.log"
# Resume after the 23:02 hang (WinError 1455: commit limit hit while a DataLoader worker loaded CUDA).
# Finished inner runs in outputs/crossval/oof_ckpt are skipped. 4 workers instead of 6 to cut commit.

Add-Content $log "== RESUME finetune_image_backbone_oof (num-workers 4) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\finetune_image_backbone_oof.py --num-workers 4 *>> $log
Add-Content $log "OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
if ($LASTEXITCODE -ne 0) { Add-Content $s31 "not started: OOF fine-tune failed $(Get-Date -Format s)"; exit 1 }

Add-Content $log "== probe start $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\probe_image_features.py --variants _ft_fold _oof_fold *> outputs\probe_oof.log
Add-Content $log "PROBE_EXIT $LASTEXITCODE"

Add-Content $log "== crossval (oof features) start $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --image-suffix-per-fold _oof_fold --label-suffix _oof --configs lstm_image tf_image tf_beam_image lstm_all tf_all lstm_all_radar tf_all_radar *>> $log
Add-Content $log "OOF_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Add-Content $s31 "== S31 frozen image features $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\extract_image_features.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv *>> $s31
Add-Content $s31 "S31_IMG_EXIT $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { exit 1 }

Add-Content $s31 "== S31 crossval $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv `
    --results outputs/crossval_s31/results.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs `
    --configs lstm_beam tf_beam tf_gps lstm_image tf_image tf_beam_image lstm_all tf_all lstm_radar tf_radar tf_beam_radar tf_all_radar lstm_all_radar *>> $s31
Add-Content $s31 "S31_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"
$log = "outputs\s31_camera_chain.log"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
Add-Content $log "== S31 inner fine-tunes (logits only, 4 workers) $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\finetune_image_backbone_oof.py @sc --logits-only --num-workers 4 --ckpt-dir outputs/crossval_s31/oof_ckpt --log outputs/crossval_s31/finetune_oof.jsonl *>> $log
Add-Content $log "S31_OOF_FT_EXIT $LASTEXITCODE $(Get-Date -Format s)"
if ($LASTEXITCODE -ne 0) { exit 1 }
& .venv\Scripts\python.exe scripts\make_camprob_features.py @sc --ckpt-dir outputs/crossval_s31/oof_ckpt *>> $log
Add-Content $log "S31_CAMPROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
if ($LASTEXITCODE -ne 0) { exit 1 }
& .venv\Scripts\python.exe scripts\probe_image_features.py @sc --variants _camprob_oof_fold _camprobm_oof_fold *> outputs\probe_s31_camprob.log
Add-Content $log "S31_PROBE_EXIT $LASTEXITCODE $(Get-Date -Format s)"
Add-Content $log "== S31 crossval camprob $(Get-Date -Format s)"
& .venv\Scripts\python.exe scripts\crossval.py @sc --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob --configs tf_image tf_beam_image lstm_all tf_all lstm_image tf_all_radar --results outputs/crossval_s31/results_camprob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --log-dir outputs/crossval_s31/logs *>> $log
Add-Content $log "S31_CAMPROB_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"

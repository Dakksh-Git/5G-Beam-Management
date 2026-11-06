Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_lidar2.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$sc = @('--scenario-dir','data/raw/deepsense6g/scenario31','--csv-name','scenario31_dev.csv')
$maps = "data/processed/deepsense6g/scenario31_lidar2_sector132-245_a160_r64.npy"
# LiDAR v2 (handoff 11t): beam field of view only (beam 0 at -120.5 deg, -1.62 deg/beam, +-5 deg margin),
# 0.71 deg azimuth bins (sensor native ~0.35-0.7), 0.75 m x 48 m range (vehicle invisible past ~42 m),
# ground cut at z > -0.6 (ground at -0.92), two channels: log1p(count) and background residual.
Add-Content $log "== S31 LiDAR v2 maps $(Get-Date -Format s)"
& $py scripts\extract_lidar_features.py @sc --sector 132 245 --angle-bins 160 --range-bins 64 --range-m 48 --z-min -0.6 --two-channel --out $maps *>> $log
Add-Content $log "S31_LIDAR2_MAPS_EXIT $LASTEXITCODE $(Get-Date -Format s)"
Push-Location scripts
& $py make_lidarprob_features.py --scenario-dir ../data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv --cache-dir ../data/processed/deepsense6g --maps ../$maps --out-tag lid2 --ckpt-dir ../outputs/crossval_s31/lid2prob_ckpt --log ../outputs/crossval_s31/lid2prob_oof.jsonl *>> ..\$log
Add-Content ..\$log "S31_LIDAR2_PROB_EXIT $LASTEXITCODE $(Get-Date -Format s)"
Pop-Location
& $py scripts\probe_image_features.py @sc --variants _lid2prob_oof_fold _lidprob_oof_fold *> outputs\probe_s31_lid2prob.log
Add-Content $log "S31_LIDAR2_PROBE_EXIT $LASTEXITCODE $(Get-Date -Format s)"
$common = @('--checkpoint-dir','outputs/crossval_s31/checkpoints','--log-dir','outputs/crossval_s31/logs')
& $py scripts\crossval.py @sc --image-suffix-per-fold _lid2prob_oof_fold --label-suffix _lid2prob --configs tf_image --results outputs/crossval_s31/results_lid2prob.jsonl @common *>> $log
& $py scripts\crossval.py @sc --image-suffix-per-fold _camlid2prob_oof_fold --label-suffix _camlid2prob --configs tf_all --results outputs/crossval_s31/results_camlid2prob.jsonl @common *>> $log
Add-Content $log "S31_LIDAR2_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _lid2prob_oof_fold --label-suffix _lid2prob --configs tf_image --results outputs/crossval_s31/results_lid2prob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_lid2prob *>> $log
& $py scripts\rescore_checkpoints.py @sc --image-suffix-per-fold _camlid2prob_oof_fold --label-suffix _camlid2prob --configs tf_all --results outputs/crossval_s31/results_camlid2prob.jsonl --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored_camlid2prob *>> $log
& $py scripts\late_fusion.py --a tf_all:_camprob_oof_fold:_camprob --b tf_image:_lid2prob_oof_fold:_lid2prob --out outputs/crossval_s31/late_fusion.jsonl *>> $log
& $py scripts\late_fusion.py --a tf_gps:: --b tf_image:_lid2prob_oof_fold:_lid2prob --out outputs/crossval_s31/late_fusion_control.jsonl *>> $log
Add-Content $log "S31_LIDAR2_EXIT $LASTEXITCODE $(Get-Date -Format s)"

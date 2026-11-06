Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_s2r_v2.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# DT31 -> S31 under protocol v2 (grad clip, warmup, early stopping on inner pass splits, geo GPS, ft lr 3e-4)
# with per-fold codebooks (audit 2026-11-06 findings 3 + step starvation).
# DT31_powers_fold*.npy must exist: python scripts/build_dt31_perfold.py (CPU, ~10 min)
$r = @('--recipe','v2','--per-fold-codebook','--configs','tf_beam','lstm_beam','tf_gps',
       '--results','outputs/crossval_s31/sim_to_real_v2.jsonl',
       '--checkpoint-dir','outputs/crossval_s31/checkpoints_s2r_v2','--log-dir','outputs/crossval_s31/logs_s2r_v2')
Add-Content $log "== DT31 -> S31, recipe v2, per-fold codebooks, 100/50/25/10% real data $(Get-Date -Format s)"
foreach ($f in '1.0','0.5','0.25','0.1') { & $py scripts\sim_to_real.py @r --train-frac $f *>> $log }
Add-Content $log "S31_S2R_V2_EXIT $LASTEXITCODE $(Get-Date -Format s)"
foreach ($f in '1.0','0.5','0.25','0.1') { & $py scripts\sim_to_real.py @r --train-frac $f --summarize *>> $log }

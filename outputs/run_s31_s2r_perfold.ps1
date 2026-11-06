Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_s2r_perfold.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# twin labels from the codebook chosen on each fold's training passes (audit 2026-11-06 finding 3)
# DT31_powers_fold*.npy must exist: python scripts/build_dt31_perfold.py (CPU, ~10 min)
$r = @('--configs','tf_beam','lstm_beam','tf_gps','--per-fold-codebook','--results','outputs/crossval_s31/sim_to_real_pf.jsonl','--checkpoint-dir','outputs/crossval_s31/checkpoints_s2r_pf')
Add-Content $log "== DT31 -> S31 with per-fold codebooks, 100/50/25/10% real data $(Get-Date -Format s)"
foreach ($f in '1.0','0.5','0.25','0.1') { & $py scripts\sim_to_real.py @r --train-frac $f *>> $log }
Add-Content $log "S31_S2R_PERFOLD_EXIT $LASTEXITCODE $(Get-Date -Format s)"
foreach ($f in '1.0','0.5','0.25','0.1') { & $py scripts\sim_to_real.py @r --train-frac $f --summarize *>> $log }

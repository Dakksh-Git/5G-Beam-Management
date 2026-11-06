Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_s2r_steps.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# audit finding: 60-epoch scratch at 10% data = ~300 optimizer steps vs ~1650 twin steps.
# Step-matched scratch control: 10% -> 300 epochs, 25% -> 150 epochs (~1500-1900 steps).
foreach ($p in @(@('0.1','300'), @('0.25','150'))) {
    $f, $ep = $p
    Add-Content $log "== scratch frac $f, $ep epochs $(Get-Date -Format s)"
    & $py scripts\sim_to_real.py --configs tf_beam lstm_beam --results "outputs/crossval_s31/sim_to_real_scratch_steps.jsonl" --checkpoint-dir outputs/crossval_s31/checkpoints_s2r_steps --epochs $ep --scratch-only --train-frac $f *>> $log
}
Add-Content $log "S31_S2R_STEPS_EXIT $LASTEXITCODE $(Get-Date -Format s)"

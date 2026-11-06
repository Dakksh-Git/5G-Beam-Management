Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_s2r_e60.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# control for the low-data twin fine-tune (30 twin + 30 real epochs): from scratch, 60 real epochs
$r = @('--configs','tf_beam','lstm_beam','--results','outputs/crossval_s31/sim_to_real_scratch_e60.jsonl','--checkpoint-dir','outputs/crossval_s31/checkpoints_s2r_e60','--epochs','60','--scratch-only')
Add-Content $log "== DT31 low-data control: scratch 60 epochs $(Get-Date -Format s)"
foreach ($f in '0.1','0.25') { & $py scripts\sim_to_real.py @r --train-frac $f *>> $log }
Add-Content $log "S31_S2R_E60_EXIT $LASTEXITCODE $(Get-Date -Format s)"

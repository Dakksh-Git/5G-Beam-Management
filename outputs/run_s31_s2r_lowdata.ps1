Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\s31_s2r_lowdata.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$r = @('--configs','tf_beam','lstm_beam','--results','outputs/crossval_s31/sim_to_real.jsonl')
Add-Content $log "== DT31 -> S31, beam history, 10/25/50% real data $(Get-Date -Format s)"
foreach ($f in '0.1','0.25','0.5') { & $py scripts\sim_to_real.py @r --train-frac $f *>> $log }
Add-Content $log "S31_S2R_LOWDATA_EXIT $LASTEXITCODE $(Get-Date -Format s)"
foreach ($f in '0.1','0.25','0.5') { & $py scripts\sim_to_real.py @r --train-frac $f --summarize *>> $log }

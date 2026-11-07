Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$log = "outputs\split_control.log"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
# Exploratory random-split control (docs/RESEARCH_NOTES.md follow-up 2): tf_gps and tf_beam with leaky
# window-level folds, each scenario on the same recipe and budget grid as its pass-grouped reference.
$scen = @{ '9' = 'scenario9.csv'; '31' = 'scenario31_dev.csv'; '32' = 'scenario32_dev.csv'; '33' = 'scenario33_dev.csv'; '34' = 'scenario34.csv' }
$grid = @{ '9' = @('10','20','40','80'); '31' = @('10','20','40','80'); '32' = @('5','10','20','40','80'); '33' = @('5','10','20','40','80'); '34' = @('5','10','20','40','80') }
foreach ($n in @('34','33','32','31','9')) {
    $sc = @('--scenario-dir',"data/raw/deepsense6g/scenario$n",'--csv-name',$scen[$n])
    $d = "outputs/split_control/s$n"
    Add-Content $log "== S$n random split $(Get-Date -Format s)"
    & $py scripts\crossval.py @sc --recipe v2 --budget-grid @($grid[$n]) --split random --configs tf_gps tf_beam --label-suffix _rand --results "$d/results_rand.jsonl" --checkpoint-dir "$d/checkpoints" --log-dir "$d/logs" *>> $log
    Add-Content $log "SPLIT_S${n}_CV_EXIT $LASTEXITCODE $(Get-Date -Format s)"
    & $py scripts\rescore_checkpoints.py @sc --recipe v2 --split random --label-suffix _rand --configs tf_gps tf_beam --results "$d/results_rand.jsonl" --checkpoint-dir "$d/checkpoints" --out "$d/rescored_rand" *>> $log
    Add-Content $log "SPLIT_S${n}_EXIT $LASTEXITCODE $(Get-Date -Format s)"
}
Add-Content $log "SPLIT_CONTROL_EXIT $(Get-Date -Format s)"

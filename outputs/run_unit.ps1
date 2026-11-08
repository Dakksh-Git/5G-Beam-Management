param([Parameter(Mandatory = $true)][string]$Name)
# One schedulable unit of the exploratory queue (outputs/supervisor.ps1 starts these). Every command is
# resumable: crossval.py / crossval_case2.py skip finished runs, rescore_checkpoints.py rewrites its output.
Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$slog = "outputs\supervisor.log"
$scen = @{ '9' = 'scenario9.csv'; '31' = 'scenario31_dev.csv'; '32' = 'scenario32_dev.csv'; '33' = 'scenario33_dev.csv'; '34' = 'scenario34.csv' }
$refgrid = @{ '9' = @('10','20','40','80'); '31' = @('10','20','40','80'); '32' = @('5','10','20','40','80'); '33' = @('5','10','20','40','80'); '34' = @('5','10','20','40','80') }
# (not "Sc": in Windows PowerShell 5.1 that is an alias of Set-Content, which wins over a function and hangs
# waiting for a path. Each unit has its own log: a running python holds its redirected log open.)
function ScenArgs($n) { @('--scenario-dir', "data/raw/deepsense6g/scenario$n", '--csv-name', $scen[$n]) }
$code = 0
function Run([string]$log, [string[]]$cmd) {
    & $py @cmd *>> $log
    if ($LASTEXITCODE -ne 0) { $script:code = $LASTEXITCODE }
}

if ($Name -match '^seq_(n\d+|full)$') {
    # S9 small-data sequence models (scripts/s9_small_data.py)
    $tag = $Matches[1]; $d = "outputs/s9_small/$tag"; $log = "outputs\s9_small_seq_$tag.log"
    $grid = @('--recipe', 'v2', '--budget-grid', '5', '10', '20', '40', '80')
    $sub = if ($tag -ne 'full') { @('--train-passes', $tag.Substring(1)) } else { @() }
    $img = if ($tag -ne 'full') { "_camprob_${tag}_oof_fold" } else { '_camprob_oof_fold' }
    Add-Content $log "== S9 $tag $(Get-Date -Format s)"
    Run $log ((@('scripts\crossval.py') + (ScenArgs '9') + $grid + $sub + @('--configs', 'tf_gps', 'tf_beam', '--label-suffix', "_$tag", '--results', "$d/results_a.jsonl", '--checkpoint-dir', "$d/checkpoints", '--log-dir', "$d/logs")))
    Run $log ((@('scripts\rescore_checkpoints.py') + (ScenArgs '9') + @('--recipe', 'v2', '--label-suffix', "_$tag", '--configs', 'tf_gps', 'tf_beam', '--results', "$d/results_a.jsonl", '--checkpoint-dir', "$d/checkpoints", '--out', "$d/rescored_a")))
    Run $log ((@('scripts\crossval.py') + (ScenArgs '9') + $grid + $sub + @('--image-suffix-per-fold', $img, '--configs', 'tf_image', 'tf_all', '--label-suffix', "_camprob_$tag", '--results', "$d/results_b.jsonl", '--checkpoint-dir', "$d/checkpoints", '--log-dir', "$d/logs")))
    Run $log ((@('scripts\rescore_checkpoints.py') + (ScenArgs '9') + @('--recipe', 'v2', '--image-suffix-per-fold', $img, '--label-suffix', "_camprob_$tag", '--configs', 'tf_image', 'tf_all', '--results', "$d/results_b.jsonl", '--checkpoint-dir', "$d/checkpoints", '--out', "$d/rescored_b")))
}
elseif ($Name -match '^quant_s(\d+)_(abs1|diff2)$') {
    # BM-Case2 with quantised L1-RSRP reports
    $n = $Matches[1]; $q = $Matches[2]; $d = "outputs/rsrp_quant/s$n/$q"; $log = "outputs\rsrp_quant_s${n}_$q.log"
    Add-Content $log "== S$n $q $(Get-Date -Format s)"
    Run $log ((@('scripts\crossval_case2.py') + (ScenArgs $n) + @('--rsrp-quant', $q, '--sizes', '8', '16', '--inputs', 'rsrp', 'rsrp_gps', '--horizons', '1', '5', '--results', "$d/case2_results.jsonl", '--checkpoint-dir', "$d/checkpoints", '--log-dir', "$d/logs", '--frames-dir', "$d/frames_case2", '--closed-loop-out', "$d/case2_closed_loop.json", '--compare')))
}
elseif ($Name -match '^gate_s(\d+)$') {
    # gated GPS + camera late fusion
    $n = $Matches[1]; $d = "outputs/gate/s$n"; $log = "outputs\gate_s$n.log"
    $img = @('--image-suffix-per-fold', '_camprob_oof_fold')
    Add-Content $log "== S$n gate $(Get-Date -Format s)"
    Run $log ((@('scripts\crossval.py') + (ScenArgs $n) + $img + @('--recipe', 'v2', '--budget-grid') + $refgrid[$n] + @('--configs', 'gate_gps_cam', '--label-suffix', '_gate', '--results', "$d/results_gate.jsonl", '--checkpoint-dir', "$d/checkpoints", '--log-dir', "$d/logs")))
    Run $log ((@('scripts\rescore_checkpoints.py') + (ScenArgs $n) + $img + @('--recipe', 'v2', '--label-suffix', '_gate', '--configs', 'gate_gps_cam', '--results', "$d/results_gate.jsonl", '--checkpoint-dir', "$d/checkpoints", '--out', "$d/rescored_gate")))
}
elseif ($Name -eq 'ana_split') {
    $env:CUDA_VISIBLE_DEVICES = "-1"  # not "": an empty value leaves CUDA visible
    & $py scripts\split_inflation.py 34 33 32 31 9 *> outputs\split_control\split_inflation.log
    $code = $LASTEXITCODE
}
elseif ($Name -eq 'ana_s9small') {
    $env:CUDA_VISIBLE_DEVICES = "-1"  # not "": an empty value leaves CUDA visible
    & $py scripts\s9_small_data.py n12 n25 n50 full *> outputs\s9_small\s9_small_data.log
    $code = $LASTEXITCODE
}
else { $code = 99 }
Add-Content $slog "UNIT_EXIT $Name $code $(Get-Date -Format s)"

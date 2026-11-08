param([Parameter(Mandatory = $true)][string]$Name)
# One unit of the CPU-only soft-label experiment (docs/EXPLORATORY_RESULTS.md section 5), started by
# outputs/run_soft_labels.ps1. Name = s<scenario>_<arm>, arm in hard | mix | ls. Resumable: crossval.py skips
# finished runs and reuses chosen budgets, rescore_checkpoints.py rewrites its output.
Set-Location C:\5G-Beam-Management
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
# Device by scenario, so every within-scenario contrast shares one device: S31 and S9 on the GPU (3 units at a
# time = the 3-GPU-job limit; the GPU queue had finished), S32-S34 on the CPU. "-1", not "": an empty value deletes the
# variable in Windows PowerShell and leaves CUDA visible (checked 2026-11-08).
if ($Name -notmatch '^s(31|9)_') { $env:CUDA_VISIBLE_DEVICES = "-1" }
$py = "C:\5G-Beam-Management\.venv\Scripts\python.exe"
$qlog = "outputs\soft_labels\queue.log"
$scen = @{ '9' = 'scenario9.csv'; '31' = 'scenario31_dev.csv'; '32' = 'scenario32_dev.csv'; '33' = 'scenario33_dev.csv'; '34' = 'scenario34.csv' }
$refgrid = @{ '9' = @('10','20','40','80'); '31' = @('10','20','40','80'); '32' = @('5','10','20','40','80'); '33' = @('5','10','20','40','80'); '34' = @('5','10','20','40','80') }
# Pre-specified 2026-11-08, before any soft-label result: lam = eps = 0.3; tau = 20/ln(10) dB = T 2 on linear power.
$armArgs = @{ hard = @(); mix = @('--soft-tau-db', '8.686', '--soft-mix', '0.3'); ls = @('--label-smoothing', '0.3') }
$code = 0
if ($Name -notmatch '^s(9|31|32|33|34)_(hard|mix|ls)$') { Add-Content $qlog "UNIT_EXIT $Name 99 $(Get-Date -Format s)"; exit 99 }
$n = $Matches[1]; $arm = $Matches[2]; $d = "outputs/soft_labels/s$n"; $log = "outputs\soft_labels\s${n}_$arm.log"
New-Item -ItemType Directory -Force $d | Out-Null
$sa = @('--scenario-dir', "data/raw/deepsense6g/scenario$n", '--csv-name', $scen[$n])
$common = @('--recipe', 'v2', '--label-suffix', "_$arm", '--configs', 'tf_gps', 'tf_beam', '--results', "$d/results_$arm.jsonl", '--checkpoint-dir', "$d/checkpoints")
Add-Content $log "== S$n $arm $(Get-Date -Format s)"
& $py @(@('scripts\crossval.py') + $sa + $common + @('--budget-grid') + $refgrid[$n] + $armArgs[$arm] + @('--log-dir', "$d/logs")) *>> $log
if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
if ($code -eq 0) {
    & $py @(@('scripts\rescore_checkpoints.py') + $sa + $common + @('--out', "$d/rescored_$arm")) *>> $log
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
Add-Content $qlog "UNIT_EXIT $Name $code $(Get-Date -Format s)"

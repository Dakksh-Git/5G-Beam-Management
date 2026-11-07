# Supervisor for the exploratory queue (2026-11-08). Every 60 s it:
#  * keeps at most 3 GPU jobs (the 2026-11-07 driver-reset limit), and the S9 camera chain stays the ONLY image
#    fine-tune (never 2 at once). A running chain or unit counts as one job, even between its python calls;
#  * restarts a chain or unit that died without its exit marker (every command resumes), at most 3 times each;
#  * starts the next ready unit in priority order when a slot is free, and the CPU analyses once their inputs
#    exist; it holds new starts if nvidia-smi fails or Windows commit headroom drops under 6 GB.
# Log: outputs/supervisor.log (START / RESTART / UNIT_EXIT / GIVEUP / HOLD / ALL_DONE).
Set-Location C:\5G-Beam-Management
$slog = "outputs\supervisor.log"
$cap = 3
function LogText($file) { ((Get-Content $file -Raw -ErrorAction SilentlyContinue) -replace "`0", "") }
function Say($msg) { Add-Content $slog "$msg $(Get-Date -Format s)" }
function Launch($argList) { Start-Process powershell.exe -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File') + $argList) -WindowStyle Hidden }

$chains = [ordered]@{
    cam   = @{ script = 'run_s9_small_camera.ps1'; log = 'outputs/s9_small.log'; done = 'S9_SMALL_CAMERA_EXIT' }
    split = @{ script = 'run_split_control.ps1'; log = 'outputs/split_control.log'; done = 'SPLIT_CONTROL_EXIT' }
}
$camReady = { param($n) (LogText 'outputs/s9_small.log') -match "S9N${n}_CAMPROB_EXIT 0" }
$units = [System.Collections.Generic.List[object]]::new()
$units.Add(@{ name = 'seq_full'; gpu = $true; ready = { $true } })
foreach ($n in '12', '25', '50') { $units.Add(@{ name = "seq_n$n"; gpu = $true; ready = [scriptblock]::Create("& `$camReady '$n'") }) }
foreach ($n in '34', '33', '32', '31') { foreach ($q in 'diff2', 'abs1') { $units.Add(@{ name = "quant_s${n}_$q"; gpu = $true; ready = { $true } }) } }
foreach ($n in '34', '33', '32', '31', '9') { $units.Add(@{ name = "gate_s$n"; gpu = $true; ready = { $true } }) }
$units.Add(@{ name = 'ana_split'; gpu = $false; ready = { (LogText 'outputs/split_control.log') -match 'SPLIT_CONTROL_EXIT' } })
$units.Add(@{ name = 'ana_s9small'; gpu = $false; ready = { $s = LogText $slog; ('seq_full', 'seq_n12', 'seq_n25', 'seq_n50' | Where-Object { $s -notmatch "UNIT_EXIT $_ 0" }).Count -eq 0 } })
# a 32-bit PowerShell sees System32 redirected to SysWOW64, where nvidia-smi does not exist
$smi = if (Test-Path "$env:windir\Sysnative\nvidia-smi.exe") { "$env:windir\Sysnative\nvidia-smi.exe" } else { "$env:windir\System32\nvidia-smi.exe" }
$tries = @{}
$miss = @{}
$held = $false

Say "SUPERVISOR_START cap=$cap units=$($units.Count)"
while ($true) {
    $ps = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Select-Object -ExpandProperty CommandLine
    $slogText = LogText $slog
    $active = 0
    foreach ($c in $chains.Keys) {
        $ch = $chains[$c]
        if (($ps | Where-Object { $_ -match [regex]::Escape($ch.script) }).Count -gt 0) { $active++; $miss[$c] = 0; continue }
        if ((LogText $ch.log) -match $ch.done) { continue }
        # two misses in a row before a restart: one bad process listing must never start a duplicate chain
        $miss[$c] = 1 + [int]$miss[$c]
        if ($miss[$c] -lt 2) { $active++; continue }
        $miss[$c] = 0
        $tries[$c] = 1 + [int]$tries[$c]
        if ($tries[$c] -le 3) { Say "RESTART chain $c (try $($tries[$c]))"; Launch @("C:\5G-Beam-Management\outputs\$($ch.script)"); $active++ }
        elseif ($tries[$c] -eq 4) { Say "GIVEUP chain $c" }
    }
    $running = @{}
    foreach ($u in $units) { if (($ps | Where-Object { $_ -match "run_unit\.ps1.*-Name $($u.name)(\s|$)" }).Count -gt 0) { $running[$u.name] = $true; if ($u.gpu) { $active++ } } }

    $healthy = $true
    & $smi --query-gpu=name --format=csv,noheader *> $null
    if ($LASTEXITCODE -ne 0) { $healthy = $false }
    $freeGB = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    if (-not $healthy -or $freeGB -lt 6) {
        if (-not $held) { Say "HOLD gpu_ok=$healthy commit_free_GB=$([math]::Round($freeGB,1))"; $held = $true }
    } else {
        $held = $false
        $pending = 0
        foreach ($u in $units) {
            if ($slogText -match "UNIT_EXIT $($u.name) 0") { continue }
            if ($running[$u.name]) { $pending++; continue }
            if ([int]$tries[$u.name] -ge 3) { if ([int]$tries[$u.name] -eq 3) { Say "GIVEUP $($u.name)"; $tries[$u.name] = 4 }; continue }
            $pending++
            if (-not (& $u.ready)) { continue }
            if ($u.gpu -and $active -ge $cap) { continue }
            $tries[$u.name] = 1 + [int]$tries[$u.name]
            Say "START $($u.name) (try $($tries[$u.name]), gpu jobs before: $active)"
            Launch @('C:\5G-Beam-Management\outputs\run_unit.ps1', '-Name', $u.name)
            if ($u.gpu) { $active++ }
            Start-Sleep -Seconds 5
        }
        $chainsLeft = ($chains.Keys | Where-Object { (LogText $chains[$_].log) -notmatch $chains[$_].done }).Count
        if ($pending -eq 0 -and $chainsLeft -eq 0) { Say "ALL_DONE"; break }
    }
    Start-Sleep -Seconds 60
}

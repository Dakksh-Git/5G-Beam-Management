# Queue for the soft-label experiment (2026-11-08). S31 units run on the GPU (at most 3, the GPU-job limit), S32-S34
# on the CPU (at most $cap, 2 threads each, CUDA hidden; see run_soft_unit.ps1). Every 60 s it starts units into free slots, holds new starts if Windows commit headroom drops under 6 GB or total CPU is
# over 85%, retries a unit that exited non-zero (resumable) at most 3 times, and logs to outputs/soft_labels/queue.log
# (QUEUE_START / START / UNIT_EXIT / GIVEUP / HOLD / ALL_DONE). Independent of outputs/supervisor.ps1 (GPU queue).
# -Only: run just these units (a second runner beside the first, sharing queue.log; added 2026-11-08 for S9).
# -NoCpuHold: hold only on commit headroom, not CPU (GPU units, started while the CPU queue keeps CPU near 90%).
param([string[]]$Only, [switch]$NoCpuHold)
Set-Location C:\5G-Beam-Management
$qlog = "outputs\soft_labels\queue.log"
$cap = 3
New-Item -ItemType Directory -Force outputs\soft_labels | Out-Null
function Say($m) { Add-Content $qlog "$m $(Get-Date -Format s)" }
$units = foreach ($a in 'mix', 'ls', 'hard') { foreach ($n in '34', '33', '32', '31') { if (-not ($n -eq '34' -and $a -eq 'hard')) { "s${n}_$a" } } }
$units = @($units) + 's34_hard'
if ($Only) { $units = $Only }
$gpuCap = 3
function IsGpu($u) { $u -like 's31_*' -or $u -like 's9_*' }
$tries = @{}; $held = $false
Say "QUEUE_START cap=$cap units=$($units.Count) only=$($Only -join ',')"
while ($true) {
    $text = (Get-Content $qlog -Raw) -replace "`0", ""
    $ps = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Select-Object -ExpandProperty CommandLine
    $running = @($units | Where-Object { $u = $_; ($ps | Where-Object { $_ -match "run_soft_unit\.ps1.*-Name $u(\s|$)" }).Count -gt 0 })
    $todo = @($units | Where-Object { $text -notmatch "UNIT_EXIT $_ 0" })
    if ($todo.Count -eq 0) { Say "ALL_DONE $($Only -join ',')"; break }
    $freeGB = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
    if ($freeGB -lt 6 -or (-not $NoCpuHold -and $cpu -gt 85)) {
        if (-not $held) { Say "HOLD commit_free_GB=$([math]::Round($freeGB,1)) cpu=$cpu"; $held = $true }
    } else {
        $held = $false
        $cpuSlots = $cap - @($running | Where-Object { -not (IsGpu $_) }).Count
        $gpuSlots = $gpuCap - @($running | Where-Object { IsGpu $_ }).Count
        foreach ($u in $todo) {
            if ($running -contains $u) { continue }
            if ((IsGpu $u) -and $gpuSlots -le 0) { continue }
            if (-not (IsGpu $u) -and $cpuSlots -le 0) { continue }
            if ([int]$tries[$u] -ge 3) { if ([int]$tries[$u] -eq 3) { Say "GIVEUP $u"; $tries[$u] = 4 }; continue }
            $tries[$u] = 1 + [int]$tries[$u]
            Say "START $u (try $($tries[$u]))"
            Start-Process powershell.exe -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'C:\5G-Beam-Management\outputs\run_soft_unit.ps1', '-Name', $u) -WindowStyle Hidden
            if (IsGpu $u) { $gpuSlots-- } else { $cpuSlots-- }
            Start-Sleep -Seconds 5
        }
        if (@($todo | Where-Object { [int]$tries[$_] -lt 4 }).Count -eq 0) { Say "ALL_DONE (with GIVEUPs)"; break }
    }
    Start-Sleep -Seconds 60
}

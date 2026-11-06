# Overnight supervisor (2026-11-06): keeps Windows from idle sleep/hibernate while the S31 jobs run
# (SetThreadExecutionState, an app power request; no power settings are changed), and relaunches a
# job whose process vanished before writing its final EXIT line (every job here resumes: finished
# fine-tune inners and crossval runs are skipped). At most 3 relaunches per job. Exits when all are done.
Set-Location C:\5G-Beam-Management
Add-Type -Namespace P -Name S -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$log = "outputs\supervise_s31_night.log"
$jobs = @(
    @{ name = "camera"; script = "outputs\run_s31_camera_chain.ps1"; log = "outputs\s31_camera_chain.log"; done = "S31_CAMPROB_CV_EXIT" },
    @{ name = "soft";   script = "outputs\run_s31_soft.ps1";         log = "outputs\s31_soft.log";         done = "S31_SOFT_CV_EXIT" },
    @{ name = "lidar";  script = "outputs\run_s31_lidar.ps1";        log = "outputs\s31_lidar.log";        done = "S31_LIDAR_CV_EXIT" }
)
$relaunches = @{ camera = 0; soft = 0; lidar = 0 }
Add-Content $log "supervisor start $(Get-Date -Format s) pid $PID"
while ($true) {
    [void][P.S]::SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    $open = 0
    foreach ($j in $jobs) {
        $text = ""
        try { $text = (Get-Content $j.log -Raw -ErrorAction Stop) -replace "`0", "" } catch { }
        if ($text -match $j.done) { continue }
        $open++
        $alive = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match [regex]::Escape((Split-Path $j.script -Leaf)) }).Count -gt 0
        if (-not $alive) {
            Start-Sleep -Seconds 20  # the EXIT line is written just before the script ends; re-read once
            try { $text = (Get-Content $j.log -Raw -ErrorAction Stop) -replace "`0", "" } catch { }
            if ($text -match $j.done) { continue }
            if ($relaunches[$j.name] -ge 3) { continue }
            $relaunches[$j.name]++
            Add-Content $log "$(Get-Date -Format s) $($j.name): process gone without $($j.done); relaunch $($relaunches[$j.name])/3"
            Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',(Resolve-Path $j.script).Path -WindowStyle Hidden
        }
    }
    if ($open -eq 0) { break }
    Start-Sleep -Seconds 120
}
[void][P.S]::SetThreadExecutionState(0x80000000)
Add-Content $log "supervisor done $(Get-Date -Format s): all jobs wrote their final EXIT line"

# Runs E3 site by site, each as soon as E1 has written that site's 4 tf_beam_gps control files.
# One GPU process at a time (with E1 and E2 that is 3 = the GPU-job limit). Log: outputs/v2/e3/logs/e3_full.log
Set-Location C:\5G-Beam-Management
$env:PYTHONPATH = "src;scripts"; $env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "4"
$env:BEAMMGMT_DATA_ROOT = "C:\5G-Beam-Management\data\raw"
$log = "outputs\v2\e3\logs\e3_full.log"
$sites = @(@('S9', 'S9'), @('S31', 'S31'), @('S32+S33', 'S32_S33'), @('S34', 'S34'))
foreach ($s in $sites) {
    $name = $s[0]; $dir = "outputs\v2\e1\" + $s[1]
    while (@(Get-ChildItem "$dir\scores_tf_beam_gps_h*.npz" -ErrorAction SilentlyContinue).Count -lt 4) { Start-Sleep -Seconds 60 }
    Start-Sleep -Seconds 30   # let E1 finish writing the last file
    Add-Content -Encoding utf8 $log "E3_SITE_START $name $(Get-Date -Format s)"
    & .\.venv\Scripts\python.exe scripts\v2_run_e3.py --device cuda --sites $name 2>&1 | Out-File -Append -Encoding utf8 $log
    Add-Content -Encoding utf8 $log "E3_SITE_EXIT $name $LASTEXITCODE $(Get-Date -Format s)"
}
Add-Content -Encoding utf8 $log "E3_EXIT $(Get-Date -Format s)"

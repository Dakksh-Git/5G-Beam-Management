Set-Location C:\5G-Beam-Management
Add-Content -Encoding utf8 outputs\v2\e3\logs\e3_full.log "E3_RESUMED (E1 crashed; restarted beside E1 resume) $(Get-Date -Format s)"
& .\outputs\run_e3_after_e1.ps1

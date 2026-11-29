# One-command demo launcher for the viva (Windows PowerShell 5+ or pwsh).
#   .\scripts\demo.ps1          start the viewer (8791) and both beam services (S9 on 8000, S31 on 8001), open the browser
#   .\scripts\demo.ps1 -Stop    stop everything this script started
#   .\scripts\demo.ps1 -Static  viewer only (no services: replay mode still works, live mode does not)
# Works offline: the map falls back to a plain canvas when the satellite tiles cannot load.
param([switch]$Stop, [switch]$Static)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
$pidFile = Join-Path $root 'outputs\demo_pids.txt'

if ($Stop) {
  if (Test-Path $pidFile) {
    Get-Content $pidFile | ForEach-Object { try { Stop-Process -Id ([int]$_) -Force -ErrorAction Stop } catch {} }
    Remove-Item $pidFile
    Write-Host 'Demo stopped.'
  } else { Write-Host 'Nothing to stop (no outputs\demo_pids.txt).' }
  return
}
if (-not (Test-Path $py)) { throw "Python venv not found at $py" }

function Test-Port([int]$port) {
  $c = New-Object Net.Sockets.TcpClient
  try { $c.Connect('127.0.0.1', $port); $true } catch { $false } finally { $c.Close() }
}
$started = @()
function Start-Bg([string]$name, [int]$port, [string[]]$pyArgs) {
  if (Test-Port $port) { Write-Host "$name : port $port already in use, leaving the running process alone"; return }
  $p = Start-Process -FilePath $py -ArgumentList $pyArgs -WorkingDirectory $root -WindowStyle Minimized -PassThru
  $script:started += $p.Id
  Write-Host "$name : started (pid $($p.Id), port $port)"
}

Start-Bg 'viewer ' 8791 @('-m', 'http.server', '8791', '--bind', '127.0.0.1', '-d', 'demo')
if (-not $Static) {
  $models = 'outputs\v2\e5\models'
  Start-Bg 'S9 svc ' 8000 @('scripts\v2_serve.py', '--model', "$models\tempe_mcallister_s8s9\ft_2_seed0.int8.onnx",
    '--scenario', 'S9', '--port', '8000', '--policy', 'hybu', '--k', '3', '--require-sidecar')
  Start-Bg 'S31 svc' 8001 @('scripts\v2_serve.py', '--model', "$models\tempe_s31\ft_2_seed0.int8.onnx",
    '--scenario', 'S31', '--port', '8001', '--policy', 'hybu', '--k', '3', '--require-sidecar')
}
if ($started.Count) { Add-Content -Path $pidFile -Value $started }

# wait for the services and check each one runs the site its port is meant for
$checks = @(@{ port = 8791; path = '/'; want = $null })
if (-not $Static) { $checks += @{ port = 8000; path = '/health'; want = 'S9' }, @{ port = 8001; path = '/health'; want = 'S31' } }
foreach ($c in $checks) {
  $r = $null
  for ($i = 0; $i -lt 60 -and -not $r; $i++) {
    try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$($c.port)$($c.path)" }
    catch { Start-Sleep -Milliseconds 500 }
  }
  if (-not $r) { throw "port $($c.port) did not answer in 30 s" }
  if ($c.want) {
    $h = $r.Content | ConvertFrom-Json
    if ($h.lcm.scenario -ne $c.want) { throw "port $($c.port) serves $($h.lcm.scenario), expected $($c.want): stop that process, then retry" }
    Write-Host ("port {0}: {1} ready, policy {2}, model {3}" -f $c.port, $c.want, $h.lcm.level, $h.model)
  } else { Write-Host "port $($c.port): viewer ready" }
}
# the "Inside the model" view (key M) reads the exported model internals; the rest of the demo works without them
try {
  $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Method Head 'http://127.0.0.1:8791/data/scenario9/pass_55/nn.json'
  Write-Host 'Inside the model: data ready'
} catch {
  Write-Host 'Inside the model: no data yet. Run .venv\Scripts\python.exe scripts\export_demo_nn.py once, then reload the page.' -ForegroundColor Yellow
}
# open the demo as a tab in Chrome (a new tab if Chrome is already open); fall back to the default browser
$url = 'http://127.0.0.1:8791/'
$chrome = @(
  (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe' -ErrorAction SilentlyContinue).'(default)',
  "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
  "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if ($chrome) { Start-Process -FilePath $chrome -ArgumentList $url } else { Start-Process $url }
Write-Host 'Open: http://127.0.0.1:8791  (if the page looks stale after an update, press Ctrl+F5)'
Write-Host 'Stop: .\scripts\demo.ps1 -Stop'

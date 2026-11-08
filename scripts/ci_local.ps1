# Local CI gate: the same checks as .github/workflows/ci.yml, plus the data tests (raw data is local).
# Run before every merge into v2:  powershell -ExecutionPolicy Bypass -File scripts\ci_local.ps1
# Exit code is non-zero if any check fails.
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
$env:CUDA_VISIBLE_DEVICES = "-1"   # "-1", not "": an empty value leaves CUDA visible
$env:PYTHONPATH = "src;scripts"
if (-not $env:BEAMMGMT_DATA_ROOT) { $env:BEAMMGMT_DATA_ROOT = (Resolve-Path "data\raw").Path }
$fail = 0
Write-Host "== ruff"; & $py -m ruff check .; if ($LASTEXITCODE) { $fail = 1 }
Write-Host "== mypy (v2, strict)"; & $py -m mypy src/beammgmt/v2; if ($LASTEXITCODE) { $fail = 1 }
Write-Host "== pytest (incl. data tests)"; & $py -m pytest -q; if ($LASTEXITCODE) { $fail = 1 }
if ($fail) { Write-Host "LOCAL CI: FAIL"; exit 1 } else { Write-Host "LOCAL CI: PASS" }

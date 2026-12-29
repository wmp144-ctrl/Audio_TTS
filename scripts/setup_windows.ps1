# One-time setup to run the application from source on Windows 10/11.
#
# Usage (PowerShell, project root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# This only installs the base app environment (PySide6). Model runtimes and
# model weights are installed later from the app's "Models" page.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { throw "Python 3.10+ is required (install from python.org and tick 'Add python.exe to PATH')." }
python --version

if (-not (Test-Path ".venv")) { python -m venv .venv }
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements\base.txt
if ($LASTEXITCODE -ne 0) { throw "Installing requirements\base.txt failed" }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not (Test-Path "tools\ffmpeg\ffmpeg.exe")) {
    Write-Host "ffmpeg was not found. Installing a static build into tools\ffmpeg ..."
    & powershell -ExecutionPolicy Bypass -File scripts\install_ffmpeg_windows.ps1
}

Write-Host ""
Write-Host "Setup complete. Start the app with:"
Write-Host "  .venv\Scripts\python.exe main.py"

# Build the Windows executable (one-folder) for Persian ASR Desktop.
#
# Usage (from the project root, PowerShell):
#   powershell -ExecutionPolicy Bypass -File build_windows.ps1
#
# Output: dist\PersianASR\PersianASR.exe  (+ PersianASR-Windows.zip)
# The heavy model runtimes are NOT bundled; the app installs them per model
# into environments\ on first use (internet required for that step only).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "== 1/5 Python check =="
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { throw "Python 3.10+ is required (python.exe not found in PATH)." }
python --version

Write-Host "== 2/5 Base build environment =="
if (-not (Test-Path ".venv")) { python -m venv .venv }
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip wheel setuptools
& $venvPython -m pip install -r requirements\base.txt pyinstaller
if ($LASTEXITCODE -ne 0) { throw "Installing build dependencies failed" }

Write-Host "== 3/5 PyInstaller build =="
& $venvPython -m PyInstaller --noconfirm --clean --windowed --name PersianASR `
    --add-data "app\assets;app\assets" `
    --add-data "model_registry;model_registry" `
    --add-data "requirements;requirements" `
    --add-data "scripts;scripts" `
    --add-data "runtimes\tinyasr_cli;runtimes\tinyasr_cli" `
    --hidden-import app.core.worker `
    --collect-submodules app `
    main.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

Write-Host "== 4/5 Copy runtime helper files next to the executable =="
$dist = Join-Path $root "dist\PersianASR"
foreach ($dir in @("model_registry", "requirements", "scripts", "runtimes\tinyasr_cli")) {
    $src = Join-Path $root $dir
    $dst = Join-Path $dist $dir
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item -Recurse -Force (Join-Path $src "*") $dst
}
# The worker process runs "<runtime_env_python> -m app.core.worker", so the pure
# Python app package must also exist next to the executable.
$appDst = Join-Path $dist "app"
New-Item -ItemType Directory -Force -Path $appDst | Out-Null
Copy-Item -Recurse -Force (Join-Path $root "app\*") $appDst
Get-ChildItem -Path $appDst -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $dist "models") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dist "outputs") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dist "environments") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dist "logs") | Out-Null
Copy-Item -Force (Join-Path $root "README_FA.md") $dist
if (Test-Path (Join-Path $root "docs")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "docs") | Out-Null
    Copy-Item -Force (Join-Path $root "docs\*") (Join-Path $dist "docs")
}
if (Test-Path (Join-Path $root "tools\ffmpeg")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "tools\ffmpeg") | Out-Null
    Copy-Item -Force (Join-Path $root "tools\ffmpeg\*") (Join-Path $dist "tools\ffmpeg")
}

Write-Host "== 5/5 Zip =="
$zip = Join-Path $root "dist\PersianASR-Windows.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $dist "*") -DestinationPath $zip
Write-Host "Done."
Write-Host "Executable : $dist\PersianASR.exe"
Write-Host "Zip        : $zip"
Write-Host "Note: ffmpeg must be installed (scripts\install_ffmpeg_windows.ps1) or present in tools\ffmpeg."

# Build the stand-alone Windows application and (if Inno Setup is installed) the installer.
# Run from the project root in PowerShell:  powershell -ExecutionPolicy Bypass -File desktop\build_app.ps1
# Same steps as desktop/build_app.sh and .github/workflows/build-windows.yml.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = if ($env:PYTHON) { $env:PYTHON } elseif (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
$env:PYTHONUTF8 = "1"
& $py run_all.py | Out-File -Encoding utf8 outputs\run_log.txt
& $py -m PyInstaller --noconfirm --clean --windowed --name SmartGridAnalysis --icon desktop\icon.ico `
  --distpath dist --workpath build `
  --add-data "src;src" `
  --add-data "desktop\icon.png;desktop" `
  --add-data "data\raw_data.csv;data" `
  --add-data "outputs\tables;outputs\tables" `
  --add-data "outputs\figures;outputs\figures" `
  --exclude-module streamlit --exclude-module plotly --exclude-module pytest --exclude-module pyarrow `
  --exclude-module lxml --exclude-module PySide6.QtQuick --exclude-module PySide6.QtQml --exclude-module PySide6.QtPdf `
  desktop\main.py
Write-Host "Built dist\SmartGridAnalysis\SmartGridAnalysis.exe"
$iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $iscc -and (Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe")) { $iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" }
if ($iscc) {
  $ver = (Select-String -Path desktop\main.py -Pattern '^APP_VERSION = "(.+)"').Matches[0].Groups[1].Value
  & $iscc "/DAppVersion=$ver" desktop\installer.iss
  Write-Host "Installer: dist_installer\SmartGridAnalysis-Setup.exe"
} else {
  Write-Host "Inno Setup not found: skipped the installer (the folder dist\SmartGridAnalysis works on its own)."
}

#!/usr/bin/env bash
# Build the stand-alone desktop application (one-folder package) with PyInstaller.
# Run on the target OS: a Windows package must be built on Windows (PyInstaller does not cross-compile).
#   Linux/macOS:  bash desktop/build_app.sh
#   Windows:      powershell -ExecutionPolicy Bypass -File desktop\build_app.ps1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
"$PY" run_all.py > outputs/run_log.txt          # make sure the bundled results are current
"$PY" -m PyInstaller --noconfirm --clean --windowed --name SmartGridAnalysis --icon desktop/icon.ico \
  --distpath dist --workpath build \
  --add-data "src:src" \
  --add-data "desktop/icon.png:desktop" \
  --add-data "data/raw_data.csv:data" \
  --add-data "outputs/tables:outputs/tables" \
  --add-data "outputs/figures:outputs/figures" \
  --exclude-module streamlit --exclude-module plotly --exclude-module pytest --exclude-module pyarrow --exclude-module lxml --exclude-module PySide6.QtQuick --exclude-module PySide6.QtQml --exclude-module PySide6.QtPdf \
  desktop/main.py
echo "Built dist/SmartGridAnalysis/  (run dist/SmartGridAnalysis/SmartGridAnalysis)"

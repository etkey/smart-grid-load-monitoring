#!/usr/bin/env bash
# Build the final report in two passes: pass 1 finds the page of every heading, table and figure,
# pass 2 writes those page numbers into CONTENTS and the lists of tables and figures.
# usage: bash report/build.sh <template.docx> <out_dir>
set -euo pipefail
TPL=$(realpath "$1"); OUT=$(realpath -m "$2"); HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-$HERE/../.venv/bin/python}; SOFFICE=${SOFFICE:-soffice}
mkdir -p "$OUT"; cd "$OUT"
pdf() { "$SOFFICE" --headless --convert-to pdf "$1" --outdir "$OUT" >/dev/null 2>&1; }
"$PY" "$HERE/make_diagrams.py" >/dev/null
"$PY" "$HERE/build_report.py" "$TPL" pass1.docx
pdf pass1.docx
"$PY" "$HERE/paginate.py" pass1.pdf pass1.heads.json pages1.json
"$PY" "$HERE/build_report.py" "$TPL" Final_Report.docx pages1.json
pdf Final_Report.docx
"$PY" "$HERE/paginate.py" Final_Report.pdf Final_Report.heads.json pages2.json
cmp -s pages1.json pages2.json && echo "page numbers stable" || echo "WARNING: page numbers changed in pass 2, run again"
rm -f pass1.* pages1.json
echo "built $OUT/Final_Report.docx and Final_Report.pdf"

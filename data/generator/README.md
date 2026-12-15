# Data generator

`generate_adana_dataset.py` creates `data/raw_data.csv`: 50,000 records every 15 minutes
(2024-01-01 00:00 – 2025-06-04 19:45) for a small commercial building in Adana
(3-phase 400 V, 30 kWp PV, 10 kW wind turbine, 40 A feeder, static compensation).

**The data are synthetic.** Every value is computed from physical models (sun position, MGM 1991–2020
climate normals, load components, reactive power and compensation, voltage drop, three-phase current).
The full model, with all equations and references, is Appendix E of the final report.

## Run (from the repository root)
```bash
python data/generator/generate_adana_dataset.py data/raw_data.csv
```
Only numpy, pandas and scipy are needed (all installed with `requirements.txt`).
The timestamps are built internally; `--timestamps data/original_kaggle_dataset.csv` reads them from the
original file instead. Both give the same result.

## Reproducibility check
The seed is fixed (20241), so the output is byte-identical to the committed file:
```bash
python data/generator/generate_adana_dataset.py /tmp/check.csv
python -c "import hashlib;print(*(hashlib.md5(open(f,'rb').read()).hexdigest() for f in ['/tmp/check.csv','data/raw_data.csv']))"
# both: 36eadf725d3681aee007a6502536bad7
```
The workbook `data/genel_veriler.xlsx` contains the same data with documentation, daily/monthly
summaries, the reactive-energy penalty check and the physical checks as Excel formulas.

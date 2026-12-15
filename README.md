# Smart Grid Load Monitoring – Adana (multidisciplinary project)

Synthetic, physics-based dataset: 50,000 records at 15-min resolution (2024-01-01 → 2025-06-04)
for a small commercial building in Adana (3-phase 400 V, 30 kWp PV, 10 kW wind turbine, 40 A feeder).
**The data is synthetic, not measured. The report must say so.** (See `data/genel_veriler.xlsx`, sheet *Açıklama*.)

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py            # all steps -> outputs/
.venv/bin/python -m pytest -q tests    # 18 tests
.venv/bin/python desktop/main.py      # offline desktop app (PySide6), the main GUI
.venv/bin/python desktop/screenshots.py  # capture app screenshots for the report
bash desktop/build_app.sh             # stand-alone Linux package -> dist/SmartGridAnalysis/
# Windows (on a Windows PC): powershell -ExecutionPolicy Bypass -File desktop\build_app.ps1
#   (also built automatically by .github/workflows/build-windows.yml: installer + portable zip)
bash report/build.sh report/template_final.docx report/out   # final report -> report/out/Final_Report.docx/.pdf
.venv/bin/python report/make_slide_figures.py && .venv/bin/python report/build_presentation.py
                                      # presentation -> report/out/Final_Presentation.pptx (13 slides + 5 backup)
.venv/bin/streamlit run app/dashboard.py   # optional browser dashboard (not part of the report)
```

## Pipeline
| Step | File | What it does |
|---|---|---|
| 1 | `src/step1_eda.py` | Data quality, physics identity checks (error rates), EDA figures |
| 2 | `src/step2_rules.py` | If-else rules (overload: I > 40 A, fault: VF < −3.5 %) vs. labels, threshold sensitivity |
| 3A | `src/step3a_forecast.py` | Day-ahead load forecast: Ridge / Random Forest / LightGBM vs. baselines |
| 3B | `src/step3b_overload.py` | Early overload warning 15 min – 2 h ahead (imbalanced classification) |
| 3C | `src/step3c_anomaly.py` | Unsupervised fault detection (Isolation Forest) |
| 3D | `src/step3d_day_risk.py` | Day-level overload risk: will today have an overload? (rule vs. ML) |
| 4 | `desktop/main.py` | Offline desktop application (PySide6, packaged with PyInstaller) |
| 0 | `data/generator/generate_adana_dataset.py` | Physics-based generation of `data/raw_data.csv` (see `data/generator/README.md`) |
| – | `report/` | Builds the final report into the faculty template (`build.sh`, `build_report.py`) |
| – | `app/dashboard.py` | Optional Streamlit dashboard |
| 5 | `tests/test_project.py` | Rule unit tests, data integrity, leakage tests (every measured column after the forecast time is perturbed; verified to catch injected leaks) |

## Key results
- Data: no gaps or duplicates; all physical identities (P = √3·V·I·PF, energy balance, PF, S, VF) hold within rounding error.
- **Both labels are deterministic**: the rules reproduce them 100 % (0 FP / 0 FN). A classifier on current/voltage
  would just relearn the rule (label leakage), so the ML tasks predict *ahead of time* or *without labels*.
- Day-ahead forecast (test = 2025), with same-day-type lags:
  - LightGBM without weather (genuinely weather-free, no lagged temperature): MAE **0.76 kW** vs. 1.13 kW for the dataset's naive forecast (**−33 %**, like-for-like).
  - LightGBM with weather (perfect weather forecast): MAE **0.65 kW** (−42 %), R² 0.95. With a realistic 1–2 °C
    temperature forecast error, MAE rises to 0.68–0.74 kW (−34 % to −40 %).
  - A Huber-loss LightGBM reaches MAE 0.60 kW but has larger daily-peak errors (3.1 vs 2.3 kW), so it is not the main model.
- Overload early warning:
  - At 15 min a train-tuned threshold on the current load (≥ 27.2 kW) **beats** the ML models
    (PR-AUC 0.63, 21 of 22 events, 0.2 false alarms/month); at 30 min neither is clearly better.
    Short-term warning is essentially persistence.
  - From ~1 h ahead LightGBM beats the baselines: 1 h PR-AUC 0.27 vs 0.15, with 11 of 22 events warned
    **before onset** (while not already overloaded) vs 6, at about 1.6 false alarms/month.
    Paired 95 % weekly block-bootstrap intervals (LightGBM minus threshold): PR-AUC +0.002 to +0.196,
    share warned before onset +0.07 to +0.39 — real on this test set, but small. 3 test events are winter heating overloads not
    present in training.
- Day-level risk: the rule "working day and forecast Tmax > 30 °C" (threshold set on train) flags 58 of 307 test
  days and catches 18 of 21 overload days. The ML models do not beat it (PR-AUC difference to LightGBM
  −0.13 to +0.13, 95 % bootstrap interval) and are clearly less precise.
- Fault detection: Isolation Forest on all electrical columns finds 1 fault in 150 flags (it flags overloads and
  high-export / low-PF moments instead). On voltage alone it ranks faults perfectly, but that is circular
  because the label is a voltage threshold.

## Assumptions / limitations
- Weather columns are used as a perfect day-ahead weather forecast in step 3A (a "no weather" variant is also reported).
- The test period for forecasting (Jan–Jun 2025) has no full summer.
- Overload test set: 66 records / 22 events, so the metrics have wide uncertainty. Steps 3B and 3D report
  95 % weekly block-bootstrap intervals (`src/bootstrap.py`, 2,000 replicates, thresholds fixed from training):
  tables 18–21 in `outputs/tables/`.
- Data generation: `data/raw_data.csv` is produced by `data/generator/generate_adana_dataset.py` (seed 20241, byte-identical output; see `data/generator/README.md` and Appendix E of the final report).
- Independent audits (leakage, evaluation, packaging, report) were run and their fixes are applied: fair baselines,
  "warned before onset" metric (excluding ongoing overloads), randomized leakage tests across tasks 3A/3B/3D,
  truly weather-free no-weather baseline, weekly grouped CV in 3D, read-only-safe frozen packaging, and corrected claims.

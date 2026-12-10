"""Run the whole pipeline: python run_all.py"""
import sys
import warnings
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import step1_eda, step2_rules, step3a_forecast, step3b_overload, step3c_anomaly, step3d_day_risk

for name, step in [("1 EDA & validation", step1_eda), ("2 Rules", step2_rules),
                   ("3A Load forecast", step3a_forecast), ("3B Overload warning", step3b_overload),
                   ("3C Fault anomaly detection", step3c_anomaly),
                   ("3D Day-level overload risk", step3d_day_risk)]:
    print(f"\n===== Step {name} =====")
    step.main()
print("\nAll outputs in ./outputs (figures/, tables/, models/)")

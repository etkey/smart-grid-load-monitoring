"""Shared paths, column names, physical constants and plot style."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "raw_data.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = OUT / "models"
if not getattr(sys, "frozen", False):
    for p in (FIG, TAB, MODELS):
        p.mkdir(parents=True, exist_ok=True)

# Column names (as in raw_data.csv)
TS = "Timestamp"
V = "Voltage (V)"
I = "Current (A)"
P = "Power Consumption (kW)"
Q = "Reactive Power (kVAR)"
PF = "Power Factor"
SOLAR = "Solar Power (kW)"
WIND = "Wind Power (kW)"
GRID = "Grid Supply (kW)"
VF = "Voltage Fluctuation (%)"
OVERLOAD = "Overload Condition"
FAULT = "Transformer Fault"
TEMP = "Temperature (°C)"
HUM = "Humidity (%)"
PRICE = "Electricity Price (USD/kWh)"
PRED = "Predicted Load (kW)"
EXPORT = "Grid Export (kW)"
S = "Apparent Power (kVA)"
CAP = "Capacitor Compensation (kVAR)"
GHI = "Solar Irradiance GHI (W/m²)"
WSPEED = "Wind Speed at Hub (m/s)"
DAYTYPE = "Day Type"

# Site physics (from the Açıklama sheet of genel_veriler.xlsx)
NOMINAL_V = 400.0          # 3-phase line-to-line voltage
RATED_CURRENT = 40.0       # feeder rated current -> overload threshold
EN50160_LOW, EN50160_HIGH = 360.0, 440.0   # ±10 % band
FAULT_VF_THRESHOLD = -3.5  # % : normal operation never goes below -2.82 %, faults are below -4.3 %

STEPS_PER_HOUR = 4
STEPS_PER_DAY = 96
STEPS_PER_WEEK = 672

# Plot palette (validated reference palette, light mode)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
C_RED = "#ec4647"
C_HOLIDAY, C_OK, C_GREY = "#f2a600", "#008a17", "#b0b0b0"   # holiday line, "normal" state, context marks
TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "lines.linewidth": 1.6,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[C1, C2, C3, "#f2a600", "#ee7fac", "#008a17"]),
    })

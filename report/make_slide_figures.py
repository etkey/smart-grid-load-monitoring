"""Figures for the presentation, drawn at slide size with large text and no titles (the slide title says it).

Writes outputs/slide_figures/*.png. Run: python report/make_slide_figures.py
Font: Liberation Sans (metric-compatible with Arial, the font of the deck).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as c          # noqa: E402
from src.data import load_data       # noqa: E402

OUT = c.OUT / "slide_figures"
OUT.mkdir(parents=True, exist_ok=True)
KAGGLE = ROOT / "data" / "original_kaggle_dataset.csv"   # the dataset assigned in the interim phase
INK, MUTED, GREY = "#1d2733", "#5a6472", "#b0b0b0"

c.set_style()
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 16, "axes.titlesize": 17, "axes.titleweight": "normal",
    "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 15,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2.2,
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("saved", name)


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=color, fontsize=15,
                va="center", fontweight="bold")


df = load_data()

# ---------------------------------------------------------------- 2 interim dataset was noise
if KAGGLE.exists():
    k = pd.read_csv(KAGGLE, parse_dates=[c.TS])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    sol = k.groupby(k[c.TS].dt.hour)[c.SOLAR].mean()
    a1.bar(sol.index, sol.values, color=c.C2, width=0.8)
    a1.set_xlabel("Hour of day"); a1.set_ylabel("Mean solar power (kW)"); a1.set_ylim(0, 30)
    a1.set_title("(a) Solar power is the same at midnight and at noon", loc="left")
    a1.set_xticks([0, 6, 12, 18, 23])
    lags = np.arange(1, 673)
    s = k[c.P]
    acf = [s.autocorr(int(L)) for L in lags[::4]]
    a2.plot(lags[::4] / 4, acf, color=c.C1)
    a2.axhline(0, color=MUTED, lw=1)
    a2.set_ylim(-0.2, 1); a2.set_xlabel("Lag (hours)"); a2.set_ylabel("Autocorrelation of load")
    a2.set_xticks([0, 24, 48, 72, 96, 120, 144, 168])
    a2.set_title("(b) Load has no daily or weekly memory", loc="left")
    a2.annotate("a real load would peak\nat 24 h and 168 h", (24, 0.02), xytext=(60, 0.55), fontsize=14, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    fig.tight_layout(w_pad=3)
    save(fig, "s02_interim_noise.png")

# ---------------------------------------------------------------- 3 daily energy
d = df.set_index(c.TS)[[c.P, c.SOLAR, c.GRID]].resample("D").sum() / 4
d = d.rolling(7, center=True, min_periods=1).mean()
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for col, lab, colr in [(c.P, "Consumption", c.C1), (c.SOLAR, "Solar", c.C2), (c.GRID, "Grid import", c.C3)]:
    ax.plot(d.index, d[col], color=colr)
    label_end(ax, d.index[-1], d[col].iloc[-1], lab, colr)
ax.set_ylabel("kWh per day (7-day mean)")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.set_xlim(d.index[0], d.index[-1] + pd.Timedelta(days=95))
save(fig, "s03_daily_energy.png")

# ---------------------------------------------------------------- 4 patterns
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
prof = df.groupby([c.DAYTYPE, "hour"])[c.P].mean()
for dt, colr, ls in [("Weekday", c.C1, "-"), ("Saturday", c.C2, "-"), ("Sunday", c.C3, "-")]:
    a1.plot(prof.loc[dt].index, prof.loc[dt].values, color=colr, ls=ls)
a1.text(13.2, 17.9, "Weekday", color=c.C1, fontsize=15, fontweight="bold")
a1.text(3.5, 15.5, "Saturday", color=c.C2, fontsize=15, fontweight="bold")
a1.text(7.5, 2.3, "Sunday / holiday", color=c.C3, fontsize=15, fontweight="bold")
a1.set_xlabel("Hour of day"); a1.set_ylabel("Mean load (kW)"); a1.set_xticks([0, 6, 12, 18, 24]); a1.set_ylim(1.5, 19.5)
a1.set_title("(a) Load follows the working hours", loc="left")
w = df[(df["is_workday"] == 1) & df["hour"].between(9, 16)]
a2.scatter(w[c.TEMP], w[c.P], s=4, alpha=0.15, color=c.C1, rasterized=True)
o = df[df[c.OVERLOAD] == 1]
a2.scatter(o[c.TEMP], o[c.P], s=26, color=c.C2, edgecolor="white", linewidth=0.6, zorder=3)
lim = np.sqrt(3) * 400 * 40 / 1000
a2.axhline(lim, color=MUTED, ls="--", lw=1.2)
a2.text(4, lim - 2.4, f"40 A ≈ {lim:.1f} kW", color=MUTED, fontsize=14)
a2.text(31, 37.5, "overloads", color=c.C2, fontsize=15, fontweight="bold", ha="right")
a2.set_xlabel("Temperature (°C)"); a2.set_ylabel("Load (kW), weekdays 09–17")
a2.set_title("(b) Cooling pushes hot afternoons over the limit", loc="left")
fig.tight_layout(w_pad=3)
save(fig, "s04_patterns.png")

# ---------------------------------------------------------------- 5 labels are rules
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
bins = np.linspace(0, 56, 113)
a1.hist(df.loc[df[c.OVERLOAD] == 0, c.I], bins=bins, color=c.C1, log=True)
a1.hist(df.loc[df[c.OVERLOAD] == 1, c.I], bins=bins, color=c.C2, log=True)
a1.axvline(40, color=INK, ls="--", lw=1.4)
a1.text(41, 3000, "overload\n= I > 40 A", color=c.C2, fontsize=17, fontweight="bold")
a1.text(10, 3000, "normal", color=c.C1, fontsize=17, fontweight="bold")
a1.set_xlabel("Line current (A)"); a1.set_ylabel("Records (log scale)")
bins = np.linspace(-13, 5, 73)
a2.hist(df.loc[df[c.FAULT] == 0, c.VF], bins=bins, color=c.C1, log=True)
a2.hist(df.loc[df[c.FAULT] == 1, c.VF], bins=bins, color=c.C2, log=True)
a2.axvline(-3.5, color=INK, ls="--", lw=1.4)
a2.text(-12.8, 120, "fault\n= VF < −3.5 %", color=c.C2, fontsize=17, fontweight="bold")
a2.text(-2.2, 9000, "normal", color=c.C1, fontsize=17, fontweight="bold", ha="right")
a2.set_xlabel("Voltage fluctuation (%)"); a2.set_ylabel("Records (log scale)")
fig.tight_layout(w_pad=3)
save(fig, "s05_labels_are_rules.png")

# ---------------------------------------------------------------- 6 time-ordered splits
fig, ax = plt.subplots(figsize=(12, 3.0))
rows = [("Day-ahead forecast", "2024-01-22", "2025-01-01"), ("Overload warning", "2024-01-01", "2024-08-01"),
        ("Day-level risk", "2024-01-01", "2024-08-01")]
end = pd.Timestamp("2025-06-05")
for i, (name, a, b) in enumerate(rows[::-1]):
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    ax.barh(i, (b - a).days, left=mdates.date2num(a), color="#cfe2f9", height=0.6)
    ax.barh(i, (end - b).days, left=mdates.date2num(b), color=c.C1, height=0.6)
    ax.text(mdates.date2num(a) + 8, i, "train", va="center", fontsize=14, color=INK)
    ax.text(mdates.date2num(b) + 8, i, "test", va="center", fontsize=14, color="white", fontweight="bold")
ax.set_yticks(range(3), [r[0] for r in rows[::-1]], fontsize=15, color=INK)
ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "s06_splits.png")

# ---------------------------------------------------------------- 7 forecast week
p = pd.read_csv(c.TAB / "09_forecast_predictions_2025.csv", parse_dates=[c.TS])
a = pd.Timestamp("2025-05-19")
wk = p[(p[c.TS] >= a) & (p[c.TS] < a + pd.Timedelta(days=7))]
fig, ax = plt.subplots(figsize=(12, 4.4))
ax.axvspan(a, a + pd.Timedelta(days=1), color="#fff0c2", zorder=0)
ax.text(a + pd.Timedelta(hours=12), 28.6, "public holiday", ha="center", fontsize=14, color=MUTED)
ax.plot(wk[c.TS], wk["actual"], color="#4a5462", lw=2.4, label="Actual load")
ax.plot(wk[c.TS], wk["Baseline: dataset Predicted Load"], color=c.C2, lw=1.8, label="Supplied forecast")
ax.plot(wk[c.TS], wk["LightGBM (no weather)"], color=c.C1, lw=2.0, label="LightGBM, no weather")
ax.annotate("supplied forecast expects a working day", (a + pd.Timedelta(hours=13), 17), xytext=(a + pd.Timedelta(hours=26), 26.6),
            fontsize=14, color=c.C2, arrowprops=dict(arrowstyle="->", color=c.C2))
ax.set_ylabel("Load (kW)"); ax.set_ylim(0, 30)
ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, 1.0))
save(fig, "s07_forecast_week.png")

# ---------------------------------------------------------------- 8 weather noise
wn = pd.read_csv(c.TAB / "17_forecast_weather_noise.csv")
fr = pd.read_csv(c.TAB / "08_forecast_results.csv", index_col=0)
nw, base = fr.loc["LightGBM (no weather)", "MAE (kW)"], fr.loc["Baseline: dataset Predicted Load", "MAE (kW)"]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x, y = wn.iloc[:, 0], wn.iloc[:, 1]
ax.plot(x, y, color=c.C1, marker="o", ms=9)
for i, (xi, yi) in enumerate(zip(x, y)):
    off = (-10, 10) if i == len(x) - 1 else (8, -22)
    ax.annotate(f"{yi:.3f}", (xi, yi), xytext=off, textcoords="offset points", fontsize=14, color=c.C1,
                ha="right" if i == len(x) - 1 else "left")
ax.axhline(nw, color=c.C3, lw=2, ls="--")
ax.text(3.05, nw, f"no weather\n{nw:.3f}", color=c.C3, fontsize=15, fontweight="bold", va="center")
ax.axhline(base, color=c.C2, lw=2, ls=":")
ax.text(3.05, base, f"supplied\nforecast {base:.3f}", color=c.C2, fontsize=15, fontweight="bold", va="center")
ax.set_xticks([0, 1, 2, 3], ["0\n(perfect)", "1", "2", "3"])
ax.set_xlabel("Temperature forecast error σ (°C)"); ax.set_ylabel("MAE (kW)"); ax.set_ylim(0.55, 1.2)
ax.set_xlim(-0.2, 3.0)
save(fig, "s08_weather_noise.png")

# ---------------------------------------------------------------- 9 overload warning horizon
ow = pd.read_csv(c.TAB / "11_overload_warning_results.csv")
owci = pd.read_csv(c.TAB / "18_overload_warning_ci.csv")
owci = owci[owci["metric"] == "PR-AUC"]
H = [15, 30, 60, 120]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
for m, lab, colr, dx in [("LightGBM", "LightGBM", c.C1, -0.07),
                         ("Baseline: load now ≥ X kW (train-tuned)", "Load threshold", c.C2, 0.07)]:
    r = ow[ow["model"] == m].set_index("horizon (min)").loc[H, "PR-AUC"].astype(float)
    ci_ = owci[owci["model"] == m].set_index("horizon (min)").loc[H]
    xs = np.arange(len(H)) + dx
    ax.errorbar(xs, r.values, yerr=[r.values - ci_["low"].values, ci_["high"].values - r.values],
                color=colr, marker="o", ms=9, capsize=5, elinewidth=1.6)
    label_end(ax, xs[-1] + 0.05, r.values[-1], lab, colr)
ax.axvspan(-0.5, 0.5, color="#fdebe1", zorder=0); ax.axvspan(0.5, 1.5, color="#f1f1f1", zorder=0)
ax.axvspan(1.5, 3.5, color="#e8f1fc", zorder=0)
ax.text(0, 0.86, "threshold\nbetter", ha="center", fontsize=14, color=c.C2)
ax.text(1, 0.86, "no clear\nwinner", ha="center", fontsize=14, color=MUTED)
ax.text(2.5, 0.86, "LightGBM better", ha="center", fontsize=14, color=c.C1)
ax.set_xticks(range(len(H)), [str(h) for h in H]); ax.set_xlim(-0.5, 4.45); ax.set_ylim(0, 0.95)
ax.set_xlabel("Warning horizon (minutes ahead)"); ax.set_ylabel("PR-AUC (higher is better)")
ax.text(2.5, 0.77, "bars: 95 % interval per method;\nzones: paired difference", fontsize=12, color=MUTED, ha="center")
save(fig, "s09_warning_horizon.png")

# ---------------------------------------------------------------- 10 day-level risk
dd = pd.read_csv(c.TAB / "16_day_risk_predictions.csv", parse_dates=["date"])
fig, ax = plt.subplots(figsize=(12, 4.4))
work = dd["working_day"] == 1
n = work & (dd["overload_day"] == 0)
ax.scatter(dd.loc[n, "date"], dd.loc[n, "temp_max"], s=22, color=c.C1)
ax.scatter(dd.loc[~work, "date"], dd.loc[~work, "temp_max"], s=22, color=GREY)
o = dd["overload_day"] == 1
ax.scatter(dd.loc[o, "date"], dd.loc[o, "temp_max"], s=70, color=c.C2, edgecolor="white", linewidth=1, zorder=3)
ax.axhline(30, color=INK, ls="--", lw=1.4)
ax.text(pd.Timestamp("2024-11-25"), 30.6, "rule: working day and Tmax > 30 °C", fontsize=15, color=INK)
ax.annotate("3 missed: cold winter mornings", (pd.Timestamp("2025-01-12"), 13), xytext=(pd.Timestamp("2025-02-20"), 9.5),
            fontsize=14, color=c.C2, arrowprops=dict(arrowstyle="->", color=c.C2))
ax.text(pd.Timestamp("2024-08-03"), 11, "●", color=c.C2, fontsize=15)
ax.text(pd.Timestamp("2024-08-13"), 11, "overload day", color=c.C2, fontsize=15, va="baseline")
ax.text(pd.Timestamp("2024-08-03"), 8.3, "●", color=c.C1, fontsize=15)
ax.text(pd.Timestamp("2024-08-13"), 8.3, "working day", color=c.C1, fontsize=15)
ax.text(pd.Timestamp("2024-10-01"), 8.3, "●", color=GREY, fontsize=15)
ax.text(pd.Timestamp("2024-10-11"), 8.3, "weekend / holiday", color=MUTED, fontsize=15)
ax.set_ylabel("Daily max temperature (°C)"); ax.set_ylim(7, 40)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[8, 10, 12, 2, 4, 6]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
save(fig, "s10_day_risk.png")

# ---------------------------------------------------------------- 11 faults
fig, ax = plt.subplots(figsize=(8.2, 4.8))
nn, ff = df[c.FAULT] == 0, df[c.FAULT] == 1
ax.scatter(df.loc[nn, c.I], df.loc[nn, c.V], s=3, alpha=0.12, color=c.C1, rasterized=True)
ax.scatter(df.loc[ff, c.I], df.loc[ff, c.V], s=34, color=c.C2, edgecolor="white", linewidth=0.6, zorder=3)
ax.axhline(386, color=INK, ls="--", lw=1.4)
ax.text(57, 386.8, "386 V (−3.5 %)", fontsize=14, color=INK, ha="right", va="bottom")
ax.text(30, 412, "normal operation", fontsize=15, color=c.C1, fontweight="bold", ha="center")
ax.text(44, 352, "102 fault records", fontsize=15, color=c.C2, fontweight="bold", ha="center")
ax.set_xlabel("Line current (A)"); ax.set_ylabel("Voltage (V)"); ax.set_ylim(345, 418); ax.set_xlim(0, 58)
save(fig, "s11_faults.png")

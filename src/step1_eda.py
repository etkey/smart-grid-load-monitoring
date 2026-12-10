"""Step 1 – data quality, physics consistency checks and exploratory figures."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import config as c
from .data import load_data


RAW_COLS_NONNEG = [c.V, c.I, c.P, c.SOLAR, c.WIND, c.GRID, c.EXPORT, c.S, c.GHI]
DERIVED_COLS = {"hour", "minute_of_day", "dayofweek", "month", "date", "season", "is_workday", "is_working_day"}


def quality_report(df):
    """Completeness, time step, duplicates and value ranges (raw columns only)."""
    rows = []
    gaps = df[c.TS].diff().dropna()
    t0, t1 = df[c.TS].min(), df[c.TS].max()
    expected_n = int((t1 - t0) / pd.Timedelta("15min")) + 1 if pd.notna(t0) and pd.notna(t1) else len(df)
    rows.append(("Records", len(df), str(expected_n)))
    rows.append(("Time range", f"{t0} → {t1}", ""))
    rows.append(("Irregular time steps (≠15 min)", int((gaps != pd.Timedelta("15min")).sum()), "0"))
    rows.append(("Duplicate timestamps", int(df[c.TS].duplicated().sum()), "0"))
    for col, n in df.isna().sum().items():
        if n and col not in DERIVED_COLS:
            expected = "96 (first day: no history)" if col == c.PRED else "0"
            rows.append((f"Missing values: {col}", int(n), expected))
    neg = (df[[k for k in RAW_COLS_NONNEG if k in df]] < 0).sum().sum()
    rows.append(("Negative values in non-negative columns", int(neg), "0"))
    return pd.DataFrame(rows, columns=["Check", "Result", "Expected"])


def physics_checks(df):
    """Error rates of the physical identities that must hold in the data.

    A missing value in any input of a check counts as a violation (it cannot be verified)."""
    p_calc = np.sqrt(3) * df[c.V] * df[c.I] * df[c.PF] / 1000
    pf_calc = df[c.P] / np.sqrt(df[c.P] ** 2 + df[c.Q] ** 2)
    s_calc = np.sqrt(df[c.P] ** 2 + df[c.Q] ** 2)
    bal = df[c.P] - df[c.SOLAR] - df[c.WIND] - df[c.GRID] + df[c.EXPORT]
    vf_calc = (df[c.V] - c.NOMINAL_V) / c.NOMINAL_V * 100
    grid_calc = (df[c.P] - df[c.SOLAR] - df[c.WIND]).clip(lower=0)
    night_solar = df.loc[df["hour"] < 4, c.SOLAR]
    normal = df[c.FAULT] == 0
    checks = [
        ("3-phase power  P = √3·V·I·PF/1000", (df[c.P] - p_calc).abs(), "kW", 0.01),
        ("Power factor  PF = P/√(P²+Q²)", (df[c.PF] - pf_calc).abs(), "-", 0.001),
        ("Apparent power  S = √(P²+Q²)", (df[c.S] - s_calc).abs(), "kVA", 0.01),
        ("Energy balance  P = solar+wind+grid−export", bal.abs(), "kW", 0.01),
        ("Voltage fluctuation  VF = (V−400)/4", (df[c.VF] - vf_calc).abs(), "%", 0.01),
        ("Grid supply = max(0, P−solar−wind)", (df[c.GRID] - grid_calc).abs(), "kW", 0.01),
        ("Night (00–04) solar power", night_solar.abs(), "kW", 1e-9),
    ]
    rows = []
    for name, err, unit, tol in checks:
        bad = (err > tol) | err.isna()
        rows.append({"Check": name, "Max abs error": err.max(), "Mean abs error": err.mean(),
                     "Unit": unit, "Tolerance": tol,
                     "Violations": int(bad.sum()),
                     "Violation rate %": 100 * bad.mean(),
                     "Pass": bool(not bad.any())})
    v = df.loc[normal, c.V]
    out_band = ((v < c.EN50160_LOW) | (v > c.EN50160_HIGH) | v.isna()).sum()
    rows.append({"Check": "EN 50160 ±10 % band (non-fault records)", "Max abs error": np.nan,
                 "Mean abs error": np.nan, "Unit": "records", "Tolerance": 0,
                 "Violations": int(out_band), "Violation rate %": 100 * out_band / max(normal.sum(), 1),
                 "Pass": bool(out_band == 0)})
    return pd.DataFrame(rows)


def lag_correlations(df):
    s = df[c.P]
    return pd.DataFrame({
        "Lag": ["15 min", "1 hour", "1 day", "1 week"],
        "Autocorrelation of load": [s.autocorr(1), s.autocorr(4), s.autocorr(96), s.autocorr(672)],
    })


# ---------------------------------------------------------------- figures
def fig_daily_energy(df):
    d = df.set_index(c.TS)[[c.P, c.SOLAR, c.WIND, c.GRID]].resample("D").sum() / 4  # kWh
    d = d.rolling(7, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    for col, lab, colr in [(c.P, "Consumption", c.C1), (c.SOLAR, "Solar", c.C2),
                           (c.GRID, "Grid import", c.C3)]:
        ax.plot(d.index, d[col], color=colr, label=lab)
    ax.set_ylabel("kWh / day")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("Daily energy, 7-day rolling mean", pad=28)
    fig.savefig(c.FIG / "01_daily_energy.png"); plt.close(fig)


def fig_hourly_heatmap(df):
    piv = df.pivot_table(index="hour", columns="month", values=c.P, aggfunc="mean")
    cmap = LinearSegmentedColormap.from_list("seq", c.SEQ_CMAP)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap, origin="upper")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(0, 24, 2)); ax.set_ylabel("Hour of day"); ax.grid(False)
    ax.set_title("Mean load (kW) by hour and month")
    fig.colorbar(im, ax=ax, label="kW", shrink=0.85)
    fig.savefig(c.FIG / "02_load_heatmap_hour_month.png"); plt.close(fig)


def fig_profile_by_daytype(df):
    fig, ax = plt.subplots(figsize=(9, 4))
    order = [("Weekday", c.C1), ("Saturday", c.C2), ("Sunday", c.C3), ("Holiday", "#f2a600")]
    prof = df.groupby([c.DAYTYPE, "minute_of_day"])[c.P].mean()
    for dt, colr in order:
        s = prof.loc[dt]
        ax.plot(s.index / 60, s.values, color=colr, label=dt)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("kW"); ax.set_xticks(range(0, 25, 3))
    ax.set_title("Average daily load profile by day type")
    ax.legend(loc="upper left")
    fig.savefig(c.FIG / "03_profile_daytype.png"); plt.close(fig)


def fig_load_vs_temp(df):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    work = df[(df["is_workday"] == 1) & df["hour"].between(9, 17)]
    ax.scatter(work[c.TEMP], work[c.P], s=4, alpha=0.25, color=c.C1, label="Working hours", rasterized=True)
    ol = work[work[c.OVERLOAD] == 1]
    ax.scatter(ol[c.TEMP], ol[c.P], s=14, color=c.C2, label="Overload records", edgecolor="white", linewidth=0.5)
    ax.axhline(27.7, color=c.TEXT2, ls="--", lw=1)
    ax.text(14.5, 28.4, "≈ 27.7 kW  (40 A rated current)", color=c.TEXT2, fontsize=9)
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Load (kW)")
    ax.set_title("Load vs. temperature, weekdays 09–17")
    ax.legend(loc="upper left")
    fig.savefig(c.FIG / "04_load_vs_temperature.png"); plt.close(fig)


def fig_events_by_month(df):
    m = df.groupby(df[c.TS].dt.to_period("M"))[[c.OVERLOAD, c.FAULT]].sum()
    x = np.arange(len(m)); w = 0.4
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(x - w / 2, m[c.OVERLOAD], w - 0.03, color=c.C1, label="Overload records")
    ax.bar(x + w / 2, m[c.FAULT], w - 0.03, color=c.C2, label="Transformer-fault records")
    ax.set_xticks(x, [str(p) for p in m.index], rotation=45, ha="right")
    ax.set_ylabel("15-min records"); ax.set_title("Overload and fault records per month")
    ax.legend(loc="upper right")
    fig.savefig(c.FIG / "05_events_per_month.png"); plt.close(fig)


def fig_correlation(df):
    cols = [c.V, c.I, c.P, c.Q, c.PF, c.SOLAR, c.WIND, c.GRID, c.EXPORT, c.TEMP, c.HUM, c.PRICE,
            c.GHI, c.WSPEED, c.CAP, c.OVERLOAD, c.FAULT]
    corr = df[cols].corr()
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c22d2e"])
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    short = [s.split(" (")[0] for s in cols]
    ax.set_xticks(range(len(cols)), short, rotation=60, ha="right"); ax.set_yticks(range(len(cols)), short)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            if abs(v) >= 0.5 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.75 else c.TEXT)
    ax.set_title("Correlation matrix (|r| ≥ 0.5 labelled)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(c.FIG / "06_correlation.png"); plt.close(fig)


def fig_sample_week(df):
    wk = df[(df[c.TS] >= "2024-07-22") & (df[c.TS] < "2024-07-29")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax = axes[0]
    ax.plot(wk[c.TS], wk[c.P], color=c.C1, label="Consumption")
    ax.plot(wk[c.TS], wk[c.SOLAR], color=c.C2, label="Solar")
    ax.plot(wk[c.TS], wk[c.GRID], color=c.C3, label="Grid import")
    ax.set_ylabel("kW"); ax.legend(loc="upper left", ncol=3)
    ax.set_title("(a) Summer sample week, 22–28 July 2024")
    ax = axes[1]
    ax.plot(wk[c.TS], wk[c.I], color=c.C1, label="Line current")
    ax.axhline(c.RATED_CURRENT, color=c.C_RED, ls="--", lw=1)
    ax.text(wk[c.TS].iloc[0], c.RATED_CURRENT + 1, "Rated current 40 A", color=c.TEXT2, fontsize=9)
    ol = wk[wk[c.OVERLOAD] == 1]
    ax.scatter(ol[c.TS], ol[c.I], color=c.C2, s=16, zorder=3, label="Overload", edgecolor="white", linewidth=0.5)
    ax.set_ylabel("A"); ax.legend(loc="upper right"); ax.set_title("(b) Line current and rated current")
    fig.savefig(c.FIG / "07_sample_week_summer.png"); plt.close(fig)


def main():
    c.set_style()
    df = load_data()
    q = quality_report(df); q.to_csv(c.TAB / "01_data_quality.csv", index=False)
    ph = physics_checks(df); ph.to_csv(c.TAB / "02_physics_checks.csv", index=False)
    lc = lag_correlations(df); lc.to_csv(c.TAB / "03_load_autocorrelation.csv", index=False)
    desc = df.describe().T; desc.to_csv(c.TAB / "04_descriptive_stats.csv")
    for f in (fig_daily_energy, fig_hourly_heatmap, fig_profile_by_daytype, fig_load_vs_temp,
              fig_events_by_month, fig_correlation, fig_sample_week):
        f(df)
    pd.set_option("display.width", 200)
    print(q.to_string(index=False)); print(); print(ph.round(6).to_string(index=False)); print(); print(lc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

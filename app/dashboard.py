"""Smart-grid project dashboard.   Run:  streamlit run app/dashboard.py
Reads the outputs produced by `python run_all.py`."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as c          # noqa: E402
from src.data import load_data       # noqa: E402
from src.rules import classify_row   # noqa: E402

st.set_page_config(page_title="Smart Grid – Adana", layout="wide")
PALETTE = [c.C1, c.C2, c.C3, "#f2a600", "#ee7fac", "#008a17"]
LAYOUT = dict(template="plotly_white", colorway=PALETTE, margin=dict(l=10, r=10, t=40, b=10),
              hovermode="x unified", legend=dict(orientation="h", y=1.08))


@st.cache_data
def data():
    return load_data()


@st.cache_data
def table(name, **kw):
    return pd.read_csv(c.TAB / name, **kw)


if not (c.TAB / "08_forecast_results.csv").exists():
    st.error("Outputs not found. Run `python run_all.py` first.")
    st.stop()

df = data()
st.title("Smart Grid Load Monitoring: Adana small commercial site")
st.caption("Synthetic, physics-based data (50,000 records at 15-min resolution, 2024-01-01 → 2025-06-04). "
           "Not measured data.")

k1, k2, k3, k4, k5 = st.columns(5)
fs = json.load(open(c.TAB / "10_forecast_summary.json"))
k1.metric("Total consumption", f"{df[c.P].sum() / 4 / 1000:.1f} MWh")
k2.metric("Renewable / load", f"{100 * (df[c.SOLAR].sum() + df[c.WIND].sum()) / df[c.P].sum():.0f} %")
k3.metric("Overload records", f"{int(df[c.OVERLOAD].sum())}", f"{100 * df[c.OVERLOAD].mean():.2f} % of time",
          delta_color="off")
k4.metric("Transformer-fault records", f"{int(df[c.FAULT].sum())}", f"{100 * df[c.FAULT].mean():.2f} % of time",
          delta_color="off")
k5.metric("Day-ahead forecast MAE", f"{fs['best_mae']:.2f} kW", f"{-fs['improvement_%']:.0f} % vs. baseline",
          delta_color="inverse",
          help=f"With perfect weather forecast. Without weather: {fs['no_weather_mae']:.2f} kW "
               f"({-fs['no_weather_improvement_%']:.0f} %), the like-for-like comparison.")

tabs = st.tabs(["Data explorer", "Data quality", "Rules vs. labels", "Load forecast",
                "Overload warning", "Day-level risk", "Fault detection", "Rule checker"])

# ------------------------------------------------------------------ explorer
with tabs[0]:
    a, b, cc = st.columns([2, 2, 3])
    d0 = a.date_input("From", pd.Timestamp("2024-07-22"), min_value=df[c.TS].min(), max_value=df[c.TS].max())
    d1 = b.date_input("To", pd.Timestamp("2024-07-28"), min_value=df[c.TS].min(), max_value=df[c.TS].max())
    num_cols = [col for col in df.select_dtypes("number").columns
                if col not in ("hour", "minute_of_day", "dayofweek", "month", "is_workday")]
    cols = cc.multiselect("Series (max 3, same unit recommended)", num_cols,
                          default=[c.P, c.SOLAR, c.GRID], max_selections=3)
    sub = df[(df[c.TS] >= pd.Timestamp(d0)) & (df[c.TS] < pd.Timestamp(d1) + pd.Timedelta(days=1))]
    if len(sub) and cols:
        fig = px.line(sub, x=c.TS, y=cols)
        fig.update_layout(**LAYOUT, height=420, yaxis_title=None, legend_title=None)
        st.plotly_chart(fig, width="stretch")
        figI = go.Figure()
        figI.add_scatter(x=sub[c.TS], y=sub[c.I], name="Current (A)", line=dict(color=c.C1))
        figI.add_hline(y=c.RATED_CURRENT, line_dash="dash", line_color=c.C_RED, annotation_text="Rated 40 A")
        ol = sub[sub[c.OVERLOAD] == 1]
        figI.add_scatter(x=ol[c.TS], y=ol[c.I], mode="markers", name="Overload",
                         marker=dict(color=c.C2, size=8, line=dict(color="white", width=1)))
        figI.update_layout(**LAYOUT, height=300, title="Line current")
        st.plotly_chart(figI, width="stretch")
    with st.expander("Raw records for this range"):
        st.dataframe(sub.drop(columns=["date"]), width="stretch", height=300)

    st.subheader("Patterns")
    l, r = st.columns(2)
    piv = df.pivot_table(index="hour", columns="month", values=c.P, aggfunc="mean")
    fig = px.imshow(piv, color_continuous_scale=c.SEQ_CMAP, aspect="auto",
                    labels=dict(x="Month", y="Hour", color="kW"), title="Mean load by hour × month")
    fig.update_layout(template="plotly_white", margin=LAYOUT["margin"], height=420)
    l.plotly_chart(fig, width="stretch")
    prof = df.groupby([c.DAYTYPE, "hour"])[c.P].mean().reset_index()
    fig = px.line(prof, x="hour", y=c.P, color=c.DAYTYPE, title="Average daily profile by day type",
                  category_orders={c.DAYTYPE: ["Weekday", "Saturday", "Sunday", "Holiday"]})
    fig.update_layout(**LAYOUT, height=420)
    r.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ quality
with tabs[1]:
    st.subheader("Data quality")
    st.dataframe(table("01_data_quality.csv"), width="stretch", hide_index=True)
    st.subheader("Physics consistency checks (error rates)")
    st.caption("Every physical identity that must hold in a 3-phase system. Errors are rounding-level.")
    st.dataframe(table("02_physics_checks.csv"), width="stretch", hide_index=True)
    st.subheader("Load autocorrelation")
    st.dataframe(table("03_load_autocorrelation.csv"), hide_index=True)
    st.image(str(c.FIG / "06_correlation.png"))

# ------------------------------------------------------------------ rules
with tabs[2]:
    st.markdown(
        "**Finding:** both labels follow a deterministic physical rule.\n"
        "- `Overload Condition = 1` ⇔ **line current > 40 A** (feeder rating, ≈ 27.7 kW)\n"
        "- `Transformer Fault = 1` ⇔ **voltage drop > 3.5 %** (normal operation never goes below −2.8 %, faults are −4.3 … −12.3 %)\n\n"
        "A classifier trained on current/voltage would just relearn these rules (label leakage). "
        "The ML tasks therefore predict *ahead of time* or *without labels*.")
    st.dataframe(table("05_rule_vs_label.csv", index_col=0), width="stretch")
    st.image(str(c.FIG / "09_rule_separation.png"))
    sens = table("06_rule_threshold_sensitivity.csv")
    which = st.radio("Threshold sensitivity", ["overload", "fault"], horizontal=True)
    s = sens[sens["rule"] == which]
    fig = go.Figure()
    fig.add_scatter(x=s["threshold"], y=s["precision"], name="Precision", mode="lines+markers")
    fig.add_scatter(x=s["threshold"], y=s["recall"], name="Recall", mode="lines+markers")
    fig.update_layout(**LAYOUT, height=350, xaxis_title="Threshold (A)" if which == "overload" else "Threshold (VF %)",
                      yaxis_range=[0, 1.05])
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ forecast
with tabs[3]:
    st.markdown("**Task:** forecast every 15-min slot of tomorrow at midnight (day-ahead). "
                "Train = 2024, test = Jan–Jun 2025, time-ordered split. Load lags ≥ 1 day only (no leakage), "
                "incl. the same slot on the last 3 days of the same day type.\n\n"
                f"Main model: **{fs['best_model']}**, MAE {fs['best_mae']:.3f} kW ({-fs['improvement_%']:.0f} % vs. "
                f"baseline) assuming a perfect weather forecast; without weather {fs['no_weather_mae']:.3f} kW "
                f"({-fs['no_weather_improvement_%']:.0f} %). The Huber model has the lowest MAE "
                f"({fs['lowest_mae']:.3f} kW) but misses daily peaks more, which matter for overload planning.")
    res = table("08_forecast_results.csv", index_col=0)
    st.dataframe(res.style.format("{:.3f}").highlight_min(subset=["MAE (kW)", "RMSE (kW)", "MAPE (%)"], color="#cce3fd"),
                 width="stretch")
    pr = table("09_forecast_predictions_2025.csv", parse_dates=[c.TS])
    models = [m for m in pr.columns if m not in (c.TS, "actual")]
    a, b = st.columns([3, 2])
    chosen = a.multiselect("Models to plot", models, default=[fs["best_model"], "Baseline: dataset Predicted Load"],
                           max_selections=3)
    wk = b.date_input("Week starting", pd.Timestamp("2025-05-19"), min_value=pr[c.TS].min(), max_value=pr[c.TS].max())
    w = pr[(pr[c.TS] >= pd.Timestamp(wk)) & (pr[c.TS] < pd.Timestamp(wk) + pd.Timedelta(days=7))]
    fig = go.Figure()
    fig.add_scatter(x=w[c.TS], y=w["actual"], name="Actual", line=dict(color="#666666", width=2))
    for i, m in enumerate(chosen):
        fig.add_scatter(x=w[c.TS], y=w[m], name=m, line=dict(color=PALETTE[i], width=1.6))
    fig.update_layout(**LAYOUT, height=420, yaxis_title="kW")
    st.plotly_chart(fig, width="stretch")
    l, r = st.columns(2)
    l.image(str(c.FIG / "12_forecast_feature_importance.png"))
    r.image(str(c.FIG / "13_forecast_residuals.png"))

# ------------------------------------------------------------------ overload warning
with tabs[4]:
    st.markdown("**Task:** at time *t*, predict whether the feeder will be overloaded at *t + h*, using only "
                "information available at *t*. Train = Jan–Jul 2024, test = Aug 2024 – Jun 2025. "
                "Overloads are rare (0.3 %), so we report PR-AUC, recall and events, not accuracy.\n\n"
                "- **Warned before onset**: the alarm came *before* the overload started. 'Events caught' also counts "
                "alarms raised while the overload was already running.\n"
                "- **Finding:** at 15 min a train-tuned threshold on the current load beats the ML models; at 30 min "
                "neither is clearly better. From ~1 h ahead LightGBM beats the baselines (PR-AUC ≈ 0.27 vs 0.15; "
                "paired 95 % bootstrap interval of the gain 0.002 to 0.196) and warns before onset for more events. 3 test events are winter heating overloads with no example in training.")
    ow = table("11_overload_warning_results.csv")
    st.dataframe(ow.style.format(precision=3), width="stretch", hide_index=True)
    l, r = st.columns(2)
    l.image(str(c.FIG / "14_overload_pr_curve.png"))
    r.image(str(c.FIG / "15_overload_horizon_tradeoff.png"))
    op = table("12_overload_warning_predictions.csv", parse_dates=[c.TS])
    d = st.date_input("Inspect test day", pd.Timestamp("2024-08-29"), min_value=op[c.TS].min(), max_value=op[c.TS].max())
    day = op[(op[c.TS] >= pd.Timestamp(d) - pd.Timedelta(days=1)) & (op[c.TS] < pd.Timestamp(d) + pd.Timedelta(days=2))]
    fig = go.Figure()
    fig.add_scatter(x=day[c.TS], y=day["prob_lgbm"], name="P(overload in 1 h), LightGBM")
    ev = day[day["actual_overload_in_1h"] == 1]
    fig.add_scatter(x=ev[c.TS], y=[1.02] * len(ev), mode="markers", name="Actual overload 1 h later",
                    marker=dict(color=c.C2, size=8))
    fig.update_layout(**LAYOUT, height=350, yaxis_range=[0, 1.08])
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ day-level risk
with tabs[5]:
    st.markdown("**Task:** at 00:00, will today contain any overload? Useful for rescheduling workshop machines. "
                "Train days before 2024-08-01, test after. Thresholds chosen on train only so that every train "
                "overload day is caught.")
    st.dataframe(table("15_day_risk_results.csv", index_col=0).style.format(precision=3), width="stretch")
    st.markdown("A one-line rule, **working day and forecast max temperature > 30 °C**, matches the ML models. "
                "The 3 missed days are winter heating mornings, which never occur in the training period.")
    st.image(str(c.FIG / "20_day_risk.png"))

# ------------------------------------------------------------------ fault detection
with tabs[6]:
    st.markdown("**Task:** can an unsupervised detector (never shown a label) find the transformer faults?")
    st.dataframe(table("13_fault_anomaly_results.csv", index_col=0).style.format(precision=3), width="stretch")
    st.markdown("Isolation Forest on **all** electrical columns finds almost none of the faults (1 of 150 flagged "
                "records). It flags other rare states instead: overloads (about a third) and high-export / low-PF "
                "moments. With voltage alone it ranks the faults perfectly, but that is expected: the fault label "
                "*is* a voltage threshold. The lesson is that domain knowledge decides which features to use.")
    st.dataframe(table("14_anomaly_flag_breakdown.csv", index_col=0))
    st.image(str(c.FIG / "19_fault_operating_points.png"))

# ------------------------------------------------------------------ live rule checker
with tabs[7]:
    st.subheader("Interactive if-else rule")
    a, b = st.columns(2)
    v = a.slider("Line-to-line voltage (V)", 340.0, 420.0, 400.0, 0.5)
    i = b.slider("Line current (A)", 0.0, 60.0, 20.0, 0.5)
    vf = (v - c.NOMINAL_V) / c.NOMINAL_V * 100
    state = classify_row(i, vf)
    p = 3 ** 0.5 * v * i * 1.0 / 1000
    st.metric("Classification", state)
    st.write(f"Voltage fluctuation = {vf:+.2f} %, power at PF = 1 ≈ {p:.1f} kW")
    st.code(f"""if voltage_fluctuation < {c.FAULT_VF_THRESHOLD}:   # {vf:+.2f}
    state = "TRANSFORMER FAULT"
elif current > {c.RATED_CURRENT:.0f}:                 # {i:.1f}
    state = "OVERLOAD"
else:
    state = "NORMAL"
# -> {state}""", language="python")

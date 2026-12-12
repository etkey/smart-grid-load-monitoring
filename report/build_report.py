"""Build the final report (English) into the faculty template.

usage: build_report.py <template.docx> <out.docx> [pages.json]
All numbers are read from outputs/ (produced by run_all.py) and data/raw_data.csv.
"""
import copy, json, re, sys
from pathlib import Path

import pandas as pd
import docx
from docx.oxml import parse_xml
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import docx_helpers as H                                     # noqa: E402
from docx_helpers import (W, P, runs, rpr, h1, h2, para, bullet, lead, caption, eq, table, code_block, spacer,
                          ppr_insert, set_text, ptext, replace_in, set_spacing, set_widths, ref_para, rebuild_two_col,
                          clear_borders, highlight_placeholders, set_jc)   # noqa: E402
from src import config as c                                  # noqa: E402
from src.data import load_data                               # noqa: E402

TPL, OUT = sys.argv[1:3]
PAGES = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
ROOT = Path(__file__).resolve().parents[1]
FIG, TAB, SHOT = c.FIG, c.TAB, c.OUT / "app_screenshots"

doc = docx.Document(TPL)
H.init(doc)
body = doc.element.body
E = list(body.iterchildren())


def pg(key):
    return str(PAGES.get(key, "0"))


def fm(x, d=3):
    t = f"{x:,.{d}f}"
    if float(x) == 0: t = t.lstrip("-")
    return t.replace("-", "−")


def pct(x, d=1):
    return fm(x, d) + "\u00a0%"


# ======================================================================= numbers
df = load_data()
N = len(df)
desc = df.drop(columns=["hour", "minute_of_day", "dayofweek", "month", "is_workday", "is_working_day"]).describe().T
phys = pd.read_csv(TAB / "02_physics_checks.csv")
acf = pd.read_csv(TAB / "03_load_autocorrelation.csv").set_index("Lag")["Autocorrelation of load"]
rules = pd.read_csv(TAB / "05_rule_vs_label.csv", index_col=0)
sens = pd.read_csv(TAB / "06_rule_threshold_sensitivity.csv")
fc = pd.read_csv(TAB / "08_forecast_results.csv", index_col=0)
fs = json.loads((TAB / "10_forecast_summary.json").read_text())
noise = pd.read_csv(TAB / "17_forecast_weather_noise.csv")
ow = pd.read_csv(TAB / "11_overload_warning_results.csv")
dr = pd.read_csv(TAB / "15_day_risk_results.csv", index_col=0)
an = pd.read_csv(TAB / "13_fault_anomaly_results.csv", index_col=0)
anb = pd.read_csv(TAB / "14_anomaly_flag_breakdown.csv", index_col=0)["records"]
owci = pd.read_csv(TAB / "18_overload_warning_ci.csv")
owd = pd.read_csv(TAB / "19_overload_warning_diff_ci.csv")
drci = pd.read_csv(TAB / "20_day_risk_ci.csv")
drd = pd.read_csv(TAB / "21_day_risk_diff_ci.csv")

e_load = df[c.P].sum() / 4 / 1000
e_solar = df[c.SOLAR].sum() / 4 / 1000
e_wind = df[c.WIND].sum() / 4 / 1000
e_imp = df[c.GRID].sum() / 4 / 1000
e_exp = df[c.EXPORT].sum() / 4 / 1000
ren_share = 100 * (e_solar + e_wind) / e_load
self_cons = 100 * (e_solar + e_wind - e_exp) / (e_solar + e_wind)
y24 = df[df[c.TS].dt.year == 2024]
solar_yield = y24[c.SOLAR].sum() / 4 / 30
wind_cf = 100 * y24[c.WIND].mean() / 10
r_temp = df[c.P].corr(df[c.TEMP])
wk = df[df[c.DAYTYPE] == "Weekday"].groupby("hour")[c.P].mean()
night_base = df[df["hour"].between(0, 5)][c.P].mean()
ol = df[c.OVERLOAD] == 1
ol_ev = int(((df[c.OVERLOAD] == 1) & (df[c.OVERLOAD].shift(fill_value=0) == 0)).sum())
f_ev = int(((df[c.FAULT] == 1) & (df[c.FAULT].shift(fill_value=0) == 0)).sum())
ol_summer = int(df.loc[ol & df["month"].isin([6, 7, 8, 9]), c.OVERLOAD].sum())
ol_hours = df.loc[ol, "hour"]
ol_weekday = 100 * df.loc[ol, "is_workday"].mean()
ol_sat = 100 * (df.loc[ol, c.DAYTYPE] == "Saturday").mean()
ol_working = 100 * df.loc[ol, "is_working_day"].mean()
ol_time_min = df.loc[ol, c.TS].dt.strftime("%H:%M").min()
ol_time_max = df.loc[ol, c.TS].dt.strftime("%H:%M").max()
ol_temp = df.loc[ol, c.TEMP].mean()
nf = df[c.FAULT] == 0
v_norm_min, v_norm_max = df.loc[nf, c.V].min(), df.loc[nf, c.V].max()
vf_norm_min = df.loc[nf, c.VF].min()
v_f_min, v_f_max = df.loc[~nf, c.V].min(), df.loc[~nf, c.V].max()
vf_f_max = df.loc[~nf, c.VF].max()
i_max_norm = df.loc[~ol, c.I].max()

F_BASE = "Baseline: dataset Predicted Load"
F_MAIN, F_NW, F_HUB = "LightGBM (with weather)", "LightGBM (no weather)", "LightGBM Huber, 3-seed avg (with weather)"
def fcv(m, col="MAE (kW)"): return fc.loc[m, col]
def owv(model, h, col):
    r = ow[(ow["model"] == model) & (ow["horizon (min)"] == h)]
    return r[col].iloc[0]
LG, LR = "LightGBM", "Logistic regression"
BL, PS = "Baseline: load now ≥ X kW (train-tuned)", "Baseline: persistence (overloaded now)"
rule_name = [i for i in dr.index if i.startswith("Rule")][0]


def oci(m, h, metric):
    r = owci[(owci["model"] == m) & (owci["horizon (min)"] == h) & (owci["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def odiff(h, metric):
    r = owd[(owd["horizon (min)"] == h) & (owd["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def dci(m, metric):
    r = drci[(drci["model"] == m) & (drci["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def ddiff(m, metric):
    r = drd[(drd["model"] == m) & (drd["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def rng(lh, d=2, pc=False):
    f = (lambda v: fm(100 * v, 0)) if pc else (lambda v: fm(v, d))
    return f"{f(lh[0])} to {f(lh[1])}" + ("\u00a0%" if pc else "")
an_all, an_v = "Isolation Forest (all electrical)", "Isolation Forest (voltage only)"
n_tests = 18

# ======================================================================= registry
HEADS, TABLES, FIGURES = [], [], []
def H1(t): HEADS.append((t, 1)); return h1(t)
def H2(t): HEADS.append((t, 2 if t.count(".") <= 2 else 3)); return h2(t)
def TCAP(t): TABLES.append(t); return caption(t, keep=True)
def FCAP(t): FIGURES.append(t); return caption(t)


def fig(path, cap, width=16):
    A(H.figure(path, width)); A(FCAP(cap)); A(spacer())


def tab(cap, header, rows, widths, align=None, sz=20, bold_first_col=False, keep_rows=10):
    A(TCAP(cap)); A(table(header, rows, widths, align=align, sz=sz, bold_first_col=bold_first_col, keep_rows=keep_rows)); A(spacer())


new = []
A = new.append

# ======================================================================= cover
assert "ABSTRACT" in ptext(E[8]) and "CONTENTS" in ptext(E[37]) and "ABBREVIATIONS" in ptext(E[41])
assert "LIST OF TABLES" in ptext(E[45]) and "LIST OF FIGURES" in ptext(E[48]) and "INTRODUCTION" in ptext(E[52])
replace_in(E[1], "MULTI-DICIPLINARY", "MULTI-DISCIPLINARY")
replace_in(E[1], "PROJECT TITLE", "DATA VISUALIZATION AND MACHINE LEARNING APPLICATIONS ON SMART GRID REAL-TIME LOAD MONITORING DATA")
STUDENTS = [("2022555462", "ENES TALHA KELEŞ"), ("2023513029", "ENGİN ÇELİK")]
srows = [r for r in E[3].findall(qn("w:tr")) if "STUDENT NUMBER" in ptext(r)]
for row, (num, name) in zip(srows, STUDENTS):
    for p in row.iter(qn("w:p")):
        if "STUDENT NUMBER" in ptext(p): set_text(p, f"{num}-{name}")
for row in srows[len(STUDENTS):]:
    E[3].remove(row)
replace_in(E[7], "2025", "2026")
tblpPr = E[7].find(qn("w:tblPr")).find(qn("w:tblpPr"))       # date block floated onto the abstract page
if tblpPr is not None: E[7].find(qn("w:tblPr")).remove(tblpPr)

# ======================================================================= abstract
ABSTRACT = (
    "Smart grids depend on reliable load forecasts and on early warnings of overload and equipment faults. This "
    "multidisciplinary project applies data visualization and machine learning to 15-minute load monitoring data. "
    "The interim phase showed that the Kaggle dataset assigned to the project had no temporal or physical structure, "
    "so a physics-based replacement was generated for a small commercial site in Adana: 50,000 records from January "
    "2024 to June 2025 with a three-phase 400 V connection, a 30 kWp photovoltaic plant, a 10 kW wind turbine and a "
    "40 A feeder. The data are synthetic and are treated as such. "
    f"Eight physical consistency checks pass on every record. The two operating labels were found to be exact rules: "
    f"overload means a line current above 40 A and a transformer fault means a voltage drop of more than 3.5 %. "
    f"Training a classifier on the same-time current or voltage would therefore only relearn the label, so the "
    f"machine learning tasks were defined as predictions made before the event. A day-ahead LightGBM load forecast "
    f"reaches a mean absolute error of {fm(fcv(F_NW))} kW without weather inputs, {pct(fs['no_weather_improvement_%'], 0)} "
    f"lower than the naive forecast supplied with the data ({fm(fcv(F_BASE))} kW), and {fm(fcv(F_MAIN))} kW with a "
    f"perfect weather forecast. For overload warnings, a tuned threshold on the present load beats the models 15 "
    f"minutes ahead and matches them at 30 minutes; from one hour ahead LightGBM nearly doubles the precision–recall area of that baseline "
    f"({fm(owv(LG, 60, 'PR-AUC'), 2)} against {fm(owv(BL, 60, 'PR-AUC'), 2)}), although a weekly block bootstrap "
    f"puts the 95 % interval of this gain at only {rng(odiff(60, 'PR-AUC'), 3)}. A one-line rule, working day and "
    f"forecast maximum temperature above 30 °C, identifies {int(dr.loc[rule_name, 'overload days caught'])} of "
    f"{int(dr.loc[rule_name, 'overload days'])} overload days in the test period. An independent audit of the "
    "pipeline found no data leakage but corrected the evaluation of the warning task and strengthened the leakage "
    "tests. The analysis is delivered as tested Python code and an offline desktop application. The study shows "
    "that physical knowledge, simple baselines and leakage control decide whether machine learning results on grid "
    "data can be trusted."
)
KEYWORDS = "Keywords: Smart Grid; Load Forecasting; Overload Warning; Data Leakage; Data Visualization"
assert len(ABSTRACT.split()) <= 500, len(ABSTRACT.split())
set_text(E[9], ABSTRACT); set_jc(E[9], "both"); set_spacing(E[9], 0, 120, 276)
set_text(E[11], KEYWORDS)
for k in range(12, 37): body.remove(E[k])                    # blank spacer lines before CONTENTS
for k in (39, 40, 43, 44, 47, 50):    # blank lines / page-break paragraphs after the front-matter tables: they overflow
    if not ptext(E[k]).strip():       # onto empty pages when a table fills its page; use page-break-before instead
        body.remove(E[k])
for k in (41, 45, 48):
    for br in list(E[k].iter(qn("w:br"))): br.getparent().remove(br)
    ppr_insert(E[k], "w:pageBreakBefore")
ppr_insert(E[37], "w:pageBreakBefore")

# sections: cover (no number) | front matter (i, ii, …) | body (1, 2, …)
sect = E[51].find(qn("w:pPr")).find(qn("w:sectPr"))
cover_sect = copy.deepcopy(sect)
for t in ("w:footerReference", "w:titlePg", "w:pgNumType"):
    for el in cover_sect.findall(qn(t)): cover_sect.remove(el)
E[7].addnext(parse_xml(f'<w:p {W}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'
                       f'<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr></w:pPr></w:p>'))
E[7].getnext().find(qn("w:pPr")).append(cover_sect)
for br in E[8].iter(qn("w:br")): br.getparent().remove(br)
sect.find(qn("w:pgNumType")).set(qn("w:fmt"), "lowerRoman"); sect.find(qn("w:pgNumType")).set(qn("w:start"), "1")
if sect.find(qn("w:titlePg")) is not None: sect.remove(sect.find(qn("w:titlePg")))
final_sect = E[-1]
fpg = final_sect.find(qn("w:pgNumType"))
foot = sect.find(qn("w:footerReference"))
if final_sect.find(qn("w:footerReference")) is None and foot is not None:
    final_sect.insert(0, copy.deepcopy(foot))

# ======================================================================= 1 INTRODUCTION
A(H1("1. INTRODUCTION"))
A(H2("1.1. Background"))
A(para("Smart grids combine digital monitoring and control with conventional power systems so that demand, local "
       "generation and network limits can be managed in real time (Fang et al., 2012). Most smart meters record "
       "consumption every 15 minutes, and load analysis, load forecasting and load management are the main uses of "
       "these data (Wang et al., 2019). Short-term load forecasting (STLF), from one hour to one day ahead, supports "
       "scheduling, the integration of renewable generation and the operation of local networks (Ibrahim et al., "
       "2022). A second use of the same data is protection: a feeder or a transformer has a rated current, and "
       "operators want to know before that rating is exceeded."))
A(para("The literature reviewed in Section 2 reports increasingly complex deep learning models for STLF (Asiri et al., "
       "2024; Wen et al., 2024). At the same time, studies on data quality and leakage show that results can be "
       "overstated when the data are flawed, when the evaluation uses information from the future or when no simple "
       "baseline is reported (Kapoor & Narayanan, 2023; Hewamalage et al., 2023). This project addresses both sides: "
       "it builds forecasting and warning models, and it checks at every step whether the results are physically "
       "plausible and fairly evaluated."))
A(H2("1.2. Interim Findings and Change of Dataset"))
A(para("The interim phase analysed the Smart Grid Real-Time Load Monitoring Dataset (Ziya, n.d.) that was assigned "
       "to the project. The checks showed that it is synthetic and has no usable structure: active power equalled "
       "voltage times current regardless of the power factor, solar power was produced at night, renewable "
       "generation was about six times the load with no record of the surplus, and the load had no daily or weekly "
       "pattern. No model forecast the load better than the training mean, and the labels could not be predicted "
       "better than chance. The interim report therefore planned to repeat the pipeline on a measured household "
       "dataset (Hébrail & Bérard, 2006) and to test the labels with a permutation test (Ojala & Garriga, 2010)."))
A(para("After the interim report, a physics-based replacement dataset was generated within the team by Engin Çelik. "
       "It keeps the 50,000 timestamps of the original file and replaces every variable with values computed from "
       "electrical and climatic models of a small commercial building in Adana (Section 3.1). The new data have "
       "daily, weekly and seasonal structure, a closed energy balance and physically meaningful labels. The planned "
       "measured reference and the permutation test were therefore no longer needed: the measured reference was "
       "meant to show that the pipeline can beat naive baselines on structured data, which the new dataset allows "
       "directly, and the labels turned out to be deterministic rules (Section 4.3), which makes a permutation test "
       "unnecessary. The data remain synthetic, and every result in this report describes the generator, not a real "
       "building (Jordon et al., 2022)."))
A(H2("1.3. Objectives and Scope"))
A(para("The objectives of the final phase are listed in Table 1.1 with a measurable success criterion for each. "
       "Section 5 reports whether each criterion was met."))
tab("Table 1.1. Objectives and success criteria.", ["Objective", "Success criterion"], [
    ["O1: Validate the data", "All physical identities of a three-phase system and the energy balance hold within rounding error; data quality documented."],
    ["O2: Explore and visualize", "Daily, weekly and seasonal patterns, weather dependence and label occurrence shown in figures."],
    ["O3: Explain the labels", "A physical if-else rule reproduces each label; agreement with the labels reported."],
    ["O4: Day-ahead load forecast", "A model beats the naive day-ahead forecast of the dataset in MAE on a later test period, using only information available at the forecast time."],
    ["O5: Overload warning", "A model or rule warns of overloads before they start, compared with tuned simple baselines."],
    ["O6: Fault detection", "The ability of an unsupervised detector to find transformer faults is measured honestly."],
    ["O7: Offline application", "A desktop application runs without internet, a server, a web browser or a Python installation and shows the same numbers as the report."],
    ["O8: Reproducibility", "One command reproduces every table and figure; automated tests detect leakage."],
], [2700, 6360], align=["left", "left"], bold_first_col=True)
A(lead("In scope:"))
for t in ["validation, visualization and modelling of the regenerated 15-minute dataset;",
          "rule-based labelling, day-ahead load forecasting, overload warning at horizons of 15 minutes to 2 hours and one day, and unsupervised fault detection;",
          "a tested analysis package and an offline desktop application."]:
    A(bullet(t))
A(lead("Out of scope:"))
for t in ["real-time deployment, data streaming and integration with grid control systems;",
          "new measurements and hardware;",
          "the deep learning architectures reviewed in Section 2, which are not needed to answer the questions of this study."]:
    A(bullet(t))
A(H2("1.4. Structure of the Report"))
A(para("Section 2 reviews the literature on load forecasting, fault and anomaly detection, data quality, leakage and "
       "forecast evaluation. Section 3 describes the dataset, the software, the checks, the rules, the features, the "
       "models, the evaluation design, the desktop application and the tests. Section 4 presents and discusses the "
       "results, including the findings of an independent audit of the pipeline. Section 5 summarizes the "
       "conclusions, limitations and future work. The appendices contain code excerpts, additional figures, "
       "descriptive statistics and instructions for reproducing the results."))

# ======================================================================= 2 LITERATURE REVIEW
A(H1("2. LITERATURE REVIEW"))
A(H2("2.1. Smart Grids and Short-Term Load Forecasting"))
A(para("Fang et al. (2012) describe the smart grid as a power grid with two-way flows of electricity and information, "
       "built from a smart infrastructure, a smart management system and a smart protection system. Wang et al. "
       "(2019) review smart meter data analytics and identify load analysis, load forecasting and load management as "
       "the key applications, with the detection of bad data and energy theft as separate topics. Ibrahim et al. "
       "(2022) identify the previous day's and previous week's load, together with temperature, as the main "
       "predictors of short-term demand. These three groups of inputs are also the main features of this project "
       "(Section 3.5)."))
A(para("Early forecasting approaches used statistical models such as ARMA and ARIMA (Hyndman & Athanasopoulos, 2021) "
       "and classical artificial intelligence techniques (Aburiyana & El-Hawary, 2017). Recent studies use deep and "
       "hybrid architectures: Asiri et al. (2024) combine a convolutional bidirectional LSTM with an autoencoder tuned "
       "by Beluga Whale Optimization, and Wen et al. (2024) combine a gated recurrent unit, a temporal convolutional "
       "network and an attention mechanism. LSTM networks (Hochreiter & Schmidhuber, 1997) have also been applied to "
       "individual households (Kong et al., 2019), and Dong et al. (2025) survey about 650 deep learning studies. For "
       "tabular data with engineered features, tree ensembles are a strong and cheap alternative: random forests "
       "average decorrelated trees (Breiman, 2001), and gradient boosting (Friedman, 2001) became scalable with "
       "XGBoost (Chen & Guestrin, 2016) and LightGBM (Ke et al., 2017). Table 2.1 summarizes the forecasting studies."))
tab("Table 2.1. Summary of related forecasting studies.", ["Reference", "Method", "Data", "Reported result"], [
    ["Aburiyana & El-Hawary (2017)", "Statistical and AI techniques", "Review", "–"],
    ["Ibrahim et al. (2022)", "Several machine learning models", "Panama grid", "Deep regression: R² = 0.93, MAPE = 2.9 %"],
    ["Asiri et al. (2024)", "CBLSTM-AE with BWO", "FE and Dayton grids", "AER 3.43 (FE), 2.26 (Dayton)"],
    ["Wen et al. (2024)", "GRU + TCN + attention", "GEFCom2014, ERCOT, AEMO, NYISO", "Lower MAPE and inference time than baselines"],
    ["Kong et al. (2019)", "LSTM", "Residential smart meters", "Better than benchmarks for volatile household load"],
], [2500, 2300, 2160, 2100], align=["left"] * 4)
A(para("The reported gains cannot be compared directly, because the studies use different datasets, metrics and "
       "baselines. Makridakis et al. (2018) showed on the M3 competition data that popular machine learning methods "
       "were often less accurate than simple statistical methods, which is why every model in this project is "
       "compared with naive and tuned baselines."))
A(H2("2.2. Overload, Fault and Anomaly Detection"))
A(para("Mohammadi Shakiba et al. (2023) survey machine learning methods for fault detection, classification and "
       "location in transmission lines, from decision trees to neural networks. Guato Burgos et al. (2024) review "
       "artificial intelligence approaches for smart grid anomaly detection, covering data integrity attacks, "
       "intrusions and infrastructure faults. Unsupervised detectors are attractive when labels are rare; the "
       "Isolation Forest isolates anomalies with random splits and needs no labels (Liu et al., 2008). Fault and "
       "overload events are rare, so classifiers face strongly imbalanced classes (He & Garcia, 2009), and Saito "
       "and Rehmsmeier (2015) show that precision–recall analysis is more informative than ROC analysis in this "
       "setting. For protection, the timing of a warning matters as much as its accuracy: an alarm raised after an "
       "overload has started is not a warning."))
A(H2("2.3. Data Quality, Leakage and Evaluation"))
A(para("Sambasivan et al. (2021) describe data cascades, problems that start in the data and surface late in a "
       "project, and report them in 92 % of the projects they studied. Gebru et al. (2021) propose datasheets that "
       "document how a dataset was created, and Altamimi et al. (2024) call for better documentation and synthetic "
       "data generation for public smart grid datasets. Data leakage, the use of information that would not be "
       "available at prediction time, is a second source of misleading results (Kaufman et al., 2012); Kapoor and "
       "Narayanan (2023) found leakage in 294 papers across 17 fields. Hewamalage et al. (2023) list pitfalls of "
       "forecast evaluation, and Bergmeir and Benítez (2012) discuss cross-validation for time series. Hyndman and "
       "Koehler (2006) explain the strengths and weaknesses of MAE, RMSE and MAPE. Finally, synthetic data contain "
       "only the relationships built into their generator (Jordon et al., 2022), so results obtained on them must be "
       "read as statements about the generator."))
A(H2("2.4. Position of This Project"))
A(para("The forecasting studies above focus on model architectures and utility-level load. This project studies a "
       "single site with on-site solar and wind generation, power quality variables and operating labels, and puts "
       "validation, leakage control and baselines before model complexity. It asks three practical questions: how "
       "well can tomorrow's load be forecast, how early can an overload be predicted, and can faults be found without "
       "labels. It also delivers the analysis as an offline tool for engineers without programming knowledge."))

# ======================================================================= 3 MATERIAL AND METHOD
A(H1("3. MATERIAL AND METHOD"))
A(para("This section describes the data, tools and methods. Figure 3.1 summarizes the workflow: the dataset is "
       "validated and explored (Step 1), the labels are compared with physical rules (Step 2), four prediction "
       "tasks are modelled with time-ordered splits (Step 3), and tests and an independent audit check the "
       "pipeline. All results are written to one output folder that feeds both this report and the desktop "
       "application."))
fig(FIG / "report_workflow.png", "Figure 3.1. Workflow of the analysis.", 16)
A(H2("3.1. Dataset"))
A(para(f"The dataset is a physics-based regeneration of the Smart Grid Real-Time Load Monitoring Dataset (Ziya, n.d.). "
       f"It keeps the original timestamps, {N:,} records every 15 minutes from 1 January 2024 00:00 to 4 June 2025 "
       f"19:45, and describes a small commercial building (office and light workshop) in Adana. Table 3.1 lists the "
       f"assumptions and summary sheets are documented in the accompanying workbook (genel_veriler.xlsx). "
       f"The generator script (gen.py, fixed seed 20241) was run offline to create the data file and is not "
       f"bundled in the analysis repository."))
tab("Table 3.1. Site assumptions of the regenerated dataset.", ["Item", "Value", "Note"], [
    ["Location", "Adana (37.00° N, 35.32° E)", "Local time UTC+3"],
    ["Site", "Small commercial building", "Weekdays 08:00–18:00, Saturday 08:00–13:00; closed on Sundays and holidays"],
    ["Connection", "3-phase, 400 V line-to-line", "Voltage column is the line-to-line RMS voltage"],
    ["Solar plant", "30 kWp, 27 kW inverter", "South-facing, 25° tilt, 12 % system losses"],
    ["Wind turbine", "10 kW, 18 m hub", "Cut-in 3 m/s, rated 11 m/s"],
    ["Feeder rating", "40 A", "Basis of the overload label"],
    ["Compensation", "Static, 0.5 kVAR steps", "Target power factor 1"],
    ["Climate", "MGM 1991–2020 normals", "Monthly temperature and sunshine (Meteoroloji Genel Müdürlüğü, n.d.)"],
], [2000, 2700, 4360], align=["left"] * 3, bold_first_col=True)
A(para("The load is the sum of a base load, office load driven by occupancy, cooling above 24 °C, heating below "
       "15 °C and workshop machines that run one to three times a day for 30 to 90 minutes. Solar power follows the "
       "sun position, a clear-sky irradiance model (Haurwitz, 1945), a cloudiness factor derived from the monthly "
       "sunshine duration, a diffuse-fraction correlation (Erbs et al., 1982) and the cell temperature. Wind power "
       "follows a turbine power curve. Grid supply and export close the energy balance exactly, and the current "
       "follows from the three-phase power equation (Section 3.3). Transformer faults are rare events of one to four "
       "hours in which the voltage collapses by 6 to 12\u00a0% below the pre-fault voltage (giving voltage fluctuations "
       "of −4.3 to −12.3\u00a0% relative to 400 V). The column 'Predicted Load' is a naive day-ahead forecast "
       "built only from past load: the average of yesterday and last week at the same time if the day types match, "
       "otherwise last week (falling back to yesterday during the first week). Table 3.2 lists all 22 columns."))
VARS = [(c.V, "V", "Line-to-line voltage"), (c.I, "A", "Line current"), (c.P, "kW", "Active power consumed"),
        (c.Q, "kVAR", "Reactive power at the meter"), (c.PF, "–", "Power factor"), (c.S, "kVA", "Apparent power"),
        (c.SOLAR, "kW", "PV generation"), (c.WIND, "kW", "Wind generation"), (c.GRID, "kW", "Power drawn from the grid"),
        (c.EXPORT, "kW", "Power fed into the grid"), (c.VF, "%", "Deviation from 400 V"), (c.CAP, "kVAR", "Compensation in service"),
        (c.TEMP, "°C", "Air temperature"), (c.HUM, "%", "Relative humidity"), (c.GHI, "W/m²", "Global horizontal irradiance"),
        (c.WSPEED, "m/s", "Wind speed at hub"), (c.PRICE, "USD/kWh", "Hypothetical market-like price"),
        (c.PRED, "kW", "Naive day-ahead forecast"), (c.OVERLOAD, "0/1", "Overload label"), (c.FAULT, "0/1", "Transformer-fault label")]
rows = [["Timestamp", "UTC+3", "2024-01-01 00:00 – 2025-06-04 19:45", "15-minute time stamp"]]
for col, u, d in VARS:
    rng_str = "0 or 1" if u == "0/1" else f"{fm(desc.loc[col, 'min'], 2)} – {fm(desc.loc[col, 'max'], 2)}"
    rows.append([col.split(" (")[0], u, rng_str, d])
rows.append(["Day Type", "–", "Weekday, Saturday, Sunday, Holiday", "Calendar, incl. Turkish public holidays"])
tab("Table 3.2. Variables of the dataset.", ["Variable", "Unit", "Range", "Description"], rows,
    [2700, 1200, 2460, 2700], align=["left", "center", "center", "left"])
A(H2("3.2. Software and Hardware"))
A(para("The analysis is written in Python (Van Rossum & Drake, 2009). Table 3.3 lists the software stack with the "
       "versions used. All experiments run on a laptop with an AMD Ryzen 7 5700U processor under Linux; no GPU is "
       "needed, and the complete pipeline runs in about two minutes. Random seeds are fixed."))
import importlib.metadata as md
def ver(p): return md.version(p)
tab("Table 3.3. Software stack.", ["Component", "Version", "Use"], [
    ["Python (Van Rossum & Drake, 2009)", sys.version.split()[0], "Programming language"],
    ["pandas (McKinney, 2010)", ver("pandas"), "Data loading, time features, aggregation"],
    ["NumPy (Harris et al., 2020)", ver("numpy"), "Numerical computation"],
    ["scikit-learn (Pedregosa et al., 2011)", ver("scikit-learn"), "Ridge, random forest, logistic regression, Isolation Forest, metrics"],
    ["LightGBM (Ke et al., 2017)", ver("lightgbm"), "Gradient-boosted trees"],
    ["joblib (Joblib Development Team, n.d.)", ver("joblib"), "Model serialization"],
    ["Matplotlib (Hunter, 2007)", ver("matplotlib"), "Figures"],
    ["PySide6 (The Qt Company, n.d.)", ver("PySide6"), "Desktop interface"],
    ["PyInstaller (PyInstaller Development Team, 2026)", ver("pyinstaller"), "Stand-alone application package"],
    ["pytest (Krekel et al., 2004)", ver("pytest"), "Automated tests"],
], [3700, 1300, 4060], align=["left", "center", "left"])
A(H2("3.3. Data Quality and Physical Consistency Checks"))
A(para("Electrical quantities obey physical relations, so the data are checked against them before any model is "
       "trained. For a balanced three-phase load with line-to-line voltage V (V), line current I (A) and power factor "
       "PF, the active power P (kW), reactive power Q (kVAR) and apparent power S (kVA) satisfy (Glover et al., 2017):"))
A(eq("P = √3 · V · I · PF / 1000", "3.1"))
A(eq("PF = P / √(P² + Q²),   S = √(P² + Q²)", "3.2"))
A(para("The energy balance of the site and the voltage fluctuation VF (%) relative to the nominal 400 V are:"))
A(eq("P = P_{solar} + P_{wind} + P_{grid} − P_{export}", "3.3"))
A(eq("VF = (V − 400) / 400 · 100", "3.4"))
A(para("In addition, solar power must be zero at night, grid supply must equal max(0, P − P_{solar} − P_{wind}), and outside "
       "fault events the voltage must stay within ±10 % of the nominal value, 360 to 440 V, as required by EN 50160 "
       "(CENELEC, 2010). Each check reports the largest and mean absolute error and the number of records outside a "
       "tolerance. The usual data quality checks (record count, regular time step, duplicates, missing values, "
       "negative values) are run as well. The Pearson correlation coefficient r (Pearson, 1895) and the "
       "autocorrelation of the load describe its dependence on temperature and on its own past."))
A(H2("3.4. Rule-Based Labelling"))
A(para("The interim work plan asked for a simple physical rule for the overload label. Two rules are defined from the "
       "site data, one for each label:"))
A(eq("overload = 1  if  I > 40 A  (equivalently P > √3 · V · 40 · PF / 1000 ≈ 27.7 kW)", "3.5"))
A(eq("fault = 1  if  VF < −3.5 %  (V < 386 V)", "3.6"))
A(para(f"The 40 A limit is the rated current of the feeder. The −3.5 % threshold lies in the gap between normal "
       f"operation, which never goes below {fm(vf_norm_min, 2)} %, and faults, which are at most {fm(vf_f_max, 2)} %. "
       "The rules are written as a plain if-else function (Appendix A) and compared with the labels using a "
       "confusion matrix. If a rule reproduces a label exactly, a classifier trained on the same-time current or "
       "voltage would only relearn the rule; such a model would be a case of leakage, not a prediction."))
A(H2("3.5. Leakage Control and Feature Engineering"))
A(para("Every feature is defined by the time at which the prediction is made. For the day-ahead forecast, the forecast "
       "for all 96 slots of day D is issued at 00:00 of D, so only load values up to 23:45 of day D−1 may be used. "
       "For the overload warning at time t, only values up to t may be used. Weather variables are used as a stand-in "
       "for a weather forecast; this assumption is stated with every result and tested in Section 4.4. Table 3.4 "
       "lists the feature groups."))
tab("Table 3.4. Feature groups.", ["Group", "Features", "Used in"], [
    ["Calendar", "3A: time of day and day of year (sine, cosine), hour, weekday, day type, weekday flag, yesterday's day type and match flag; 3B: target-time sine/cosine, hour, day type and weekday flag; 3D: working-day flag (weekday or Saturday) and day-of-year sine/cosine", "3A, 3B, 3D"],
    ["Load lags & naive forecast", "3A: load 1, 2, 7 and 14 days earlier at the same slot, yesterday's mean and max, last week's mean; 3B: yesterday and last week at target slot t + h, naive forecast for t + h; 3D: daily max of naive forecast", "3A, 3B, 3D"],
    ["Same-day-type lags", "3A: same slot on the last three earlier days of the same type (weekday, Saturday, Sunday/holiday), their mean and gap in days; 3B: 1st lag and 3-day mean at target slot; 3D: daily max of 1st lag", "3A, 3B, 3D"],
    ["Recent load & solar", "Load at t and 15 min to 2 h earlier, 1-h change, 30-min slope, 2-h mean, maximum so far today, PV generation at t", "3B"],
    ["Operating state", "Overloaded now (3B), overload records in the last 7 days (3B, 3D), yesterday's peak load (3B, 3D)", "3B, 3D"],
    ["Weather", "3A (weather variant): temperature, humidity, GHI, cooling/heating degree days, yesterday's max temperature; 3B: temp/humidity/GHI at t, 1-h temp change, target-time temp and daily max temp (full-day forecast assumption); 3D: daily max and mean temp (forecast assumption)", "3A, 3B, 3D"],
    ["Excluded", "Same-time current, voltage, grid supply, apparent power and any label of the target time", "–"],
], [2000, 5660, 1400], align=["left", "left", "center"], bold_first_col=True)
A(para("The same-day-type lags were added after the audit (Section 4.9). The plain one-day lag is weak on Mondays, "
       "when it points at a Sunday, and after holidays; the same-day-type lag points at the most recent comparable "
       "day instead. Automated tests perturb every measured value after the prediction time and require the "
       "features to stay unchanged (Section 3.8)."))
A(H2("3.6. Modelling and Evaluation Design"))
A(para("Four prediction tasks are defined. Table 3.5 gives the target, the information allowed, the split and the "
       "metrics of each. All splits are chronological: the models are trained on the past and tested on a later "
       "period, and no test data are used to choose settings (Hewamalage et al., 2023)."))
tab("Table 3.5. Prediction tasks and evaluation design.", ["Task", "Target", "Split (train / test)", "Metrics"], [
    ["3A Day-ahead load forecast", "Load of every slot of day D, issued at 00:00", "22 Jan–31 Dec 2024 / 1 Jan–4 Jun 2025", "MAE, RMSE, MAPE, R², peak error"],
    ["3B Overload warning", "Overload at t + h, h = 15, 30, 60, 120 min", "Jan–Jul 2024 / Aug 2024–Jun 2025", "PR-AUC, precision, recall, F1, events warned before onset, false alarms; 95 % bootstrap CIs"],
    ["3C Fault detection", "Transformer fault (labels used only for evaluation)", "Unsupervised, whole period", "PR-AUC, precision, recall"],
    ["3D Day-level risk", "Any overload on day D, issued at 00:00", "Days before / after 1 Aug 2024", "PR-AUC, overload days caught, days flagged; 95 % bootstrap CIs"],
], [2100, 2400, 2460, 2100], align=["left"] * 4, bold_first_col=True)
A(H2("3.6.1. Day-Ahead Load Forecasting"))
A(para("Two baselines set the level to beat: the naive forecast supplied with the dataset and a seasonal naive forecast "
       "(same slot last week). Three models are compared with them, each with and without weather features (the "
       "no-weather variant uses no weather inputs at all, not even lagged temperature): ridge regression with "
       "standardization (alpha = 1.0; Hoerl & Kennard, 1970), a random forest with 300 trees and minimum leaf size 3 "
       "(Breiman, 2001), and LightGBM with 800 trees, learning rate 0.03, 63 leaves, and 0.8 row and column "
       "subsampling (Ke et al., 2017). A three-seed average of LightGBM models with the Huber loss (Huber, 1964) is "
       f"reported as an alternative; its tree count ({int(fs.get('huber_n_estimators', 580))} trees, min_child_samples "
       "= 20) is chosen by early stopping on an inner chronological split inside 2024 (January–September for fitting, "
       "October–December for validation), without touching 2025. To test the weather-forecast assumption, the test "
       "temperature is replaced by the true value plus a random forecast error of total standard deviation σ of 1, 2 "
       "and 3 °C (90\u00a0% variance as daily bias, 10\u00a0% as slot noise; humidity and GHI kept unperturbed), and "
       "the trained model is evaluated again."))
A(H2("3.6.2. Early Overload Warning"))
A(para("At time t the model predicts whether the feeder will be overloaded at t + h. Standardized logistic regression "
       "(Cox, 1958) with balanced class weights and LightGBM (400 trees, learning rate 0.03, 15 leaves, minimum child "
       "samples 20, 0.8 subsampling, no class reweighting) are compared with two baselines that need no learning: "
       "persistence (alarm if the feeder is overloaded now) and a threshold on the present load. All thresholds, "
       "including the baseline's, are chosen on the training period only: the model thresholds by the best F1 score "
       "on 5-fold out-of-fold predictions grouped by calendar week, and the load threshold by the best F1 score on "
       "the training data. Because only 0.32\u00a0% of the records are overloads, accuracy is meaningless and the "
       "area under the precision–recall curve (PR-AUC) is the main metric (Saito & Rehmsmeier, 2015). Event-level "
       "metrics are also reported: an event is a run of consecutive overload records; it is caught if any of its "
       "records is predicted, and warned before onset only if an alarm was issued before the overload started while "
       "the feeder was not already overloaded. False alarms are alarm episodes that do not touch an overload."))
A(para("The warning and day-level test sets contain only 22 overload events and 21 overload days, so every metric of "
       "tasks 3B and 3D is reported with a 95 % confidence interval (CI) from a weekly block bootstrap (Efron & "
       "Tibshirani, 1993; Künsch, 1989). The calendar weeks of the test period are resampled with replacement 2,000 "
       "times, and every record or day of a drawn week enters with that week's multiplicity. Whole weeks are kept "
       "together because the records of one overload event or one heat wave are strongly correlated. Models and "
       "thresholds stay fixed from the training period, so the intervals describe only the sampling uncertainty of "
       "the test set. All methods are scored on the same replicates, which gives paired intervals for their "
       "differences; the interval bounds are the 2.5th and 97.5th percentiles."))
A(H2("3.6.3. Day-Level Overload Risk and Fault Detection"))
A(para("The day-level task asks at midnight whether the coming day will contain any overload. A one-line rule, "
       "working day (weekday or Saturday) and forecast maximum temperature above T, with T chosen as the highest "
       "value that still catches every overload day of the training period, is compared with standardized logistic "
       "regression (alpha = 3.33, balanced class weights) and LightGBM (200 trees, learning rate 0.03, 7 leaves, "
       "minimum child samples 5) trained on daily features, using the lowest 5-fold weekly out-of-fold probability on "
       "training overload days as the safety-first threshold. Fault detection uses a standardized Isolation Forest "
       "(300 trees; Liu et al., 2008) on seven electrical columns (V, I, P, Q, PF, grid supply and grid export), and "
       "on voltage alone, with contamination set to 0.003 (near the true 0.20\u00a0% fault rate, using prior "
       "knowledge) and fault labels used only for evaluation."))
A(H2("3.6.4. Evaluation Metrics"))
A(para("With observed values yᵢ, predicted values ŷᵢ, their mean ȳ and n test records, the forecasts are compared with:"))
A(eq("MAE = (1/n) Σ |yᵢ − ŷᵢ|,   RMSE = √[(1/n) Σ (yᵢ − ŷᵢ)²]", "3.7"))
A(eq("MAPE = (100 % / n) Σ |(yᵢ − ŷᵢ) / yᵢ|,   R² = 1 − Σ (yᵢ − ŷᵢ)² / Σ (yᵢ − ȳ)²", "3.8"))
A(para("MAPE is stable here because the smallest test load is above 2 kW (Hyndman & Koehler, 2006). The daily-peak "
       "error is the mean absolute difference between the forecast and actual daily maximum, which matters for "
       "overload planning. With TP, FP and FN the true positives, false positives and false negatives, the "
       "classifiers are compared with:"))
A(eq("precision = TP / (TP + FP),   recall = TP / (TP + FN)", "3.9"))
A(eq("F1 = 2 · precision · recall / (precision + recall)", "3.10"))
A(H2("3.7. Offline Desktop Application"))
A(para("Following the guidance received during the interim phase, the interactive part of the project is an offline "
       "desktop application rather than a website. It must run on a laptop without internet access, a server, a web "
       "browser or a Python installation, load the dataset or any file with the same columns, show the checks and "
       "results, export figures and tables, and produce the same numbers as the report. It is built with PySide6, the "
       "Python binding of the Qt framework (The Qt Company, n.d.), and packaged with PyInstaller (PyInstaller "
       "Development Team, 2026)."))
A(para("Figure 3.2 shows the architecture. The interface only calls the analysis core, the same Python package that "
       "produces this report, and reads the result tables written by the pipeline. The checks and rules are "
       "recomputed for any loaded file, while the model results are those of the report, so the two cannot disagree. "
       "Table 3.6 lists the tabs."))
A(para("A loaded file is validated before anything is shown. Missing columns, unreadable dates, text in numeric "
       "columns, empty files and semicolon-separated files are handled with a message that names the column and the "
       "row; unknown day types give a warning. When a file other than the dataset is loaded, the model tabs show a "
       "notice that their results belong to the dataset of the report. Figures use the colours of this report, and "
       "tables use plain column names with explanations as tooltips, because the users are engineers and operators "
       "rather than data scientists."))
fig(FIG / "report_app_architecture.png", "Figure 3.2. Architecture of the offline desktop application.", 15)
tab("Table 3.6. Tabs of the desktop application.", ["Tab", "Content"], [
    ["Header (all tabs)", "Loaded file, period, number of records, physics-check status and label counts; Open and Export buttons, also in the File menu (Ctrl+O, Ctrl+E)"],
    ["Overview", "Records, period, energy, peak load, renewable generation relative to consumption, share of the load covered on site, label counts; daily energy chart"],
    ["Data quality", "One-line verdict; data quality table; physics checks with largest error, tolerance and pass/fail"],
    ["Exploration", "Up to three variables of the same unit for any period and resolution; current against the 40 A rating; heatmap and daily profiles by day type"],
    ["Rules", "Rules against labels; interactive checker with adjustable overload and fault limits and one result per condition; separation histograms"],
    ["Load forecast", "Models sorted by error with the best highlighted; forecast against actual for any test week and model, with public holidays marked"],
    ["Overload warning", "Results per horizon in operator terms (overloads caught, warned in advance, false alarms per month); probability timeline on a log scale with alarm periods"],
    ["Day-level risk", "Results of the rule and the models; daily maximum temperature of the test days with the rule threshold"],
    ["Fault detection", "Detection results, what the detector flagged, and the voltage–current operating points of the loaded file"],
    ["Export", "Choice of figures (PNG and PDF at a fixed size), report tables and tables of the loaded file; list of the saved files"],
], [2400, 6660], align=["left", "left"], bold_first_col=True)
A(H2("3.8. Testing and Independent Audit"))
A(para("Seventeen automated tests (Krekel et al., 2004) cover three areas (Table 3.7). The leakage tests overwrite "
       "every measured column after the prediction time with independent random values (breaking rank- and "
       "order-preserving leaks), rebuild the features across multiple day types (weekday, Saturday, Sunday and "
       "holiday) and require them to stay unchanged. Weather columns are exempt only within the forecast day (and "
       "perturbed from day D+1 onward, and everywhere for the weather-free matrix); 'Predicted Load' is exempt only "
       "up to t + h in the warning test and verified separately from past load. Step 3D's daily feature table is "
       "tested in the same way."))
tab("Table 3.7. Automated tests.", ["Area", "Tests"], [
    ["Rules & metrics (unit tests)", "Boundary values of both rules; if-else classification; power form equals current form; confusion counts; event counting; warned-before-onset excludes ongoing overloads"],
    ["Data integrity", "50,000 records at a regular 15-minute step; all physics checks pass; missing values fail them; rules reproduce the labels; malformed files are rejected by the application with readable messages"],
    ["Leakage", "Day-ahead (with/without weather), warning (all horizons) and day-risk features unchanged under random future perturbation across multiple day types; target correctly shifted; 'Predicted Load' rebuilt from past load only"],
], [2400, 6660], align=["left", "left"], bold_first_col=True)
A(para("In addition, the whole pipeline was audited independently to check for leakage, evaluation errors and bugs "
       "and to test improvements on the same splits. The audit findings and the corrections made are reported in "
       "Section 4.9."))

# ======================================================================= 4 RESULT AND DISCUSSION
A(H1("4. RESULT AND DISCUSSION"))
A(H2("4.1. Data Quality and Physical Consistency"))
ph_rows = []
for _, r in phys.iterrows():
    if pd.isna(r["Max abs error"]):
        err = "–"
    elif str(r["Unit"]).strip() in ("-", "–", "records", ""):
        err = f"{r['Max abs error']:.4f}"
    else:
        err = f"{r['Max abs error']:.4f} {r['Unit']}"
    ph_rows.append([r["Check"].replace("  ", ": "), err, str(int(r["Violations"])), "Pass" if r["Pass"] else "Fail"])
A(para(f"The file is complete: {N:,} records at exactly 15-minute steps, no duplicates and no negative values. The only "
       f"missing values are the 96 'Predicted Load' values of the first day, which has no history. Table 4.1 shows "
       f"that all eight physical checks pass; the remaining errors are at the level of the rounding of the stored "
       f"values. Outside fault events the voltage stays between {fm(v_norm_min, 1)} and {fm(v_norm_max, 1)} V, well within "
       f"the EN 50160 band. These results contrast with the interim dataset, which failed eight of eleven checks."))
tab("Table 4.1. Physical consistency checks.", ["Check", "Largest error", "Violations", "Result"], ph_rows,
    [4700, 1900, 1260, 1200], align=["left", "center", "center", "center"])
A(H2("4.2. Exploratory Analysis"))
A(para(f"Over the whole period the site consumed {fm(e_load, 1)} MWh. Solar and wind produced {fm(e_solar, 1)} and "
       f"{fm(e_wind, 1)} MWh, {pct(ren_share, 0)} of the consumption; {pct(self_cons, 0)} of this generation was used "
       f"on site and {fm(e_exp, 1)} MWh was exported, while {fm(e_imp, 1)} MWh was imported. The specific solar yield "
       f"in 2024 (calendar year, 366 days) was {fm(solar_yield, 0)} kWh/kWp, a plausible value for Adana, and the wind turbine reached a capacity "
       f"factor of only {pct(wind_cf, 1)} because of the weak urban wind. Figure 4.1 shows the daily energy: "
       f"consumption peaks in the hot summer of 2024, when cooling is needed, while solar generation peaks earlier "
       f"in late spring."))
fig(FIG / "01_daily_energy.png", "Figure 4.1. Daily consumption, solar generation and grid import (7-day rolling mean).", 16)
A(para(f"Figure 4.2 shows the mean load by hour and month and Figure 4.3 the average profile by day type. The load "
       f"follows the working hours: on weekdays it rises from a night base of about {fm(night_base, 1)} kW to "
       f"{fm(wk.max(), 1)} kW around midday, on Saturdays only in the morning, and it stays at the base load on Sundays "
       f"and holidays. The load is strongly autocorrelated: {fm(acf['15 min'], 3)} at 15 minutes, {fm(acf['1 day'], 3)} "
       f"at one day and {fm(acf['1 week'], 3)} at one week. The one-week value is higher than the one-day value because "
       f"a day is most similar to the same weekday of the previous week."))
fig(FIG / "02_load_heatmap_hour_month.png", "Figure 4.2. Mean load (kW) by hour of day and month.", 13)
fig(FIG / "03_profile_daytype.png", "Figure 4.3. Average daily load profile by day type.", 14)
A(para(f"The load increases with temperature (r = {fm(r_temp, 2)} over all records) because of cooling. Figure 4.4 "
       f"shows the working hours: above about 30 °C the load approaches the 27.7 kW that corresponds to the 40 A "
       f"rating, and most overload records lie at the top of the hottest days, with a small winter heating cluster "
       f"around 7–13 °C. Of the {int(ol.sum())} overload records ({ol_ev} events), {ol_summer} occur between June and "
       f"September, {pct(ol_weekday, 0)} on weekdays and {pct(ol_sat, 0)} on Saturdays ({pct(ol_working, 0)} on "
       f"working days, none on Sundays or holidays), and all between {ol_time_min} and {ol_time_max}; the mean "
       f"temperature during overloads is {fm(ol_temp, 1)} °C. Figure 4.5 shows the overload and fault records per "
       f"month; the {int((~nf).sum())} fault records form {f_ev} separate events."))
fig(FIG / "04_load_vs_temperature.png", "Figure 4.4. Load against temperature on weekdays between 09:00 and 17:00, with overload records.", 13)
fig(FIG / "05_events_per_month.png", "Figure 4.5. Overload and transformer-fault records per month.", 16)
A(H2("4.3. Rule-Based Labels"))
ro, rf = rules.loc["Overload: I > 40 A"], rules.loc["Fault: VF < -3.5 %"]
A(para("Table 4.2 compares the rules of Section 3.4 with the labels. Both rules agree with the labels on every record: "
       "no false positives and no false negatives. The power form of the overload rule gives the same result. Figure "
       f"4.6 shows why: the largest current without an overload label is {fm(i_max_norm, 3)} A, just below the 40 A "
       f"limit, and the fault records ({fm(v_f_min, 1)} to {fm(v_f_max, 1)} V) are separated from normal operation by a gap."))
tab("Table 4.2. Physical rules compared with the dataset labels.", ["Rule", "TP", "FP", "FN", "TN", "Agreement"], [
    [n.replace("-3.5", "−3.5"), f"{int(r['TP']):,}", f"{int(r['FP'])}", f"{int(r['FN'])}", f"{int(r['TN']):,}", pct(r["agreement_%"], 1)]
    for n, r in rules.iterrows()], [3460, 1000, 900, 900, 1500, 1300], align=["left"] + ["center"] * 5)
fig(FIG / "09_rule_separation.png", "Figure 4.6. Separation of the labels: (a) overload against line current; (b) transformer fault against voltage fluctuation (logarithmic counts; dashed lines: rule thresholds).", 16)
A(para("This is the main finding of the labelling task: the labels are not hidden patterns to be learned but "
       "deterministic functions of same-time measurements. A classifier trained on the current or the voltage would "
       "report almost perfect accuracy while predicting nothing that is not already measured. The useful questions "
       "are therefore whether an overload can be predicted before it happens (Sections 4.5 and 4.6) and whether "
       "faults can be found without labels (Section 4.7)."))
A(H2("4.4. Day-Ahead Load Forecasting"))
fc_rows = [[m, fm(r["MAE (kW)"]), fm(r["RMSE (kW)"]), fm(r["MAPE (%)"], 2), fm(r["R²"]),
            fm(r["Daily-peak error (kW)"])] for m, r in fc.iterrows()]
A(para(f"Table 4.3 lists the results on the 2025 test period. All three model families beat both baselines. Without "
       f"weather inputs, LightGBM reaches an MAE of {fm(fcv(F_NW))} kW, {pct(fs['no_weather_improvement_%'], 0)} lower than "
       f"the naive forecast of the dataset ({fm(fcv(F_BASE))} kW); this is the like-for-like comparison, because the "
       f"baseline uses no weather either. With weather features the MAE falls to {fm(fcv(F_MAIN))} kW "
       f"({pct(fs['improvement_%'], 0)} lower) and R² rises to {fm(fcv(F_MAIN, 'R²'))}. Ridge regression improves less "
       f"because the load depends on the calendar and the temperature in a non-linear way."))
tab("Table 4.3. Day-ahead load forecasting results on the test period (1 January to 4 June 2025).",
    ["Model", "MAE (kW)", "RMSE (kW)", "MAPE (%)", "R²", "Peak error (kW)"], fc_rows,
    [3460, 1050, 1150, 1100, 900, 1400], align=["left"] + ["center"] * 5)
A(para(f"The Huber-loss model has the lowest MAE ({fm(fcv(F_HUB))} kW) but a larger daily-peak error "
       f"({fm(fcv(F_HUB, 'Daily-peak error (kW)'))} against {fm(fcv(F_MAIN, 'Daily-peak error (kW)'))} kW): it learns to "
       f"ignore the short machine peaks, which are exactly what matters for overload planning. The standard LightGBM "
       f"model is therefore kept as the main model. Figure 4.7 compares the models and Figure 4.8 shows one test week. "
       f"Monday 19 May 2025 is a public holiday: the naive baseline copies the previous weekday and predicts a working "
       f"day, while the model uses the day type and predicts the base load."))
fig(FIG / "10_forecast_model_comparison.png", "Figure 4.7. Mean absolute error of the day-ahead forecasts on the test period.", 15)
fig(FIG / "11_forecast_vs_actual_week.png", "Figure 4.8. Day-ahead forecast and actual load, 19–25 May 2025.", 16)
A(para("Table 4.4 tests the perfect-weather assumption. With a realistic temperature forecast error of 1 °C the MAE "
       f"rises to {fm(noise.iloc[1]['MAE (kW)'])} kW; at 2 °C it reaches {fm(noise.iloc[2]['MAE (kW)'])} kW, about the "
       f"level of the model without weather ({fm(fcv(F_NW))} kW). The weather features are therefore only worth using "
       f"with a good temperature forecast, and the no-weather result is the safer claim. Figure B.3 in Appendix B "
       f"shows the most important features: the same-day-type lags, the time of day and the temperature."))
tab("Table 4.4. Effect of temperature forecast errors on the weather model (mean of five repetitions).",
    ["Temperature error σ (°C)", "MAE (kW)", "Change against perfect weather"],
    [[fm(r.iloc[0], 0), fm(r["MAE (kW)"]), pct(100 * (r["MAE (kW)"] / noise.iloc[0]["MAE (kW)"] - 1), 1)] for _, r in noise.iterrows()],
    [3300, 2400, 3360], align=["center"] * 3)
A(H2("4.5. Early Overload Warning"))
show = [LR, LG, PS, BL]
ow_rows = []
for h in (15, 30, 60, 120):
    for m in show:
        r = ow[(ow["model"] == m) & (ow["horizon (min)"] == h)].iloc[0]
        ow_rows.append([str(h), m.replace("Baseline: ", "").replace(" (train-tuned)", ", tuned").replace(" (overloaded now)", ""),
                        "–" if pd.isna(r["PR-AUC"]) else fm(r["PR-AUC"], 2), fm(r["precision"], 2), fm(r["recall"], 2),
                        f"{int(r['events caught'])}/{int(r['events'])}", f"{int(r['warned before onset'])}", fm(r["false alarms / month"], 1)])
A(para("Table 4.5 lists the warning results for all horizons. The test period contains 66 overload records in 22 "
       "events. The picture depends strongly on the horizon. At 15 minutes the tuned load threshold beats both "
       f"models, and at 30 minutes it is at least as good: 15 minutes ahead it reaches a PR-AUC of {fm(owv(BL, 15, 'PR-AUC'), 2)} against {fm(owv(LG, 15, 'PR-AUC'), 2)} "
       f"for LightGBM, catches {int(owv(BL, 15, 'events caught'))} of 22 events and raises only "
       f"{fm(owv(BL, 15, 'false alarms / month'), 1)} false alarms per month. Persistence alone catches "
       f"{int(owv(PS, 15, 'events caught'))} events. However, most of these catches are alarms raised while the overload "
       f"is already running: only {int(owv(BL, 15, 'warned before onset'))} events were warned before they started. At "
       f"short horizons the task is mostly persistence."))
tab("Table 4.5. Overload warning results on the test period (1 August 2024 to 4 June 2025).",
    ["h (min)", "Model", "PR-AUC", "Prec.", "Recall", "Events caught", "Warned before onset", "False alarms / month"],
    ow_rows, [700, 2560, 850, 800, 850, 1100, 1100, 1100], align=["center", "left"] + ["center"] * 6, sz=18, keep_rows=20)
A(para(f"From one hour ahead the order reverses. LightGBM reaches a PR-AUC of {fm(owv(LG, 60, 'PR-AUC'), 2)} against "
       f"{fm(owv(BL, 60, 'PR-AUC'), 2)} for the load threshold and warns before onset for "
       f"{int(owv(LG, 60, 'warned before onset'))} of 22 events against {int(owv(BL, 60, 'warned before onset'))}, at "
       f"about {fm(owv(LG, 60, 'false alarms / month'), 1)} false alarms per month. Two hours ahead the threshold is "
       f"almost useless (PR-AUC {fm(owv(BL, 120, 'PR-AUC'), 2)}) while LightGBM still reaches "
       f"{fm(owv(LG, 120, 'PR-AUC'), 2)}. Logistic regression is weak at the longer horizons because the combination of "
       f"time of day, temperature and working day is not linear. Figure 4.9 shows the precision–recall curves at one "
       f"hour, Figure 4.10 the effect of the horizon and Figure 4.11 the predicted probability around four test events."))
fig(FIG / "14_overload_pr_curve.png", "Figure 4.9. Precision–recall curves of the one-hour warning on the test period.", 11.5)
fig(FIG / "15_overload_horizon_tradeoff.png", "Figure 4.10. PR-AUC of LightGBM and of the tuned load threshold against the warning horizon.", 11.5)
fig(FIG / "18_overload_timeline.png", "Figure 4.11. Predicted probability of an overload one hour later, 26–30 August 2024, with the actual overloads.", 16)
A(para("The absolute numbers are modest, and there are physical and statistical reasons for this. Most overloads start "
       "when a workshop machine is switched on during a hot afternoon (or, occasionally, a cold winter morning), and "
       "the generator schedules these machines at random times. No model can know an hour in advance when a machine "
       "will start; it can only know that the risk is high. In addition, three of the 22 test events are winter "
       "heating overloads (14 December 2024, 11 and 13 January 2025, around 09:30), a pattern that never occurs in "
       "the training period. Finally, because training positives are scarce (93 records), out-of-fold probability "
       f"calibration and threshold selection are unstable at longer horizons: LightGBM's chosen threshold falls to "
       f"{fm(owv(LG, 60, 'threshold'), 4)} at 60 minutes and {fm(owv(LG, 120, 'threshold'), 4)} at 120 minutes, which "
       "is a clear limitation of threshold-based alerting on small event counts."))
A(para(f"With only 22 events, each number in Table 4.5 is uncertain, and the 95 % intervals of single methods are "
       f"wide. One hour ahead, LightGBM warns before onset for {int(owv(LG, 60, 'warned before onset'))} of 22 events "
       f"(CI {rng(oci(LG, 60, 'warned before onset (share)'), pc=True)} of events) and the load threshold for "
       f"{int(owv(BL, 60, 'warned before onset'))} (CI {rng(oci(BL, 60, 'warned before onset (share)'), pc=True)}); "
       f"the PR-AUC intervals are {rng(oci(LG, 60, 'PR-AUC'))} and {rng(oci(BL, 60, 'PR-AUC'))}. These intervals "
       f"overlap, but both methods are scored on the same events, so the paired differences in Table 4.6 are much "
       f"narrower. At 15 minutes the threshold is clearly better: the difference in PR-AUC is "
       f"{rng(odiff(15, 'PR-AUC'), 3)} and in the share of events caught {rng(odiff(15, 'event recall'))}. At 30 "
       f"minutes no method is clearly better. One hour ahead LightGBM's advantage excludes zero both in PR-AUC "
       f"({rng(odiff(60, 'PR-AUC'), 3)}) and in the share of events warned before onset "
       f"({rng(odiff(60, 'warned before onset (share)'))}), but the lower bounds are close to zero: the gain is real "
       f"on this test set yet small, and a longer test period is needed to size it. Two hours ahead LightGBM's PR-AUC "
       f"is higher ({rng(odiff(120, 'PR-AUC'), 3)}) and it raises far fewer false alarms "
       f"({rng(odiff(120, 'false alarms / month'), 1)} per month), while the share warned before onset no longer "
       f"differs clearly."))
_dm = {"PR-AUC": 3, "warned before onset (share)": 2, "event recall": 2, "false alarms / month": 1}
_d_rows = []
for h in (15, 30, 60, 120):
    pr_d = owv(LG, h, "PR-AUC") - owv(BL, h, "PR-AUC")
    ev_d = (owv(LG, h, "events caught") - owv(BL, h, "events caught")) / 22
    wb_d = (owv(LG, h, "warned before onset") - owv(BL, h, "warned before onset")) / 22
    fa_d = owv(LG, h, "false alarms / month") - owv(BL, h, "false alarms / month")
    _d_rows.append([str(h)] + [f"{fm(v, _dm[k])} ({rng(odiff(h, k), _dm[k])})" for v, k in
                               [(pr_d, "PR-AUC"), (ev_d, "event recall"), (wb_d, "warned before onset (share)"),
                                (fa_d, "false alarms / month")]])
tab("Table 4.6. LightGBM minus the tuned load threshold on the same test events, with 95 % weekly block-bootstrap intervals "
    "(positive = LightGBM higher).", ["h (min)", "PR-AUC", "Share of events caught", "Share warned before onset", "False alarms / month"],
    _d_rows, [700, 2500, 2100, 2000, 1760], align=["center"] * 5, sz=18)
A(H2("4.6. Day-Level Overload Risk"))
dr_rows = [[n, f"{fm(r['PR-AUC'], 2)} ({rng(dci(n, 'PR-AUC'))})", fm(r["ROC-AUC"], 2), f"{int(r['flagged days'])}",
            f"{int(r['overload days caught'])}/{int(r['overload days'])}"] for n, r in dr.iterrows()]
A(para(f"Because the exact start of an overload is hard to predict, the risk can be judged a day ahead instead. Table "
       f"4.7 shows the results on the {int(dr.iloc[0]['overload days'])} overload days of the test period. The rule "
       f"'working day and forecast maximum temperature above 30 °C' flags {int(dr.loc[rule_name, 'flagged days'])} of "
       f"307 test days and catches {int(dr.loc[rule_name, 'overload days caught'])} overload days (recall CI "
       f"{rng(dci(rule_name, 'recall'), pc=True)}); its PR-AUC ({fm(dr.loc[rule_name, 'PR-AUC'], 2)}) is the highest, "
       f"but the paired difference to LightGBM ({rng(ddiff(LG, 'PR-AUC'))}) and to logistic regression "
       f"({rng(ddiff(LR, 'PR-AUC'))}) includes zero, so the models do not beat the rule. The rule's clear advantage is "
       f"precision: both models are less precise, by {rng((-ddiff(LG, 'precision')[1], -ddiff(LG, 'precision')[0]))} "
       f"(LightGBM) and {rng((-ddiff(LR, 'precision')[1], -ddiff(LR, 'precision')[0]))} (logistic regression), "
       f"meaning more days flagged for nothing. With the same safety-first "
       f"threshold policy (using 5-fold weekly out-of-fold probabilities), logistic regression flags "
       f"{int(dr.loc[LR, 'flagged days'])} days to catch {int(dr.loc[LR, 'overload days caught'])}, while LightGBM "
       f"catches {int(dr.loc[LG, 'overload days caught'])} of {int(dr.loc[LG, 'overload days'])} only by flagging "
       f"{int(dr.loc[LG, 'flagged days'])} days because its out-of-fold threshold collapses to "
       f"{fm(dr.loc[LG, 'threshold'], 4)}. The three days missed by the rule are the winter heating mornings of "
       f"Section 4.5 (Figure 4.12)."))
tab("Table 4.7. Day-level overload risk on the test period (PR-AUC with its 95 % weekly block-bootstrap interval).",
    ["Method", "PR-AUC (95 % CI)", "ROC-AUC", "Days flagged", "Overload days caught"],
    dr_rows, [3260, 2000, 1100, 1200, 1500], align=["left"] + ["center"] * 4)
fig(FIG / "20_day_risk.png", "Figure 4.12. Daily maximum temperature of the test days with the overload days and the rule threshold.", 16)
A(para("For an operator this is the most useful result of the warning tasks: on a hot working day, the use of the "
       "workshop machines in the afternoon can be planned so that they do not run together with the full cooling "
       "load. A simple rule is also easier to explain and to trust than a model."))
A(H2("4.7. Unsupervised Fault Detection"))
A(para(f"Table 4.8 shows the Isolation Forest results. On all electrical columns it flags 150 records but only "
       f"{int(anb.get('Transformer fault', 0))} of them is a fault: {int(anb.get('Overload', 0))} are overloads and "
       f"{int(anb.iloc[-1])} are other rare states such as high export or a low power factor at light load. These are "
       f"real anomalies, but not the ones that were sought. On the voltage alone the detector ranks the faults "
       f"perfectly (PR-AUC {fm(an.loc[an_v, 'PR-AUC'], 2)}); this is expected, because the label is itself a voltage "
       f"threshold, and even with contamination set to 0.003 (150 flagged records, using prior knowledge of the "
       f"0.20\u00a0% fault rate) the precision is only {fm(an.loc[an_v, 'precision'], 2)} (the scikit-learn default "
       f"'auto' flags over 8,500 records with precision 0.01). Figure 4.13 shows the operating points."))
an_rows = [[n.replace("-3.5", "−3.5"), "–" if pd.isna(r["PR-AUC"]) else fm(r["PR-AUC"], 3), fm(r["precision"], 2), fm(r["recall"], 2), f"{int(r['flagged'])}"]
           for n, r in an.iterrows()]
tab("Table 4.8. Fault detection results (102 fault records).", ["Method", "PR-AUC", "Precision", "Recall", "Flagged"],
    an_rows, [3860, 1300, 1300, 1300, 1300], align=["left"] + ["center"] * 4)
fig(FIG / "19_fault_operating_points.png", "Figure 4.13. Voltage against current; transformer faults and the voltage rule.", 12.5)
A(para("The lesson is that an unsupervised detector finds what is unusual in the features it is given, not what the "
       "engineer is looking for. Domain knowledge, here that a transformer fault shows itself as a voltage collapse, "
       "decides which features to use, and once that is known a physical limit is simpler than a model."))
A(H2("4.8. Offline Desktop Application"))
A(para("The desktop application of Section 3.7 was implemented and packaged. The stand-alone folder built with "
       "PyInstaller (about 370 MB on Linux) was started outside the project folder in a clean environment without "
       "access to the project's Python installation, and it opened all tabs. It was also given twelve malformed or "
       "unusual files (missing column, day-first dates, text in a numeric column, empty file, semicolon separator, "
       "three days only, Turkish day types and others) and a read-only export folder; each case ends with a message "
       "instead of a crash or a silent failure. Figure 4.14 shows the overview tab, Figure 4.15 the rules tab with the "
       "interactive checker and Figure 4.16 the forecast tab; Figure B.6 and Figure B.7 in Appendix B show two further "
       "tabs."))
A(para("PyInstaller does not cross-compile, so the Windows package is built on a Windows machine. A GitHub Actions "
       "workflow does this automatically on a Windows runner: it runs the tests and the pipeline, builds the "
       "application, starts the executable in an automated start-up test and produces an installer and a portable "
       "folder. The Windows package has not yet been tested by a user on a Windows computer."))
fig(SHOT / "01_overview.png", "Figure 4.14. Overview tab of the desktop application.", 16)
fig(SHOT / "04_rules.png", "Figure 4.15. Rules tab with the interactive rule checker.", 16)
fig(SHOT / "05_load_forecast.png", "Figure 4.16. Load forecast tab with a test week of the main model.", 16)
A(H2("4.9. Independent Audit and Corrections"))
A(para("The independent review (Section 3.8) found no leakage in the features or the targets. It did find problems in "
       "the evaluation, the tests and the application, which were corrected before the results above were produced. Table 4.9 lists "
       "them. The most important correction concerned the warning task: before the audit, the only baseline used a "
       "hand-picked threshold while the models had tuned thresholds, and the event metric counted alarms raised during "
       "an ongoing overload as warnings. The earlier conclusion that the 15-minute warning was a success did not "
       "survive the correction."))
tab("Table 4.9. Findings of the independent audit and their correction.", ["Finding", "Correction"], [
    ["The overload warning was compared only with an untuned load threshold; a tuned threshold beats the models at 15–30 min.", "Tuned threshold and persistence added as baselines; conclusions limited to horizons of 1 h and more."],
    ["'Events caught' counted alarms issued after an overload had started.", "New metric 'warned before onset'."],
    ["Thresholds chosen on out-of-fold probabilities were unstable (near zero for long horizons).", "Model settings changed (no class reweighting); the instability is reported as a limitation."],
    ["Two leakage tests changed only the load column and one assertion could never fail.", "Tests now perturb every measured column; five injected leaks are detected."],
    ["The headline forecast gain compared a perfect-weather model with a no-weather baseline, and the no-weather matrix still contained yesterday's max temperature.", "Yesterday's max temperature moved to weather features; both weather-free and weather results reported with noise sensitivity (Table 4.4)."],
    ["The fault result on voltage alone was presented as a success although it is circular, and contamination = 0.003 was misstated as default.", "Reported as expected; prior-knowledge contamination = 0.003 disclosed; all-feature result is the informative one."],
    ["The desktop application reported renewable generation as the 'renewable share of load', failed silently on export errors, accepted files with missing values as valid and could not be made smaller than 895 px.", "KPI split into generation/consumption and load covered on site; errors shown in dialogs; missing values fail the physics checks; scalable layout; file validation added."],
    ["Forecasts were weak on Mondays and after holidays.", f"Same-day-type lags added: with weather MAE 0.663 → {fm(fcv(F_MAIN))} kW (matched 22 Jan split); truly weather-free MAE reaches {fm(fcv(F_NW))} kW."],
], [4900, 4160], align=["left", "left"])
A(H2("4.10. Discussion"))
A(para(f"The results answer the three practical questions of Section 2.4. Tomorrow's load can be forecast well, with "
       f"an MAE of {fm(fcv(F_MAIN), 2)} to {fm(fcv(F_NW), 2)} kW on a load that varies between {fm(df[c.P].min(), 1)} "
       f"and {fm(df[c.P].max(), 1)} kW, mainly from the load of the most "
       "recent comparable day, the calendar and the temperature, the same predictors that Ibrahim et al. (2022) "
       "identified for measured demand. An overload cannot be predicted reliably to the minute, but its risk can be "
       "judged a day ahead with a rule, and from one hour ahead a model adds real value over simple thresholds. Faults "
       "are found by a physical voltage limit, not by an unsupervised model on all features."))
A(para("The comparison with the literature has to be read with care. The MAPE of about 8 % is higher than the 2.9 % "
       "reported by Ibrahim et al. (2022) for a national grid, but a single small building with machines that start at "
       "random is much more volatile than aggregated demand, as Kong et al. (2019) note for households. The deep "
       "architectures of Section 2.1 were not needed: a gradient-boosted tree model with physically motivated "
       "features beat the baselines clearly, and the remaining error comes from random machine starts that no model "
       "can know. This agrees with Makridakis et al. (2018): the gain comes from the features and the evaluation, not "
       "from model complexity."))
A(para("The strongest results of the project are methodological. Both labels turned out to be exact rules, so a naive "
       "study would have reported almost perfect classifiers (Kaufman et al., 2012; Kapoor & Narayanan, 2023). A tuned "
       "simple baseline beat the models at short horizons, and the audit showed how an event metric can overstate a "
       "warning system. Without physics checks, rule tests, tuned baselines and leakage tests, several results of "
       "this report would have looked better and been wrong. The main limitation is that the data are synthetic: they "
       "contain only what the generator put in, and the results do not prove how the methods perform on a real "
       f"building (Jordon et al., 2022). The test set of the warning task is small (22 events): one hour ahead, the 95 % "
       f"interval for the share of events LightGBM warns before onset runs from "
       f"{rng(oci(LG, 60, 'warned before onset (share)'), pc=True)}, and only paired comparisons on the same events "
       f"separate the methods; out-of-fold probability thresholds are unstable at long horizons and in day-level "
       "risk; and the weather features assume a forecast that is better than available in practice."))

# ======================================================================= 5 CONCLUSION
A(H1("5. CONCLUSION"))
A(para("This project applied data visualization and machine learning to 15-minute smart grid data. After the interim "
       "phase showed that the assigned dataset had no structure, a physics-based dataset for a small commercial site "
       "in Adana was generated and analysed with a pipeline that places validation, leakage control and baselines "
       "before model complexity. Table 5.1 summarizes the objectives of Table 1.1."))
tab("Table 5.1. Achievement of the objectives.", ["Objective", "Result", "Status"], [
    ["O1: Validate the data", "All 8 physics checks pass; complete regular series", "Met"],
    ["O2: Explore and visualize", "Daily, weekly, seasonal and temperature patterns; label occurrence", "Met"],
    ["O3: Explain the labels", "Both labels reproduced exactly by if-else rules", "Met"],
    ["O4: Day-ahead forecast", f"MAE {fm(fcv(F_NW))} kW without weather vs. {fm(fcv(F_BASE))} kW baseline", "Met"],
    ["O5: Overload warning", "Models beat tuned baselines from 1 h ahead (paired 95 % intervals exclude zero, gain small); a temperature rule finds 18 of 21 overload days; short horizons solved by a threshold", "Partly met"],
    ["O6: Fault detection", "Measured honestly: unsupervised detection fails on all features; voltage limit suffices", "Met"],
    ["O7: Offline application", "PySide6 application packaged and tested on Linux; Windows installer built and start-up tested automatically, not yet tested on a Windows computer", "Mostly met"],
    ["O8: Reproducibility", f"One command reproduces all analysis outputs; {n_tests} tests incl. randomized leakage tests (gen.py external)", "Met"],
], [2500, 5160, 1400], align=["left", "left", "center"], bold_first_col=True)
A(para("The project contributes a reusable protocol for load monitoring data: physical consistency checks and an energy "
       "balance before modelling, explicit rules for labels that follow from physics, features defined by the "
       "prediction time and verified by perturbation tests, chronological splits, and tuned simple baselines with "
       "event-level metrics. For a site operator it provides a day-ahead forecast, a one-line overload risk rule and "
       "a desktop tool that engineers without programming knowledge can use. It also shows the value of combining "
       "the two disciplines: power engineering defined the checks, rules and features, and computer engineering made "
       "them testable and reproducible."))
A(para("Several limitations bound these conclusions. First, the dataset is synthetic (generated externally by gen.py), "
       "so all results characterize the physical generator rather than a measured building. Second, the day-ahead "
       "test set (January–June 2025) does not cover a full summer, and the overload warning test set contains only "
       "22 events, giving wide statistical uncertainty (quantified with weekly block-bootstrap intervals in Sections "
       "4.5 and 4.6) and unstable near-zero out-of-fold thresholds in tasks 3B and "
       "3D. Third, the weather-enabled models assume a perfect forecast (including a full-day maximum temperature "
       "forecast in task 3B), and the stand-alone desktop package has been tested by hand only on Linux; on Windows "
       "it has only passed an automated start-up test."))
A(para("Future work should run the same pipeline on measured data from a real feeder or building, add real day-ahead "
       "weather forecasts instead of observed weather, record machine schedules so that overload warnings can use "
       "them, and test the Windows package of the application on the computers of its users."))

# ======================================================================= back matter
A(H1("ACKNOWLEDGEMENT"))
A(para("The authors thank their advisors, Asst. Prof. Oğuzhan Timur and Lect. PhD Yunus Emre Çoğurcu, for their "
       "guidance during the project, and the publisher of the original Smart Grid Real-Time Load Monitoring Dataset, "
       "whose timestamps were kept in the regenerated dataset. The project received no external funding."))

REFS = [
    "Aburiyana, G., & El-Hawary, M. E. (2017). An overview of forecasting techniques for load, wind and solar powers. In *2017 IEEE Electrical Power and Energy Conference (EPEC)* (pp. 1–7). IEEE. https://doi.org/10.1109/EPEC.2017.8286192",
    "Altamimi, E., Al-Ali, A., Malluhi, Q. M., & Al-Ali, A. K. (2024). Smart grid public datasets: Characteristics and associated applications. *IET Smart Grid, 7*(5), 503–530. https://doi.org/10.1049/stg2.12161",
    "Asiri, M. M., Aldehim, G., Alotaibi, F. A., Alnfiai, M. M., Assiri, M., & Mahmud, A. (2024). Short-term load forecasting in smart grids using hybrid deep learning. *IEEE Access, 12*, 23504–23513. https://doi.org/10.1109/ACCESS.2024.3358182",
    "Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. https://doi.org/10.1016/j.ins.2011.12.028",
    "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "CENELEC. (2010). *EN 50160: Voltage characteristics of electricity supplied by public electricity networks*. European Committee for Electrotechnical Standardization.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939785",
    "Cox, D. R. (1958). The regression analysis of binary sequences. *Journal of the Royal Statistical Society: Series B (Methodological), 20*(2), 215–232. https://doi.org/10.1111/j.2517-6161.1958.tb00292.x",
    "Dong, Q., Huang, R., Cui, C., Towey, D., Zhou, L., Tian, J., & Wang, J. (2025). Short-term electricity-load forecasting by deep learning: A comprehensive survey. *Engineering Applications of Artificial Intelligence, 154*, Article 110980. https://doi.org/10.1016/j.engappai.2025.110980",
    "Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall/CRC. https://doi.org/10.1201/9780429246593",
    "Erbs, D. G., Klein, S. A., & Duffie, J. A. (1982). Estimation of the diffuse radiation fraction for hourly, daily and monthly-average global radiation. *Solar Energy, 28*(4), 293–302. https://doi.org/10.1016/0038-092X(82)90302-4",
    "Fang, X., Misra, S., Xue, G., & Yang, D. (2012). Smart grid—The new and improved power grid: A survey. *IEEE Communications Surveys & Tutorials, 14*(4), 944–980. https://doi.org/10.1109/SURV.2011.101911.00087",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
    "Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92. https://doi.org/10.1145/3458723",
    "Glover, J. D., Overbye, T. J., & Sarma, M. S. (2017). *Power system analysis and design* (6th ed.). Cengage Learning.",
    "Guato Burgos, M. F., Morato, J., & Vizcaino Imacaña, F. P. (2024). A review of smart grid anomaly detection approaches pertaining to artificial intelligence. *Applied Sciences, 14*(3), Article 1194. https://doi.org/10.3390/app14031194",
    "Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2",
    "Haurwitz, B. (1945). Insolation in relation to cloudiness and cloud density. *Journal of Meteorology, 2*(3), 154–166. https://doi.org/10.1175/1520-0469(1945)002<0154:IIRTCA>2.0.CO;2",
    "He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239",
    "Hébrail, G., & Bérard, A. (2006). *Individual household electric power consumption* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54",
    "Hewamalage, H., Ackermann, K., & Bergmeir, C. (2023). Forecast evaluation for data scientists: Common pitfalls and best practices. *Data Mining and Knowledge Discovery, 37*(2), 788–832. https://doi.org/10.1007/s10618-022-00894-5",
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735",
    "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634",
    "Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1), 73–101. https://doi.org/10.1214/aoms/1177703732",
    "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55",
    "Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/",
    "Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001",
    "Ibrahim, B., Rabelo, L., Gutierrez-Franco, E., & Clavijo-Buritica, N. (2022). Machine learning for short-term load forecasting in smart grids. *Energies, 15*(21), Article 8079. https://doi.org/10.3390/en15218079",
    "Joblib Development Team. (n.d.). *Joblib: Running Python functions as pipeline jobs* [Computer software]. Retrieved December 10, 2026, from https://joblib.readthedocs.io/",
    "Jordon, J., Szpruch, L., Houssiau, F., Bottarelli, M., Cherubin, G., Maple, C., Cohen, S. N., & Weller, A. (2022). *Synthetic data – what, why and how?* (arXiv:2205.03257). arXiv. https://doi.org/10.48550/arXiv.2205.03257",
    "Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804",
    "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in Neural Information Processing Systems* (Vol. 30, pp. 3146–3154). Curran Associates.",
    "Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid, 10*(1), 841–851. https://doi.org/10.1109/TSG.2017.2753802",
    "Krekel, H., Oliveira, B., Pfannschmidt, R., Bruynooghe, F., Laugher, B., & Bruhin, F. (2004). *pytest* [Computer software]. https://github.com/pytest-dev/pytest",
    "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. https://doi.org/10.1214/aos/1176347265",
    "Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17",
    "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: Concerns and ways forward. *PLOS ONE, 13*(3), Article e0194889. https://doi.org/10.1371/journal.pone.0194889",
    "McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a",
    "Meteoroloji Genel Müdürlüğü. (n.d.). *Resmî istatistikler: Adana* [Official statistics: Adana]. Retrieved December 10, 2026, from https://mgm.gov.tr/veridegerlendirme/il-ve-ilceler-istatistik.aspx?k=H&m=ADANA",
    "Mohammadi Shakiba, F., Azizi, S. M., Zhou, M., & Abusorrah, A. (2023). Application of machine learning methods in fault detection and classification of power transmission lines: A survey. *Artificial Intelligence Review, 56*(7), 5799–5836. https://doi.org/10.1007/s10462-022-10296-0",
    "Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863.",
    "Pearson, K. (1895). Note on regression and inheritance in the case of two parents. *Proceedings of the Royal Society of London, 58*, 240–242. https://doi.org/10.1098/rspl.1895.0041",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.",
    "PyInstaller Development Team. (2026). *PyInstaller* (Version 6.22.3) [Computer software]. https://pyinstaller.org/",
    "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432",
    "Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. M. (2021). “Everyone wants to do the model work, not the data work”: Data cascades in high-stakes AI. In *Proceedings of the 2021 CHI Conference on Human Factors in Computing Systems* (pp. 1–15). Association for Computing Machinery. https://doi.org/10.1145/3411764.3445518",
    "The Qt Company. (n.d.). *Qt for Python documentation*. Retrieved December 10, 2026, from https://doc.qt.io/qtforpython-6/",
    "Van Rossum, G., & Drake, F. L. (2009). *Python 3 reference manual*. CreateSpace.",
    "Wang, Y., Chen, Q., Hong, T., & Kang, C. (2019). Review of smart meter data analytics: Applications, methodologies, and challenges. *IEEE Transactions on Smart Grid, 10*(3), 3125–3148. https://doi.org/10.1109/TSG.2018.2818167",
    "Wen, X., Liao, J., Niu, Q., Shen, N., & Bao, Y. (2024). Deep learning-driven hybrid model for short-term load forecasting and smart grid information management. *Scientific Reports, 14*, Article 13720. https://doi.org/10.1038/s41598-024-63262-x",
    "Ziya. (n.d.). *Smart grid real-time load monitoring dataset* [Data set]. Kaggle. Retrieved December 10, 2026, from https://www.kaggle.com/datasets/ziya07/smart-grid-real-time-load-monitoring-dataset",
]
A(H1("REFERENCES"))
for t in sorted(REFS, key=lambda s: s.replace("*", "").lower()):
    A(ref_para(t))

A(H1("ABOUT THE AUTHORS AND AUTHOR CONTRIBUTION"))
def author(head, text):
    return P('<w:spacing w:after="120" w:line="276" w:lineRule="auto"/><w:jc w:val="left"/>',
             runs("\t") + f"<w:r>{rpr(b=True)}<w:t xml:space='preserve'>{head}</w:t></w:r>" + runs(text))
A(author("2022555462 - Enes Talha Keleş (Computer Engineering): ",
         "Responsible for the analysis of the regenerated dataset: the data quality and physical consistency checks, "
         "the exploratory analysis and figures, the rule-based labelling, the feature engineering and leakage tests, "
         "the forecasting, warning and fault detection models, the offline desktop application and its package, and "
         "the writing of this report. In the interim phase he carried out the data quality analysis and the first "
         "baseline experiments."))
A(author("2023513029 - Engin Çelik (Electrical and Electronics Engineering): ",
         "Responsible for the physics-based regeneration of the dataset after the interim phase: the site assumptions, "
         "the load, solar, wind, voltage, reactive power and compensation models, the climate data for Adana and the "
         "physical checks of the generated data documented in the accompanying workbook. In the interim phase he "
         "analysed the renewable generation and the energy balance of the original dataset."))

A(H1("APPENDICES"))
A(para("Appendix A shows excerpts of the analysis code. Appendix B contains additional figures, Appendix C the "
       "descriptive statistics of the dataset and Appendix D the instructions for reproducing every result."))


def func_lines(name, path):
    src = (ROOT / path).read_text().splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith(f"def {name}("))
    end = start + 1
    while end < len(src) and (src[end].startswith(" ") or not src[end].strip()):
        end += 1
    while not src[end - 1].strip(): end -= 1
    return src[start:end]


A(H2("Appendix A: Source Code"))
A(lead("A.1. src/rules.py: the if-else rules (functions overload_rule, fault_rule, classify_row)"))
A(code_block(func_lines("overload_rule", "src/rules.py") + [""] + func_lines("fault_rule", "src/rules.py") + [""] +
             func_lines("classify_row", "src/rules.py")))
A(spacer())
A(lead("A.2. src/features.py: same-day-type lags without leakage (function same_daytype_lag_features)"))
A(code_block(func_lines("same_daytype_lag_features", "src/features.py")))
A(spacer())
A(lead("A.3. src/step3b_overload.py: warned-before-onset metric (function warned_before_onset)"))
A(code_block(func_lines("warned_before_onset", "src/step3b_overload.py")))
A(spacer())
A(lead("A.4. tests/test_project.py: leakage test of the warning features"))
A(code_block(func_lines("test_warning_features_do_not_see_the_future", "tests/test_project.py")))
A(spacer())
A(H2("Appendix B: Additional Figures"))
A(para("Figure B.1 shows the correlation matrix of the variables and Figure B.2 a summer week with the line current "
       "against the 40 A rating. Figure B.3 and Figure B.4 show the feature importance and the error distribution of the "
       "day-ahead forecast, Figure B.5 the feature importance of the one-hour overload warning, and Figure B.6 and "
       "Figure B.7 two further tabs of the desktop application."))
fig(FIG / "06_correlation.png", "Figure B.1. Pearson correlation matrix of the variables (|r| ≥ 0.5 labelled).", 14)
fig(FIG / "07_sample_week_summer.png", "Figure B.2. Summer sample week, 22–28 July 2024: (a) consumption, solar and grid import; (b) line current with the 40 A rating and the overload records.", 16)
fig(FIG / "12_forecast_feature_importance.png", "Figure B.3. Feature importance of the LightGBM day-ahead model (share of total gain).", 13)
fig(FIG / "13_forecast_residuals.png", "Figure B.4. Distribution of the day-ahead forecast errors of the main model.", 12)
fig(FIG / "17_overload_feature_importance.png", "Figure B.5. Feature importance of the one-hour overload warning model.", 13)
fig(SHOT / "03_exploration.png", "Figure B.6. Exploration tab of the desktop application.", 16)
fig(SHOT / "06_overload_warning.png", "Figure B.7. Overload warning tab of the desktop application.", 16)
A(H2("Appendix C: Descriptive Statistics"))
A(para(f"Table C.1 lists the mean, standard deviation, minimum and maximum of every numeric variable ({N:,} records; "
       f"{int(df[c.PRED].notna().sum()):,} non-null records for Predicted Load)."))
crow = [[col.split(" (")[0] + (f" ({u})" if u not in ("–",) else ""), fm(desc.loc[col, "mean"]), fm(desc.loc[col, "std"]),
         fm(desc.loc[col, "min"]), fm(desc.loc[col, "max"])] for col, u, _ in VARS]
tab("Table C.1. Descriptive statistics of the dataset.", ["Variable", "Mean", "Std. dev.", "Minimum", "Maximum"],
    crow, [3460, 1400, 1400, 1400, 1400], align=["left"] + ["center"] * 4)
A(H2("Appendix D: Reproducing the Results"))
A(para("The project folder contains the data (generated externally by gen.py with seed 20241), the analysis package "
       "(src/), the tests, the desktop application (desktop/) and this report's build script (report/). The following "
       "commands, run in the project folder, reproduce every number, table, figure, screenshot, package and report:"))
A(code_block(["python3 -m venv .venv && .venv/bin/pip install -r requirements.txt",
              ".venv/bin/python run_all.py                          # all analysis steps -> outputs/",
              ".venv/bin/python -m pytest -q tests                  # automated tests",
              ".venv/bin/python desktop/main.py                     # desktop application from source",
              ".venv/bin/python desktop/screenshots.py              # capture app screenshots",
              "bash desktop/build_app.sh                            # stand-alone package -> dist/SmartGridAnalysis/",
              "bash report/build.sh report/template_final.docx report/out   # this report (DOCX and PDF)"]))

# ======================================================================= assemble
for el in E[52:-1]:
    if el.getparent() is not None: body.remove(el)
for el in new:
    final_sect.addprevious(el)
# remove the empty section-break paragraph's page break issue: E[51] stays as the front-matter section end

FRONT = [("ABSTRACT", "main"), ("CONTENTS", "main"), ("ABBREVIATIONS AND SYMBOLS", "main"),
         ("LIST OF TABLES", "main"), ("LIST OF FIGURES", "main")]
contents = [(t, pg(t), s) for t, s in FRONT] + [(t, pg(t), "main" if l == 1 else "sub") for t, l in HEADS]
rebuild_two_col(E[38], True, contents, tight=True)
for p_ in E[38].iter(qn("w:p")): set_spacing(p_, 0, 0, 240)   # compact: CONTENTS fits on one page
rebuild_two_col(E[46], True, [(t, pg(t), "label") for t in TABLES])
rebuild_two_col(E[49], True, [(t, pg(t), "label") for t in FIGURES])
for t in (E[46], E[49]): set_widths(t, [8162, 900])
for t in (E[38], E[46], E[49]): clear_borders(t)

ABBR = [("AEMO", "Australian Energy Market Operator"), ("AER", "Average Error Rate"), ("AI", "Artificial Intelligence"),
        ("ARIMA", "Autoregressive Integrated Moving Average"), ("ARMA", "Autoregressive Moving Average"),
        ("BWO", "Beluga Whale Optimization"), ("CBLSTM-AE", "Convolutional Bidirectional LSTM with Autoencoder"),
        ("CENELEC", "European Committee for Electrotechnical Standardization"), ("CI", "Confidence Interval"), ("CSV", "Comma-Separated Values"),
        ("DOCX", "Office Open XML Document"), ("EN", "European Standard"),
        ("ERCOT", "Electric Reliability Council of Texas"), ("F1", "Harmonic mean of precision and recall"),
        ("FE", "FirstEnergy (utility grid dataset)"), ("FN", "False Negatives"), ("FP", "False Positives"),
        ("GEFCom2014", "Global Energy Forecasting Competition 2014"),
        ("GHI", "Global Horizontal Irradiance"), ("GPU", "Graphics Processing Unit"), ("GRU", "Gated Recurrent Unit"),
        ("LightGBM", "Light Gradient Boosting Machine"), ("LSTM", "Long Short-Term Memory"), ("MAE", "Mean Absolute Error"),
        ("MAPE", "Mean Absolute Percentage Error"), ("MB", "Megabyte"),
        ("MGM", "Meteoroloji Genel Müdürlüğü (Turkish State Meteorological Service)"),
        ("NYISO", "New York Independent System Operator"), ("PDF", "Portable Document Format"), ("PNG", "Portable Network Graphics"),
        ("PR-AUC", "Area Under the Precision–Recall Curve"), ("PV", "Photovoltaic"), ("RMS", "Root Mean Square"),
        ("RMSE", "Root Mean Squared Error"), ("ROC", "Receiver Operating Characteristic"), ("ROC-AUC", "Area Under the ROC Curve"),
        ("STLF", "Short-Term Load Forecasting"), ("TCN", "Temporal Convolutional Network"), ("TN", "True Negatives"),
        ("TP", "True Positives"), ("USD", "United States Dollar"), ("UTC", "Coordinated Universal Time"),
        ("XGBoost", "Extreme Gradient Boosting")]
SYMS = [("D", "Target forecast day", "sym"), ("h", "Warning horizon (minutes)", "sym"),
        ("I", "Line current (A)", "sym"), ("n", "Number of test records", "sym"),
        ("P", "Active power, power consumption (kW)", "sym"),
        ("P_{solar}, P_{wind}, P_{grid}, P_{export}", "Solar, wind, grid import and grid export power (kW)", "sym"),
        ("PF", "Power factor", "sym"), ("Q", "Reactive power (kVAR)", "sym"),
        ("r", "Pearson correlation coefficient", "sym"), ("R²", "Coefficient of determination", "sym"),
        ("S", "Apparent power (kVA)", "sym"), ("t", "Time of prediction", "sym"),
        ("T, Tmax", "Temperature threshold, daily maximum temperature (°C)", "sym"),
        ("V", "Line-to-line voltage (V)", "sym"), ("VF", "Voltage fluctuation (%)", "sym"),
        ("yᵢ, ŷᵢ, ȳ", "Observed value, predicted value, mean of observed values", "sym"),
        ("σ", "Standard deviation of the temperature forecast error (°C)", "sym"),
        ("A", "Ampere", "plain"), ("kVA", "Kilovolt-ampere", "plain"), ("kVAR", "Kilovolt-ampere reactive", "plain"),
        ("kW, kWp", "Kilowatt, kilowatt peak", "plain"), ("kWh, MWh", "Kilowatt-hour, megawatt-hour", "plain"),
        ("m/s", "Metres per second", "plain"), ("W/m²", "Watts per square metre", "plain"), ("°C", "Degrees Celsius", "plain")]
# Exclude REFERENCES when scanning used abbreviations (prevents reference-only tokens like UCI)
ref_start_i = next(i for i, el in enumerate(new) if ptext(el).strip() == "REFERENCES")
auth_start_i = next(i for i, el in enumerate(new) if ptext(el).strip().startswith("ABOUT THE AUTHORS"))
_used_no_refs = " ".join(t.text or "" for el in (new[:ref_start_i] + new[auth_start_i:]) for t in el.iter(qn("w:t"))) + " " + ABSTRACT
ABBR = [(a, b) for a, b in ABBR if re.search(r"(?<![\w-])" + re.escape(a) + r"(?![\w-])", _used_no_refs)]
rebuild_two_col(E[42], False, [(a, b, "plain") for a, b in ABBR] + [("Symbols and Units", "", "main")] + SYMS,
                tight=True, right_jc="left")
for gc, w in zip(E[42].iter(qn("w:gridCol")), [2400, 6662]):
    gc.set(qn("w:w"), str(w))
for tr in E[42].findall(qn("w:tr")):
    for tc, w in zip(tr.findall(qn("w:tc")), [2400, 6662]):
        tcpr = tc.find(qn("w:tcPr"))
        tw = tcpr.find(qn("w:tcW"))
        if tw is None:
            tw = parse_xml(f'<w:tcW {W} w:type="dxa"/>'); tcpr.insert(0, tw)
        tw.set(qn("w:w"), str(w)); tw.set(qn("w:type"), "dxa")
highlight_placeholders(body)

# ======================================================================= consistency checks
body_text = " ".join(t.text or "" for el in new[:ref_start_i] for t in el.iter(qn("w:t"))) + " " + ABSTRACT
for r in REFS:
    first = re.split(r"[,.(]", r.replace("*", ""))[0].strip()
    key = first.split()[-1] if first not in ("The Qt Company", "Meteoroloji Genel Müdürlüğü", "CENELEC", "PyInstaller Development Team", "Joblib Development Team") else first
    if not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", body_text):
        print("WARNING reference possibly not cited:", key)
text = " ".join(t.text or "" for el in new for t in el.iter(qn("w:t"))) + " " + ABSTRACT
for t in TABLES + FIGURES:
    lab = re.match(r"((?:Table|Figure) [A-Z0-9]+\.[0-9]+)\.", t).group(1)
    if len(re.findall(re.escape(lab) + r"(?![0-9])", text)) < 2:
        print("WARNING not referenced in text:", lab)

Path(OUT).with_suffix(".heads.json").write_text(json.dumps(
    {"heads": [h for h, _ in HEADS], "tables": TABLES, "figures": FIGURES, "front": [t for t, _ in FRONT]}, ensure_ascii=False))
doc.save(OUT)
print("saved", OUT, "| abstract words:", len(ABSTRACT.split()), "| tables:", len(TABLES), "| figures:", len(FIGURES))

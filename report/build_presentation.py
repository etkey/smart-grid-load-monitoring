"""Build the final presentation (16:9 PPTX): 13 main slides and 4 backup slides, with speaker notes.

Design: white slides, Arial, one figure per slide, titles that state the finding, text no smaller than 18 pt on the
main slides. Colours carry meaning only: blue = model/data, orange = overload/event or baseline, green = rule/physics.
Numbers are read from outputs/tables and data/raw_data.csv; figures come from report/make_slide_figures.py.

Run:  python report/make_slide_figures.py && python report/build_presentation.py
Out:  report/out/Final_Presentation.pptx
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as c     # noqa: E402
from src.data import load_data  # noqa: E402

TAB, SF, SHOT = c.TAB, c.OUT / "slide_figures", c.OUT / "app_screenshots"
TPL = ROOT / "report" / "template_final.docx"
OUT = ROOT / "report" / "out" / "Final_Presentation.pptx"
OUT.parent.mkdir(parents=True, exist_ok=True)
REPO = "github.com/etkey/smart-grid-load-monitoring"

INK, MUTED, LINE = RGBColor(0x1D, 0x27, 0x33), RGBColor(0x5A, 0x64, 0x72), RGBColor(0xD0, 0xD7, 0xE2)
BLUE, ORANGE, GREEN = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xF4, 0x72, 0x30), RGBColor(0x00, 0x8F, 0x75)
TINT = RGBColor(0xF3, 0xF6, 0xFA)
FONT = "Arial"
W, H, M = 13.333, 7.5, 0.6          # slide size and margin (inches)

# ------------------------------------------------------------------ numbers
df = load_data()
N = len(df)
energy = df[c.P].sum() / 4 / 1000
ph = pd.read_csv(TAB / "02_physics_checks.csv")
fr = pd.read_csv(TAB / "08_forecast_results.csv", index_col=0)
mae = fr["MAE (kW)"]
nw, wx, base = mae["LightGBM (no weather)"], mae["LightGBM (with weather)"], mae["Baseline: dataset Predicted Load"]
gain_nw, gain_wx = 100 * (1 - nw / base), 100 * (1 - wx / base)
noise = pd.read_csv(TAB / "17_forecast_weather_noise.csv").set_index("temperature forecast error σ (°C)")["MAE (kW)"]
ow = pd.read_csv(TAB / "11_overload_warning_results.csv")


def owv(model, h, col):
    return ow[(ow["model"].str.startswith(model)) & (ow["horizon (min)"] == h)][col].iloc[0]


LG, BL = "LightGBM", "Baseline: load now"
dr = pd.read_csv(TAB / "15_day_risk_results.csv", index_col=0)
rule = dr.iloc[0]
owd = pd.read_csv(TAB / "19_overload_warning_diff_ci.csv")
drd = pd.read_csv(TAB / "21_day_risk_diff_ci.csv")


def od(h, metric):
    r = owd[(owd["horizon (min)"] == h) & (owd["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def dd_(model, metric):
    r = drd[(drd["model"] == model) & (drd["metric"] == metric)].iloc[0]
    return r["low"], r["high"]


def sg(v, d=2):
    t = f"{v:+.{d}f}"
    if float(t) == 0:
        t = t[1:]
    return t.replace("-", "−")
fa = pd.read_csv(TAB / "13_fault_anomaly_results.csv", index_col=0)
fb = pd.read_csv(TAB / "14_anomaly_flag_breakdown.csv", index_col=0)["records"]
ol = df[df[c.OVERLOAD] == 1]
ol_wd, ol_sat, ol_summer = int((ol[c.DAYTYPE] == "Weekday").sum()), int((ol[c.DAYTYPE] == "Saturday").sum()), \
    int(ol["month"].between(6, 9).sum())
n_tests = 18

# ------------------------------------------------------------------ helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
SLIDE_NO = [0]


def text(slide, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.1, name=None):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {size, color, bold}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing = align, spacing
        if i:
            p.space_before = Pt(size * 0.5)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold = FONT, Pt(o.get("size", size)), o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def picture(slide, path, x, y, w, h, align="center"):
    """Fit an image into the box, keeping its aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    s = min(w / iw, h / ih)
    pw, phh = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else x
    return slide.shapes.add_picture(str(path), Inches(px), Inches(y + (h - phh) / 2), Inches(pw), Inches(phh))


def new_slide(title, notes="", backup=False):
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    text(s, M, 0.42, W - 2 * M, 1.15, title, size=28, bold=True, anchor=MSO_ANCHOR.BOTTOM, spacing=1.0,
         name="Title")
    label = f"Backup · {SLIDE_NO[0]}" if backup else str(SLIDE_NO[0])
    text(s, W - M - 2, H - 0.45, 2, 0.3, label, size=12, color=MUTED, align=PP_ALIGN.RIGHT, name="Slide number")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(slide, line, y=6.35):
    text(slide, M, y, W - 2 * M, 0.8, line, size=20, color=INK, name="Takeaway")


def stat(slide, x, y, w, number, label, color=BLUE, nsize=36):
    text(slide, x, y, w, 0.65, number, size=nsize, bold=True, color=color)
    text(slide, x, y + 0.68, w, 0.8, label, size=18, color=MUTED)


def table(slide, x, y, w, header, rows, widths, size=14, highlight=None, row_h=0.38):
    shp = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                 Inches(row_h * (len(rows) + 1)))
    t = shp.table
    for r_ in t.rows:
        r_.height = Inches(row_h)
    tot = sum(widths)
    def _is_num(v):
        s = str(v).strip()
        if s in ("–", "Pass", "Fail"):
            return True
        tok = s.split()[0] if s else ""
        try:
            float(tok.replace("−", "-").replace(",", ""))
            return True
        except ValueError:
            return False

    num_col = [all(_is_num(r[j]) for r in rows) for j in range(len(header))]
    for j, wd in enumerate(widths):
        t.columns[j].width = Inches(w * wd / tot)
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF1, 0xFC) if (highlight is not None and i - 1 in highlight) \
                else (TINT if i == 0 else RGBColor(0xFF, 0xFF, 0xFF))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            tf = cell.text_frame
            tf.text = str(val)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (j and (_is_num(val) or (i == 0 and num_col[j]))) else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.name, r.font.size, r.font.color.rgb = FONT, Pt(size), INK
                r.font.bold = i == 0 or (highlight is not None and i - 1 in highlight)
    return shp


f2, f3 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}")

# ================================================================== 1 title
s = prs.slides.add_slide(BLANK)
SLIDE_NO[0] += 1
with zipfile.ZipFile(TPL) as z:
    for x, name in ((M, "word/media/image1.png"), (W - M - 1.0, "word/media/image3.png")):
        s.shapes.add_picture(io.BytesIO(z.read(name)), Inches(x), Inches(0.5), Inches(1.0), Inches(1.0))
text(s, M, 1.75, W - 2 * M, 0.4, "Çukurova University · Faculty of Engineering · Multidisciplinary Engineering Project",
     size=16, color=MUTED)
text(s, M, 2.35, W - 2 * M, 1.6, "Data visualization and machine learning on smart-grid load monitoring data",
     size=40, bold=True, spacing=1.0)
text(s, M, 4.05, W - 2 * M, 0.5, "A synthetic 15-minute dataset for a 40 A commercial feeder in Adana", size=22,
     color=MUTED)
text(s, M, 5.15, W - 2 * M, 1.4, [
    [("Enes Talha Keleş · Engin Çelik", {"size": 22, "bold": True})],
    [("Advisors: Asst. Prof. Oğuzhan Timur · Lect. PhD Yunus Emre Çoğurcu", {"size": 16, "color": MUTED})],
    [("Final presentation · December 2026", {"size": 16, "color": MUTED})]], size=16)
s.notes_slide.notes_text_frame.text = (
    "Good morning. We are Enes Talha Keleş and Engin Çelik. Our project applies data visualization and machine "
    "learning to smart-grid load monitoring data. In the next twelve minutes we show what the data contain, what can "
    "really be predicted, and an offline tool that engineers can use. [about 30 s]")

# ================================================================== 2 interim
s = new_slide("The assigned Kaggle dataset was random noise, so we regenerated the data from physics",
              "In the interim phase we analysed the Kaggle dataset we were given. It failed eight of eleven physical "
              "checks. On the left: the mean solar power is about 25 kW at every hour, also at midnight. On the right: "
              "a real load repeats every day and every week, but here the autocorrelation is zero at every lag. "
              "Renewable generation was 6.3 times the load. Nothing in it could be learned. After the interim report, "
              "Engin regenerated the dataset from physical models of a real-sized site, keeping the same timestamps "
              "and columns. Everything that follows uses this regenerated dataset, and it is synthetic. [about 75 s]")
picture(s, SF / "s02_interim_noise.png", M, 1.75, W - 2 * M, 4.45)
takeaway(s, "Interim checks: 8 of 11 physical checks failed; renewable generation was 6.3 × the load.")

# ================================================================== 3 data
n_ok = int(ph["Pass"].sum())
s = new_slide(f"The regenerated site obeys all {len(ph)} three-phase and energy-balance checks",
              f"The new site is a small commercial building in Adana with a 30 kWp solar plant, a 10 kW wind turbine "
              f"and a 40 ampere feeder. It has {N:,} records every 15 minutes from January 2024 to June 2025. Before any "
              f"modelling we checked the physics: three-phase power, power factor, apparent power, energy balance, "
              f"voltage fluctuation, grid supply, no solar at night and the EN 50160 voltage band. All {n_ok} pass. "
              f"The chart shows the daily energy: consumption peaks in summer because of cooling, and solar covers a "
              f"large part of it. Remember that this is generated data, not a measured building. [about 70 s]")
picture(s, SF / "s03_daily_energy.png", M, 1.75, 8.2, 4.6)
x0 = 9.35
stat(s, x0, 1.9, 3.4, f"{N:,}", "records, every 15 min,\nJan 2024 – Jun 2025")
stat(s, x0, 3.35, 3.4, f"{energy:.1f} MWh", "consumed by the site")
stat(s, x0, 4.8, 3.4, f"{n_ok} / {len(ph)}", "physics checks pass", color=GREEN)
takeaway(s, "30 kWp solar · 10 kW wind · 3-phase 400 V · 40 A feeder. The data are synthetic, not measured.")

# ================================================================== 4 patterns
s = new_slide("Load follows the working hours and the temperature; overloads happen on hot working afternoons",
              f"Two patterns drive everything. On the left, the load is about 3.5 kW at night and rises to 16 or 17 kW "
              f"during working hours; Saturday stops at noon and Sunday stays at the base load. On the right, above "
              f"about 25 degrees the load grows with temperature because of cooling, and the hottest working afternoons "
              f"cross the 27.7 kW that corresponds to 40 amperes. All {len(ol)} overload records are on working days, "
              f"between 9 and 17 o'clock, and {ol_summer} of them are between June and September. [about 70 s]")
picture(s, SF / "s04_patterns.png", M, 1.75, W - 2 * M, 4.5)
takeaway(s, f"All {len(ol)} overload records fall on working days ({ol_wd} weekdays, {ol_sat} Saturdays) between "
            f"09:00 and 17:00; {ol_summer} of them in June–September.")

# ================================================================== 5 labels are rules
s = new_slide("Both labels are exact thresholds, so a classifier on the same record would only relearn them",
              "This is the key finding for the machine-learning design. The overload label is exactly 'current above "
              "40 amperes', and the transformer-fault label is exactly 'voltage more than 3.5 percent below 400 volts'. "
              "A two-line if-else rule reproduces both labels on all 50,000 records with no error. A classifier trained "
              "on the same record would just relearn the threshold and look perfect while predicting nothing. So we "
              "changed the questions: predict tomorrow's load, warn before an overload starts, judge a day's risk at "
              "midnight, and find faults without using the labels. [about 75 s]")
picture(s, SF / "s05_labels_are_rules.png", M, 1.75, W - 2 * M, 4.45)
takeaway(s, "So every task predicts before the event: tomorrow's load, an overload 15 min to 2 h ahead, a risky day, "
            "and faults without labels.")

# ================================================================== 6 method
s = new_slide("Every model learns from the past, is tested on the future and must beat a simple baseline",
              f"All splits are in time order: the models are trained on the earlier period and tested on the later one, "
              f"never shuffled. Every threshold is chosen on the training data only. Each model is compared with a "
              f"simple baseline that is also tuned, for example a threshold on the present load. Features use only "
              f"what is known at the moment of the prediction, and {n_tests} automated tests change every future value "
              f"and check that the features do not move. An independent audit of the pipeline then corrected the "
              f"overload-warning evaluation; its effect shows in the warning results. [about 60 s]")
picture(s, SF / "s06_splits.png", M, 1.85, W - 2 * M, 3.1)
text(s, M, 5.25, W - 2 * M, 1.2, [
    "Thresholds are tuned on the training period only; each model faces a tuned simple baseline.",
    f"{n_tests} automated tests change every future value and require the features to stay the same."], size=20)

# ================================================================== 7 forecast
s = new_slide(f"Without weather data, LightGBM forecasts tomorrow's load {gain_nw:.0f} % better than the supplied "
              f"forecast",
              f"The forecast is made at midnight for all 96 quarter-hours of the next day. The fair comparison is "
              f"without weather inputs, because the supplied forecast uses none. LightGBM reaches a mean absolute error "
              f"of {nw:.2f} kilowatts against {base:.2f} for the supplied forecast, {gain_nw:.0f} percent lower. Its main "
              f"inputs are the load of the last comparable day, the calendar and the time of day. The chart shows a test "
              f"week in May 2025. Monday the 19th is a public holiday: the supplied forecast expects a working day, "
              f"while our model knows the day type and predicts the base load. [about 75 s]")
picture(s, SF / "s07_forecast_week.png", M, 1.75, 8.9, 4.4)
x0 = 9.95
stat(s, x0, 1.95, 2.9, f"{nw:.3f} kW", "mean absolute error,\nLightGBM, no weather", color=BLUE)
stat(s, x0, 3.45, 2.9, f"{base:.3f} kW", "supplied forecast", color=ORANGE)
stat(s, x0, 4.75, 2.9, f"−{gain_nw:.0f} %", "error reduction", color=INK)
takeaway(s, "Test period: 1 January – 4 June 2025, forecasts issued at 00:00 for every 15-min slot of the next day.")

# ================================================================== 8 weather
s = new_slide(f"A perfect weather forecast cuts the error by {gain_wx:.0f} %, but at 2 °C forecast error most of "
              f"that gain is gone",
              f"With the observed temperature as input the error drops to {wx:.2f} kilowatts, {gain_wx:.0f} percent "
              f"below the supplied forecast. But that assumes a perfect weather forecast. We added random temperature "
              f"errors to test this: at 1 degree the error is {noise[1.0]:.3f}, at 2 degrees {noise[2.0]:.3f}, almost the "
              f"{nw:.3f} of the model without weather, and at 3 degrees it is worse. So weather inputs are only worth "
              f"using with a good local temperature forecast, and the weather-free result is the one we stand behind. "
              f"[about 60 s]")
picture(s, SF / "s08_weather_noise.png", M, 1.75, 7.6, 4.5)
x0 = 8.75
text(s, x0, 2.0, 4.0, 4.2, [
    [("Perfect weather: ", {"bold": True}), (f"{wx:.3f} kW", {"bold": True, "color": BLUE})],
    [("σ = 2 °C: ", {"bold": True}), (f"{noise[2.0]:.3f} kW", {"bold": True, "color": BLUE}),
     (f" against {nw:.3f} kW without weather", {})],
    "Weather inputs pay off only with a good local temperature forecast."], size=20)

# ================================================================== 9 warning
s = new_slide("15 minutes ahead a load threshold is better; from 1 hour ahead LightGBM warns earlier",
              f"The warning task asks at time t whether the feeder will be overloaded at t plus h. The audit changed our "
              f"conclusion here: short horizons are mostly persistence. 15 minutes ahead, a threshold on the present "
              f"load, tuned on the training data, ranks overloads better than any model. From one hour ahead LightGBM "
              f"is better: it warned before {int(owv(LG, 60, 'warned before onset'))} of the 22 overload events in the "
              f"test period had started, against {int(owv(BL, 60, 'warned before onset'))} for the threshold, with "
              f"{owv(LG, 60, 'false alarms / month'):.1f} false alarms per month. The precision-recall area is "
              f"{owv(LG, 60, 'PR-AUC'):.2f} against {owv(BL, 60, 'PR-AUC'):.2f}: better, but from a low base. "
              f"With only 22 events we checked whether this is luck, with a weekly block bootstrap: we resample whole "
              f"test weeks two thousand times and score both methods on the same events. The bars are wide, but the "
              f"paired difference at one hour stays above zero: plus {od(60, 'PR-AUC')[0]:.3f} to plus "
              f"{od(60, 'PR-AUC')[1]:.2f} in PR-AUC. At 30 minutes neither method is clearly better. So the gain "
              f"is real on this test set, but small. [about 90 s]")
picture(s, SF / "s09_warning_horizon.png", M, 1.75, 7.6, 4.5)
x0 = 8.75
text(s, x0, 1.9, 4.0, 0.4, "1 hour ahead, 22 test events:", size=18, color=MUTED)
stat(s, x0, 2.4, 4.0, f"{int(owv(LG, 60, 'warned before onset'))} / 22",
     f"warned before onset\n(threshold: {int(owv(BL, 60, 'warned before onset'))} / 22)")
stat(s, x0, 4.1, 4.0, f"{owv(LG, 60, 'false alarms / month'):.1f}",
     f"false alarms per month\n(threshold: {owv(BL, 60, 'false alarms / month'):.1f})")
takeaway(s, f"1 h, paired 95 % interval of LightGBM minus threshold: PR-AUC {sg(od(60, 'PR-AUC')[0], 3)} to "
            f"{sg(od(60, 'PR-AUC')[1])}, warned before onset {sg(od(60, 'warned before onset (share)')[0] * 22, 1)} to "
            f"{sg(od(60, 'warned before onset (share)')[1] * 22, 1)} of 22 events. Real, but small.")

# ================================================================== 10 day risk
lr, lg = dr.loc["Logistic regression"], dr.loc["LightGBM"]
s = new_slide(f"One rule, working day and Tmax > 30 °C, flags {int(rule['overload days caught'])} of "
              f"{int(rule['overload days'])} overload days with fewer alarms than the models",
              f"If the exact minute is hard, the day is easy. At midnight, a single rule, 'working day and forecast "
              f"maximum temperature above 30 degrees', flags {int(rule['flagged days'])} days in the ten-month test "
              f"period and catches {int(rule['overload days caught'])} of the {int(rule['overload days'])} overload days. "
              f"Logistic regression and LightGBM need {int(lr['flagged days'])} to {int(lg['flagged days'])} alarms to "
              f"catch {int(lr['overload days caught'])} to {int(lg['overload days caught'])}. The three missed days are "
              f"cold winter mornings with heating overloads around half past nine, a pattern that never occurs in the "
              f"training period. The bootstrap confirms that the models do not beat the rule: the PR-AUC difference "
              f"to LightGBM runs from minus {-dd_(LG, 'PR-AUC')[0]:.2f} to plus {dd_(LG, 'PR-AUC')[1]:.2f}, while the "
              f"rule is clearly more precise. For an operator this is the most useful result: plan the afternoon "
              f"machines on flagged days. [about 75 s]")
picture(s, SF / "s10_day_risk.png", M, 1.75, W - 2 * M, 4.45)
takeaway(s, f"Rule: {int(rule['flagged days'])} days flagged, {int(rule['overload days caught'])} caught. Logistic "
            f"regression and LightGBM: {int(lr['flagged days'])}–{int(lg['flagged days'])} days flagged, "
            f"{int(lr['overload days caught'])}–{int(lg['overload days caught'])} caught. PR-AUC gap to LightGBM: "
            f"{sg(dd_(LG, 'PR-AUC')[0])} to {sg(dd_(LG, 'PR-AUC')[1])} (95 %).")

# ================================================================== 11 faults
iso = fa.loc["Isolation Forest (all electrical)"]
s = new_slide(f"Isolation Forest flagged {int(iso['flagged'])} records and only {int(fb['Transformer fault'])} was a "
              f"fault; a voltage limit finds all {int(df[c.FAULT].sum())}",
              f"For faults we tried an unsupervised detector, Isolation Forest, on all electrical columns, using the "
              f"labels only to evaluate it. Of the {int(iso['flagged'])} records it flagged, only "
              f"{int(fb['Transformer fault'])} was a transformer fault; {int(fb['Overload'])} were overloads and "
              f"{int(fb.iloc[2])} other rare but normal states such as high export. The plot shows why a physical "
              f"limit is enough: every fault lies below 386 volts, far from normal operation. A detector finds what is "
              f"unusual in its inputs, not what the engineer is looking for; domain knowledge decides the inputs. "
              f"[about 60 s]")
picture(s, SF / "s11_faults.png", M, 1.75, 7.6, 4.5)
x0 = 8.75
stat(s, x0, 1.95, 4.0, f"{int(fb['Transformer fault'])} of {int(iso['flagged'])}",
     "flagged records were faults\n(Isolation Forest, all columns)", color=ORANGE)
stat(s, x0, 3.65, 4.0, f"{int(df[c.FAULT].sum())} of {int(df[c.FAULT].sum())}",
     "faults found by the\nvoltage limit V < 386 V", color=GREEN)
takeaway(s, f"The other flags: {int(fb['Overload'])} overloads and {int(fb.iloc[2])} rare normal states "
            "(high export, low power factor).")

# ================================================================== 12 app
s = new_slide("An offline desktop tool lets engineers rerun the checks and rules on any CSV file",
              "All of this is in an offline desktop application with nine tabs. It needs no internet, server, web "
              "browser or Python installation. It validates any file with the same columns and explains problems by "
              "column and row, recomputes the physics checks and the rules, and shows the model results of this report. "
              "Here is the rules tab with the interactive checker: enter a voltage and a current and it shows whether "
              "the record is an overload or a fault. The Linux package was tested by hand. The Windows installer is "
              "built and start-up tested automatically, but nobody has yet tested it on a Windows computer. "
              "[about 60 s, or a short live demo]")
picture(s, SHOT / "04_rules.png", M, 1.75, 8.3, 5.2)
x0 = 9.2
text(s, x0, 1.95, 3.55, 4.6, [
    "9 tabs: overview, data quality, exploration, rules, forecast, warnings, day risk, faults, export.",
    "No internet, server, browser or Python needed.",
    "Linux: tested. Windows: installer built and start-up tested automatically, not yet tested on a Windows PC."],
    size=18)

# ================================================================== 13 conclusion
s = new_slide("Physics checks and simple baselines decided which machine-learning results were real",
              f"To conclude. First, the physics: checks and if-else rules explained the data and both labels before any "
              f"model. Second, tomorrow's load can be forecast {gain_nw:.0f} percent better than the supplied forecast "
              f"without weather data, and the day-level overload risk is a one-line rule. Third, machine learning adds "
              f"value only where the baseline cannot reach: overload warnings from one hour ahead. The limits: the "
              f"data are synthetic, the warning test has only 22 events, so the intervals are wide, the weather results assume a perfect "
              f"forecast, and unsupervised fault detection did not work. The next step is to run the same pipeline on "
              f"measured data from a real feeder. Thank you; we are happy to take questions. [about 70 s]")
items = [
    ("1", "Checks and rules first.", f"All {len(ph)} physics checks pass; two if-else rules reproduce both labels exactly."),
    ("2", "Simple where simple works.", f"Day-ahead forecast {gain_nw:.0f} % better without weather; a one-line rule "
     f"catches {int(rule['overload days caught'])} of {int(rule['overload days'])} overload days."),
    ("3", "Machine learning where it adds value.", f"From 1 h ahead LightGBM warns before {int(owv(LG, 60, 'warned before onset'))} "
     f"of 22 overloads start, the threshold {int(owv(BL, 60, 'warned before onset'))}: real, but small."),
]
for i, (num, head, body) in enumerate(items):
    y = 1.9 + i * 1.2
    text(s, M, y, 0.6, 0.8, num, size=36, bold=True, color=BLUE)
    text(s, M + 0.75, y + 0.05, W - 2 * M - 0.75, 1.0, [[(head + " ", {"bold": True}), (body, {})]], size=20)
text(s, M, 5.65, W - 2 * M, 0.9, [[("Limits: ", {"bold": True, "color": MUTED}),
     ("synthetic data · 22 warning test events (wide 95 % intervals) · weather results assume a perfect forecast · unsupervised fault "
      "detection failed. Next: the same pipeline on measured feeder data.", {"color": MUTED})]], size=18)
text(s, M, 6.65, W - 2 * M, 0.4, f"Code, tests, report and application: {REPO}", size=16, color=MUTED)

# ================================================================== backup
s = new_slide("Backup: day-ahead forecast results on the test period (1 January – 4 June 2025)", backup=True)
order = fr.sort_values("MAE (kW)")
rows = [[k, f3(r["MAE (kW)"]), f3(r["RMSE (kW)"]), f"{r['MAPE (%)']:.1f}", f3(r["R²"]), f3(r["Daily-peak error (kW)"])]
        for k, r in order.iterrows()]
table(s, M, 1.85, W - 2 * M, ["Model", "MAE (kW)", "RMSE (kW)", "MAPE (%)", "R²", "Daily-peak error (kW)"], rows,
      [4.6, 1.3, 1.3, 1.2, 1.0, 2.2], size=15,
      highlight=[list(order.index).index("LightGBM (no weather)")])
text(s, M, 6.1, W - 2 * M, 0.6, "Models 'with weather' use the observed weather as a perfect forecast. Highlighted: the "
     "weather-free main model.", size=14, color=MUTED)

s = new_slide("Backup: overload warning results by horizon (test period 1 August 2024 – 4 June 2025, 22 events)",
              backup=True)
rows = []
for h in (15, 30, 60, 120):
    for m, lab in [(LG, "LightGBM"), ("Logistic", "Logistic regression"), (BL, "Load threshold (tuned)"),
                   ("Baseline: persistence", "Persistence")]:
        pr = owv(m, h, "PR-AUC")
        rows.append([f"{h} min", lab, "–" if pd.isna(pr) else f2(pr), f"{int(owv(m, h, 'events caught'))} / 22",
                     f"{int(owv(m, h, 'warned before onset'))} / 22", f"{owv(m, h, 'false alarms / month'):.1f}"])
table(s, M, 1.75, W - 2 * M, ["Horizon", "Method", "PR-AUC", "Events caught", "Warned before onset",
                              "False alarms / month"], rows, [1.2, 3.2, 1.2, 1.7, 2.2, 2.3], size=13, row_h=0.285,
      highlight=[i for i, r in enumerate(rows) if r[1] == "LightGBM" and r[0] in ("60 min", "120 min")])

s = new_slide("Backup: 95 % weekly block-bootstrap intervals (2,000 replicates, thresholds fixed from training)",
              backup=True)
rows = []
for h in (15, 30, 60, 120):
    pr_d = owv(LG, h, "PR-AUC") - owv(BL, h, "PR-AUC")
    wb_d = owv(LG, h, "warned before onset") - owv(BL, h, "warned before onset")
    fa_d = owv(LG, h, "false alarms / month") - owv(BL, h, "false alarms / month")
    lo, hi = od(h, "PR-AUC"); wl, wh = od(h, "warned before onset (share)"); fl, fh = od(h, "false alarms / month")
    rows.append([f"{h} min", f"{sg(pr_d, 3)} ({sg(lo, 3)} to {sg(hi, 3)})",
                 f"{sg(wb_d, 0)} ({sg(wl * 22, 1)} to {sg(wh * 22, 1)})", f"{sg(fa_d, 1)} ({sg(fl, 1)} to {sg(fh, 1)})"])
text(s, M, 1.7, W - 2 * M, 0.4, "Overload warning: LightGBM minus the tuned load threshold, same 22 test events",
     size=16, color=MUTED)
table(s, M, 2.1, W - 2 * M, ["Horizon", "PR-AUC", "Events warned before onset", "False alarms / month"], rows,
      [1.6, 3.6, 3.6, 3.3], size=14, highlight=[2])
rows = []
for m in ("LightGBM", "Logistic regression"):
    r = dr.loc[m]
    lo, hi = dd_(m, "PR-AUC"); pl, ph_ = dd_(m, "precision")
    rows.append([m, f"{sg(r['PR-AUC'] - rule['PR-AUC'])} ({sg(lo)} to {sg(hi)})",
                 f"{sg(r['precision'] - rule['precision'])} ({sg(pl)} to {sg(ph_)})"])
text(s, M, 4.3, W - 2 * M, 0.4, f"Day-level risk: model minus the rule, same {int(rule['overload days'])} overload days",
     size=16, color=MUTED)
table(s, M, 4.7, W - 2 * M, ["Model", "PR-AUC", "Precision"], rows, [3.6, 4.3, 4.2], size=14)
text(s, M, 6.0, W - 2 * M, 0.6, "Whole calendar weeks are resampled so that correlated records stay together. "
     "An interval that excludes zero means a difference on this test set, not on a real building.", size=14, color=MUTED)

s = new_slide("Backup: findings of the independent audit and their correction (report Table 4.8)", backup=True)
audit = [
    ["Warning compared only with an untuned threshold; a tuned threshold wins at 15–30 min",
     "Tuned threshold and persistence added; claims limited to ≥ 1 h"],
    ["'Events caught' counted alarms raised after an overload had started", "New metric: warned before onset"],
    ["Out-of-fold thresholds unstable (near zero at long horizons)", "Class reweighting removed; reported as a limitation"],
    ["Two leakage tests changed only the load column", "Every measured column perturbed; 5 injected leaks caught"],
    ["Headline forecast gain used perfect weather against a weather-free baseline",
     "Weather-free result is the headline; weather-noise test added"],
    ["Fault result on voltage alone presented as a success (circular)", "Reported as expected; all-column result is the real test"],
    ["Desktop app: renewable KPI mislabelled, silent export errors, missing values passed checks",
     "KPI corrected, error dialogs, file validation, missing values fail"],
    ["Forecasts weak on Mondays and after holidays", f"Same-day-type lags: MAE 0.663 → {wx:.3f} kW (with weather)"],
]
table(s, M, 1.75, W - 2 * M, ["Finding", "Correction"], audit, [6.4, 5.7], size=13)

s = new_slide("Backup: physics consistency checks of the regenerated dataset", backup=True)
rows = [[r["Check"],
         "–" if pd.isna(r["Max abs error"]) else (
             f"{r['Max abs error']:.2g}" if str(r["Unit"]).strip() in ("-", "records")
             else f"{r['Max abs error']:.2g} {r['Unit']}"),
         f"{r['Tolerance']:g}", f"{int(r['Violations'])}", "Pass" if r["Pass"] else "Fail"] for _, r in ph.iterrows()]
table(s, M, 1.85, W - 2 * M, ["Check", "Largest error", "Tolerance", "Violations", "Result"], rows,
      [5.4, 2.0, 1.5, 1.5, 1.4], size=15)

prs.save(str(OUT))
print(f"saved {OUT} ({SLIDE_NO[0]} slides)")

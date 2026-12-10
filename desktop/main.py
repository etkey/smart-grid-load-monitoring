"""Offline desktop application (PySide6) for the smart-grid analysis.

Runs without internet, a server or a web browser.
- Loads the dataset (or any CSV with the same columns) from the local disk and runs the
  data-quality / physics checks and the if-else rules on it.
- Shows the model results produced by `python run_all.py` (the same tables as the report).
- Exports figures (PNG/PDF) and tables (CSV).

Run from source:  python desktop/main.py
"""
import sys
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QAbstractTableModel, QDate, QLocale
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
                               QFormLayout, QLabel, QPushButton, QComboBox, QDateEdit, QTableView, QSplitter,
                               QFileDialog, QMessageBox, QGroupBox, QDoubleSpinBox, QListWidget,
                               QAbstractItemView, QHeaderView, QGridLayout, QFrame)
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from src import config as c                                   # noqa: E402
from src.data import load_data                                # noqa: E402
from src.rules import overload_rule, fault_rule, classify_row, compare   # noqa: E402
from src.step1_eda import quality_report, physics_checks      # noqa: E402

c.set_style()
NUMERIC_SKIP = {"hour", "minute_of_day", "dayofweek", "month", "is_workday", "is_working_day"}
REQUIRED_COLS = {c.TS, c.V, c.I, c.P, c.Q, c.PF, c.S, c.SOLAR, c.WIND, c.GRID, c.EXPORT,
                 c.VF, c.GHI, c.OVERLOAD, c.FAULT, c.DAYTYPE}


# ---------------------------------------------------------------- widgets
class DataFrameModel(QAbstractTableModel):
    def __init__(self, df=None, digits=3):
        super().__init__()
        self.df, self.digits = (df if df is not None else pd.DataFrame()), digits

    def set(self, df):
        self.beginResetModel(); self.df = df; self.endResetModel()

    def rowCount(self, parent=None):
        return len(self.df)

    def columnCount(self, parent=None):
        return self.df.shape[1]

    def data(self, idx, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            v = self.df.iat[idx.row(), idx.column()]
            if isinstance(v, (float, np.floating)):
                if pd.isna(v):
                    return ""
                return f"{v:,.0f}" if float(v).is_integer() and (abs(v) >= 1 or v == 0) else f"{v:,.{self.digits}f}"
            return str(v)
        if role == Qt.TextAlignmentRole:
            v = self.df.iat[idx.row(), idx.column()]
            return int(Qt.AlignRight | Qt.AlignVCenter) if isinstance(v, (int, float, np.number)) else int(Qt.AlignLeft | Qt.AlignVCenter)
        return None

    def headerData(self, s, o, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return str(self.df.columns[s]) if o == Qt.Horizontal else str(self.df.index[s])


def table_view(df=None, digits=3):
    v = QTableView()
    m = DataFrameModel(df, digits)
    v.setModel(m)
    v.setAlternatingRowColors(True)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    v.horizontalHeader().setStretchLastSection(False)
    v.setSelectionBehavior(QAbstractItemView.SelectRows)
    return v, m


class Plot(QWidget):
    """Matplotlib canvas + toolbar (zoom, pan, save)."""

    def __init__(self, h=4.0):
        super().__init__()
        self.fig = Figure(figsize=(9, h), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self)); lay.addWidget(self.canvas)

    def ax(self, n=1, sharex=False):
        self.fig.clear()
        return self.fig.subplots(n, 1, sharex=sharex) if n > 1 else self.fig.add_subplot(111)

    def draw(self):
        self.canvas.draw_idle()


def note(text):
    lab = QLabel(text); lab.setWordWrap(True); lab.setTextFormat(Qt.RichText)
    return lab


def tab_with(*widgets, stretch_last=True):
    w = QWidget(); lay = QVBoxLayout(w)
    for i, x in enumerate(widgets):
        lay.addWidget(x, 1 if (stretch_last and i == len(widgets) - 1) else 0)
    return w


def read_table(name, **kw):
    p = c.TAB / name
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame({"missing": [f"{name}: run `python run_all.py`"]})


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Grid Load Monitoring: offline analysis tool")
        self.resize(1280, 820)
        self.df = None
        self.figures = {}           # name -> Figure, for export
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_tabs()
        self.load(c.DATA_CSV)

    # ------------------------------------------------------------ data
    def load(self, path):
        prev_df, prev_path = self.df, getattr(self, "path", None)
        try:
            header_cols = set(pd.read_csv(path, nrows=0).columns)
            missing = REQUIRED_COLS - header_cols
            if missing:
                raise ValueError(f"Missing required columns: {sorted(missing)}")
            df = load_data(path)
            self.df, self.path = df, Path(path)
            self.refresh_all()
        except Exception as e:  # noqa: BLE001
            self.df, self.path = prev_df, prev_path
            QMessageBox.critical(self, "Could not load file", str(e))

    def open_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open dataset", str(c.ROOT / "data"), "CSV files (*.csv)")
        if f:
            self.load(f)

    def refresh_all(self):
        df = self.df
        self.statusBar().showMessage(f"{self.path.name}: {len(df):,} records, {df[c.TS].min():%Y-%m-%d} to "
                                     f"{df[c.TS].max():%Y-%m-%d}")
        self.refresh_overview(); self.refresh_quality(); self.refresh_rules()
        lo, hi = df[c.TS].min().date(), df[c.TS].max().date()
        for d in (self.d0, self.d1):
            d.setDateRange(QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day))
        self.var_list.clear()
        self.var_list.addItems([col for col in df.select_dtypes("number").columns if col not in NUMERIC_SKIP])
        for i in range(self.var_list.count()):
            if self.var_list.item(i).text() in (c.P, c.SOLAR, c.GRID):
                self.var_list.item(i).setSelected(True)
        self.plot_explore(); self.plot_patterns()

    # ------------------------------------------------------------ tabs
    def _build_tabs(self):
        self.tabs.addTab(self._overview_tab(), "Overview")
        self.tabs.addTab(self._quality_tab(), "Data quality")
        self.tabs.addTab(self._explore_tab(), "Exploration")
        self.tabs.addTab(self._rules_tab(), "Rules")
        self.tabs.addTab(self._forecast_tab(), "Load forecast")
        self.tabs.addTab(self._warning_tab(), "Overload warning")
        self.tabs.addTab(self._dayrisk_tab(), "Day-level risk")
        self.tabs.addTab(self._fault_tab(), "Fault detection")
        self.tabs.addTab(self._export_tab(), "Export")

    # Overview ------------------------------------------------------
    def _overview_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        top = QHBoxLayout()
        btn = QPushButton("Open dataset…"); btn.clicked.connect(self.open_file)
        top.addWidget(btn); top.addStretch(1); lay.addLayout(top)
        self.kpi = QGridLayout(); box = QGroupBox("Summary of the loaded data"); box.setLayout(self.kpi)
        lay.addWidget(box)
        self.kpi_labels = {}
        for i, k in enumerate(["Records", "Period", "Total consumption", "Peak load", "Renewable share of load",
                               "Overload records", "Transformer-fault records", "Physics checks passed"]):
            name = QLabel(k); name.setStyleSheet("color:#666")
            val = QLabel("–"); val.setStyleSheet("font-size:18px; font-weight:600")
            self.kpi.addWidget(name, (i // 4) * 2, i % 4); self.kpi.addWidget(val, (i // 4) * 2 + 1, i % 4)
            self.kpi_labels[k] = val
        lay.addWidget(note("<b>Synthetic data.</b> The dataset is a physics-based regeneration for a small commercial "
                           "site in Adana (3-phase 400 V, 30 kWp PV, 10 kW wind turbine, 40 A feeder). It is not "
                           "measured data. Model results in the other tabs are those of the final report "
                           "(<code>outputs/</code>); the checks and rules are recomputed for any loaded file."))
        self.ov_plot = Plot(3.6); lay.addWidget(self.ov_plot, 1)
        return w

    def refresh_overview(self):
        df = self.df
        ph = physics_checks(df)
        vals = {"Records": f"{len(df):,}",
                "Period": f"{df[c.TS].min():%d %b %Y} – {df[c.TS].max():%d %b %Y}",
                "Total consumption": f"{df[c.P].sum() / 4 / 1000:,.1f} MWh",
                "Peak load": f"{df[c.P].max():.1f} kW",
                "Renewable share of load": f"{100 * (df[c.SOLAR].sum() + df[c.WIND].sum()) / df[c.P].sum():.0f} %",
                "Overload records": f"{int(df[c.OVERLOAD].sum())} ({100 * df[c.OVERLOAD].mean():.2f} %)",
                "Transformer-fault records": f"{int(df[c.FAULT].sum())} ({100 * df[c.FAULT].mean():.2f} %)",
                "Physics checks passed": f"{int(ph['Pass'].sum())} / {len(ph)}"}
        for k, v in vals.items():
            self.kpi_labels[k].setText(v)
        d = df.set_index(c.TS)[[c.P, c.SOLAR, c.GRID]].resample("D").sum() / 4
        d = d.rolling(7, center=True).mean()
        ax = self.ov_plot.ax()
        for col, lab, colr in [(c.P, "Consumption", c.C1), (c.SOLAR, "Solar", c.C2), (c.GRID, "Grid import", c.C3)]:
            ax.plot(d.index, d[col], color=colr, label=lab)
        ax.set_ylabel("kWh / day"); ax.set_title("Daily energy, 7-day rolling mean"); ax.legend(loc="upper left", ncol=3)
        self.figures["overview_daily_energy"] = self.ov_plot.fig; self.ov_plot.draw()

    # Data quality ----------------------------------------------------
    def _quality_tab(self):
        self.q_view, self.q_model = table_view()
        self.ph_view, self.ph_model = table_view(digits=6)
        return tab_with(note("<b>Data quality</b>: completeness, regular time step, duplicates and value ranges."),
                        self.q_view,
                        note("<b>Physics consistency checks (validation rules)</b>: every identity that must hold in a "
                             "balanced 3-phase system. A check passes when the largest error is within the tolerance."),
                        self.ph_view)

    def refresh_quality(self):
        self.q_model.set(quality_report(self.df).astype(str))
        self.ph_model.set(physics_checks(self.df))

    # Exploration -----------------------------------------------------
    def _explore_tab(self):
        w = QWidget(); lay = QHBoxLayout(w)
        side = QWidget(); form = QFormLayout(side); side.setMaximumWidth(330)
        self.d0, self.d1 = QDateEdit(QDate(2024, 7, 22)), QDateEdit(QDate(2024, 7, 28))
        for d in (self.d0, self.d1):
            d.setCalendarPopup(True); d.setDisplayFormat("yyyy-MM-dd")
        self.res = QComboBox(); self.res.addItems(["15 min (raw)", "1 hour", "1 day"])
        self.var_list = QListWidget(); self.var_list.setSelectionMode(QAbstractItemView.MultiSelection)
        btn = QPushButton("Plot"); btn.clicked.connect(self.plot_explore)
        form.addRow("From", self.d0); form.addRow("To", self.d1); form.addRow("Resolution", self.res)
        form.addRow(QLabel("Variables (up to 3; same unit recommended)")); form.addRow(self.var_list); form.addRow(btn)
        right = QSplitter(Qt.Vertical)
        self.ex_plot, self.pat_plot = Plot(4), Plot(3.6)
        right.addWidget(self.ex_plot); right.addWidget(self.pat_plot)
        lay.addWidget(side); lay.addWidget(right, 1)
        return w

    def plot_explore(self):
        if self.df is None:
            return
        cols = [i.text() for i in self.var_list.selectedItems()][:3]
        d0, d1 = self.d0.date().toPython(), self.d1.date().toPython()
        if d0 > d1:
            d0, d1 = d1, d0
        a, b = pd.Timestamp(d0), pd.Timestamp(d1) + pd.Timedelta(days=1)
        sub = self.df[(self.df[c.TS] >= a) & (self.df[c.TS] < b)].set_index(c.TS)
        rule = {"1 hour": "1h", "1 day": "1D"}.get(self.res.currentText())
        axes = self.ex_plot.ax(2, sharex=True)
        if len(sub) and cols:
            s = sub[cols].resample(rule).mean() if rule else sub[cols]
            for col, colr in zip(cols, [c.C1, c.C2, c.C3]):
                axes[0].plot(s.index, s[col], color=colr, label=col)
            axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8)
            axes[0].set_title("Selected variables", pad=22)
            cur = sub[c.I].resample(rule).max() if rule else sub[c.I]
            axes[1].plot(cur.index, cur.values, color=c.C1, label="Line current" + (" (max)" if rule else ""))
            axes[1].axhline(c.RATED_CURRENT, color=c.C_RED, ls="--", lw=1)
            ol = sub[sub[c.OVERLOAD] == 1]
            axes[1].scatter(ol.index, ol[c.I], color=c.C2, s=14, zorder=3, label="Overload")
            axes[1].set_ylabel("A"); axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
            axes[1].set_title("Line current and rated current (40 A)", pad=22)
        self.figures["exploration_timeseries"] = self.ex_plot.fig; self.ex_plot.draw()

    def plot_patterns(self):
        piv = self.df.pivot_table(index="hour", columns="month", values=c.P, aggfunc="mean")
        self.pat_plot.fig.clear()
        a1, a2 = self.pat_plot.fig.subplots(1, 2)
        from matplotlib.colors import LinearSegmentedColormap
        im = a1.imshow(piv.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("s", c.SEQ_CMAP))
        a1.set_xticks(range(len(piv.columns)), [str(m) for m in piv.columns]); a1.set_xlabel("Month")
        a1.set_ylabel("Hour"); a1.grid(False); a1.set_title("Mean load (kW) by hour × month")
        self.pat_plot.fig.colorbar(im, ax=a1, label="kW", pad=0.04)
        prof = self.df.groupby([c.DAYTYPE, "hour"])[c.P].mean()
        for dt, colr in [("Weekday", c.C1), ("Saturday", c.C2), ("Sunday", c.C3), ("Holiday", "#f2a600")]:
            if dt in prof.index.get_level_values(0):
                a2.plot(prof.loc[dt].index, prof.loc[dt].values, color=colr, label=dt)
        a2.set_xlabel("Hour"); a2.set_ylabel("kW"); a2.legend(fontsize=8); a2.set_title("Daily profile by day type")
        self.figures["exploration_patterns"] = self.pat_plot.fig; self.pat_plot.draw()

    # Rules -------------------------------------------------------------
    def _rules_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(note("Both labels follow a physical if-else rule: <b>Overload</b> = line current &gt; 40 A "
                           "(feeder rating); <b>Transformer fault</b> = voltage drop larger than 3.5 % of 400 V. "
                           "The table compares the rules with the labels of the loaded file."))
        self.rule_view, self.rule_model = table_view()
        lay.addWidget(self.rule_view)
        box = QGroupBox("Interactive rule checker"); g = QHBoxLayout(box)
        self.v_in = QDoubleSpinBox(); self.v_in.setRange(300, 460); self.v_in.setValue(400); self.v_in.setSuffix(" V")
        self.i_in = QDoubleSpinBox(); self.i_in.setRange(0, 80); self.i_in.setValue(20); self.i_in.setSuffix(" A")
        self.thr_in = QDoubleSpinBox(); self.thr_in.setRange(20, 60); self.thr_in.setValue(c.RATED_CURRENT)
        self.thr_in.setSuffix(" A (rated)")
        self.state = QLabel(); self.state.setStyleSheet("font-size:18px; font-weight:700")
        for lab, wdg in (("Voltage", self.v_in), ("Current", self.i_in), ("Overload limit", self.thr_in)):
            g.addWidget(QLabel(lab)); g.addWidget(wdg)
            wdg.valueChanged.connect(self.update_checker)
        self.thr_in.valueChanged.connect(self._on_threshold_changed)
        g.addStretch(1); g.addWidget(self.state)
        lay.addWidget(box)
        self.sep_plot = Plot(3.4); lay.addWidget(self.sep_plot, 1)
        self.update_checker()
        return w

    def _on_threshold_changed(self):
        if self.df is not None:
            self.refresh_rules()

    def update_checker(self):
        vf = (self.v_in.value() - c.NOMINAL_V) / c.NOMINAL_V * 100
        s = classify_row(self.i_in.value(), vf, rated_a=self.thr_in.value())
        col = {"TRANSFORMER FAULT": c.C_RED, "OVERLOAD": c.C2, "NORMAL": "#008a17"}[s]
        p = 3 ** 0.5 * self.v_in.value() * self.i_in.value() / 1000
        self.state.setText(f"{s}   (VF {vf:+.2f} %, P ≈ {p:.1f} kW at PF 1)")
        self.state.setStyleSheet(f"font-size:16px; font-weight:700; color:{col}")

    def refresh_rules(self):
        df = self.df
        thr = self.thr_in.value()
        res = {f"Overload: I > {thr:.1f} A": compare(overload_rule(df[c.I], thr), df[c.OVERLOAD]),
               "Fault: VF < −3.5 %": compare(fault_rule(df[c.VF]), df[c.FAULT])}
        self.rule_model.set(pd.DataFrame(res).T)
        self.sep_plot.fig.clear()
        axes = self.sep_plot.fig.subplots(1, 2)
        bins = np.linspace(0, max(56, df[c.I].max() + 1), 113)
        axes[0].hist(df.loc[df[c.OVERLOAD] == 0, c.I], bins=bins, color=c.C1, log=True, label="Label 0")
        axes[0].hist(df.loc[df[c.OVERLOAD] == 1, c.I], bins=bins, color=c.C2, log=True, label="Label 1")
        axes[0].axvline(thr, color=c.TEXT, ls="--", lw=1); axes[0].set_xlabel("Current (A)")
        axes[0].set_title("Overload vs. current"); axes[0].legend(fontsize=8)
        bins = np.linspace(df[c.VF].min() - 0.5, df[c.VF].max() + 0.5, 69)
        axes[1].hist(df.loc[df[c.FAULT] == 0, c.VF], bins=bins, color=c.C1, log=True, label="Label 0")
        axes[1].hist(df.loc[df[c.FAULT] == 1, c.VF], bins=bins, color=c.C2, log=True, label="Label 1")
        axes[1].axvline(c.FAULT_VF_THRESHOLD, color=c.TEXT, ls="--", lw=1); axes[1].set_xlabel("Voltage fluctuation (%)")
        axes[1].set_title("Transformer fault vs. voltage drop"); axes[1].legend(fontsize=8)
        self.figures["rules_separation"] = self.sep_plot.fig; self.sep_plot.draw()

    # Forecast -----------------------------------------------------------
    def _forecast_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(note("<b>Day-ahead load forecast.</b> Issued at 00:00 for every 15-min slot of the day. "
                           "Train = 2024, test = Jan–Jun 2025 (time-ordered). Weather models assume a perfect "
                           "weather forecast; the no-weather models are the like-for-like comparison."))
        v, m = table_view(read_table("08_forecast_results.csv", index_col=0)); lay.addWidget(v)
        ctl = QHBoxLayout()
        self.fc_pred = read_table("09_forecast_predictions_2025.csv", parse_dates=[c.TS])
        self.fc_model = QComboBox()
        models = [x for x in self.fc_pred.columns if x not in (c.TS, "actual", "missing")]
        self.fc_model.addItems(models)
        if "LightGBM (with weather)" in models:
            self.fc_model.setCurrentText("LightGBM (with weather)")
        self.fc_week = QDateEdit(QDate(2025, 5, 19)); self.fc_week.setCalendarPopup(True)
        self.fc_week.setDisplayFormat("yyyy-MM-dd")
        if c.TS in self.fc_pred and len(self.fc_pred):
            lo, hi = self.fc_pred[c.TS].min().date(), (self.fc_pred[c.TS].max() - pd.Timedelta(days=6)).date()
            self.fc_week.setDateRange(QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day))
        else:
            self.fc_week.setDateRange(QDate(2025, 1, 1), QDate(2025, 5, 29))
        for wdg in (self.fc_model, self.fc_week):
            (wdg.currentIndexChanged if isinstance(wdg, QComboBox) else wdg.dateChanged).connect(self.plot_forecast)
        ctl.addWidget(QLabel("Model")); ctl.addWidget(self.fc_model, 1); ctl.addWidget(QLabel("Week starting"))
        ctl.addWidget(self.fc_week); lay.addLayout(ctl)
        self.fc_plot = Plot(3.6); lay.addWidget(self.fc_plot, 1)
        self.plot_forecast()
        return w

    def plot_forecast(self):
        p = self.fc_pred
        if "actual" not in p:
            return
        a = pd.Timestamp(self.fc_week.date().toPython())
        wk = p[(p[c.TS] >= a) & (p[c.TS] < a + pd.Timedelta(days=7))]
        ax = self.fc_plot.ax()
        ax.plot(wk[c.TS], wk["actual"], color="#666666", lw=1.6, label="Actual")
        if "Baseline: dataset Predicted Load" in wk:
            ax.plot(wk[c.TS], wk["Baseline: dataset Predicted Load"], color=c.C2, lw=1.1, label="Baseline (dataset)")
        m = self.fc_model.currentText()
        ax.plot(wk[c.TS], wk[m], color=c.C1, lw=1.4, label=m)
        mae = (wk[m] - wk["actual"]).abs().mean()
        ax.set_title(f"Forecast vs. actual, week of {a:%d %b %Y}  (MAE this week: {mae:.2f} kW)")
        ax.set_ylabel("kW"); ax.legend(loc="upper left", ncol=3, fontsize=8)
        self.figures["forecast_week"] = self.fc_plot.fig; self.fc_plot.draw()

    # Overload warning ----------------------------------------------------
    def _warning_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(note("<b>Early overload warning.</b> At time t, predict an overload at t + h from information "
                           "available at t. <i>Warned before onset</i> counts only alarms issued before the overload "
                           "started. At 15–30 min a train-tuned load threshold beats the models; from about 1 h "
                           "ahead LightGBM is better."))
        tab = read_table("11_overload_warning_results.csv")
        self.ow_thr = None
        if "model" in tab and "horizon (min)" in tab and "threshold" in tab:
            r60 = tab[(tab["model"] == "LightGBM") & (tab["horizon (min)"] == 60)]
            if len(r60):
                self.ow_thr = float(r60["threshold"].iloc[0])
        keep = [k for k in ["model", "horizon (min)", "PR-AUC", "precision", "recall", "F1", "events",
                            "events caught", "warned before onset", "false alarms / month"] if k in tab]
        v, _ = table_view(tab[keep] if keep else tab); lay.addWidget(v)
        ctl = QHBoxLayout()
        self.ow = read_table("12_overload_warning_predictions.csv", parse_dates=[c.TS])
        self.ow_day = QDateEdit(QDate(2024, 8, 28)); self.ow_day.setCalendarPopup(True)
        self.ow_day.setDisplayFormat("yyyy-MM-dd")
        if c.TS in self.ow and len(self.ow):
            lo, hi = self.ow[c.TS].min().date(), self.ow[c.TS].max().date()
            self.ow_day.setDateRange(QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day))
        else:
            self.ow_day.setDateRange(QDate(2024, 8, 1), QDate(2025, 6, 3))
        self.ow_day.dateChanged.connect(self.plot_warning)
        ctl.addWidget(QLabel("Show 3 days from")); ctl.addWidget(self.ow_day); ctl.addStretch(1); lay.addLayout(ctl)
        self.ow_plot = Plot(3.4); lay.addWidget(self.ow_plot, 1)
        self.plot_warning()
        return w

    def plot_warning(self):
        p = self.ow
        if "prob_lgbm" not in p:
            return
        a = pd.Timestamp(self.ow_day.date().toPython())
        d = p[(p[c.TS] >= a) & (p[c.TS] < a + pd.Timedelta(days=3))]
        ax = self.ow_plot.ax()
        ax.plot(d[c.TS], d["prob_lgbm"], color=c.C1, label="P(overload in 1 h), LightGBM")
        if self.ow_thr is not None:
            ax.axhline(self.ow_thr, color=c.TEXT2, ls="--", lw=1, label=f"Alarm threshold ({self.ow_thr:.4f})")
        ev = d[d["actual_overload_in_1h"] == 1]
        ax.scatter(ev[c.TS], np.full(len(ev), 1.03), color=c.C2, s=16, label="Overload 1 h later")
        ax.set_ylim(0, 1.08); ax.legend(loc="center left", fontsize=8); ax.set_title("Early-warning timeline")
        self.figures["overload_warning_timeline"] = self.ow_plot.fig; self.ow_plot.draw()

    # Day-level risk ---------------------------------------------------------
    def _dayrisk_tab(self):
        v, _ = table_view(read_table("15_day_risk_results.csv", index_col=0))
        return tab_with(note("<b>Day-level overload risk.</b> At 00:00: will today contain an overload? A one-line "
                             "rule (working day and forecast maximum temperature &gt; 30 °C) is compared with "
                             "logistic regression and LightGBM. Thresholds are chosen on the training period."),
                        v, self._image("20_day_risk.png"))

    # Fault detection ---------------------------------------------------------
    def _fault_tab(self):
        v, _ = table_view(read_table("13_fault_anomaly_results.csv", index_col=0))
        v2, _ = table_view(read_table("14_anomaly_flag_breakdown.csv", index_col=0))
        return tab_with(note("<b>Unsupervised fault detection</b> (Isolation Forest, labels used only for evaluation). "
                             "On all electrical columns it finds 1 fault in 150 flags; it flags other rare states. "
                             "On voltage alone it ranks faults perfectly, which is expected because the label is a "
                             "voltage threshold."), v, v2, self._image("19_fault_operating_points.png"))

    def _image(self, name):
        from PySide6.QtGui import QPixmap
        lab = QLabel(alignment=Qt.AlignCenter)
        pm = QPixmap(str(c.FIG / name))
        lab.setPixmap(pm.scaledToWidth(900, Qt.SmoothTransformation) if not pm.isNull() else QPixmap())
        if pm.isNull():
            lab.setText(f"{name} not found: run `python run_all.py`")
        return lab

    # Export ------------------------------------------------------------------
    def _export_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(note("Save the figures currently shown in the application (PNG and PDF), the result tables "
                           "of the report (CSV) and the data-quality and rule tables of the loaded file."))
        b1 = QPushButton("Export figures and tables to a folder…"); b1.clicked.connect(self.export)
        lay.addWidget(b1)
        self.export_log = QLabel(); self.export_log.setWordWrap(True); lay.addWidget(self.export_log)
        line = QFrame(); line.setFrameShape(QFrame.HLine); lay.addWidget(line); lay.addStretch(1)
        return w

    def export(self):
        d = QFileDialog.getExistingDirectory(self, "Choose an export folder")
        if not d:
            return
        out = Path(d) / "smart_grid_export"
        (out / "figures").mkdir(parents=True, exist_ok=True); (out / "tables").mkdir(exist_ok=True)
        for name, fig in self.figures.items():
            fig.savefig(out / "figures" / f"{name}.png", dpi=150); fig.savefig(out / "figures" / f"{name}.pdf")
        for static_fig in ("19_fault_operating_points.png", "20_day_risk.png"):
            src_fig = c.FIG / static_fig
            if src_fig.exists():
                shutil.copy(src_fig, out / "figures" / static_fig)
        for f in list(c.TAB.glob("*.csv")) + list(c.TAB.glob("*.json")):
            shutil.copy(f, out / "tables" / f.name)
        quality_report(self.df).to_csv(out / "tables" / "loaded_file_quality.csv", index=False)
        physics_checks(self.df).to_csv(out / "tables" / "loaded_file_physics_checks.csv", index=False)
        self.rule_model.df.to_csv(out / "tables" / "loaded_file_rules_vs_labels.csv")
        n = len(list((out / "figures").iterdir())) + len(list((out / "tables").iterdir()))
        self.export_log.setText(f"Saved {n} files to {out}")


def main():
    QLocale.setDefault(QLocale.c())
    app = QApplication(sys.argv)
    app.setApplicationName("Smart Grid Analysis")
    win = MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

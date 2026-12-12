"""Offline desktop application (PySide6) for the smart-grid analysis.

Runs without internet, a server or a web browser.
- Loads the dataset (or any CSV with the same columns) from the local disk, validates it and runs the
  data-quality / physics checks and the if-else rules on it.
- Shows the model results produced by `python run_all.py` (the same tables as the report).
- Exports figures (PNG/PDF) and tables (CSV).

Run from source:  python desktop/main.py
Environment: SG_SCREENSHOT=1 hides the plot toolbars (used by desktop/screenshots.py).
"""
import csv
import os
import shutil
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QAbstractTableModel, QDate, QLocale, QSize, QTimer, QSettings, QStandardPaths, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPalette
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
                               QFormLayout, QLabel, QPushButton, QComboBox, QDateEdit, QTableView, QSplitter,
                               QFileDialog, QMessageBox, QGroupBox, QDoubleSpinBox, QListWidget, QCheckBox,
                               QAbstractItemView, QHeaderView, QGridLayout, QFrame, QPlainTextEdit, QSizePolicy)
import matplotlib
import matplotlib.dates as mdates
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from src import config as c                                   # noqa: E402
from src.data import add_calendar                             # noqa: E402
from src.rules import overload_rule, fault_rule, compare      # noqa: E402
from src.step1_eda import quality_report, physics_checks      # noqa: E402

APP_VERSION = "1.1.0"
SCREENSHOT = os.environ.get("SG_SCREENSHOT") == "1"
ICON = Path(__file__).resolve().parent / "icon.png"
if not ICON.exists():                                         # frozen app: bundled under desktop/
    ICON = ROOT / "desktop" / "icon.png"

c.set_style()
matplotlib.rcParams.update({"figure.dpi": 96, "font.size": 11, "legend.fontsize": 10, "axes.titlesize": 12,
                            "xtick.labelsize": 10, "ytick.labelsize": 10})

NUMERIC_COLS = [c.V, c.I, c.P, c.Q, c.PF, c.S, c.SOLAR, c.WIND, c.GRID, c.EXPORT, c.VF, c.GHI, c.OVERLOAD, c.FAULT]
REQUIRED_COLS = set(NUMERIC_COLS) | {c.TS, c.DAYTYPE}
DAY_TYPES = {"Weekday", "Saturday", "Sunday", "Holiday"}
NOT_PLOTTABLE = {"hour", "minute_of_day", "dayofweek", "month", "is_workday", "is_working_day", c.OVERLOAD, c.FAULT}

# Plain-language column names and header tooltips (the operator does not need ML jargon)
RENAME = {
    "TP": "Both 1 (TP)", "TN": "Both 0 (TN)", "FP": "Rule only (FP)", "FN": "Label only (FN)",
    "agreement_%": "Agreement (%)", "precision": "Precision", "recall": "Recall",
    "Max abs error": "Largest error", "Mean abs error": "Mean error", "Violation rate %": "Violations (%)",
    "Pass": "Result", "PR-AUC": "PR-AUC (0–1)", "ROC-AUC": "ROC-AUC (0–1)",
    "flagged days": "Days flagged", "overload days caught": "Overload days caught",
    "overload days": "Overload days", "threshold": "Threshold", "flagged": "Records flagged",
    "records": "Records",
}
TOOLTIPS = {
    "Both 1 (TP)": "Rule and label both say 'yes' (true positives).",
    "Both 0 (TN)": "Rule and label both say 'no' (true negatives).",
    "Rule only (FP)": "The rule flags a record that the label does not (false positives).",
    "Label only (FN)": "The label flags a record that the rule misses (false negatives).",
    "Precision": "Share of alarms that were real events.",
    "Recall": "Share of real events that raised an alarm.",
    "PR-AUC (0–1)": "Ranking quality over all thresholds: 1 = perfect; a random ranking scores the share of positives.",
    "ROC-AUC (0–1)": "Ranking quality: 1 = perfect, 0.5 = random.",
    "Warned in advance": "Overload events with an alarm before the overload started (not while it was running).",
    "Overloads caught": "Overload events with at least one alarm during the event or the horizon before it.",
    "False alarms / month": "Alarm episodes that did not touch an overload, per 30 days.",
    "MAE (kW)": "Mean absolute error of the forecast; lower is better.",
    "Daily-peak error (kW)": "Mean error of the forecast daily maximum; matters for overload planning.",
    "Largest error": "Largest deviation from the physical identity in any record.",
    "Threshold": "Decision threshold, chosen on the training period only.",
}


# ---------------------------------------------------------------- helpers
def fmt_number(v, digits=3):
    if pd.isna(v):
        return "–"
    if float(v).is_integer() and abs(v) < 1e15:
        return f"{v:,.0f}"
    return f"{v:,.{digits}f}"


@contextmanager
def busy(win, message):
    QApplication.setOverrideCursor(Qt.WaitCursor)
    win.statusBar().showMessage(message)
    QApplication.processEvents()
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def unit_of(col):
    return col[col.rfind("(") + 1:col.rfind(")")] if "(" in col else "-"


def read_table(name, **kw):
    p = c.TAB / name
    return pd.read_csv(p, **kw) if p.exists() else None


# ---------------------------------------------------------------- widgets
class DataFrameModel(QAbstractTableModel):
    """pandas DataFrame -> Qt table. Per-column formats, Pass/Fail colours, highlighted rows, sorting."""

    def __init__(self, df=None, fmt=None, digits=3):
        super().__init__()
        self.df, self.fmt, self.digits = pd.DataFrame(), fmt or {}, digits
        self.highlight = set()          # values of the first column whose rows are emphasised
        self._int_cols = set()
        if df is not None:
            self.set(df)

    def set(self, df, highlight=()):
        self.beginResetModel()
        self.df = df.reset_index(drop=True)
        self.highlight = set(highlight)
        self._int_cols = {k for k in self.df.columns
                          if pd.api.types.is_numeric_dtype(self.df[k]) and not pd.api.types.is_bool_dtype(self.df[k])
                          and self.df[k].dropna().apply(lambda x: float(x).is_integer()).all()}
        self.endResetModel()

    def rowCount(self, parent=None):
        return len(self.df)

    def columnCount(self, parent=None):
        return self.df.shape[1]

    def _text(self, r, k):
        v = self.df.iat[r, k]
        col = self.df.columns[k]
        if isinstance(v, (bool, np.bool_)):
            return "✔ Pass" if v else "✖ Fail"
        if isinstance(v, (int, float, np.number)):
            if pd.isna(v):
                return "–"
            if col in self.fmt:
                return self.fmt[col].format(v)
            return f"{v:,.0f}" if col in self._int_cols else fmt_number(v, self.digits)
        return str(v)

    def data(self, idx, role=Qt.DisplayRole):
        r, k = idx.row(), idx.column()
        v = self.df.iat[r, k]
        if role == Qt.DisplayRole:
            return self._text(r, k)
        if role == Qt.TextAlignmentRole:
            num = isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
            return int((Qt.AlignRight if num else Qt.AlignLeft) | Qt.AlignVCenter)
        if role == Qt.ForegroundRole and isinstance(v, (bool, np.bool_)):
            return QColor(c.C_OK if v else c.C_RED)
        if self.highlight and self.df.shape[1] and self.df.iat[r, 0] in self.highlight:
            if role == Qt.BackgroundRole:
                return QColor("#e8f1fc")
            if role == Qt.FontRole:
                f = QFont(); f.setBold(True); return f
        return None

    def headerData(self, s, o, role=Qt.DisplayRole):
        if o != Qt.Horizontal:
            return None
        name = str(self.df.columns[s])
        if role == Qt.DisplayRole:
            return name
        if role == Qt.ToolTipRole:
            return TOOLTIPS.get(name)
        return None

    def sort(self, column, order=Qt.AscendingOrder):
        if not len(self.df):
            return
        self.beginResetModel()
        self.df = self.df.sort_values(self.df.columns[column], ascending=order == Qt.AscendingOrder,
                                      kind="stable", na_position="last").reset_index(drop=True)
        self.endResetModel()


class FitTable(QTableView):
    """Table that is exactly as tall as its rows (no empty grey area, no hidden rows) up to max_rows."""

    def __init__(self, model, max_rows=12):
        super().__init__()
        self.max_rows = max_rows
        self.setModel(model)
        self.setAlternatingRowColors(True)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(26)
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setStretchLastSection(False)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setSectionsClickable(True)
        hh.sectionClicked.connect(self._sort)
        self._order = {}
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        model.modelReset.connect(self.fit)
        self.fit()

    def _sort(self, col):
        order = Qt.DescendingOrder if self._order.get(col) == Qt.AscendingOrder else Qt.AscendingOrder
        self._order = {col: order}
        self.model().sort(col, order)

    def _height(self, rows):
        h = (self.horizontalHeader().sizeHint().height() + rows * self.verticalHeader().defaultSectionSize()
             + 2 * self.frameWidth())
        if self.horizontalHeader().length() > self.viewport().width() > 50:
            h += self.horizontalScrollBar().sizeHint().height()
        return h

    def fit(self):
        """Preferred height = all rows (up to max_rows); on a small screen it may shrink to 3 rows and scroll."""
        n = min(self.model().rowCount(), self.max_rows)
        self._full = self._height(n)
        self.setMinimumHeight(self._height(min(n, 3)))
        self.setMaximumHeight(self._full)
        self.updateGeometry()

    def sizeHint(self):
        return QSize(super().sizeHint().width(), getattr(self, "_full", 120))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


def table(df=None, fmt=None, max_rows=12, digits=3):
    m = DataFrameModel(df, fmt, digits)
    return FitTable(m, max_rows), m


class SlimToolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Home", "Pan", "Zoom", "Save")]


class Plot(QWidget):
    """Matplotlib canvas with a small toolbar (home, pan, zoom, save)."""

    def __init__(self, h=4.0, export_size=(10, 4.5)):
        super().__init__()
        self.export_size = export_size
        self.fig = Figure(figsize=(9, h), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(170)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        if not SCREENSHOT:
            tb = SlimToolbar(self.canvas, self); tb.setIconSize(QSize(16, 16)); lay.addWidget(tb)
        lay.addWidget(self.canvas)

    def ax(self, n=1, sharex=False):
        self.fig.clear()
        return self.fig.subplots(n, 1, sharex=sharex) if n > 1 else self.fig.add_subplot(111)

    def draw(self):
        self.canvas.draw_idle()


def note(text):
    lab = QLabel(text); lab.setWordWrap(True); lab.setTextFormat(Qt.RichText)
    lab.setProperty("role", "note")
    return lab


def page(*items):
    """Vertical page; a (widget, stretch) tuple sets the stretch, layouts are added as they are."""
    w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(12, 10, 12, 10); lay.setSpacing(8)
    for it in items:
        if isinstance(it, tuple):
            lay.addWidget(it[0], it[1])
        elif isinstance(it, QHBoxLayout):
            lay.addLayout(it)
        else:
            lay.addWidget(it)
    return w


def badge(text, ok):
    return (f'<span style="background:{"#e3f6ec" if ok else "#fde8e8"}; color:{c.C_OK if ok else c.C_RED};'
            f' font-weight:600">&nbsp;{text}&nbsp;</span>')


STYLE = f"""
QWidget {{ color: #1d2733; }}
QMainWindow {{ background: white; }}
QTabWidget::pane {{ border-top: 1px solid #d0d7e2; background: white; }}
QTabBar::tab {{ padding: 7px 14px; border: none; color: #5a6472; }}
QTabBar::tab:selected {{ color: {c.C1}; border-bottom: 2px solid {c.C1}; font-weight: 600; }}
QGroupBox {{ font-weight: 600; border: 1px solid #e3e7ee; border-radius: 6px; margin-top: 14px;
             padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
QHeaderView::section {{ background: #f3f6fa; border: 0; border-bottom: 1px solid #d0d7e2; padding: 4px 6px;
                        font-weight: 600; }}
QTableView {{ gridline-color: #eef0f3; border: 1px solid #e3e7ee; selection-background-color: #cfe2f9;
              selection-color: #1d2733; background: white; alternate-background-color: #f7f9fc; }}
QPushButton {{ padding: 5px 12px; border: 1px solid #c4ccd8; border-radius: 4px; background: #f7f9fc; }}
QPushButton:hover {{ background: #eef3fa; }}
QPushButton[primary="true"] {{ background: {c.C1}; color: white; border: 1px solid {c.C1}; font-weight: 600; }}
QPushButton:disabled {{ color: #a0a7b2; background: #f2f3f5; border-color: #e0e3e8; }}
QLabel[role="note"] {{ color: #3b4654; }}
QLabel[role="kpiName"] {{ color: #5a6472; }}
QLabel[role="kpiValue"] {{ font-size: 17px; font-weight: 600; }}
QLabel[role="banner"] {{ background: #fff6d6; border: 1px solid #f2d27a; border-radius: 4px; padding: 6px 8px; }}
QFrame#header {{ background: #f5f8fc; border-bottom: 1px solid #d0d7e2; }}
QLabel#fileName {{ font-size: 15px; font-weight: 700; }}
"""


# ---------------------------------------------------------------- data loading
class LoadError(Exception):
    pass


def read_dataset(path):
    """Read and validate a CSV; raise LoadError with a message an operator can act on.

    Returns (DataFrame with calendar columns, list of warnings)."""
    p = Path(path)
    if not p.exists():
        raise LoadError(f"File not found:\n{p}")
    if p.stat().st_size == 0:
        raise LoadError("The file is empty.")
    with open(p, encoding="utf-8-sig", errors="replace") as f:
        first = f.readline()
    try:
        sep = csv.Sniffer().sniff(first, delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(p, sep=sep, encoding="utf-8-sig")
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise LoadError(f"The file could not be read as a CSV table.\n{e}") from e
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise LoadError("These required columns are missing:\n  • " + "\n  • ".join(sorted(missing)) +
                        "\n\nThe file must have the same column names as raw_data.csv.")
    if df.empty:
        raise LoadError("The file has a header but no data rows.")
    ts = pd.to_datetime(df[c.TS], format="ISO8601", errors="coerce")
    if ts.isna().any():
        r = int(np.flatnonzero(ts.isna())[0])
        raise LoadError(f"The Timestamp column could not be read as dates.\nRow {r + 2} of the file contains "
                        f"'{df[c.TS].iloc[r]}'; expected YYYY-MM-DD HH:MM (for example 2024-07-22 14:15).")
    df[c.TS] = ts
    for col in NUMERIC_COLS:
        num = pd.to_numeric(df[col], errors="coerce")
        bad = num.isna() & df[col].notna()
        if bad.any():
            r = int(np.flatnonzero(bad)[0])
            raise LoadError(f"Column '{col}' must contain numbers.\nRow {r + 2} of the file contains "
                            f"'{df[col].iloc[r]}'.")
        df[col] = num
    warnings = []
    unknown = set(df[c.DAYTYPE].dropna().astype(str)) - DAY_TYPES
    if unknown:
        warnings.append(f"Unknown values in 'Day Type': {', '.join(sorted(unknown)[:5])}. Expected Weekday, "
                        "Saturday, Sunday or Holiday; the working-day profiles will be incomplete.")
    if len(df) < 96:
        warnings.append("The file covers less than one day; the daily charts will be sparse.")
    return add_calendar(df), warnings


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Grid Load Monitoring: offline analysis tool")
        if ICON.exists():
            self.setWindowIcon(QIcon(str(ICON)))
        self.resize(1280, 820)
        self.df, self.path, self.ph = None, None, None
        self._last_export = None
        self.settings = QSettings("SmartGridAnalysis", "SmartGridAnalysis")
        self.figures = {}           # name -> Plot, for export
        self.banners = []
        self.base = self._load_reference()
        self._rule_timer = QTimer(self)
        self._rule_timer.setSingleShot(True); self._rule_timer.setInterval(250)
        self._rule_timer.timeout.connect(self._refresh_rules_safe)

        central = QWidget(); lay = QVBoxLayout(central); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        lay.addWidget(self._header())
        self.tabs = QTabWidget(); self.tabs.setDocumentMode(True)
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._menu()
        self._build_tabs()
        if c.DATA_CSV.exists():
            self.load(c.DATA_CSV)
        else:
            self._set_enabled(False)
            self.statusBar().showMessage("No dataset loaded: use File → Open dataset.")

    @staticmethod
    def _load_reference():
        """The bundled dataset, used to mark public holidays in the forecast tab."""
        try:
            return read_dataset(c.DATA_CSV)[0]
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------ chrome
    def _header(self):
        f = QFrame(); f.setObjectName("header"); h = QHBoxLayout(f); h.setContentsMargins(14, 8, 14, 8)
        col = QVBoxLayout(); col.setSpacing(2)
        self.h_name = QLabel("No file loaded"); self.h_name.setObjectName("fileName")
        self.h_info = QLabel(""); self.h_info.setTextFormat(Qt.RichText)
        col.addWidget(self.h_name); col.addWidget(self.h_info)
        h.addLayout(col, 1)
        b_open = QPushButton("Open dataset…"); b_open.clicked.connect(self.open_file)
        self.b_export = QPushButton("Export…"); self.b_export.setProperty("primary", True)
        self.b_export.clicked.connect(self.export)
        h.addWidget(b_open); h.addWidget(self.b_export)
        return f

    def _menu(self):
        m = self.menuBar().addMenu("&File")
        a = QAction("&Open dataset…", self); a.setShortcut(QKeySequence.Open); a.triggered.connect(self.open_file)
        m.addAction(a)
        self.export_action = QAction("&Export figures and tables…", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+E")); self.export_action.triggered.connect(self.export)
        m.addAction(self.export_action); m.addSeparator()
        a = QAction("&Quit", self); a.setShortcut(QKeySequence.Quit); a.triggered.connect(self.close); m.addAction(a)
        h = self.menuBar().addMenu("&Help")
        a = QAction("&About", self); a.triggered.connect(self.about); h.addAction(a)

    def about(self):
        QMessageBox.about(self, "About", f"<b>Smart Grid Load Monitoring</b> {APP_VERSION}<br><br>"
                          "Offline analysis tool of the multidisciplinary engineering project, Çukurova University."
                          "<br><br><b>The bundled dataset is synthetic</b>: a physics-based regeneration for a "
                          "small commercial site in Adana, not measured data.<br><br>Enes Talha Keleş, Engin Çelik")

    def _set_enabled(self, on):
        for w in (self.b_export, self.export_action, self.b_do_export):
            w.setEnabled(on)

    # ------------------------------------------------------------ data
    def load(self, path):
        prev = (self.df, self.path, self.ph)
        try:
            with busy(self, f"Loading {Path(path).name}…"):
                df, warnings = read_dataset(path)
                self.df, self.path, self.ph = df, Path(path), physics_checks(df)
                self.refresh_all()
        except Exception as e:  # noqa: BLE001
            self.df, self.path, self.ph = prev
            msg = str(e) if isinstance(e, LoadError) else f"{type(e).__name__}: {e}"
            if self.df is not None:
                self.refresh_all()          # restore every panel and the header to the previous file
            else:
                self.statusBar().showMessage("No dataset loaded.")
            QMessageBox.critical(self, "Could not load file", f"{Path(path).name} was not loaded.\n\n{msg}")
            return
        self._set_enabled(True)
        if warnings:
            QMessageBox.warning(self, "File loaded with warnings", "\n\n".join(warnings))

    def open_file(self):
        start = self.settings.value("last_dir", QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))
        f, _ = QFileDialog.getOpenFileName(self, "Open dataset", str(start), "CSV files (*.csv);;All files (*)")
        if f:
            self.settings.setValue("last_dir", str(Path(f).parent))
            self.load(f)

    def refresh_all(self):
        df = self.df
        t0, t1 = df[c.TS].min(), df[c.TS].max()
        n_ok, n_ph = int(self.ph["Pass"].sum()), len(self.ph)
        self.h_name.setText(self.path.name)
        self.h_info.setText(f"{t0:%d %b %Y} – {t1:%d %b %Y} · {len(df):,} records &nbsp; "
                            f"{badge(f'Physics checks {n_ok}/{n_ph}', n_ok == n_ph)} &nbsp; "
                            f"Overload records: <b>{int(df[c.OVERLOAD].sum())}</b> · "
                            f"Transformer-fault records: <b>{int(df[c.FAULT].sum())}</b>")
        self.statusBar().showMessage(f"Loaded {self.path}")
        is_ref = self.path.resolve() == c.DATA_CSV.resolve()
        for b in self.banners:
            b.setVisible(not is_ref)
        self.refresh_overview(); self.refresh_quality(); self.refresh_rules(); self.refresh_fault_plot()
        # exploration: a summer week of the bundled data, otherwise the last 7 days of the file
        a, b = (pd.Timestamp("2024-07-22"), pd.Timestamp("2024-07-28")) if is_ref else (t1 - pd.Timedelta(days=6), t1)
        a = max(a, t0.normalize())
        for d in (self.d0, self.d1):
            d.blockSignals(True)
            d.setDateRange(QDate(t0.year, t0.month, t0.day), QDate(t1.year, t1.month, t1.day))
        self.d0.setDate(QDate(a.year, a.month, a.day)); self.d1.setDate(QDate(b.year, b.month, b.day))
        for d in (self.d0, self.d1):
            d.blockSignals(False)
        self.var_list.blockSignals(True); self.var_list.clear()
        cols = [k for k in df.select_dtypes("number").columns if k not in NOT_PLOTTABLE]
        cols.sort(key=lambda k: (unit_of(k) != "kW", unit_of(k), k))
        self.var_list.addItems(cols)
        self._sel_order = [k for k in (c.P, c.SOLAR, c.GRID) if k in cols]
        for i in range(self.var_list.count()):
            self.var_list.item(i).setSelected(self.var_list.item(i).text() in self._sel_order)
        self.var_list.blockSignals(False)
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
        self.export_page = self._export_tab()
        self.tabs.addTab(self.export_page, "Export")

    def _banner(self):
        lab = QLabel("These are the results of the report, computed on <b>raw_data.csv</b> (January 2024 – June "
                     "2025). They are not recomputed for the loaded file.")
        lab.setWordWrap(True); lab.setProperty("role", "banner"); lab.hide()
        self.banners.append(lab)
        return lab

    def _plot(self, key, h=3.6, export_size=(10, 4.5)):
        p = Plot(h, export_size); self.figures[key] = p
        return p

    # Overview ------------------------------------------------------
    KPIS = ["Records", "Period", "Total consumption", "Peak load",
            "Renewable generation / consumption", "Load covered on site", "Overload records",
            "Transformer-fault records"]
    KPI_TIPS = {"Renewable generation / consumption": "Solar + wind energy divided by consumed energy. Part of the "
                "generation is exported, so this is larger than the share of the load covered on site.",
                "Load covered on site": "1 − grid import / consumption: the share of the load not drawn from the grid."}

    def _overview_tab(self):
        grid = QGridLayout(); grid.setHorizontalSpacing(24); grid.setVerticalSpacing(2)
        box = QGroupBox("Summary of the loaded data"); box.setLayout(grid)
        self.kpi_labels = {}
        for i, k in enumerate(self.KPIS):
            name = QLabel(k); name.setProperty("role", "kpiName"); name.setToolTip(self.KPI_TIPS.get(k, ""))
            val = QLabel("–"); val.setProperty("role", "kpiValue")
            grid.addWidget(name, (i // 4) * 2, i % 4); grid.addWidget(val, (i // 4) * 2 + 1, i % 4)
            self.kpi_labels[k] = val
        info = note("<b>Synthetic data.</b> The bundled dataset is a physics-based regeneration for a small "
                    "commercial site in Adana (3-phase 400 V, 30 kWp PV, 10 kW wind turbine, 40 A feeder), not "
                    "measured data. The checks and rules are recomputed for any loaded file; the model tabs show "
                    "the fixed results of the report.")
        self.ov_plot = self._plot("overview_daily_energy", 3.6)
        return page(box, info, (self.ov_plot, 1))

    def refresh_overview(self):
        df = self.df
        p_sum = df[c.P].sum()
        has_p = bool(pd.notna(p_sum) and p_sum > 0)
        vals = {"Records": f"{len(df):,}",
                "Period": f"{df[c.TS].min():%d %b %Y} – {df[c.TS].max():%d %b %Y}",
                "Total consumption": f"{p_sum / 4 / 1000:,.1f} MWh",
                "Peak load": f"{df[c.P].max():.1f} kW" if df[c.P].notna().any() else "–",
                "Renewable generation / consumption": (f"{100 * (df[c.SOLAR].sum() + df[c.WIND].sum()) / p_sum:.0f} %"
                                                       if has_p else "–"),
                "Load covered on site": f"{100 * (1 - df[c.GRID].sum() / p_sum):.0f} %" if has_p else "–",
                "Overload records": f"{int(df[c.OVERLOAD].sum())} ({100 * df[c.OVERLOAD].mean():.2f} %)",
                "Transformer-fault records": f"{int(df[c.FAULT].sum())} ({100 * df[c.FAULT].mean():.2f} %)"}
        for k, v in vals.items():
            self.kpi_labels[k].setText(v)
        d = df.set_index(c.TS)[[c.P, c.SOLAR, c.GRID]].resample("D").sum() / 4
        long = len(d) >= 14
        if long:
            d = d.rolling(7, center=True, min_periods=1).mean()
        title = "Daily energy, 7-day rolling mean" if long else "Daily energy"
        ax = self.ov_plot.ax()
        for col, lab, colr in [(c.P, "Consumption", c.C1), (c.SOLAR, "Solar", c.C2), (c.GRID, "Grid import", c.C3)]:
            ax.plot(d.index, d[col], color=colr, label=lab, marker=None if long else "o")
        ax.set_ylabel("kWh / day")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
        ax.set_title(title, pad=26)
        self.ov_plot.draw()

    # Data quality ----------------------------------------------------
    def _quality_tab(self):
        self.q_verdict = QLabel(); self.q_verdict.setTextFormat(Qt.RichText)
        self.q_view, self.q_model = table()
        self.ph_view, self.ph_model = table(fmt={"Largest error": "{:.2g}", "Mean error": "{:.2g}",
                                                 "Tolerance": "{:g}", "Violations (%)": "{:.2f}"})
        return page(self.q_verdict,
                    note("<b>Data quality</b>: completeness, regular time step, duplicates and value ranges."),
                    self.q_view,
                    note("<b>Physics consistency checks</b>: identities that must hold in a balanced 3-phase "
                         "system. A check passes when every record is within the tolerance; a missing value "
                         "counts as a violation."),
                    self.ph_view, (QWidget(), 1))

    def refresh_quality(self):
        q = quality_report(self.df)
        self.q_model.set(q.astype(str))
        self.ph_model.set(self.ph.rename(columns=RENAME))
        gaps = int(q.loc[q["Check"].str.startswith("Irregular"), "Result"].iloc[0])
        dups = int(q.loc[q["Check"].str.startswith("Duplicate"), "Result"].iloc[0])
        ok, n = int(self.ph["Pass"].sum()), len(self.ph)
        good = ok == n and gaps == 0 and dups == 0
        self.q_verdict.setText(badge("✔" if good else "✖", good) + f"&nbsp; <b>{ok} of {n} physics checks "
                               f"passed</b> · {dups} duplicate timestamps · {gaps} irregular time steps")

    # Exploration -----------------------------------------------------
    def _explore_tab(self):
        side = QWidget(); form = QFormLayout(side); side.setMaximumWidth(330)
        self.d0, self.d1 = QDateEdit(), QDateEdit()
        for d in (self.d0, self.d1):
            d.setCalendarPopup(True); d.setDisplayFormat("yyyy-MM-dd"); d.dateChanged.connect(self.plot_explore)
        self.res = QComboBox(); self.res.addItems(["15 min (raw)", "1 hour", "1 day"])
        self.res.currentIndexChanged.connect(self.plot_explore)
        self.var_list = QListWidget(); self.var_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.var_list.itemSelectionChanged.connect(self._on_vars_changed)
        self._sel_order = []
        form.addRow("From", self.d0); form.addRow("To", self.d1); form.addRow("Resolution", self.res)
        hint = QLabel("Variables: up to 3 with the same unit.\nPicking another unit replaces the selection.")
        hint.setProperty("role", "kpiName")
        form.addRow(hint); form.addRow(self.var_list)
        right = QSplitter(Qt.Vertical)
        self.ex_plot = self._plot("exploration_timeseries", 4, (10, 6))
        self.pat_plot = self._plot("exploration_patterns", 3.6, (10, 4))
        right.addWidget(self.ex_plot); right.addWidget(self.pat_plot)
        right.setStretchFactor(0, 3); right.setStretchFactor(1, 2)
        w = QWidget(); lay = QHBoxLayout(w); lay.setContentsMargins(12, 10, 12, 10)
        lay.addWidget(side); lay.addWidget(right, 1)
        return w

    def _on_vars_changed(self):
        sel = [i.text() for i in self.var_list.selectedItems()]
        order = [k for k in self._sel_order if k in sel] + [k for k in sel if k not in self._sel_order]
        msg = ""
        if order:
            unit = unit_of(order[-1])
            if any(unit_of(k) != unit for k in order):
                order = [k for k in order if unit_of(k) == unit]
                msg = f"Selection limited to one unit ({unit})."
            if len(order) > 3:
                order = order[-3:]
                msg = "At most 3 variables: the oldest selection was removed."
        if set(order) != set(sel):
            self.var_list.blockSignals(True)
            for i in range(self.var_list.count()):
                it = self.var_list.item(i); it.setSelected(it.text() in order)
            self.var_list.blockSignals(False)
        self._sel_order = order
        if msg:
            self.statusBar().showMessage(msg, 4000)
        self.plot_explore()

    def plot_explore(self):
        if self.df is None:
            return
        cols = self._sel_order[:3]
        d0, d1 = sorted([self.d0.date().toPython(), self.d1.date().toPython()])
        a, b = pd.Timestamp(d0), pd.Timestamp(d1) + pd.Timedelta(days=1)
        sub = self.df[(self.df[c.TS] >= a) & (self.df[c.TS] < b)].set_index(c.TS)
        rule = {"1 hour": "1h", "1 day": "1D"}.get(self.res.currentText())
        axes = self.ex_plot.ax(2, sharex=True)
        if len(sub):
            if cols:
                s = sub[cols].resample(rule).mean() if rule else sub[cols]
                for col, colr in zip(cols, [c.C1, c.C2, c.C3]):
                    axes[0].plot(s.index, s[col], color=colr, label=col)
                axes[0].set_ylabel(unit_of(cols[0]))
                axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
            axes[0].set_title("Selected variables", pad=26)
            cur = sub[c.I].resample(rule).max() if rule else sub[c.I]
            axes[1].plot(cur.index, cur.values, color=c.C1, label="Line current" + (" (max)" if rule else ""))
            axes[1].axhline(c.RATED_CURRENT, color=c.C_RED, ls="--", lw=1.2, label="Rated current 40 A")
            ol = sub[sub[c.OVERLOAD] == 1]
            axes[1].scatter(ol.index, ol[c.I], color=c.C2, s=30, zorder=3, edgecolor="white", linewidth=0.8,
                            label="Overload record")
            axes[1].set_ylabel("A"); axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
            loc = mdates.AutoDateLocator(maxticks=8)
            axes[1].xaxis.set_major_locator(loc); axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            axes[1].set_title("Line current and rated current", pad=26)
        else:
            axes[0].text(0.5, 0.5, "No records in the selected period", ha="center", transform=axes[0].transAxes)
        self.ex_plot.draw()

    def plot_patterns(self):
        piv = self.df.pivot_table(index="hour", columns="month", values=c.P, aggfunc="mean")
        self.pat_plot.fig.clear()
        a1, a2 = self.pat_plot.fig.subplots(1, 2)
        im = a1.imshow(piv.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("s", c.SEQ_CMAP))
        a1.set_xticks(range(len(piv.columns)), [str(m) for m in piv.columns]); a1.set_xlabel("Month")
        a1.set_yticks(range(0, len(piv.index), 4), [str(h) for h in piv.index[::4]])
        a1.set_ylabel("Hour of day"); a1.grid(False); a1.set_title("Mean load (kW) by hour and month")
        self.pat_plot.fig.colorbar(im, ax=a1, pad=0.02)
        prof = self.df.groupby([c.DAYTYPE, "hour"])[c.P].mean()
        for dt, colr, ls in [("Weekday", c.C1, "-"), ("Saturday", c.C2, "-"), ("Sunday", c.C3, "-"),
                             ("Holiday", c.C_HOLIDAY, "--")]:
            if dt in prof.index.get_level_values(0):
                a2.plot(prof.loc[dt].index, prof.loc[dt].values, color=colr, ls=ls, label=dt)
        a2.set_xlabel("Hour of day"); a2.set_ylabel("Mean load (kW)"); a2.legend()
        a2.set_title("Daily profile by day type")
        self.pat_plot.draw()

    # Rules -------------------------------------------------------------
    def _rules_tab(self):
        intro = note("Both labels follow a physical if-else rule: <b>Overload</b> = line current &gt; 40 A "
                     "(feeder rating); <b>Transformer fault</b> = voltage more than 3.5 % below 400 V. "
                     "The table compares the rules with the labels of the loaded file.")
        self.rule_view, self.rule_model = table(fmt={"Agreement (%)": "{:.2f}", "Precision": "{:.3f}",
                                                     "Recall": "{:.3f}"})
        box = QGroupBox("Interactive rule checker")
        form = QFormLayout()
        self.v_in = QDoubleSpinBox(); self.v_in.setRange(300, 460); self.v_in.setValue(400); self.v_in.setSuffix(" V")
        self.i_in = QDoubleSpinBox(); self.i_in.setRange(0, 80); self.i_in.setValue(20); self.i_in.setSuffix(" A")
        self.thr_in = QDoubleSpinBox(); self.thr_in.setRange(20, 60); self.thr_in.setValue(c.RATED_CURRENT)
        self.thr_in.setSuffix(" A")
        self.fthr_in = QDoubleSpinBox(); self.fthr_in.setRange(-15, 0); self.fthr_in.setSingleStep(0.1)
        self.fthr_in.setValue(c.FAULT_VF_THRESHOLD); self.fthr_in.setSuffix(" %")
        for wdg in (self.v_in, self.i_in, self.thr_in, self.fthr_in):
            wdg.setFixedWidth(120); wdg.valueChanged.connect(self.update_checker)
        for wdg in (self.thr_in, self.fthr_in):          # the rule table/plots are recomputed after a pause
            wdg.setKeyboardTracking(False); wdg.valueChanged.connect(lambda *_: self._rule_timer.start())
        form.addRow("Voltage (line-to-line)", self.v_in); form.addRow("Current", self.i_in)
        form.addRow("Overload limit (current >)", self.thr_in); form.addRow("Fault limit (VF <)", self.fthr_in)
        res = QVBoxLayout()
        self.badge_ol, self.badge_f = QLabel(), QLabel()
        for b in (self.badge_ol, self.badge_f):
            b.setMinimumWidth(260); b.setAlignment(Qt.AlignCenter); res.addWidget(b)
        self.check_info = QLabel(); self.check_info.setProperty("role", "kpiName"); res.addWidget(self.check_info)
        res.addStretch(1)
        g = QHBoxLayout(box); g.addLayout(form); g.addSpacing(30); g.addLayout(res); g.addStretch(1)
        self.sep_plot = self._plot("rules_separation", 3.4)
        self.update_checker()
        return page(intro, self.rule_view, box, (self.sep_plot, 1))

    def update_checker(self):
        vf = round((self.v_in.value() - c.NOMINAL_V) / c.NOMINAL_V * 100, 6)   # avoid −3.5000000000000004
        overload = self.i_in.value() > self.thr_in.value()
        fault = vf < self.fthr_in.value()
        for lab, name, on, colr in ((self.badge_ol, "Overload", overload, c.C2),
                                    (self.badge_f, "Transformer fault", fault, c.C_RED)):
            lab.setText(f"{name}: {'YES' if on else 'no'}")
            lab.setStyleSheet(f"font-size:16px; font-weight:700; padding:6px; border-radius:4px; "
                              f"color:{'white' if on else c.C_OK}; background:{colr if on else '#e3f6ec'}")
        p = 3 ** 0.5 * self.v_in.value() * self.i_in.value() / 1000
        self.check_info.setText(f"Voltage fluctuation {vf:+.2f} %  ·  P ≈ {p:.1f} kW at power factor 1")

    def _refresh_rules_safe(self):
        if self.df is not None:
            with busy(self, "Recomputing the rules…"):
                self.refresh_rules(); self.refresh_fault_plot()
            self.statusBar().clearMessage()

    def refresh_rules(self):
        df = self.df
        thr, fthr = self.thr_in.value(), self.fthr_in.value()
        res = {f"Overload: current > {thr:g} A": compare(overload_rule(df[c.I], thr), df[c.OVERLOAD]),
               f"Fault: VF < {fthr:g} %": compare(fault_rule(df[c.VF], fthr), df[c.FAULT])}
        t = pd.DataFrame(res).T.rename(columns=RENAME).rename_axis("Rule").reset_index()
        self.rule_model.set(t)
        self.sep_plot.fig.clear()
        axes = self.sep_plot.fig.subplots(1, 2)
        i_vals = df[c.I].dropna()
        if len(i_vals):
            bins = np.linspace(0, max(56, float(i_vals.max()) + 1), 113)
            i_norm = df.loc[df[c.OVERLOAD] == 0, c.I].dropna()
            i_ol = df.loc[df[c.OVERLOAD] == 1, c.I].dropna()
            if len(i_norm):
                axes[0].hist(i_norm, bins=bins, color=c.C1, log=True, label="Normal record")
            if len(i_ol):
                axes[0].hist(i_ol, bins=bins, color=c.C2, log=True, label="Overload record")
            if len(i_norm) or len(i_ol):
                axes[0].legend()
        else:
            axes[0].text(0.5, 0.5, "No valid current values", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].axvline(thr, color=c.TEXT, ls="--", lw=1); axes[0].set_xlabel("Current (A)")
        axes[0].set_ylabel("Records (log scale)"); axes[0].set_title("(a) Overload label against current")

        vf_vals = df[c.VF].dropna()
        if len(vf_vals):
            bins = np.linspace(float(vf_vals.min()) - 0.5, float(vf_vals.max()) + 0.5, 69)
            vf_norm = df.loc[df[c.FAULT] == 0, c.VF].dropna()
            vf_f = df.loc[df[c.FAULT] == 1, c.VF].dropna()
            if len(vf_norm):
                axes[1].hist(vf_norm, bins=bins, color=c.C1, log=True, label="No fault")
            if len(vf_f):
                axes[1].hist(vf_f, bins=bins, color=c.C2, log=True, label="Transformer fault")
            if len(vf_norm) or len(vf_f):
                axes[1].legend(loc="upper left")
        else:
            axes[1].text(0.5, 0.5, "No valid voltage fluctuation values", ha="center", va="center",
                         transform=axes[1].transAxes)
        axes[1].axvline(fthr, color=c.TEXT, ls="--", lw=1); axes[1].set_xlabel("Voltage fluctuation (%)")
        axes[1].set_ylabel("Records (log scale)"); axes[1].set_title("(b) Fault label against voltage drop")
        self.sep_plot.draw()

    # Forecast -----------------------------------------------------------
    def _forecast_tab(self):
        intro = note("<b>Day-ahead load forecast.</b> Issued at 00:00 for every 15-min slot of the day. "
                     "Trained on 2024, tested on January–June 2025. Models <i>with weather</i> assume a perfect "
                     "weather forecast; the <i>no weather</i> models are the like-for-like comparison with the "
                     "baselines. The lowest error is highlighted; click a column header to sort.")
        t = read_table("08_forecast_results.csv", index_col=0)
        self.fc_view, m = table(fmt={"R²": "{:.3f}", "MAPE (%)": "{:.1f}"})
        if t is not None:
            t = t.sort_values("MAE (kW)").rename_axis("Model").reset_index()
            m.set(t, highlight=[t["Model"].iloc[0]])
        self.fc_pred = read_table("09_forecast_predictions_2025.csv", parse_dates=[c.TS])
        ctl = QHBoxLayout()
        self.fc_model = QComboBox(); self.fc_model.setMinimumContentsLength(34)
        self.fc_model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.fc_week = QDateEdit(QDate(2025, 5, 19)); self.fc_week.setCalendarPopup(True)
        self.fc_week.setDisplayFormat("yyyy-MM-dd")
        ctl.addWidget(QLabel("Model")); ctl.addWidget(self.fc_model); ctl.addSpacing(16)
        ctl.addWidget(QLabel("Week starting")); ctl.addWidget(self.fc_week); ctl.addStretch(1)
        self.fc_plot = self._plot("forecast_week", 3.6)
        if self.fc_pred is not None:
            models = [x for x in self.fc_pred.columns if x not in (c.TS, "actual")]
            self.fc_model.addItems(models)
            if "LightGBM (with weather)" in models:
                self.fc_model.setCurrentText("LightGBM (with weather)")
            lo, hi = self.fc_pred[c.TS].min().date(), (self.fc_pred[c.TS].max() - pd.Timedelta(days=6)).date()
            self.fc_week.setDateRange(QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day))
            self.fc_model.currentIndexChanged.connect(self.plot_forecast)
            self.fc_week.dateChanged.connect(self.plot_forecast)
            self.plot_forecast()
        else:
            intro.setText(intro.text() + "<br><b>Result files not found: run <code>python run_all.py</code>.</b>")
        return page(self._banner(), intro, self.fc_view, ctl, (self.fc_plot, 1))

    def plot_forecast(self):
        p = self.fc_pred
        a = pd.Timestamp(self.fc_week.date().toPython())
        e = a + pd.Timedelta(days=7)
        wk = p[(p[c.TS] >= a) & (p[c.TS] < e)]
        ax = self.fc_plot.ax()
        if self.base is not None:
            hol = self.base.loc[(self.base[c.DAYTYPE] == "Holiday") & (self.base[c.TS] >= a)
                                & (self.base[c.TS] < e), "date"].unique()
            for i, day in enumerate(hol):
                ax.axvspan(day, day + pd.Timedelta(days=1), color="#fff0c2", zorder=0,
                           label="Public holiday" if i == 0 else None)
        ax.plot(wk[c.TS], wk["actual"], color="#4a5462", lw=1.6, label="Actual")
        if "Baseline: dataset Predicted Load" in wk:
            ax.plot(wk[c.TS], wk["Baseline: dataset Predicted Load"], color=c.C2, lw=1.1, label="Baseline (dataset)")
        m = self.fc_model.currentText()
        ax.plot(wk[c.TS], wk[m], color=c.C1, lw=1.4, label=m)
        mae = (wk[m] - wk["actual"]).abs().mean()
        ax.set_ylabel("Load (kW)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
        ax.set_title(f"Week of {a:%d %b %Y}: MAE of the selected model {mae:.2f} kW", pad=26)
        self.fc_plot.draw()

    # Overload warning ----------------------------------------------------
    def _warning_tab(self):
        intro = note("<b>Early overload warning.</b> At time t, predict an overload at t + h from information "
                     "available at t. <i>Warned in advance</i> counts only alarms raised before the overload "
                     "started. 15 min ahead a simple load threshold beats the models, at 30 min neither is clearly "
                     "better, and from about 1 h ahead LightGBM is better (95 % bootstrap interval above zero, "
                     "but the gain is small). Hover over a column header for its meaning.")
        self.ow_tab = read_table("11_overload_warning_results.csv")
        ctl = QHBoxLayout()
        self.ow_h = QComboBox(); self.ow_h.addItems(["15 min", "30 min", "60 min", "120 min"])
        self.ow_h.setCurrentText("60 min")
        ctl.addWidget(QLabel("Warning horizon")); ctl.addWidget(self.ow_h); ctl.addStretch(1)
        self.ow_view, self.ow_model = table(fmt={"PR-AUC (0–1)": "{:.2f}", "Precision": "{:.2f}",
                                                 "Recall": "{:.2f}", "False alarms / month": "{:.1f}"})
        self.ow_thr = None
        if self.ow_tab is not None:
            r60 = self.ow_tab[(self.ow_tab["model"] == "LightGBM") & (self.ow_tab["horizon (min)"] == 60)]
            if len(r60):
                self.ow_thr = float(r60["threshold"].iloc[0])
            self.ow_h.currentIndexChanged.connect(self.refresh_warning_table)
            self.refresh_warning_table()
        ctl2 = QHBoxLayout()
        self.ow = read_table("12_overload_warning_predictions.csv", parse_dates=[c.TS])
        self.ow_day = QDateEdit(QDate(2024, 8, 28)); self.ow_day.setCalendarPopup(True)
        self.ow_day.setDisplayFormat("yyyy-MM-dd")
        ctl2.addWidget(QLabel("Timeline of LightGBM 1 h ahead, 3 days from")); ctl2.addWidget(self.ow_day)
        ctl2.addStretch(1)
        self.ow_plot = self._plot("overload_warning_timeline", 3.4)
        if self.ow is not None:
            lo, hi = self.ow[c.TS].min().date(), self.ow[c.TS].max().date()
            self.ow_day.setDateRange(QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day))
            self.ow_day.dateChanged.connect(self.plot_warning)
            self.plot_warning()
        return page(self._banner(), intro, ctl, self.ow_view, ctl2, (self.ow_plot, 1))

    def refresh_warning_table(self):
        h = float(self.ow_h.currentText().split()[0])
        t = self.ow_tab[self.ow_tab["horizon (min)"] == h]

        def method(r):
            if r["model"].startswith("Baseline: load now"):
                return f"Baseline: load now ≥ {r['threshold']:.1f} kW (tuned on training data)"
            if r["model"].startswith("Baseline: persistence"):
                return "Baseline: alarm while overloaded now"
            return r["model"]
        out = pd.DataFrame({
            "Method": t.apply(method, axis=1).values,
            "PR-AUC (0–1)": t["PR-AUC"].values,
            "Precision": t["precision"].values, "Recall": t["recall"].values,
            "Overloads caught": [f"{int(a)} / {int(b)}" for a, b in zip(t["events caught"], t["events"])],
            "Warned in advance": [f"{int(a)} / {int(b)}" for a, b in zip(t["warned before onset"], t["events"])],
            "False alarms / month": t["false alarms / month"].values})
        best = out.loc[out["PR-AUC (0–1)"].idxmax(), "Method"] if out["PR-AUC (0–1)"].notna().any() else None
        self.ow_model.set(out, highlight=[best] if best else [])

    def plot_warning(self):
        p = self.ow
        a = pd.Timestamp(self.ow_day.date().toPython())
        d = p[(p[c.TS] >= a) & (p[c.TS] < a + pd.Timedelta(days=3))]
        ax = self.ow_plot.ax()
        prob = d["prob_lgbm"].clip(lower=1e-6)
        if self.ow_thr is not None:
            ax.fill_between(d[c.TS], 1e-6, 3, where=(prob >= self.ow_thr).values, step="post", color="#fde3d3",
                            lw=0, label="Alarm on")
            ax.axhline(self.ow_thr, color=c.TEXT2, ls="--", lw=1, label=f"Alarm threshold ({self.ow_thr:.2g})")
        ax.plot(d[c.TS], prob, color=c.C1, label="Probability of an overload in 1 h")
        ev = d[d["actual_overload_in_1h"] == 1]
        ax.scatter(ev[c.TS], np.full(len(ev), 1.6), color=c.C2, s=26, marker="v", zorder=3,
                   label="Overload 1 h later")
        ax.set_yscale("log"); ax.set_ylim(1e-6, 3)
        ax.set_ylabel("Probability (log scale)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
        ax.set_title("Early-warning timeline", pad=26)
        self.ow_plot.draw()

    # Day-level risk ---------------------------------------------------------
    def _dayrisk_tab(self):
        intro = note("<b>Day-level overload risk.</b> At 00:00: will today contain an overload? A one-line rule "
                     "(working day and forecast maximum temperature &gt; 30 °C) is compared with logistic "
                     "regression and LightGBM. Thresholds are chosen on the training period (before August 2024).")
        t = read_table("15_day_risk_results.csv", index_col=0)
        v, m = table(fmt={"Threshold": "{:.3g}", "PR-AUC (0–1)": "{:.2f}", "ROC-AUC (0–1)": "{:.2f}",
                          "Precision": "{:.2f}", "Recall": "{:.2f}"})
        self.dr_plot = self._plot("day_level_risk", 3.6)
        rule_t = 30.0
        if t is not None:
            rule_t = float(t["threshold"].iloc[0])
            t = t.rename(columns=RENAME).rename_axis("Method").reset_index()
            m.set(t, highlight=[t["Method"].iloc[0]])
        d = read_table("16_day_risk_predictions.csv", parse_dates=["date"])
        if d is not None:
            ax = self.dr_plot.ax()
            work = d["working_day"] == 1
            n = work & (d["overload_day"] == 0)
            ax.scatter(d.loc[n, "date"], d.loc[n, "temp_max"], s=16, color=c.C1, label="Working day, no overload")
            ax.scatter(d.loc[~work, "date"], d.loc[~work, "temp_max"], s=16, color=c.C_GREY,
                       label="Weekend / holiday")
            o = d["overload_day"] == 1
            ax.scatter(d.loc[o, "date"], d.loc[o, "temp_max"], s=44, color=c.C2, edgecolor="white", linewidth=0.8,
                       zorder=3, label="Day with an overload")
            ax.axhline(rule_t, color=c.TEXT2, ls="--", lw=1, label=f"Rule: Tmax > {rule_t:g} °C")
            ax.set_ylabel("Daily max temperature (°C)")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
            ax.set_title("Test period (August 2024 – June 2025)", pad=26)
            self.dr_plot.draw()
        return page(self._banner(), intro, v, (self.dr_plot, 1))

    # Fault detection ---------------------------------------------------------
    def _fault_tab(self):
        intro = note("<b>Unsupervised fault detection</b> (Isolation Forest; the labels are used only for "
                     "evaluation). On all electrical columns it finds 1 fault among 150 flagged records and "
                     "mostly flags other rare states. On voltage alone it ranks the faults perfectly, which is "
                     "expected because the label is a voltage threshold. The physics rule finds all faults.")
        t1 = read_table("13_fault_anomaly_results.csv", index_col=0)
        t2 = read_table("14_anomaly_flag_breakdown.csv", index_col=0)
        v1, m1 = table(fmt={"PR-AUC (0–1)": "{:.3f}", "Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}"})
        v2, m2 = table()
        if t1 is not None:
            t1 = t1.rename(columns=RENAME).rename_axis("Method").reset_index()
            m1.set(t1, highlight=[k for k in t1["Method"] if k.startswith("Physics")])
        if t2 is not None:
            m2.set(t2.rename(columns=RENAME).rename_axis("Flagged by the all-column detector").reset_index())
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        b1 = QGroupBox("Detection results"); QVBoxLayout(b1).addWidget(v1)
        b2 = QGroupBox("What the 150 flagged records were"); QVBoxLayout(b2).addWidget(v2)
        h.addWidget(b1, 3); h.addWidget(b2, 2)
        self.fault_plot = self._plot("fault_operating_points", 3.6)
        return page(self._banner(), intro, row, (self.fault_plot, 1))

    def refresh_fault_plot(self):
        df = self.df
        ax = self.fault_plot.ax()
        n, f = df[c.FAULT] == 0, df[c.FAULT] == 1
        ax.scatter(df.loc[n, c.I], df.loc[n, c.V], s=3, alpha=0.15, color=c.C1, label="Normal record",
                   rasterized=True)
        ax.scatter(df.loc[f, c.I], df.loc[f, c.V], s=18, color=c.C2, edgecolor="white", linewidth=0.5,
                   label="Transformer fault")
        lim = c.NOMINAL_V * (1 + self.fthr_in.value() / 100)
        ax.axhline(lim, color=c.TEXT2, ls="--", lw=1, label=f"Fault rule: V < {lim:.0f} V")
        ax.axvline(self.thr_in.value(), color=c.TEXT2, ls=":", lw=1, label=f"Overload limit {self.thr_in.value():g} A")
        ax.set_xlabel("Current (A)"); ax.set_ylabel("Voltage (V)")
        leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, markerscale=2)
        for hnd in leg.legend_handles:
            hnd.set_alpha(1)
        ax.set_title("Operating points of the loaded file", pad=26)
        self.fault_plot.draw()

    # Export ------------------------------------------------------------------
    def _export_tab(self):
        box = QGroupBox("What to export")
        v = QVBoxLayout(box)
        self.ex_figs = QCheckBox("Figures of every tab (PNG at 150 dpi and PDF, fixed size)")
        self.ex_rep = QCheckBox("Result tables of the report (CSV / JSON)")
        self.ex_file = QCheckBox("Data-quality, physics-check and rule tables of the loaded file (CSV)")
        for cb in (self.ex_figs, self.ex_rep, self.ex_file):
            cb.setChecked(True); v.addWidget(cb)
        btns = QHBoxLayout()
        self.b_do_export = QPushButton("Export to a folder…"); self.b_do_export.setProperty("primary", True)
        self.b_do_export.clicked.connect(self.export)
        self.b_open_dir = QPushButton("Open export folder"); self.b_open_dir.setEnabled(False)
        self.b_open_dir.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_export))))
        btns.addWidget(self.b_do_export); btns.addWidget(self.b_open_dir); btns.addStretch(1)
        self.export_log = QPlainTextEdit(); self.export_log.setReadOnly(True)
        self.export_log.setPlaceholderText("The list of saved files appears here.")
        return page(box, btns, (self.export_log, 1))

    def export(self, folder=None):
        """Export the selected items. `folder` skips the dialog (used by tests and screenshots)."""
        if self.df is None:
            QMessageBox.information(self, "Nothing to export", "Load a dataset first.")
            return
        self.tabs.setCurrentWidget(self.export_page)
        if not isinstance(folder, (str, Path)):
            start = self.settings.value("export_dir",
                                        QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))
            folder = QFileDialog.getExistingDirectory(self, "Choose an export folder", str(start))
            if not folder:
                return
            self.settings.setValue("export_dir", folder)
        self.export_log.clear(); self.b_open_dir.setEnabled(False)
        out = Path(folder) / "smart_grid_export"
        saved = []
        try:
            with busy(self, "Exporting…"):
                if self.ex_figs.isChecked():
                    (out / "figures").mkdir(parents=True, exist_ok=True)
                    for name, p in self.figures.items():
                        size = p.fig.get_size_inches().copy()
                        p.fig.set_size_inches(*p.export_size)
                        try:
                            for ext in ("png", "pdf"):
                                f = out / "figures" / f"{name}.{ext}"
                                p.fig.savefig(f, dpi=150); saved.append(f)
                        finally:
                            p.fig.set_size_inches(*size); p.draw()
                tdir = out / "tables"
                if self.ex_rep.isChecked() or self.ex_file.isChecked():
                    tdir.mkdir(parents=True, exist_ok=True)
                if self.ex_rep.isChecked():
                    for f in sorted(list(c.TAB.glob("*.csv")) + list(c.TAB.glob("*.json"))):
                        shutil.copy(f, tdir / f.name); saved.append(tdir / f.name)
                if self.ex_file.isChecked():
                    for name, t in (("loaded_file_quality.csv", quality_report(self.df)),
                                    ("loaded_file_physics_checks.csv", self.ph),
                                    ("loaded_file_rules_vs_labels.csv", self.rule_model.df)):
                        t.to_csv(tdir / name, index=False); saved.append(tdir / name)
        except Exception as e:  # noqa: BLE001
            self.export_log.setPlainText(f"Export failed after {len(saved)} files:\n{e}")
            self.statusBar().showMessage("Export failed", 5000)
            QMessageBox.critical(self, "Export failed", f"The files could not be written to\n{out}\n\n{e}")
            return
        if not saved:
            self.export_log.setPlainText("Nothing selected: tick at least one option above.")
            return
        self._last_export = out; self.b_open_dir.setEnabled(True)
        self.export_log.setPlainText(f"Saved {len(saved)} files to {out}\n\n" +
                                     "\n".join(str(f.relative_to(out)) for f in saved))
        self.statusBar().showMessage(f"Saved {len(saved)} files to {out}", 8000)


def _excepthook(kind, value, tb):
    traceback.print_exception(kind, value, tb)
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "Unexpected error", f"{kind.__name__}: {value}\n\nThe action was not completed.")


def light_palette():
    """Fixed light palette, independent of the system dark/light setting."""
    pal = QPalette()
    for group in (QPalette.Active, QPalette.Inactive, QPalette.Disabled):
        for role, colr in [(QPalette.Window, "#ffffff"), (QPalette.WindowText, "#1d2733"),
                           (QPalette.Base, "#ffffff"), (QPalette.AlternateBase, "#f7f9fc"),
                           (QPalette.Text, "#1d2733"), (QPalette.PlaceholderText, "#8a93a0"),
                           (QPalette.Button, "#f7f9fc"), (QPalette.ButtonText, "#1d2733"),
                           (QPalette.BrightText, "#ffffff"), (QPalette.Highlight, "#cfe2f9"),
                           (QPalette.HighlightedText, "#1d2733"), (QPalette.ToolTipBase, "#ffffff"),
                           (QPalette.ToolTipText, "#1d2733"), (QPalette.Link, c.C1),
                           (QPalette.Light, "#ffffff"), (QPalette.Midlight, "#eef0f3"), (QPalette.Mid, "#c4ccd8"),
                           (QPalette.Dark, "#a0a7b2"), (QPalette.Shadow, "#5a6472")]:
            pal.setColor(group, role, QColor(colr))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#a0a7b2"))
    return pal


def make_app(argv=None):
    QLocale.setDefault(QLocale.c())
    if sys.platform == "win32":      # turn off Qt's Windows dark-mode support (must be set before QApplication)
        os.environ.setdefault("QT_QPA_PLATFORM", "windows:darkmode=0")
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Smart Grid Analysis")
    app.setApplicationVersion(APP_VERSION)
    # Light theme on every OS. Since Qt 6.5 Fusion's standardPalette() follows the system colour scheme,
    # so on Windows/Linux in dark mode it returned a dark palette while STYLE sets dark text -> unreadable
    # tables. Ask Qt for the light scheme and set an explicit light palette instead.
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)   # Qt >= 6.8
    except AttributeError:
        pass
    app.setStyle("Fusion"); app.setPalette(light_palette())
    f = app.font(); f.setPointSize(10); app.setFont(f)
    app.setStyleSheet(STYLE)
    if ICON.exists():
        app.setWindowIcon(QIcon(str(ICON)))
    return app


def main():
    app = make_app()
    sys.excepthook = _excepthook
    win = MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

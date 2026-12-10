"""Workflow and application-architecture diagrams for the report (outputs/figures/report_*.png)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as c  # noqa: E402

c.set_style()
FILL, EDGE = "#eaf2fc", c.C1


def box(ax, x, y, w, h, title, body="", fill=FILL, edge=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=c.TEXT)
    if body:
        ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=8, color=c.TEXT, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c.TEXT2, lw=1.3))


def workflow():
    fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
    box(ax, 0.1, 1.6, 1.9, 1.6, "Dataset", "50,000 records\n15-min, 22 columns\nraw_data.csv")
    box(ax, 2.5, 1.6, 2.0, 1.6, "Step 1", "Data quality\nphysics checks\nexploratory analysis")
    box(ax, 5.0, 1.6, 1.8, 1.6, "Step 2", "If-else rules\nvs. labels\n(I > 40 A, VF < −3.5 %)")
    box(ax, 7.3, 2.95, 3.6, 1.5, "Step 3: models (time-ordered splits)",
        "3A day-ahead load forecast\n3B early overload warning · 3C fault detection\n3D day-level overload risk")
    box(ax, 7.3, 1.35, 3.6, 1.35, "Tests and independent audit", "leakage tests (perturbation)\nfair baselines, corrected metrics")
    box(ax, 2.5, 0.05, 4.3, 1.05, "outputs/: figures, tables, models", "", fill="#fff4ec", edge=c.C2)
    box(ax, 7.3, 0.05, 3.6, 1.05, "Desktop application + report", "", fill="#e6f7f2", edge=c.C3)
    arrow(ax, 2.0, 2.4, 2.5, 2.4); arrow(ax, 4.5, 2.4, 5.0, 2.4); arrow(ax, 6.8, 2.6, 7.3, 3.6)
    arrow(ax, 9.1, 2.95, 9.1, 2.7); arrow(ax, 3.5, 1.6, 3.5, 1.1); arrow(ax, 5.9, 1.6, 5.9, 1.1)
    arrow(ax, 7.3, 1.8, 6.8, 0.8); arrow(ax, 6.8, 0.55, 7.3, 0.55)
    fig.savefig(c.FIG / "report_workflow.png"); plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    box(ax, 0.2, 3.0, 9.6, 1.25, "Desktop interface (PySide6 / Qt)",
        "Overview · Data quality · Exploration · Rules · Load forecast · Overload warning · Day-level risk · Fault detection · Export")
    box(ax, 0.2, 1.5, 4.6, 1.2, "Analysis core (src/)",
        "load_data · quality_report · physics_checks\noverload_rule · fault_rule · features · models")
    box(ax, 5.2, 1.5, 4.6, 1.2, "Results (outputs/)", "tables (CSV) · figures (PNG) · models (joblib)\nproduced by run_all.py",
        fill="#fff4ec", edge=c.C2)
    box(ax, 0.2, 0.05, 4.6, 1.15, "Local files", "raw_data.csv or any CSV\nwith the same columns", fill="#f2f2f2", edge=c.TEXT2)
    box(ax, 5.2, 0.05, 4.6, 1.15, "Export (from the interface)", "figures (PNG, PDF) and tables (CSV)\nto a chosen folder", fill="#e6f7f2", edge=c.C3)
    arrow(ax, 2.5, 2.7, 2.5, 3.0); arrow(ax, 7.5, 2.7, 7.5, 3.0); arrow(ax, 2.5, 1.2, 2.5, 1.5)
    arrow(ax, 4.8, 2.1, 5.2, 2.1)
    ax.text(5.0, 2.22, "run_all.py", fontsize=7.5, ha="center", va="bottom", color=c.TEXT2)
    fig.savefig(c.FIG / "report_app_architecture.png"); plt.close(fig)


if __name__ == "__main__":
    workflow(); architecture(); print("ok")

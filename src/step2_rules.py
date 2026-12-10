"""Step 2 – rule-based labeling and comparison with the dataset's labels."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as c
from .data import load_data
from .rules import overload_rule, overload_rule_from_power, fault_rule, classify_row, compare


def fig_confusion(ax, res, title):
    m = np.array([[res["TN"], res["FP"]], [res["FN"], res["TP"]]])
    ax.imshow(np.log1p(m), cmap="Blues", vmin=0, vmax=np.log1p(m.max()) * 1.3)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12, color=c.TEXT)
    ax.set_xticks([0, 1], ["Rule: 0", "Rule: 1"]); ax.set_yticks([0, 1], ["Label: 0", "Label: 1"])
    ax.grid(False); ax.set_title(title)


def main():
    c.set_style()
    df = load_data()
    df["rule_overload"] = overload_rule(df[c.I])
    df["rule_overload_power"] = overload_rule_from_power(df[c.P], df[c.V], df[c.PF])
    df["rule_fault"] = fault_rule(df[c.VF])
    df["rule_class"] = [classify_row(i, v) for i, v in zip(df[c.I], df[c.VF])]

    res = {
        "Overload: I > 40 A": compare(df["rule_overload"], df[c.OVERLOAD]),
        "Overload: P > √3·V·40·PF/1000": compare(df["rule_overload_power"], df[c.OVERLOAD]),
        "Fault: VF < -3.5 %": compare(df["rule_fault"], df[c.FAULT]),
    }
    tab = pd.DataFrame(res).T
    tab.to_csv(c.TAB / "05_rule_vs_label.csv")
    print(tab.to_string())

    # Threshold sensitivity: how agreement changes if the threshold is wrong
    sens = []
    for thr in np.arange(30, 46, 1.0):
        r = compare(overload_rule(df[c.I], thr), df[c.OVERLOAD])
        sens.append({"rule": "overload", "threshold": thr, **r})
    for thr in np.arange(-8, -1.5, 0.5):
        r = compare(fault_rule(df[c.VF], thr), df[c.FAULT])
        sens.append({"rule": "fault", "threshold": thr, **r})
    pd.DataFrame(sens).to_csv(c.TAB / "06_rule_threshold_sensitivity.csv", index=False)

    df[[c.TS, c.I, c.VF, c.OVERLOAD, c.FAULT, "rule_overload", "rule_fault", "rule_class"]] \
        .to_csv(c.TAB / "07_rule_labels.csv", index=False)
    print(df["rule_class"].value_counts().to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig_confusion(axes[0], res["Overload: I > 40 A"], "Overload rule (I > 40 A)")
    fig_confusion(axes[1], res["Fault: VF < -3.5 %"], "Fault rule (VF < −3.5 %)")
    fig.savefig(c.FIG / "08_rule_confusion.png"); plt.close(fig)

    # Separation plots: show the gap between classes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    bins = np.linspace(0, 56, 113)
    ax.hist(df.loc[df[c.OVERLOAD] == 0, c.I], bins=bins, color=c.C1, label="Label 0", log=True)
    ax.hist(df.loc[df[c.OVERLOAD] == 1, c.I], bins=bins, color=c.C2, label="Label 1 (overload)", log=True)
    ax.axvline(c.RATED_CURRENT, color=c.TEXT, ls="--", lw=1)
    ax.set_xlim(0, 62)
    ax.set_xlabel("Current (A)"); ax.set_ylabel("records (log)"); ax.set_title("(a) Current separates overload")
    ax.legend(loc="upper right")
    ax = axes[1]
    bins = np.linspace(-13, 4, 69)
    ax.hist(df.loc[df[c.FAULT] == 0, c.VF], bins=bins, color=c.C1, label="Label 0", log=True)
    ax.hist(df.loc[df[c.FAULT] == 1, c.VF], bins=bins, color=c.C2, label="Label 1 (fault)", log=True)
    ax.axvline(c.FAULT_VF_THRESHOLD, color=c.TEXT, ls="--", lw=1)
    ax.set_xlabel("Voltage fluctuation (%)"); ax.set_title("(b) Voltage drop separates faults")
    ax.legend(loc="upper left")
    fig.savefig(c.FIG / "09_rule_separation.png"); plt.close(fig)


if __name__ == "__main__":
    main()

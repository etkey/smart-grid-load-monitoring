"""Step 3C – unsupervised fault detection (no labels used in training).

Isolation Forest on the electrical measurements. The labels are used ONLY to evaluate:
can a detector that never saw a fault label find the transformer faults?
Compared with the physics rule (VF < -3.5 %).

Caveat: the fault label is itself defined by a voltage threshold, so any score that is
monotone in voltage ranks faults perfectly (PR-AUC 1.0 is expected, not an achievement).
The informative result is the all-feature detector: without domain knowledge it flags
other rare states (overloads, high export, low PF) rather than faults.
contamination=0.003 is close to the true fault rate (0.2 %), i.e. it uses prior knowledge.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

from . import config as c
from .data import load_data
from .rules import fault_rule

FEATURES = [c.V, c.I, c.P, c.Q, c.PF, c.GRID, c.EXPORT]


def main():
    c.set_style()
    df = load_data()
    y = df[c.FAULT].values
    rows = {}
    scores = {}
    for name, feats in [("Isolation Forest (all electrical)", FEATURES),
                        ("Isolation Forest (voltage only)", [c.V])]:
        Xs = StandardScaler().fit_transform(df[feats])
        iso = IsolationForest(n_estimators=300, contamination=0.003, random_state=0).fit(Xs)
        s = -iso.score_samples(Xs)            # higher = more anomalous
        pred = (iso.predict(Xs) == -1).astype(int)
        scores[name] = s
        rows[name] = {"PR-AUC": average_precision_score(y, s), "precision": precision_score(y, pred),
                      "recall": recall_score(y, pred), "F1": f1_score(y, pred), "flagged": int(pred.sum())}
    rp = fault_rule(df[c.VF])
    rows["Physics rule VF < -3.5 %"] = {"PR-AUC": np.nan, "precision": precision_score(y, rp),
                                        "recall": recall_score(y, rp), "F1": f1_score(y, rp), "flagged": int(rp.sum())}
    res = pd.DataFrame(rows).T
    res.to_csv(c.TAB / "13_fault_anomaly_results.csv")
    print(res.round(3).to_string())

    # what else does the all-feature detector flag? (overloads, low-PF moments...)
    name = "Isolation Forest (all electrical)"
    top = np.argsort(-scores[name])[:int(0.003 * len(df))]
    flagged = df.iloc[top]
    breakdown = pd.Series({
        "Transformer fault": int((flagged[c.FAULT] == 1).sum()),
        "Overload": int((flagged[c.OVERLOAD] == 1).sum()),
        "Other (high export / low PF etc.)": int(((flagged[c.FAULT] == 0) & (flagged[c.OVERLOAD] == 0)).sum())})
    breakdown.to_csv(c.TAB / "14_anomaly_flag_breakdown.csv", header=["records"])
    print(breakdown.to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    n = df[c.FAULT] == 0
    ax.scatter(df.loc[n, c.I], df.loc[n, c.V], s=3, alpha=0.15, color=c.C1, label="Normal", rasterized=True)
    f = df[c.FAULT] == 1
    ax.scatter(df.loc[f, c.I], df.loc[f, c.V], s=16, color=c.C2, label="Transformer fault",
               edgecolor="white", linewidth=0.5)
    ax.axhline(c.NOMINAL_V * (1 + c.FAULT_VF_THRESHOLD / 100), color=c.TEXT2, ls="--", lw=1)
    ax.text(41, c.NOMINAL_V * (1 + c.FAULT_VF_THRESHOLD / 100) + 1, "rule: VF = −3.5 %", color=c.TEXT2, fontsize=9)
    ax.axvline(c.RATED_CURRENT, color=c.TEXT2, ls=":", lw=1)
    ax.text(c.RATED_CURRENT + 0.6, 353, "rated current 40 A", color=c.TEXT2, fontsize=9, rotation=90, va="bottom")
    ax.set_xlabel("Current (A)"); ax.set_ylabel("Voltage (V)")
    ax.set_title("Operating points: faults sit far below normal voltage", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.savefig(c.FIG / "19_fault_operating_points.png"); plt.close(fig)


if __name__ == "__main__":
    main()

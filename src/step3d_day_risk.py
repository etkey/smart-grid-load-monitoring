"""Step 3D – day-level overload risk: at 00:00 of day D, will D contain any overload?

Operationally useful (e.g. reschedule workshop machines on risky days).
Same split as 3B: train days < 2024-08-01, test after. Weather of D = perfect day-ahead forecast.
Compared: a one-line rule (working day AND forecast Tmax > T, T chosen on train) vs. ML models.
Uncertainty: 95 % weekly block-bootstrap intervals on the test period, paired across methods (src/bootstrap.py).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score

from . import config as c
from .data import load_data
from .features import DAYTYPE_GROUP, same_daytype_lag_features
from .bootstrap import WeekBootstrap, ratio, ci, weighted_ap, B

SPLIT = "2024-08-01"


def day_table(df):
    g = df.groupby("date")
    D = pd.DataFrame({"overload_day": g[c.OVERLOAD].max(), "n": g.size()})
    D["temp_max"] = g[c.TEMP].max()
    D["temp_mean"] = g[c.TEMP].mean()
    D["working_day"] = (g[c.DAYTYPE].first().map(DAYTYPE_GROUP) < 2).astype(int)
    D["predload_max"] = g[c.PRED].max()                      # naive day-ahead forecast (past data only)
    D["load_max_yesterday"] = g[c.P].max().shift(1)
    D["overload_records_last7d"] = g[c.OVERLOAD].sum().rolling(7, min_periods=1).sum().shift(1)
    D["sdt_daymax"] = same_daytype_lag_features(df).groupby(df["date"])["sdt_lag1"].max()
    doy = D.index.day_of_year / 365.25
    D["doy_sin"], D["doy_cos"] = np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)
    return D[D["n"] == 96].drop(columns="n").dropna()


def bootstrap_days(days, y, rule_name, rule_score, preds, probs):
    """Weekly block bootstrap of the test days (thresholds fixed on train): CIs + paired differences vs the rule."""
    wb = WeekBootstrap(days)
    W = wb.record_weights(days)
    scores = {rule_name: rule_score, **probs}
    alarms = {rule_name: preds["rule"], **{k: v for k, v in preds.items() if k != "rule"}}
    od = wb.totals(days, y)
    reps, rows = {}, []
    for name in scores:
        a = np.asarray(alarms[name]).astype(int)
        r = {"PR-AUC": weighted_ap(y, scores[name], W),
             "recall": ratio(wb.totals(days, a * y), od),
             "precision": ratio(wb.totals(days, a * y), wb.totals(days, a)),
             "flagged days": wb.totals(days, a)}
        reps[name] = r
        for metric, v in r.items():
            lo, hi = ci(v)
            rows.append({"model": name, "metric": metric, "low": lo, "high": hi})
    pd.DataFrame(rows).to_csv(c.TAB / "20_day_risk_ci.csv", index=False)
    diffs = []
    for name in probs:
        for metric in ["PR-AUC", "recall", "precision"]:
            dv = reps[name][metric] - reps[rule_name][metric]
            lo, hi = ci(dv)
            diffs.append({"model": name, "metric": metric, "low": lo, "high": hi,
                          "P(model > rule)": float(np.nanmean(dv > 0))})
    dif = pd.DataFrame(diffs)
    dif.to_csv(c.TAB / "21_day_risk_diff_ci.csv", index=False)
    print(f"\n95 % weekly block-bootstrap CIs ({B} replicates), model minus rule:")
    print(dif.round(3).to_string(index=False))


def main():
    c.set_style()
    df = load_data()
    D = day_table(df)
    tr, te = D.index < SPLIT, D.index >= SPLIT
    y = D["overload_day"]
    F = [col for col in D.columns if col != "overload_day"]
    rows = {}

    # Rule: highest T that still catches every overload day in TRAIN (safety-first)
    best_T = None
    for T in np.arange(25, 38.5, 0.5):
        r = ((D["working_day"] == 1) & (D["temp_max"] > T)).astype(int)
        if recall_score(y[tr], r[tr]) == 1.0:
            best_T = T
    rule = ((D["working_day"] == 1) & (D["temp_max"] > best_T)).astype(int)
    score_rule = D["temp_max"] * D["working_day"]
    rows[f"Rule: working day & Tmax > {best_T:.1f} °C"] = {
        "threshold": float(best_T),
        "PR-AUC": average_precision_score(y[te], score_rule[te]), "ROC-AUC": roc_auc_score(y[te], score_rule[te]),
        "flagged days": int(rule[te].sum()), "overload days caught": int((rule[te] & y[te]).sum()),
        "overload days": int(y[te].sum()), "precision": precision_score(y[te], rule[te]),
        "recall": recall_score(y[te], rule[te])}

    groups = D.index[tr].isocalendar().week.values
    probs, preds = {}, {"rule": rule[te].values}
    for name, m in [("Logistic regression", make_pipeline(StandardScaler(),
                     LogisticRegression(alpha=1 / 0.3, class_weight="balanced", max_iter=2000))),
                    ("LightGBM", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7,
                                                    min_child_samples=5, random_state=0, verbose=-1))]:
        # out-of-fold train probabilities by weekly groups (avoids adjacent-day leakage),
        # then the same safety-first policy as the rule: lowest threshold that catches every train overload day
        ptr = np.zeros(tr.sum())
        for a, b in GroupKFold(n_splits=5).split(D.loc[tr, F], y[tr], groups):
            mc = clone(m).fit(D.loc[tr, F].iloc[a], y[tr].iloc[a])
            ptr[b] = mc.predict_proba(D.loc[tr, F].iloc[b])[:, 1]
        thr = float(ptr[y[tr] == 1].min())
        m.fit(D.loc[tr, F], y[tr])
        p = m.predict_proba(D.loc[te, F])[:, 1]
        pred = (p >= thr).astype(int)
        probs[name] = p; preds[name] = pred
        rows[name] = {"threshold": thr, "PR-AUC": average_precision_score(y[te], p), "ROC-AUC": roc_auc_score(y[te], p),
                      "flagged days": int(pred.sum()), "overload days caught": int((pred & y[te].values).sum()),
                      "overload days": int(y[te].sum()), "precision": precision_score(y[te], pred),
                      "recall": recall_score(y[te], pred)}
    res = pd.DataFrame(rows).T
    res.to_csv(c.TAB / "15_day_risk_results.csv")
    print(f"train days {tr.sum()} ({int(y[tr].sum())} overload days), test days {te.sum()} ({int(y[te].sum())})")
    print(res.round(3).to_string())
    bootstrap_days(D.index[te], y[te].values, rule_name := res.index[0], score_rule[te].values, preds, probs)
    missed = D[te & (y == 1) & (rule == 0)]
    print("Missed by rule:", [str(d.date()) for d in missed.index])
    out = D.loc[te, ["temp_max", "working_day", "overload_day"]].assign(rule_alarm=rule[te],
                                                                       prob_logreg=probs["Logistic regression"])
    out.to_csv(c.TAB / "16_day_risk_predictions.csv")

    fig, ax = plt.subplots(figsize=(11, 4))
    d = D.loc[te]
    work = d["working_day"] == 1
    ax.scatter(d.index[work & (d.overload_day == 0)], d.loc[work & (d.overload_day == 0), "temp_max"],
               s=14, color=c.C1, label="Working day, no overload")
    ax.scatter(d.index[~work], d.loc[~work, "temp_max"], s=14, color="#b0b0b0", label="Weekend / holiday")
    ax.scatter(d.index[d.overload_day == 1], d.loc[d.overload_day == 1, "temp_max"], s=40, color=c.C2,
               label="Day with overload", edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(best_T, color=c.TEXT2, ls="--", lw=1)
    ax.text(pd.Timestamp("2024-11-15"), best_T + 0.6, f"rule: Tmax > {best_T:.1f} °C", color=c.TEXT2, fontsize=9)
    ax.set_ylabel("Daily max temperature (°C)")
    ax.set_title("Day-level overload risk (test period): hot working days")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("Day-level overload risk (test period): hot working days", pad=34)
    fig.savefig(c.FIG / "20_day_risk.png"); plt.close(fig)


if __name__ == "__main__":
    main()

"""Step 3B – early overload warning (imbalanced classification).

Question: at time t, will the feeder be overloaded (I > 40 A) at time t+h?
Features use only information available at t (load and weather up to t, calendar of t+h).
Current/voltage at t+h are NOT used, otherwise the task collapses to the if-else rule.

Split: train = Jan–Jul 2024 (93 positive records), test = Aug 2024 – Jun 2025 (66 positives).
Decision threshold chosen by grouped CV (week groups) on the training period only.

Baselines (thresholds also tuned on train only): persistence ("overloaded now") and
"load now >= X kW". An event counts as *warned before onset* only if an alarm was issued
before the overload started (alarms issued during an ongoing overload are persistence, not warning).
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             precision_score, recall_score, f1_score, confusion_matrix)
import lightgbm as lgb

from . import config as c
from .data import load_data
from .features import calendar_features, same_daytype_lag_features

TRAIN_END = "2024-08-01"
HORIZONS = [1, 2, 4, 8]   # steps of 15 min
MAIN_H = 4                 # 1 hour ahead


def warning_matrix(df, h):
    p, t = df[c.P], df[c.TEMP]
    X = pd.DataFrame(index=df.index)
    X["load_now"] = p
    for k in (1, 2, 4, 8):
        X[f"load_lag_{k}"] = p.shift(k)
    X["load_change_1h"] = p - p.shift(4)
    X["load_mean_2h"] = p.rolling(8).mean()
    X["load_max_today_so_far"] = df.groupby("date")[c.P].cummax()
    X["load_same_slot_yesterday_ahead"] = p.shift(c.STEPS_PER_DAY - h)   # yesterday at time t+h
    X["load_same_slot_lastweek_ahead"] = p.shift(c.STEPS_PER_WEEK - h)
    X["temp_now"] = t
    X["temp_change_1h"] = t - t.shift(4)
    X["humidity_now"] = df[c.HUM]
    X["ghi_now"] = df[c.GHI]
    X["solar_now"] = df[c.SOLAR]
    X["load_slope_30m"] = p - p.shift(2)
    X["overload_now"] = df[c.OVERLOAD]                                   # known at t
    X["n_overload_last7d"] = df[c.OVERLOAD].rolling(c.STEPS_PER_WEEK, min_periods=1).sum()
    X["max_load_yesterday"] = df["date"].map(df.groupby("date")[c.P].max().shift(1))
    # naive day-ahead forecast for the target slot: built from load at t+h-96 / t+h-672 (both <= t)
    X["predload_target"] = df[c.PRED].shift(-h)
    sdt = same_daytype_lag_features(df).shift(-h)                        # earlier same-type days, target slot
    X["sdt_lag1_target"], X["sdt_mean3_target"] = sdt["sdt_lag1"], sdt["sdt_mean3"]
    # weather at the target time / of the day: perfect weather-forecast assumption (as in 3A)
    X["temp_target"] = t.shift(-h)
    X["temp_max_today"] = df["date"].map(df.groupby("date")[c.TEMP].max())
    cal = calendar_features(df).shift(-h)   # calendar of the target time is known in advance
    cal.columns = [f"target_{col}" for col in cal.columns]
    X = pd.concat([X, cal[["target_tod_sin", "target_tod_cos", "target_doy_sin", "target_doy_cos",
                           "target_hour", "target_daytype", "target_is_workday"]]], axis=1)
    y = df[c.OVERLOAD].shift(-h)
    return X, y


def make_models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(class_weight="balanced", max_iter=2000)),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                       min_child_samples=20, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8,  # no reweighting: better-calibrated probabilities, threshold tuned instead
                                       random_state=0, verbose=-1),
    }


def best_f1_threshold(y, prob):
    pr, rc, th = precision_recall_curve(y, prob)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.nanargmax(f1[:-1])])


def event_metrics(ts, y_true, y_pred):
    """Event = run of consecutive overload records. Caught if any record in it is predicted."""
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    starts = np.flatnonzero((y_true == 1) & (np.r_[0, y_true[:-1]] == 0))
    caught = 0
    for s in starts:
        e = s
        while e + 1 < len(y_true) and y_true[e + 1] == 1:
            e += 1
        caught += int(y_pred[s:e + 1].any())
    # false alarm episodes: runs of predictions that do not touch a true record
    fa_starts = np.flatnonzero((y_pred == 1) & (np.r_[0, y_pred[:-1]] == 0))
    false_alarms = 0
    for s in fa_starts:
        e = s
        while e + 1 < len(y_pred) and y_pred[e + 1] == 1:
            e += 1
        false_alarms += int(not y_true[s:e + 1].any())
    months = (pd.Series(ts).max() - pd.Series(ts).min()).days / 30.4
    return {"events": len(starts), "events caught": caught,
            "event recall": caught / len(starts) if len(starts) else np.nan,
            "false-alarm episodes": false_alarms, "false alarms / month": false_alarms / months}


def warned_before_onset(overload, alarm, h):
    """overload[t]: label at t (unshifted); alarm[t]: alarm issued at t for time t+h.
    An event starting at s is warned before onset if some alarm issued at t in [s-h, s-1]
    while the feeder is NOT already overloaded (overload[t] == 0) targets a time inside the event."""
    y = np.asarray(overload).astype(int); a = np.asarray(alarm).astype(int)
    starts = np.flatnonzero((y == 1) & (np.r_[0, y[:-1]] == 0))
    warned = 0
    for s in starts:
        e = s
        while e + 1 < len(y) and y[e + 1] == 1:
            e += 1
        warned += int(any(a[t] and y[t] == 0 for t in range(max(0, s - h), s) if t + h <= e))
    return warned


def run_horizon(df, h, save=False):
    X, y = warning_matrix(df, h)
    ok = X.notna().all(axis=1) & y.notna()
    X, y, ts = X[ok], y[ok].astype(int), df.loc[ok, c.TS]
    tr, te = ts < TRAIN_END, ts >= TRAIN_END
    groups = ts[tr].dt.isocalendar().week.values
    out, probs = {}, {}
    test_idx = X.index[te]
    span = slice(test_idx.min(), test_idx.max() + h)

    def score(name, thr, pred, prob=None):
        cm = confusion_matrix(y[te], pred, labels=[0, 1])
        alarm = pd.Series(0, index=df.index)
        alarm.loc[test_idx] = np.asarray(pred)
        out[name] = {"horizon (min)": 15 * h, "threshold": thr,
                     "PR-AUC": average_precision_score(y[te], prob) if prob is not None else np.nan,
                     "ROC-AUC": roc_auc_score(y[te], prob) if prob is not None else np.nan,
                     "precision": precision_score(y[te], pred, zero_division=0),
                     "recall": recall_score(y[te], pred), "F1": f1_score(y[te], pred),
                     "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1],
                     **event_metrics(ts[te].values, y[te].values, pred),
                     "warned before onset": warned_before_onset(df.loc[span, c.OVERLOAD].values,
                                                                alarm.loc[span].values, h)}
    for name, model in make_models().items():
        # out-of-fold probabilities on the training period -> threshold
        oof = np.zeros(tr.sum())
        for a, b in GroupKFold(n_splits=5).split(X[tr], y[tr], groups):
            m = make_models()[name]
            m.fit(X[tr].iloc[a], y[tr].iloc[a])
            oof[b] = m.predict_proba(X[tr].iloc[b])[:, 1]
        thr = best_f1_threshold(y[tr].values, oof)
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        score(name, thr, (p >= thr).astype(int), p)
        probs[name] = p
        if save and name == "LightGBM":
            joblib.dump({"model": model, "threshold": thr, "features": list(X.columns), "horizon": h},
                        c.MODELS / "overload_warning_lgbm.joblib")
            imp = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
    # baselines (no ML). Persistence: "overloaded now" -> alarm. Load threshold tuned on train by best F1.
    score("Baseline: persistence (overloaded now)", np.nan, X.loc[te, "overload_now"].astype(int).values)
    kw = best_f1_threshold(y[tr].values, X.loc[tr, "load_now"].values)
    score("Baseline: load now ≥ X kW (train-tuned)", kw, (X.loc[te, "load_now"] >= kw).astype(int).values,
          X.loc[te, "load_now"].values)
    extra = {"load_now": X.loc[te, "load_now"].values, "y_test": y[te].values, "ts_test": ts[te].values, "probs": probs,
             "imp": imp if save else None}
    return pd.DataFrame(out).T, extra


def main():
    c.set_style()
    df = load_data()
    all_res = []
    for h in HORIZONS:
        res, extra = run_horizon(df, h, save=(h == MAIN_H))
        res.insert(0, "model", res.index)
        all_res.append(res)
        if h == MAIN_H:
            main_extra, main_res = extra, res
    allr = pd.concat(all_res, ignore_index=True)
    allr.to_csv(c.TAB / "11_overload_warning_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(allr.round(3).to_string(index=False))

    # predictions for the dashboard
    pd.DataFrame({c.TS: main_extra["ts_test"], "actual_overload_in_1h": main_extra["y_test"],
                  "prob_lgbm": main_extra["probs"]["LightGBM"],
                  "prob_logreg": main_extra["probs"]["Logistic regression"]}) \
        .to_csv(c.TAB / "12_overload_warning_predictions.csv", index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(7, 5))
    yt = main_extra["y_test"]
    for name, colr in [("LightGBM", c.C1), ("Logistic regression", c.C2)]:
        pr, rc, _ = precision_recall_curve(yt, main_extra["probs"][name])
        ap = average_precision_score(yt, main_extra["probs"][name])
        ax.plot(rc, pr, color=colr, label=f"{name} (PR-AUC {ap:.2f})")
    pr_, rc_, _ = precision_recall_curve(yt, main_extra["load_now"])
    ax.plot(rc_, pr_, color=c.C3, label=f"Baseline: load now (PR-AUC {average_precision_score(yt, main_extra['load_now']):.2f})")
    ax.axhline(yt.mean(), color=c.TEXT2, ls="--", lw=1)
    ax.text(0.02, yt.mean() + 0.02, f"Random classifier ({yt.mean():.4f})", color=c.TEXT2, fontsize=9)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    ax.set_title("Overload 1 h ahead: precision–recall (test)")
    ax.legend(loc="upper right")
    fig.savefig(c.FIG / "14_overload_pr_curve.png"); plt.close(fig)

    hz = allr[allr["model"] == "LightGBM"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hz["horizon (min)"], hz["PR-AUC"].astype(float), marker="o", ms=8, color=c.C1, label="LightGBM")
    bl = allr[allr["model"] == "Baseline: load now ≥ X kW (train-tuned)"]
    ax.plot(bl["horizon (min)"], bl["PR-AUC"].astype(float), marker="o", ms=8, color=c.C2, ls="--",
            label="Baseline: load now ≥ X kW (train-tuned)")
    ax.set_xticks(hz["horizon (min)"].astype(int)); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Warning horizon (minutes ahead)"); ax.set_ylabel("PR-AUC (test)")
    ax.set_title("ML only beats a simple threshold from ~1 h ahead")
    ax.legend(loc="upper right")
    fig.savefig(c.FIG / "15_overload_horizon_tradeoff.png"); plt.close(fig)

    lg = main_res.loc["LightGBM"]
    m = np.array([[lg["TN"], lg["FP"]], [lg["FN"], lg["TP"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(np.log1p(m), cmap="Blues", vmin=0, vmax=np.log1p(m.max()) * 1.3)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12, color=c.TEXT)
    ax.set_xticks([0, 1], ["Pred: normal", "Pred: overload"]); ax.set_yticks([0, 1], ["Actual: normal", "Actual: overload"])
    ax.grid(False); ax.set_title("LightGBM, 1 h ahead (test)")
    fig.savefig(c.FIG / "16_overload_confusion.png"); plt.close(fig)

    imp = main_extra["imp"]; imp = (100 * imp / imp.sum()).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp.index, imp.values, color=c.C1, height=0.6)
    ax.set_xlabel("Share of total gain (%)"); ax.set_title("Overload warning: feature importance")
    ax.grid(axis="y", visible=False)
    fig.savefig(c.FIG / "17_overload_feature_importance.png"); plt.close(fig)

    # example timeline around a test event
    pr = pd.read_csv(c.TAB / "12_overload_warning_predictions.csv", parse_dates=[c.TS])
    day = pr[(pr[c.TS] >= "2024-08-26") & (pr[c.TS] < "2024-08-31")]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(day[c.TS], day["prob_lgbm"], color=c.C1, label="Predicted probability (overload in 1 h)")
    ax.axhline(lg["threshold"], color=c.TEXT2, ls="--", lw=1)
    ax.text(pd.Timestamp("2024-08-30 04:00"), float(lg["threshold"]) + 0.04,
            f"alarm threshold ({float(lg['threshold']):.4f})", color=c.TEXT2, fontsize=9)
    ev = day[day["actual_overload_in_1h"] == 1]
    ax.scatter(ev[c.TS], np.ones(len(ev)) * 1.02, color=c.C2, s=14, label="Actual overload (1 h later)")
    ax.set_ylim(0, 1.08); ax.set_title("Early-warning timeline, 26–30 Aug 2024 (test)", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.savefig(c.FIG / "18_overload_timeline.png"); plt.close(fig)


if __name__ == "__main__":
    main()

"""Step 3A – day-ahead load forecasting (regression).

Split by time (no shuffling): train = 2024 (from 22 Jan, so weekly and same-day-type lags exist), test = 2025.
Baselines: the dataset's own 'Predicted Load' (naive day-ahead) and a seasonal-naive (same slot last week).
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

from . import config as c
from .data import load_data
from .features import dayahead_matrix

TRAIN_START, TEST_START = "2024-01-22", "2025-01-01"


def metrics(y, yhat, mask_peak):
    return {"MAE (kW)": mean_absolute_error(y, yhat),
            "RMSE (kW)": mean_squared_error(y, yhat) ** 0.5,
            "MAPE (%)": 100 * np.mean(np.abs((y - yhat) / y)),
            "R²": r2_score(y, yhat),
            "MAE working hours (kW)": mean_absolute_error(y[mask_peak], yhat[mask_peak]),
            "Daily-peak error (kW)": np.nan}


def daily_peak_error(dates, y, yhat):
    d = pd.DataFrame({"date": dates, "y": y, "yhat": yhat}).groupby("date").max()
    return (d["yhat"] - d["y"]).abs().mean()


def weather_noise_sensitivity(df, model, X, test, y, sigmas=(0.0, 1.0, 2.0, 3.0), reps=5):
    """Replace the 'perfect' test temperature by temperature + N(0, sigma²) forecast error
    (day-level bias + slot noise with normalized total std = sigma) and re-evaluate the weather model.
    Humidity and GHI are kept unperturbed."""
    rng = np.random.default_rng(0)
    rows = []
    Xte = X[test]
    dates = df.loc[test, "date"]
    for s in sigmas:
        maes = []
        day_std, slot_std = s * np.sqrt(0.9), s * np.sqrt(0.1)
        for _ in range(reps if s > 0 else 1):
            day_bias = dates.map(pd.Series(rng.normal(0, day_std, dates.nunique()), index=dates.unique()))
            temp = df.loc[test, c.TEMP] + day_bias.values + rng.normal(0, slot_std, test.sum())
            Xn = Xte.copy()
            Xn["temp"] = temp.values
            Xn["cooling_dd"] = (temp - 24).clip(lower=0).values
            Xn["heating_dd"] = (15 - temp).clip(lower=0).values
            maes.append(mean_absolute_error(y[test], model.predict(Xn)))
        rows.append({"temperature forecast error σ (°C)": s, "MAE (kW)": np.mean(maes),
                     "MAE std over repeats": np.std(maes)})
    out = pd.DataFrame(rows)
    out.to_csv(c.TAB / "17_forecast_weather_noise.csv", index=False)
    return out


def main():
    c.set_style()
    df = load_data()
    y = df[c.P]
    train = (df[c.TS] >= TRAIN_START) & (df[c.TS] < TEST_START)
    test = df[c.TS] >= TEST_START
    peak = (df["is_workday"] == 1) & df["hour"].between(8, 17)

    results, preds = {}, pd.DataFrame({c.TS: df.loc[test, c.TS], "actual": y[test]})

    def record(name, yhat_test):
        m = metrics(y[test].values, np.asarray(yhat_test), peak[test].values)
        m["Daily-peak error (kW)"] = daily_peak_error(df.loc[test, "date"].values, y[test].values, yhat_test)
        results[name] = m
        preds[name] = np.asarray(yhat_test)

    record("Baseline: dataset Predicted Load", df.loc[test, c.PRED].values)
    record("Baseline: same slot last week", y.shift(c.STEPS_PER_WEEK)[test].values)

    importances = {}
    for with_weather in (False, True):
        X = dayahead_matrix(df, with_weather=with_weather)
        tag = "with weather" if with_weather else "no weather"
        Xtr, ytr, Xte = X[train], y[train], X[test]
        assert not Xtr.isna().any().any() and not Xte.isna().any().any()
        models = {
            "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0),
            "LightGBM": lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=63,
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                          random_state=0, verbose=-1),
        }
        for name, model in models.items():
            model.fit(Xtr, ytr)
            record(f"{name} ({tag})", model.predict(Xte))
            if name == "LightGBM":
                importances[tag] = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
                joblib.dump(model, c.MODELS / f"forecast_lgbm_{tag.replace(' ', '_')}.joblib")
                if with_weather:
                    sens = weather_noise_sensitivity(df, model, X, test, y)
        if with_weather:
            # Huber loss ignores short machine spikes -> lower MAE, but worse daily-peak error.
            # Tree count selected by early stopping on an inner chronological split inside 2024
            # (fit Jan–Sep, validate Oct–Dec); 2025 test set is never touched.
            tr_in = (df[c.TS] >= TRAIN_START) & (df[c.TS] < "2024-10-01")
            va_in = (df[c.TS] >= "2024-10-01") & (df[c.TS] < TEST_START)
            huber_sel = lgb.LGBMRegressor(objective="huber", n_estimators=2000, learning_rate=0.03, num_leaves=63,
                                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.8, random_state=0, verbose=-1)
            huber_sel.fit(X[tr_in], y[tr_in], eval_X=X[va_in], eval_y=y[va_in],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            huber_trees = int(huber_sel.best_iteration_)
            huber = [lgb.LGBMRegressor(objective="huber", n_estimators=huber_trees, learning_rate=0.03, num_leaves=63,
                                       min_child_samples=20, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=seed, verbose=-1).fit(Xtr, ytr)
                     for seed in (0, 1, 2)]
            record(f"LightGBM Huber, 3-seed avg ({tag})", np.mean([m.predict(Xte) for m in huber], axis=0))

    res = pd.DataFrame(results).T
    res.to_csv(c.TAB / "08_forecast_results.csv")
    preds.to_csv(c.TAB / "09_forecast_predictions_2025.csv", index=False)
    print(res.round(3).to_string())

    base = res.loc["Baseline: dataset Predicted Load", "MAE (kW)"]
    best = res["MAE (kW)"].idxmin()
    # "main" model = best balance of MAE and daily-peak error (peaks matter for overload planning)
    main_m = "LightGBM (with weather)"
    nw = "LightGBM (no weather)"
    summary = {"best_model": main_m, "best_mae": res.loc[main_m, "MAE (kW)"], "baseline_mae": base,
               "improvement_%": 100 * (1 - res.loc[main_m, "MAE (kW)"] / base),
               "no_weather_mae": res.loc[nw, "MAE (kW)"],
               "no_weather_improvement_%": 100 * (1 - res.loc[nw, "MAE (kW)"] / base),
               "lowest_mae_model": best, "lowest_mae": res.loc[best, "MAE (kW)"],
               "lowest_mae_improvement_%": 100 * (1 - res.loc[best, "MAE (kW)"] / base),
               "huber_n_estimators": huber_trees,
               "note": "Weather models assume a perfect day-ahead weather forecast; the no-weather "
                       "model uses no weather inputs (not even lagged temperature) and is the like-for-like comparison with the baseline."}
    best = main_m
    with open(c.TAB / "10_forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(summary)

    # ---- figures
    order = res.sort_values("MAE (kW)", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [c.C2 if n.startswith("Baseline") else c.C1 for n in order.index]
    ax.barh(order.index, order["MAE (kW)"], color=colors, height=0.6)
    for i, v in enumerate(order["MAE (kW)"]):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9, color=c.TEXT)
    ax.invert_yaxis(); ax.set_xlabel("MAE on 2025 test set (kW), lower is better")
    ax.set_title("Day-ahead load forecast: model comparison"); ax.grid(axis="y", visible=False)
    fig.savefig(c.FIG / "10_forecast_model_comparison.png"); plt.close(fig)

    wk = preds[(preds[c.TS] >= "2025-05-19") & (preds[c.TS] < "2025-05-26")]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(wk[c.TS], wk["actual"], color=c.TEXT2, lw=1.4, label="Actual")
    ax.plot(wk[c.TS], wk["Baseline: dataset Predicted Load"], color=c.C2, lw=1.2, label="Baseline (dataset)")
    ax.plot(wk[c.TS], wk[best], color=c.C1, lw=1.4, label=f"{best}")
    ax.set_ylabel("kW"); ax.set_title("Forecast vs. actual, test week 19–25 May 2025", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    fig.savefig(c.FIG / "11_forecast_vs_actual_week.png"); plt.close(fig)

    imp = importances["with weather"].sort_values().tail(15)
    imp = 100 * imp / importances["with weather"].sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color=c.C1, height=0.6)
    ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance (top 15)")
    ax.grid(axis="y", visible=False)
    fig.savefig(c.FIG / "12_forecast_feature_importance.png"); plt.close(fig)

    err = preds[best] - preds["actual"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(err, bins=80, color=c.C1)
    ax.set_xlabel("Forecast error (kW)"); ax.set_ylabel("records")
    ax.set_title(f"Residual distribution, {best}")
    fig.savefig(c.FIG / "13_forecast_residuals.png"); plt.close(fig)


if __name__ == "__main__":
    main()

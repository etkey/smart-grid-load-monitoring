import numpy as np
import pandas as pd
import pytest

from src import config as c
from src.data import load_data
from src.rules import overload_rule, overload_rule_from_power, fault_rule, classify_row, compare
from src.features import dayahead_matrix
from src.step1_eda import physics_checks
from src.step3b_overload import warning_matrix, event_metrics, warned_before_onset
from src.step3d_day_risk import day_table


@pytest.fixture(scope="session")
def df():
    return load_data()


# ---------- rules (unit tests, no data needed)
def test_overload_rule_boundary():
    assert overload_rule([39.999, 40.0, 40.001]).tolist() == [0, 0, 1]


def test_fault_rule_boundary():
    assert fault_rule([-3.4, -3.5, -3.6, -10]).tolist() == [0, 0, 1, 1]


def test_classify_row():
    assert classify_row(10, 0.5) == "NORMAL"
    assert classify_row(45, 0.5) == "OVERLOAD"
    assert classify_row(45, -8) == "TRANSFORMER FAULT"


def test_power_rule_equivalent_to_current_rule():
    v, pf = np.array([400.0, 400.0]), np.array([1.0, 1.0])
    p_at_limit = np.sqrt(3) * 400 * 40 / 1000
    assert overload_rule_from_power([p_at_limit - 0.01, p_at_limit + 0.01], v, pf).tolist() == [0, 1]


def test_compare_counts():
    r = compare(np.array([1, 0, 1, 0]), pd.Series([1, 0, 0, 1]))
    assert (r["TP"], r["TN"], r["FP"], r["FN"]) == (1, 1, 1, 1)


def test_event_metrics():
    y_true = [0, 1, 1, 0, 0, 1, 0, 0]
    y_pred = [0, 0, 1, 0, 1, 0, 0, 0]
    m = event_metrics(pd.date_range("2024-01-01", periods=8, freq="D"), y_true, y_pred)
    assert m["events"] == 2 and m["events caught"] == 1 and m["false-alarm episodes"] == 1


def test_warned_before_onset_ignores_ongoing_overload():
    # Two bursts separated by 2 steps (30 min); with h=4 (60 min), an alarm raised during
    # burst 1 (t=1, where overload[1]==1) targets t+4=5 (inside burst 2), but must NOT count
    # as warned before onset because the feeder was already overloaded at t=1.
    overload = [0, 1, 1, 0, 0, 1, 0, 0]
    alarm_during_burst1 = [0, 1, 0, 0, 0, 0, 0, 0]
    alarm_before_burst2 = [0, 0, 0, 1, 0, 0, 0, 0]   # t=3 (overload=0) targets t+4=7 -> outside
    alarm_clean_warning = [0, 0, 0, 0, 1, 0, 0, 0]   # t=4 (overload=0), h=1 targets 5 -> inside
    assert warned_before_onset(overload, alarm_during_burst1, h=4) == 0
    assert warned_before_onset(overload, alarm_before_burst2, h=4) == 0
    assert warned_before_onset(overload, alarm_clean_warning, h=1) == 1



def test_week_bootstrap_keeps_weeks_whole_and_is_reproducible():
    from src.bootstrap import WeekBootstrap, ratio
    ts = pd.date_range("2024-08-05", periods=4 * 7 * 96, freq="15min")       # 4 whole weeks
    y = np.zeros(len(ts)); y[:96] = 1                                        # positives only in week 1
    wb = WeekBootstrap(ts, b=500, seed=1)
    assert wb.M.shape == (500, 4) and (wb.M.sum(axis=1) == 4).all()
    tot = wb.totals(ts, y)
    assert set(np.unique(tot)) <= {0, 96, 192, 288, 384}                     # whole weeks only
    assert np.array_equal(wb.M, WeekBootstrap(ts, b=500, seed=1).M)
    share = ratio(tot, wb.totals(ts))
    assert np.nanmin(share) >= 0 and np.nanmax(share) <= 1


# ---------- data integrity
def test_data_shape_and_regular_time(df):
    assert len(df) == 50000
    assert (df[c.TS].diff().dropna() == pd.Timedelta("15min")).all()


def test_physics_checks_pass(df):
    assert physics_checks(df)["Pass"].all()


def test_rules_reproduce_labels(df):
    assert (overload_rule(df[c.I]) == df[c.OVERLOAD]).all()
    assert (fault_rule(df[c.VF]) == df[c.FAULT]).all()


# ---------- leakage tests: changing the future must not change today's features
CALENDAR = {"hour", "minute_of_day", "dayofweek", "month", "is_workday", "is_working_day"}
WEATHER = {c.TEMP, c.HUM, c.GHI}   # allowed: perfect day-ahead weather forecast assumption


def _measured_cols(df, exclude=()):
    """Every measured numeric column (incl. labels and Predicted Load), not calendar ones."""
    return [col for col in df.select_dtypes("number").columns if col not in CALENDAR | set(exclude)]


def _perturb_from(df, start_idx, cols, seed=123):
    """Overwrite every column in `cols` from `start_idx` onward with independent random values
    (breaks affine/rank/order-preserving leaks that survive deterministic scaling)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    n = len(d) - start_idx
    for col in cols:
        d[col] = d[col].astype(float)
        d.loc[start_idx:, col] = rng.uniform(-500.0, 500.0, size=n)
    return d


def test_dayahead_features_have_no_same_day_load(df):
    """Features for day D may only use load up to 23:45 of D-1, and weather up to day D;
    the no-weather matrix must not depend on any weather column at any time."""
    cols = _measured_cols(df, exclude=WEATHER)
    X0_ww = dayahead_matrix(df, with_weather=True)
    for dt_str in ("2024-06-10 00:00", "2024-07-06 00:00", "2024-07-07 00:00", "2025-05-19 00:00"):
        day_start = int(df.index[df[c.TS] == dt_str][0])
        rows = range(day_start, day_start + c.STEPS_PER_DAY)   # whole day D
        X1 = dayahead_matrix(_perturb_from(df, day_start, cols), with_weather=True).loc[rows]
        pd.testing.assert_frame_equal(X0_ww.loc[rows], X1)
        # Future weather (day D+1 onward) must not affect day D
        X2 = dayahead_matrix(_perturb_from(df, day_start + c.STEPS_PER_DAY, list(WEATHER)), with_weather=True).loc[rows]
        pd.testing.assert_frame_equal(X0_ww.loc[rows], X2)
    # The no-weather matrix must be 100 % weather-free (even past weather perturbed)
    X0_nw = dayahead_matrix(df, with_weather=False)
    X1_nw = dayahead_matrix(_perturb_from(df, 0, list(WEATHER)), with_weather=False)
    pd.testing.assert_frame_equal(X0_nw, X1_nw)


def test_warning_features_do_not_see_the_future(df):
    cols_non_w_pred = _measured_cols(df, exclude=WEATHER | {c.PRED})
    for h in (1, 4, 8):
        X0, _ = warning_matrix(df, h)
        for ts_str in ("2024-07-15 12:00", "2024-07-15 23:00", "2024-08-03 11:00", "2025-05-19 10:00"):
            t = int(df.index[df[c.TS] == ts_str][0])
            # 1) All measured columns after t (except weather & PRED) perturbed
            X1, _ = warning_matrix(_perturb_from(df, t + 1, cols_non_w_pred), h)
            pd.testing.assert_series_equal(X0.loc[t], X1.loc[t])
            # 2) Predicted Load strictly after t + h must not affect row t
            X2, _ = warning_matrix(_perturb_from(df, t + h + 1, [c.PRED]), h)
            pd.testing.assert_series_equal(X0.loc[t], X2.loc[t])
            # 3) Weather strictly after day D (when t+h is on day D) must not affect row t
            if df.loc[t, "date"] == df.loc[t + h, "date"]:
                next_day_idx = int(df.index[df["date"] > df.loc[t, "date"]][0])
                X3, _ = warning_matrix(_perturb_from(df, next_day_idx, list(WEATHER)), h)
                pd.testing.assert_series_equal(X0.loc[t], X3.loc[t])


def test_day_risk_table_has_no_same_day_non_weather_leak(df):
    """Step 3D day_table features for day D must not use non-weather/non-pred values from D onward,
    nor weather/pred values from D+1 onward."""
    D0 = day_table(df).drop(columns=["overload_day"])
    cols = _measured_cols(df, exclude=WEATHER | {c.PRED})
    for dt_str in ("2024-06-10", "2024-08-01", "2025-01-13", "2025-05-19"):
        dt = pd.Timestamp(dt_str)
        day_start = int(df.index[df[c.TS] == f"{dt_str} 00:00"][0])
        D1 = day_table(_perturb_from(df, day_start, cols)).drop(columns=["overload_day"])
        pd.testing.assert_series_equal(D0.loc[dt], D1.loc[dt])
        D2 = day_table(_perturb_from(df, day_start + c.STEPS_PER_DAY, list(WEATHER) + [c.PRED])).drop(columns=["overload_day"])
        pd.testing.assert_series_equal(D0.loc[dt], D2.loc[dt])


def test_predicted_load_uses_only_past_days(df):
    """Rebuild 'Predicted Load' from the documented formula using load >= 96 steps back."""
    p, same = df[c.P], df[c.DAYTYPE] == df[c.DAYTYPE].shift(c.STEPS_PER_DAY)
    rebuilt = np.where(same, 0.5 * p.shift(c.STEPS_PER_DAY) + 0.5 * p.shift(c.STEPS_PER_WEEK),
                       p.shift(c.STEPS_PER_WEEK))
    ok = df[c.TS] >= "2024-01-15"
    assert np.nanmax(np.abs(rebuilt[ok] - df.loc[ok, c.PRED])) < 0.01


def test_warning_target_is_shifted(df):
    _, y = warning_matrix(df, 4)
    assert (y.iloc[:-4].values == df[c.OVERLOAD].iloc[4:].values).all()


# ---------------------------------------------------------------- data validation (desktop app)
def test_physics_checks_fail_on_missing_values(df):
    d = df.copy()
    d.loc[d.index[:6], c.I] = np.nan
    ph = physics_checks(d)
    assert not ph.loc[ph["Check"].str.startswith("3-phase"), "Pass"].iloc[0]


def test_app_rejects_bad_files_with_readable_messages(tmp_path):
    import os
    import sys
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(c.ROOT / "desktop"))
    from main import read_dataset, LoadError
    raw = pd.read_csv(c.DATA_CSV, nrows=200)
    cases = {"empty.csv": "", "missing.csv": raw.drop(columns=[c.EXPORT]).to_csv(index=False)}
    bad_ts = raw.copy(); bad_ts[c.TS] = "31.12.2024 10:00"; cases["dates.csv"] = bad_ts.to_csv(index=False)
    bad_num = raw.copy(); bad_num[c.I] = bad_num[c.I].astype(str); bad_num.loc[3, c.I] = "abc"
    cases["text.csv"] = bad_num.to_csv(index=False)
    expected = {"empty.csv": "empty", "missing.csv": "Grid Export", "dates.csv": "Timestamp", "text.csv": "abc"}
    for name, text in cases.items():
        f = tmp_path / name; f.write_text(text, encoding="utf-8")
        with pytest.raises(LoadError, match=expected[name]):
            read_dataset(f)
    f = tmp_path / "semicolon.csv"; f.write_text(raw.to_csv(index=False, sep=";"), encoding="utf-8")
    df, warnings = read_dataset(f)
    assert len(df) == 200 and "hour" in df

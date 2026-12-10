"""Leakage-free feature engineering.

Day-ahead setting: the forecast for every 15-min slot of day D is issued at 00:00 of D,
so only load values up to 23:45 of D-1 may be used -> every load lag is >= 96 steps
(and daily aggregates come from D-1 or earlier).

Weather columns (temperature, humidity, irradiance) are used as a stand-in for a
day-ahead weather forecast ("perfect forecast" assumption) – stated in the report.
"""
import numpy as np
import pandas as pd
from . import config as c

DAYTYPE_CODE = {"Weekday": 0, "Saturday": 1, "Sunday": 2, "Holiday": 3}
# Day-type groups with similar load: holidays behave like Sundays (site closed)
DAYTYPE_GROUP = {"Weekday": 0, "Saturday": 1, "Sunday": 2, "Holiday": 2}


def _daily_shift(df, col, agg, days):
    """Daily aggregate of `col`, taken `days` days back, mapped to every row."""
    daily = df.groupby("date")[col].agg(agg)
    shifted = daily.shift(days)
    return df["date"].map(shifted)


def calendar_features(df):
    X = pd.DataFrame(index=df.index)
    tod = df["minute_of_day"] / 1440
    X["tod_sin"], X["tod_cos"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)
    doy = df[c.TS].dt.day_of_year / 365.25
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)
    X["hour"] = df["hour"]
    X["dayofweek"] = df["dayofweek"]
    X["daytype"] = df[c.DAYTYPE].map(DAYTYPE_CODE)
    X["is_workday"] = df["is_workday"]
    dt_yday = df[c.DAYTYPE].shift(c.STEPS_PER_DAY).map(DAYTYPE_CODE)
    X["daytype_yesterday"] = dt_yday
    X["same_daytype_as_yesterday"] = (X["daytype"] == dt_yday).astype(int)
    return X


def weather_features(df):
    return pd.DataFrame({"temp": df[c.TEMP], "humidity": df[c.HUM], "ghi": df[c.GHI],
                         "cooling_dd": (df[c.TEMP] - 24).clip(lower=0),
                         "heating_dd": (15 - df[c.TEMP]).clip(lower=0),
                         "temp_prevday_max": _daily_shift(df, c.TEMP, "max", 1)}, index=df.index)


def load_lag_features(df, min_lag=c.STEPS_PER_DAY):
    """Load history. All lags >= min_lag steps."""
    p = df[c.P]
    X = pd.DataFrame(index=df.index)
    for lag in sorted({min_lag, 2 * c.STEPS_PER_DAY, c.STEPS_PER_WEEK, 2 * c.STEPS_PER_WEEK}):
        if lag >= min_lag:
            X[f"load_lag_{lag}"] = p.shift(lag)
    if min_lag <= c.STEPS_PER_DAY:
        X["load_prevday_mean"] = _daily_shift(df, c.P, "mean", 1)
        X["load_prevday_max"] = _daily_shift(df, c.P, "max", 1)
    X["load_prevweek_mean"] = _daily_shift(df, c.P, "mean", 7)
    return X


def same_daytype_lag_features(df, ks=(1, 2, 3)):
    """Load at the same 15-min slot on the k-th most recent EARLIER day of the same day-type group.

    Fixes the weak spot of the plain 1-day lag: on a Monday it points at a Sunday,
    after a holiday it points at a closed day. Only days strictly before D are used.
    """
    slot = df["minute_of_day"] // 15
    prof = df.pivot_table(index="date", columns=slot, values=c.P)          # dates x 96 slots
    grp = df.groupby("date")[c.DAYTYPE].first().map(DAYTYPE_GROUP)
    key = pd.MultiIndex.from_arrays([df["date"], slot])
    X = pd.DataFrame(index=df.index)
    for k in ks:
        X[f"sdt_lag{k}"] = prof.groupby(grp).shift(k).stack(future_stack=True).reindex(key).values
    X["sdt_mean3"] = X[[f"sdt_lag{k}" for k in ks]].mean(axis=1)
    d = pd.Series(prof.index, index=prof.index)
    X["sdt_gapdays"] = df["date"].map((d - d.groupby(grp).shift(1)).dt.days).values
    return X


def dayahead_matrix(df, with_weather=True):
    parts = [calendar_features(df), load_lag_features(df), same_daytype_lag_features(df)]
    if with_weather:
        parts.append(weather_features(df))
    return pd.concat(parts, axis=1)

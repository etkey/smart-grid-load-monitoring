"""Loading and calendar features."""
import pandas as pd
from . import config as c

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def load_data(path=c.DATA_CSV) -> pd.DataFrame:
    return add_calendar(pd.read_csv(path, parse_dates=[c.TS]))


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by time and add the calendar columns used everywhere (hour, month, day type flags...)."""
    df = df.sort_values(c.TS).reset_index(drop=True)
    df["hour"] = df[c.TS].dt.hour
    df["minute_of_day"] = df[c.TS].dt.hour * 60 + df[c.TS].dt.minute
    df["dayofweek"] = df[c.TS].dt.day_of_week
    df["month"] = df[c.TS].dt.month
    df["date"] = df[c.TS].dt.normalize()
    df["season"] = df["month"].map(SEASONS)
    df["is_workday"] = (df[c.DAYTYPE] == "Weekday").astype(int)
    df["is_working_day"] = df[c.DAYTYPE].isin(["Weekday", "Saturday"]).astype(int)
    return df

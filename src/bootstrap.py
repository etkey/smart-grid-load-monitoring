"""Weekly block bootstrap for test-period uncertainty (used by steps 3B and 3D).

Test records/days are grouped into calendar weeks (Monday start). Each replicate draws as many weeks
as the test period has, with replacement, and every record of a drawn week enters with that week's
multiplicity. Whole weeks are resampled so that the strong autocorrelation inside a week (an overload
event, a heat wave) stays together. Models and thresholds are NOT refitted: they were fixed on the
training period, so the intervals describe test-set sampling uncertainty only.

All methods share the same replicates, so differences between methods are paired.
"""
import numpy as np
import pandas as pd

B = 2000
SEED = 20241
_MONDAY = pd.Timestamp("2024-01-01")   # a Monday


def week_ids(ts) -> np.ndarray:
    return np.asarray((pd.DatetimeIndex(ts) - _MONDAY).days // 7)


class WeekBootstrap:
    def __init__(self, ts, b=B, seed=SEED):
        self.weeks = np.unique(week_ids(ts))
        nw = len(self.weeks)
        rng = np.random.default_rng(seed)
        self.M = rng.multinomial(nw, np.full(nw, 1 / nw), size=b)   # (b, n_weeks) multiplicities

    def pos(self, ts):
        p = np.searchsorted(self.weeks, week_ids(ts))
        return np.clip(p, 0, len(self.weeks) - 1)

    def per_week(self, ts, values=None):
        """Sum of `values` (default 1) per test week, as a vector aligned with self.weeks."""
        ts = pd.DatetimeIndex(ts)
        v = np.ones(len(ts)) if values is None else np.asarray(values, dtype=float)
        return np.bincount(self.pos(ts), weights=v, minlength=len(self.weeks))

    def totals(self, ts, values=None):
        """Replicate totals: (b,) vector."""
        return self.M @ self.per_week(ts, values)

    def record_weights(self, ts):
        """(b, n_records) weights: each record weighted by its week's multiplicity."""
        return self.M[:, self.pos(ts)]


def ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci(samples, level=0.95):
    s = np.asarray(samples, dtype=float)
    s = s[~np.isnan(s)]
    a = (1 - level) / 2 * 100
    return float(np.percentile(s, a)), float(np.percentile(s, 100 - a))


def weighted_ap(y, score, W):
    """Average precision (PR-AUC) for every row of weights W; replicates without a positive -> NaN."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int); score = np.asarray(score, dtype=float)
    out = np.full(len(W), np.nan)
    for i, w in enumerate(W):
        m = w > 0
        if y[m].any():
            out[i] = average_precision_score(y[m], score[m], sample_weight=w[m])
    return out

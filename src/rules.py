"""Physical if-else rules that reproduce the labels.

Overload: line current above the feeder's rated current (40 A).
  Equivalent in power: P > sqrt(3) * V * I_rated * PF / 1000  (≈ 27.7 kW at 400 V, PF≈1).
Transformer fault: voltage collapse. Normal operation stays within -2.82 % .. +3.8 %
  of 400 V; during faults the voltage drops 6–12 %. A -3.5 % threshold separates them.
"""
import numpy as np
import pandas as pd
from . import config as c


def overload_rule(current_a, rated_a=c.RATED_CURRENT):
    """1 if current exceeds the rated current, else 0."""
    return (np.asarray(current_a) > rated_a).astype(int)


def overload_rule_from_power(p_kw, v, pf, rated_a=c.RATED_CURRENT):
    """Same rule expressed with power: P > √3·V·I_rated·PF."""
    limit_kw = np.sqrt(3) * np.asarray(v) * rated_a * np.asarray(pf) / 1000
    return (np.asarray(p_kw) > limit_kw).astype(int)


def fault_rule(voltage_fluct_pct, threshold=c.FAULT_VF_THRESHOLD):
    """1 if the voltage has dropped more than |threshold| % below nominal."""
    return (np.asarray(voltage_fluct_pct) < threshold).astype(int)


def classify_row(current_a, voltage_fluct_pct, rated_a=c.RATED_CURRENT):
    """Plain if-else version, one record at a time (readable for the report)."""
    if voltage_fluct_pct < c.FAULT_VF_THRESHOLD:
        return "TRANSFORMER FAULT"
    elif current_a > rated_a:
        return "OVERLOAD"
    else:
        return "NORMAL"


def compare(rule: np.ndarray, label: pd.Series) -> dict:
    rule = np.asarray(rule)
    lab = np.asarray(label)
    tp = int(((rule == 1) & (lab == 1)).sum())
    tn = int(((rule == 0) & (lab == 0)).sum())
    fp = int(((rule == 1) & (lab == 0)).sum())
    fn = int(((rule == 0) & (lab == 1)).sum())
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "agreement_%": 100 * (tp + tn) / len(lab),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan")}

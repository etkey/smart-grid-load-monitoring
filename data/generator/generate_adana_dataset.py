"""Physics-based regeneration of the Smart Grid Real-Time Load Monitoring Dataset for a site in Adana.

Keeps the original 50,000 timestamps (15-min, 2024-01-01 00:00 .. 2025-06-04 19:45, local time UTC+3)
and the original 16 column names, and rebuilds every value from physical models:
  weather (MGM 1991-2020 normals) -> PV and wind generation
  occupancy + temperature -> load components -> P, Q (with compensation), PF
  grid + local voltage drop (three-phase, 400 V line-to-line) -> V, I
  energy balance -> grid import / export
  rule-based labels, market-like price, day-ahead forecast using past data only.
usage (from the repository root):
    python data/generator/generate_adana_dataset.py data/raw_data.csv
    python data/generator/generate_adana_dataset.py data/raw_data.csv --timestamps data/original_kaggle_dataset.csv
The 50,000 timestamps are built internally (identical to the original file); --timestamps reads them from a file
instead. With seed 20241 the output is byte-identical to data/raw_data.csv.
Model description: final report, Appendix E (Data Generation Model). Requires numpy, pandas and scipy.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

SEED = 20241
rng = np.random.default_rng(SEED)
import argparse
ap = argparse.ArgumentParser(description="Regenerate the Adana smart-grid dataset.")
ap.add_argument("out", help="output CSV path")
ap.add_argument("--timestamps", help="optional CSV with a Timestamp column (default: built internally)")
args = ap.parse_args()
OUT = args.out
if args.timestamps:
    stamps = pd.read_csv(args.timestamps, usecols=["Timestamp"])["Timestamp"]
else:
    stamps = pd.Series(pd.date_range("2024-01-01 00:00:00", periods=50000, freq="15min").strftime("%Y-%m-%d %H:%M:%S"))
ts = pd.to_datetime(stamps)
n = len(ts)
assert (ts.diff().dropna() == pd.Timedelta("15min")).all()

# ---------------------------------------------------------------- site constants
LAT, LON, UTC_OFF = 37.00, 35.32, 3.0      # Adana, Turkey (UTC+3, no daylight saving)
V_NOM = 400.0                               # three-phase LV, line-to-line RMS (230 V line-to-neutral)
PV_KWP, PV_AC_MAX, TILT = 30.0, 27.0, 25.0  # rooftop PV, south-facing
WT_RATED, V_IN, V_R, V_OUT, HUB_FACTOR = 10.0, 3.0, 11.0, 25.0, 1.15   # small turbine, 18 m hub
I_RATED = 40.0                               # rating of the site feeder / main protection (A)

# MGM Adana, 1991-2020 normals (monthly): mean, mean max, mean min temperature, sunshine hours
T_MEAN = np.array([9.5, 10.7, 13.9, 17.7, 22.1, 25.9, 28.6, 29.2, 26.6, 22.4, 15.8, 11.1])
T_MAX = np.array([15.0, 16.6, 19.9, 24.1, 28.4, 31.7, 33.9, 34.9, 33.2, 29.5, 22.6, 16.8])
T_MIN = np.array([5.6, 6.3, 8.9, 12.4, 16.6, 20.8, 24.3, 24.7, 21.4, 16.9, 11.0, 7.3])
SUN_H = np.array([4.3, 5.2, 5.9, 6.9, 8.6, 9.9, 10.1, 9.4, 8.7, 7.2, 5.7, 4.0])
# assumptions (approximate climate values for Adana): relative humidity (%) and 10 m wind speed (m/s)
RH_M = np.array([66, 64, 65, 66, 65, 66, 69, 68, 62, 59, 60, 65])
WIND_M = np.array([2.8, 2.9, 2.9, 2.7, 2.5, 2.6, 2.6, 2.4, 2.2, 2.1, 2.3, 2.7])

MID = np.array([16, 45, 75, 105, 136, 166, 197, 228, 258, 289, 319, 350])


def clim(doy, monthly):
    """Smooth periodic interpolation of monthly normals to day of year."""
    x = np.concatenate([MID - 365, MID, MID + 365])
    y = np.tile(monthly, 3)
    return np.interp(doy, x, y)


def ar1(m, phi, sd, rng):
    """Stationary AR(1) series with marginal standard deviation sd (sd may be an array)."""
    e = rng.standard_normal(m) * np.sqrt(1 - phi ** 2)
    x = np.empty(m); x[0] = rng.standard_normal()
    for k in range(1, m):
        x[k] = phi * x[k - 1] + e[k]
    return x * sd


# ---------------------------------------------------------------- calendar
date = ts.dt.normalize()
day = ((date - date.iloc[0]).dt.days).to_numpy()
nd = day.max() + 1
days = pd.date_range(date.iloc[0], periods=nd, freq="D")
doy_d = days.dayofyear.to_numpy()
h = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
doy = ts.dt.dayofyear.to_numpy()
dow = ts.dt.dayofweek.to_numpy()
HOL = pd.to_datetime([
    "2024-01-01", "2024-04-10", "2024-04-11", "2024-04-12", "2024-04-23", "2024-05-01", "2024-05-19",
    "2024-06-16", "2024-06-17", "2024-06-18", "2024-06-19", "2024-07-15", "2024-08-30", "2024-10-29",
    "2025-01-01", "2025-03-30", "2025-03-31", "2025-04-01", "2025-04-23", "2025-05-01", "2025-05-19"])
is_hol = date.isin(HOL).to_numpy()
daytype = np.where(is_hol, "Holiday", np.where(dow == 6, "Sunday", np.where(dow == 5, "Saturday", "Weekday")))

# ---------------------------------------------------------------- solar geometry
B = np.deg2rad(360 * (doy - 81) / 364)
eot = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)          # minutes
solar_time = h - UTC_OFF + LON / 15 + eot / 60
w = np.deg2rad(15 * (solar_time - 12))
dec = np.deg2rad(23.45 * np.sin(np.deg2rad(360 / 365 * (284 + doy))))
phi = np.deg2rad(LAT); beta = np.deg2rad(TILT)
cosz = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(w)
cosz_p = np.clip(cosz, 0, None)
ghi_cs = np.where(cosz > 0.01, 1098 * cosz_p * np.exp(-0.059 / np.maximum(cosz_p, 0.01)), 0.0)  # Haurwitz
g0 = 1361 * (1 + 0.033 * np.cos(np.deg2rad(360 * doy / 365))) * cosz_p                          # extraterrestrial
cos_inc = np.sin(dec) * np.sin(phi - beta) + np.cos(dec) * np.cos(phi - beta) * np.cos(w)

# daily clearness: mean set from sunshine fraction (Angstrom-Prescott), day-to-day persistence
day_len = 24 / np.pi * np.arccos(-np.tan(phi) * np.tan(np.deg2rad(23.45 * np.sin(np.deg2rad(360 / 365 * (284 + doy_d))))))
s_frac = np.clip(clim(doy_d, SUN_H) / day_len, 0.05, 0.95)
m_clear = np.clip((0.25 + 0.5 * s_frac) / 0.70, 0.3, 0.97)
kappa = 3.5
z = ar1(nd, 0.55, 1.0, rng)
c_day = stats.beta.ppf(stats.norm.cdf(z), m_clear * kappa, (1 - m_clear) * kappa)
c_day = np.clip(c_day, 0.08, 1.0)
cd = c_day[day]
sig = 0.55 * cd * (1 - cd)
k_cloud = np.clip(cd + sig * ar1(n, 0.8, 1.0, rng), 0.05, 1.08)
ghi = ghi_cs * k_cloud
# diffuse fraction (Erbs) and plane-of-array irradiance
kt = np.where(g0 > 5, np.clip(ghi / np.maximum(g0, 1), 0, 1), 0)
fd = np.where(kt <= 0.22, 1 - 0.09 * kt,
              np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
rb = np.where(cosz > 0.08, np.clip(cos_inc, 0, None) / np.maximum(cosz, 0.08), 0)
rb = np.clip(rb, 0, 3)
poa = ghi * ((1 - fd) * rb + fd * (1 + np.cos(beta)) / 2) + ghi * 0.2 * (1 - np.cos(beta)) / 2

# ---------------------------------------------------------------- temperature and humidity
anom_sd = clim(doy_d, np.array([2.3, 2.3, 2.2, 2.1, 1.9, 1.8, 1.8, 1.8, 1.8, 1.8, 2.0, 2.3]))
t_anom_d = ar1(nd, 0.78, 1.0, rng) * anom_sd
t_mean_d = clim(doy_d, T_MEAN) + t_anom_d
amp_d = clim(doy_d, (T_MAX - T_MIN) / 2) * (0.55 + 0.45 * c_day) / (0.55 + 0.45 * m_clear)
xd = np.arange(nd) * 96 + 48                                                   # noon of each day
xi = np.arange(n)
t_mean_i = np.interp(xi, xd, t_mean_d)
amp_i = np.interp(xi, xd, amp_d)
diurnal = np.cos(2 * np.pi * (h - 15) / 24) * 0.9 + 0.1 * np.cos(4 * np.pi * (h - 15) / 24)
temp = t_mean_i + amp_i * diurnal + ar1(n, 0.95, 0.35, rng)
rh = (clim(doy, RH_M) - 2.3 * (temp - t_mean_i) + 14 * (m_clear[day] - cd) + ar1(n, 0.97, 3.0, rng))
rh = np.clip(rh, 12, 98)

# ---------------------------------------------------------------- PV generation
t_cell = temp + 0.03125 * poa
pv = PV_KWP * poa / 1000 * (1 - 0.004 * (t_cell - 25)) * 0.88
pv = np.clip(pv, 0, PV_AC_MAX)
pv[ghi_cs <= 0] = 0.0

# ---------------------------------------------------------------- wind
syn_sd = clim(doy_d, np.array([0.40, 0.40, 0.38, 0.33, 0.28, 0.24, 0.22, 0.22, 0.25, 0.30, 0.35, 0.40]))
syn = np.interp(xi, xd, ar1(nd, 0.6, 1.0, rng) * syn_sd)
A = clim(doy, np.array([0.30, 0.33, 0.40, 0.48, 0.55, 0.60, 0.62, 0.60, 0.55, 0.45, 0.35, 0.30]))
d_wind = 1 + A * np.cos(2 * np.pi * (h - 15) / 24)
intra = ar1(n, 0.93, 0.22, rng)
ws10 = clim(doy, WIND_M) * d_wind * np.exp(syn + intra - (syn_sd[day] ** 2 + 0.22 ** 2) / 2)
ws = np.clip(ws10 * HUB_FACTOR, 0, None)
wind = np.where((ws >= V_IN) & (ws < V_R), WT_RATED * (ws ** 3 - V_IN ** 3) / (V_R ** 3 - V_IN ** 3),
                np.where((ws >= V_R) & (ws < V_OUT), WT_RATED, 0.0))

# ---------------------------------------------------------------- load (small commercial building)
def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0, 1)

wk = daytype == "Weekday"; sat = daytype == "Saturday"
occ = np.where(wk, ramp(h, 7.5, 8.5) * (1 - ramp(h, 17.5, 18.5)), 0.0)
occ = np.where(sat, ramp(h, 7.5, 8.5) * (1 - ramp(h, 12.75, 13.5)), occ)
occ = occ * np.where((h >= 12.5) & (h < 13.5) & wk, 0.85, 1.0)
hvac_on = np.where(wk, ramp(h, 6.75, 7.5) * (1 - ramp(h, 17.75, 18.5)), 0.0)
hvac_on = np.where(sat, ramp(h, 6.75, 7.5) * (1 - ramp(h, 12.75, 13.5)), hvac_on)
busy = np.repeat(rng.normal(1.0, 0.06, nd), 96)[:n]
winter_light = np.isin(ts.dt.month, [11, 12, 1, 2]).astype(float)

p_base = 3.4 + 0.06 * np.clip(temp - 20, 0, None) + ar1(n, 0.9, 0.25, rng)       # fridges, servers, standby
p_occ = (8.5 + 1.0 * winter_light) * occ * busy                                     # lighting, IT, equipment
p_cool = 1.1 * np.clip(temp - 24, 0, None) * hvac_on + 0.15 * np.clip(temp - 28, 0, None) * (1 - hvac_on)
p_heat = 0.9 * np.clip(15 - temp, 0, None) * hvac_on
# workshop machines: 1-3 blocks of 30-90 min on working days
p_mach = np.zeros(n)
for d_ in range(nd):
    base = d_ * 96
    if base >= n or daytype[min(base, n - 1)] not in ("Weekday", "Saturday"):
        continue
    end_h = 17 if daytype[base] == "Weekday" else 12.5
    for _ in range(rng.integers(1, 4)):
        st = rng.uniform(8.5, end_h - 1)
        dur = rng.integers(2, 7)
        k0 = base + int(st * 4)
        p_mach[k0:min(k0 + dur, n)] += rng.uniform(3, 5)
p_occ = np.clip(p_occ + 0.05 * p_occ * ar1(n, 0.85, 1.0, rng), 0, None)
P_load = np.clip(p_base + p_occ + p_cool + p_heat + p_mach, 1.5, None)

# reactive power by component, then static compensation (see below)
tanf = lambda pf: np.tan(np.arccos(pf))
Q_load = (p_base * tanf(0.92) + p_occ * tanf(0.96) + p_cool * tanf(0.86) + p_heat * tanf(0.90) + p_mach * tanf(0.80))
# Static (thyristor-switched) compensation with binary-weighted steps 0.5-1-2-4-8-8 kVAR (0 .. 23.5 kVAR in 0.5 kVAR
# increments), target cos phi = 1. It switches within cycles, so it follows the load; the 15-min residual comes from
# the load changing inside the interval and the measurement error of the reactive power relay (sigma 0.25 kVAR).
# A separate random stream keeps every other column identical to the previous version.
rng_c = np.random.default_rng(SEED + 1)
q_est = Q_load + ar1(n, 0.6, 0.25, rng_c)
comp = 0.5 * np.clip(np.round(q_est / 0.5), 0, 47)
Q = Q_load - comp
S_app = np.sqrt(P_load ** 2 + Q ** 2)
PF = P_load / S_app

# ---------------------------------------------------------------- grid, voltage, current
net = P_load - pv - wind
grid_in = np.clip(net, 0, None)
grid_out = np.clip(-net, 0, None)
g_daily = (0.010 * np.exp(-((h - 4) / 3) ** 2) - 0.012 * np.exp(-((h - 20.5) / 2) ** 2)
           - 0.008 * np.exp(-((h - 15) / 3) ** 2) * np.clip((temp - 30) / 8, 0, 1))
v_grid = V_NOM * (1 + 0.005 + g_daily + ar1(n, 0.97, 0.004, rng) + np.interp(xi, xd, ar1(nd, 0.7, 0.003, rng)))
V = v_grid * (1 - 0.0010 * net) + ar1(n, 0.5, 0.4, rng)

# transformer fault episodes (more likely in heat waves and at high loading): voltage sag 6-12 %
hazard = 8e-5 + 6e-4 * np.clip((temp - 36) / 6, 0, 1) + 3e-4 * (P_load > 0.8 * np.sqrt(3) * V_NOM * I_RATED / 1000 * 0.95)
fault = np.zeros(n, dtype=int)
k = 0
while k < n:
    if rng.random() < hazard[k]:
        dur = int(rng.integers(4, 17)); sag = rng.uniform(0.06, 0.12)
        fault[k:k + dur] = 1
        V[k:k + dur] *= (1 - sag)
        k += dur
    else:
        k += 1
I = P_load * 1000 / (np.sqrt(3) * V * PF)
vfluct = (V - V_NOM) / V_NOM * 100
overload = (I > I_RATED).astype(int)

# ---------------------------------------------------------------- electricity price (market-like, hourly)
hr = ts.dt.hour.to_numpy(); mon = ts.dt.month.to_numpy()
season = clim(doy, np.array([1.00, 0.95, 0.88, 0.85, 0.88, 1.02, 1.12, 1.12, 1.02, 0.95, 0.98, 1.02]))
shape = (0.80 + 0.30 * np.exp(-((hr - 20) / 2.2) ** 2) + 0.12 * np.exp(-((hr - 9) / 2) ** 2)
         - np.where(np.isin(mon, [3, 4, 5, 6]), 0.35, 0.12) * np.exp(-((hr - 13) / 2.2) ** 2))
dayf = np.repeat(np.exp(ar1(nd, 0.7, 0.08, rng)), 96)[:n] * np.where(np.isin(daytype, ["Sunday", "Holiday"]), 0.85, 1.0)
heat = 1 + 0.012 * np.clip(temp - 30, 0, None)
hour_key = ts.dt.floor("h")
price = pd.Series(0.070 * season * shape * dayf * heat).groupby(hour_key.values).transform("first").to_numpy()
price = np.round(np.clip(price, 0.0, 0.095), 4)

# ---------------------------------------------------------------- day-ahead forecast from past data only
Ps = pd.Series(P_load)
lag1, lag7 = Ps.shift(96), Ps.shift(672)
dt_s = pd.Series(daytype)
same1 = dt_s.eq(dt_s.shift(96))
pred = np.where(lag7.notna() & same1, 0.5 * lag1 + 0.5 * lag7, np.where(lag7.notna(), lag7, lag1))

# ---------------------------------------------------------------- assemble
out = pd.DataFrame({
    "Timestamp": stamps,
    "Voltage (V)": np.round(V, 2),
    "Current (A)": np.round(I, 3),
    "Power Consumption (kW)": np.round(P_load, 3),
    "Reactive Power (kVAR)": np.round(Q, 3),
    "Power Factor": np.round(PF, 4),
    "Solar Power (kW)": np.round(pv, 3),
    "Wind Power (kW)": np.round(wind, 3),
    "Grid Supply (kW)": np.round(grid_in, 3),
    "Voltage Fluctuation (%)": np.round(vfluct, 3),
    "Overload Condition": overload,
    "Transformer Fault": fault,
    "Temperature (°C)": np.round(temp, 2),
    "Humidity (%)": np.round(rh, 1),
    "Electricity Price (USD/kWh)": price,
    "Predicted Load (kW)": np.round(pred, 3),
    # added columns
    "Grid Export (kW)": np.round(grid_out, 3),
    "Apparent Power (kVA)": np.round(S_app, 3),
    "Capacitor Compensation (kVAR)": comp,
    "Solar Irradiance GHI (W/m²)": np.round(ghi, 1),
    "Wind Speed at Hub (m/s)": np.round(ws, 2),
    "Day Type": daytype,
})
out.to_csv(OUT, index=False)
print("written", OUT, out.shape)

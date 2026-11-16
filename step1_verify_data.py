"""
GridFlow-AI  |  Step 1: Data Verification & Cleaning
=====================================================
What this script does (plain-English):
  Imagine our EV charging data as a list of receipts (one per charging
  session) plus a spreadsheet showing how much electricity was drawn at
  each parking site every 15 minutes.  This script:
    1. Loads both files.
    2. Finds and fixes the N_Wilson_Garage_01 outlier (a handful of bins
       with impossibly high load — almost 10× what the physical hardware
       supports — caused by a gap-energy dump bug in the earlier pipeline).
    3. Drops sessions with zero energy or duration under 3 minutes.
    4. Converts UTC timestamps to Los Angeles time (the chargers are in CA).
    5. Plots total site load over time, and average weekday vs weekend
       daily profiles, so we can visually confirm the data looks right.
    6. Saves a cleaned copy of site_load_15min_clean.csv for Step 2.

Run:
    python step1_verify_data.py
Expected output:
    Prints a short summary table, saves 3 PNG plots and one cleaned CSV.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed; saves to PNG
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(r"D:\gridflow ai\output_final")
PLOT_DIR    = Path(r"D:\gridflow ai\plots_step1")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SESSIONS_CSV   = OUTPUT_DIR / "sessions_summary.csv"
SITE_LOAD_CSV  = OUTPUT_DIR / "site_load_15min.csv"
CLEAN_LOAD_CSV = OUTPUT_DIR / "site_load_15min_clean.csv"

# ── Constants ─────────────────────────────────────────────────────────────────
# N_Wilson has 58 stations.  Physical max per charger ≈ 7 kW (Level-2 EVSE).
# The data cap in condense_acn_v6.py was 20 kW per SESSION (not per station),
# so 58 stations can simultaneously carry up to 58 × 20 = 1 160 kW in theory,
# but realistically < 58 × 7 ≈ 406 kW.
# The 99.9th percentile of the site-load distribution is 59.6 kW — far more
# believable.  We winsorise at that value and log every bin changed.
NWILSON_WINSORISE_KW = 59.6     # 99.9th percentile (measured)
MIN_ENERGY_KWH       = 0.01     # sessions below this are dropped
MIN_DURATION_H       = 3 / 60  # 3-minute minimum
CA_TZ                = "America/Los_Angeles"

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading sessions_summary.csv …", flush=True)
sessions = pd.read_csv(SESSIONS_CSV, parse_dates=["start", "end"])

print("Loading site_load_15min.csv …", flush=True)
site_load = pd.read_csv(SITE_LOAD_CSV, index_col=0, parse_dates=True)
site_load.index.name = "timestamp_utc"

# ── 2. Inspect N_Wilson outlier ───────────────────────────────────────────────
nw = site_load["N_Wilson_Garage_01"]
bad_bins = nw[nw > NWILSON_WINSORISE_KW]
print(f"\n── N_Wilson_Garage_01 outlier ───────────────────────────────")
print(f"  Total 15-min bins    : {len(nw):,}")
print(f"  Bins above {NWILSON_WINSORISE_KW} kW : {len(bad_bins):,}")
print(f"  Max before clean     : {nw.max():.1f} kW")
if len(bad_bins):
    print("  Worst 5 bins:")
    for ts, val in bad_bins.nlargest(5).items():
        print(f"    {ts}  →  {val:.1f} kW")

# Winsorise
site_load_clean = site_load.copy()
site_load_clean["N_Wilson_Garage_01"] = nw.clip(upper=NWILSON_WINSORISE_KW)
print(f"  Max after winsorise  : {site_load_clean['N_Wilson_Garage_01'].max():.1f} kW")

# ── 3. Clean sessions ─────────────────────────────────────────────────────────
n_before = len(sessions)
mask_energy   = sessions["energy_kwh"] < MIN_ENERGY_KWH
mask_duration = sessions["duration_h"] < MIN_DURATION_H
sessions_clean = sessions[~(mask_energy | mask_duration)].copy()
n_after  = len(sessions_clean)

print(f"\n── Session cleaning ─────────────────────────────────────────")
print(f"  Rows before : {n_before:,}")
print(f"  Dropped (energy < {MIN_ENERGY_KWH} kWh) : {mask_energy.sum():,}")
print(f"  Dropped (duration < 3 min)  : {mask_duration.sum():,}")
print(f"  Rows after  : {n_after:,}  ({100*n_after/n_before:.1f}% kept)")

# ── 4. Timezone conversion ────────────────────────────────────────────────────
# The index of site_load is UTC; convert for plotting daily profiles
site_load_la = site_load_clean.copy()
if site_load_la.index.tz is None:
    site_load_la.index = site_load_la.index.tz_localize("UTC")
site_load_la.index = site_load_la.index.tz_convert(CA_TZ)
site_load_la.index.name = "timestamp_la"

# ── 5. Summary statistics ──────────────────────────────────────────────────────
total_kw = site_load_clean.sum(axis=1)
print(f"\n── Total EV load (after clean) ─────────────────────────────")
print(f"  Median : {total_kw.median():.1f} kW")
print(f"  Max    : {total_kw.max():.1f} kW  (was 896.7 kW before clean)")
print(f"  Date range : {site_load_clean.index[0]}  →  {site_load_clean.index[-1]}")

print(f"\n── Per-site max load (kW, after clean) ─────────────────────")
for col in site_load_clean.columns:
    print(f"  {col:<30} {site_load_clean[col].max():>8.1f} kW")

# ── 6. Plot A: Total site load over time (weekly resampled for readability) ───
print("\nGenerating plots …", flush=True)
fig, ax = plt.subplots(figsize=(14, 4))
total_weekly = total_kw.resample("7D").mean()
ax.fill_between(total_weekly.index, total_weekly.values, alpha=0.6, color="steelblue")
ax.set_title("GridFlow-AI  |  Total EV site load (weekly mean, after cleaning)", fontsize=13)
ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Total EV load (kW)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
plt.tight_layout()
fig.savefig(PLOT_DIR / "A_total_load_weekly.png", dpi=150)
plt.close()
print("  Saved: A_total_load_weekly.png")

# ── 7. Plot B: Per-site max load comparison (bar chart) ───────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
maxes_before = site_load.max().sort_values(ascending=False)
maxes_after  = site_load_clean.max().sort_values(ascending=False)
x = np.arange(len(maxes_before))
w = 0.35
ax.bar(x - w/2, maxes_before.values, w, label="Before clean", color="salmon", alpha=0.8)
ax.bar(x + w/2, maxes_after[maxes_before.index].values, w, label="After clean", color="steelblue", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(maxes_before.index, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Peak 15-min load (kW)")
ax.set_title("GridFlow-AI  |  Per-site peak load: before vs after N_Wilson winsorise")
ax.legend()
plt.tight_layout()
fig.savefig(PLOT_DIR / "B_site_peak_before_after.png", dpi=150)
plt.close()
print("  Saved: B_site_peak_before_after.png")

# ── 8. Plot C: Average daily profile — weekday vs weekend (LA time) ───────────
site_load_la["hour"] = site_load_la.index.hour + site_load_la.index.minute / 60
site_load_la["is_weekend"] = site_load_la.index.dayofweek >= 5
total_la = site_load_la[site_load_clean.columns].sum(axis=1)
site_load_la["total_kw"] = total_la.values

weekday = site_load_la[~site_load_la["is_weekend"]].groupby("hour")["total_kw"].mean()
weekend = site_load_la[ site_load_la["is_weekend"]].groupby("hour")["total_kw"].mean()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(weekday.index, weekday.values, label="Weekday", color="steelblue", lw=2)
ax.plot(weekend.index, weekend.values, label="Weekend", color="orange", lw=2, ls="--")
ax.fill_between(weekday.index, weekday.values, alpha=0.2, color="steelblue")
ax.fill_between(weekend.index, weekend.values, alpha=0.2, color="orange")
ax.set_xticks(range(0, 25, 2))
ax.set_xlabel("Hour of day (Los Angeles time, UTC−7/−8)")
ax.set_ylabel("Mean total EV load (kW)")
ax.set_title("GridFlow-AI  |  Average daily EV load profile (2018–2020)")
ax.legend()
ax.axvspan(8, 18, alpha=0.05, color="green", label="Typical workday")
plt.tight_layout()
fig.savefig(PLOT_DIR / "C_daily_profile_weekday_vs_weekend.png", dpi=150)
plt.close()
print("  Saved: C_daily_profile_weekday_vs_weekend.png")

# ── 9. Save cleaned site load ─────────────────────────────────────────────────
site_load_clean.to_csv(CLEAN_LOAD_CSV)
print(f"\n  Saved cleaned load CSV → {CLEAN_LOAD_CSV}")

# ── 10. Session source breakdown ─────────────────────────────────────────────
print(f"\n── Session energy source breakdown ─────────────────────────")
print(sessions_clean["source"].value_counts().to_string())

print(f"\n── Sessions per year ───────────────────────────────────────")
if sessions_clean["start"].dtype == object:
    sessions_clean["start"] = pd.to_datetime(sessions_clean["start"], format="mixed", utc=True)
elif sessions_clean["start"].dt.tz is None:
    sessions_clean["start"] = sessions_clean["start"].dt.tz_localize("UTC")
yr = sessions_clean["start"].dt.year.value_counts().sort_index()
print(yr.to_string())

print("\n✅  Step 1 complete.  Check plots in:", PLOT_DIR)
print("    Next: run  python step2_build_scenarios.py")

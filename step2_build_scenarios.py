"""
GridFlow-AI  |  Step 2: Build EV Load Scenarios on IEEE 14-Bus System
======================================================================
Plain-English analogy:
  Think of the IEEE 14-bus network as a city water distribution system
  with 14 junctions (buses).  Some junctions have pumps (generators) that
  push pressure in; the rest are taps (loads) that draw it out.
  We want to inject our real EV charging demand at specific taps, at
  different "penetration levels" (how big the EV load is relative to the
  normal city demand).

What this script does:
  1.  Loads the cleaned 15-min EV load time-series (from Step 1).
  2.  Loads the IEEE 14-bus network with pandapower.
  3.  Prints a summary of the network (buses, lines, generators) for the report.
  4.  Maps our 7 ACN sites to 7 load (PQ) buses — documented in a table.
  5.  Builds a normalized base-load daily profile (Californian time axis).
  6.  For each of 4 EV penetration scenarios (5%, 15%, 30%, 50%), computes
      the time-varying P and Q load at each bus for every 15-min step.
  7.  Saves the scenarios as a single Parquet file with a MultiIndex
      (scenario, timestamp) for fast access in Step 3.

Run:
    pip install pandapower  (if not already installed)
    python step2_build_scenarios.py

Expected output:
    Prints network summary + scale factors, saves scenarios_input.parquet
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# ── Dependency check ──────────────────────────────────────────────────────────
try:
    import pandapower as pp
    import pandapower.networks as pn
except ImportError:
    print("pandapower not found. Installing…")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandapower", "-q"])
    import pandapower as pp
    import pandapower.networks as pn

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(r"D:\gridflow ai\output_final")
GRID_DIR    = Path(r"D:\gridflow ai\grid_dataset")
GRID_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_LOAD_CSV     = OUTPUT_DIR / "site_load_15min_clean.csv"
SCENARIOS_PARQUET  = GRID_DIR / "scenarios_input.parquet"

# ── 1. Load cleaned EV site load ──────────────────────────────────────────────
print("Loading site_load_15min_clean.csv …", flush=True)
site_load = pd.read_csv(CLEAN_LOAD_CSV, index_col=0, parse_dates=True)
# Convert to LA time for daily-profile alignment (chargers are in California)
if site_load.index.tz is None:
    site_load.index = site_load.index.tz_localize("UTC")
site_load_la = site_load.tz_convert("America/Los_Angeles")
print(f"  Shape: {site_load.shape}   ({site_load.index[0]} → {site_load.index[-1]})")

# ── 2. Load IEEE 14-bus network ───────────────────────────────────────────────
print("\nLoading IEEE 14-bus network (pandapower) …", flush=True)
net = pn.case14()

print("\n── IEEE 14-Bus Network Summary ─────────────────────────────────────")
print(f"  Buses        : {len(net.bus)}")
print(f"  Lines        : {len(net.line)}")
print(f"  Transformers : {len(net.trafo)}")
print(f"  Generators   : {len(net.gen)}  (PV buses — hold voltage fixed)")
print(f"  Ext. grid    : {len(net.ext_grid)}  (slack bus)")
print(f"  Static loads : {len(net.load)}")

# Print bus table
print("\nBus table:")
bus_info = net.bus[["name","vn_kv","type"]].copy()
bus_info.index.name = "bus_id"
print(bus_info.to_string())

# Print load table
print("\nLoad table (original nominal loads):")
load_info = net.load[["bus","p_mw","q_mvar","name"]].copy()
print(load_info.to_string())

# Total base load
total_p_mw = net.load["p_mw"].sum()
total_q_mvar = net.load["q_mvar"].sum()
print(f"\n  Total base P load : {total_p_mw:.2f} MW")
print(f"  Total base Q load : {total_q_mvar:.2f} MVAr")

# ── 3. Site → Bus mapping ─────────────────────────────────────────────────────
# Strategy: spread the 7 ACN sites across load buses.
# Prefer "weak" buses far from generators (buses 9-14 in the 14-bus model).
# Bus 1 = slack (ext_grid), Buses 2,3,6,8 = PV (generator).
# PQ load buses: 4,5,7,9,10,11,12,13,14.

SITE_BUS_MAP = {
    # ACN site name             bus_id  (0-indexed pandapower internal)
    "California_Garage_01"  : 3,   # Bus 4  — large load, moderately strong
    "California_Garage_02"  : 4,   # Bus 5  — adjacent bus
    "N_Wilson_Garage_01"    : 8,   # Bus 9  — far/weak bus
    "Arroyo_Garage_01"      : 9,   # Bus 10 — JPL, far
    "S_Wilson_Garage_01"    : 11,  # Bus 12 — smaller load bus
    "LIGO_01"               : 12,  # Bus 13 — small research load
    "Parking_Lot_01"        : 13,  # Bus 14 — office lot, terminal bus
}

print("\n── Site → Bus Mapping ───────────────────────────────────────────────")
print(f"  {'ACN Site':<30}  {'Bus ID':>6}  {'V_nom kV':>9}  {'Base P_MW':>10}  {'Type':>6}")
print(f"  {'-'*30}  {'-'*6}  {'-'*9}  {'-'*10}  {'-'*6}")
for site, bus_id in SITE_BUS_MAP.items():
    v_nom = net.bus.loc[bus_id, "vn_kv"]
    # Find any existing load on this bus
    bus_loads = net.load[net.load["bus"] == bus_id]
    base_p = bus_loads["p_mw"].sum() if len(bus_loads) else 0.0
    bus_type = net.bus.loc[bus_id, "type"]
    print(f"  {site:<30}  {bus_id+1:>6}  {v_nom:>9.1f}  {base_p:>10.3f}  {bus_type:>6}")

# ── 4. Build normalized base-load daily profile ───────────────────────────────
# A sinusoidal daily curve peaking at 19:00 LA time (typical commercial peak).
# We multiply the nominal bus loads by this profile to simulate a realistic
# day that is NOT driven by EV alone (avoids the professor's objection).

def base_load_profile(timestamps_la):
    """
    Returns a scalar multiplier in [0.6, 1.0] for each timestamp,
    representing daily load variation relative to the bus nominal loads.
    """
    hour_float = timestamps_la.hour + timestamps_la.minute / 60.0
    # Sinusoid: minimum at 04:00, maximum at 19:00 → shift by 4 h
    angle = 2 * np.pi * (hour_float - 4) / 24
    profile = 0.8 + 0.2 * np.sin(angle)   # range [0.6, 1.0]
    return profile

# ── 5. Penetration scenarios ──────────────────────────────────────────────────
# EV total clean max ≈ 351 kW = 0.351 MW.
# Base load = 259 MW.
# For 5% penetration: EV peak = 0.05 × 259 = 12.95 MW → k = 12.95 / 0.000351 ≈ 36.9
# (we scale the kW values, not the MW; division by 1000 converts kW → MW)

EV_MAX_KW  = site_load.sum(axis=1).max()   # after cleaning: ≈ 351 kW
PENETRATIONS = [0.05, 0.15, 0.30, 0.50]   # fraction of base load

print("\n── EV Penetration Scenarios ──────────────────────────────────────────")
print(f"  Base load     : {total_p_mw:.2f} MW")
print(f"  EV site max   : {EV_MAX_KW:.1f} kW  (after N_Wilson winsorise)")
print(f"\n  {'Scenario':>10}  {'EV target MW':>13}  {'Scale factor k':>14}")
print(f"  {'-'*10}  {'-'*13}  {'-'*14}")
scale_factors = {}
for pct in PENETRATIONS:
    target_mw = pct * total_p_mw
    k = (target_mw * 1000) / EV_MAX_KW   # kW → MW: divide by 1000 later
    scale_factors[pct] = k
    print(f"  {pct*100:>9.0f}%  {target_mw:>13.2f}  {k:>14.4f}")

# ── 6. Build scenario input DataFrame ────────────────────────────────────────
# For each scenario × timestamp, we need P_mw and Q_mvar at each bus.
# Power factor for EV chargers: assumed 0.95 (cos φ = 0.95 → Q = P × tan(arccos(0.95)))
EV_POWER_FACTOR = 0.95
EV_TAN_PHI      = np.tan(np.arccos(EV_POWER_FACTOR))   # ≈ 0.3287

print("\nBuilding scenario input table …", flush=True)

# Align timestamps — use the full UTC index from site_load
ts_utc = site_load.index
ts_la  = site_load_la.index
base_multiplier = pd.Series(base_load_profile(ts_la), index=ts_utc)

records = []

for pct in PENETRATIONS:
    k = scale_factors[pct]
    label = f"{int(pct*100)}pct"

    for bus_idx, (site, bus_id) in enumerate(SITE_BUS_MAP.items()):
        # EV load at this site, scaled to MW
        ev_kw   = site_load[site]           # kW, shape (T,)
        ev_mw   = ev_kw * k / 1000.0       # MW

        # Base load at this bus (nominal × daily profile)
        bus_loads = net.load[net.load["bus"] == bus_id]
        base_p_nom = bus_loads["p_mw"].sum() if len(bus_loads) else 0.0
        base_q_nom = bus_loads["q_mvar"].sum() if len(bus_loads) else 0.0

        p_base = base_p_nom * base_multiplier   # time-varying base
        q_base = base_q_nom * base_multiplier

        # Total load = base + EV
        p_total = p_base + ev_mw
        q_total = q_base + ev_mw * EV_TAN_PHI

        df_site = pd.DataFrame({
            "scenario"  : label,
            "bus_id"    : bus_id,
            "site"      : site,
            "p_mw"      : p_total.values,
            "q_mvar"    : q_total.values,
            "ev_mw"     : ev_mw.values,
            "base_p_mw" : p_base.values,
        }, index=ts_utc)
        records.append(df_site)

    print(f"  Scenario {label} done.")

scenarios_df = pd.concat(records)
scenarios_df.index.name = "timestamp"

print(f"\n  Scenario table shape: {scenarios_df.shape}")
print(f"  Scenarios: {scenarios_df['scenario'].unique().tolist()}")
print(f"  Buses covered: {sorted(scenarios_df['bus_id'].unique().tolist())}")

# ── 7. Save ───────────────────────────────────────────────────────────────────
scenarios_df.to_parquet(SCENARIOS_PARQUET)
print(f"\n  Saved → {SCENARIOS_PARQUET}")

# Quick sanity check — print peak P per scenario
print("\n── Peak total EV+base P load per scenario (MW) ──────────────────────")
for label, grp in scenarios_df.groupby("scenario"):
    bus_sums = grp.groupby(grp.index)["p_mw"].sum()
    print(f"  {label:>6}  median {bus_sums.median():.2f} MW  |  max {bus_sums.max():.2f} MW")

print(f"\nDone.  Network object saved for reuse in Step 3.")
print("Next: run  python step3_run_powerflow.py")

# Save net to a pickle so Step 3 can reuse it without rebuilding
import pickle
with open(GRID_DIR / "net_case14.pkl", "wb") as f:
    pickle.dump(net, f)
print(f"  pandapower net saved → {GRID_DIR / 'net_case14.pkl'}")

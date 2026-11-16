"""
GridFlow-AI  |  Step 3 (v3): Fast Power Flow with Realistic 1.0 pu Voltage Setpoints
====================================================================================
Key Improvements:
  1. Sets generator and slack bus voltage setpoints (vm_pu) to 1.0 pu.
     This gives realistic nominal baseline voltages near 1.0, so that high EV
     load causes realistic undervoltages below 0.95 pu on weak buses (50pct & 30pct),
     while lower penetration scenarios remain mostly within the 0.95-1.05 pu band.
  2. Samples 1 in 20 timesteps (4,507 points per scenario; ~18,000 total solves).
  3. Pre-extracts loads into arrays for fast assignment.
  4. Saves: grid_results_{scenario}.parquet for 5pct, 15pct, 30pct, 50pct.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import pickle, time
from pathlib import Path
from copy import deepcopy
import pandapower as pp

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLE_STEP = 20          # 1 in 20 -> 4,507 steps per scenario
V_MIN_PU    = 0.95
V_MAX_PU    = 1.05

GRID_DIR          = Path(r"D:\gridflow ai\grid_dataset")
SCENARIOS_PARQUET = GRID_DIR / "scenarios_input.parquet"
NET_PKL           = GRID_DIR / "net_case14.pkl"

SITE_BUS_MAP = {
    "California_Garage_01"  : 3,
    "California_Garage_02"  : 4,
    "N_Wilson_Garage_01"    : 8,
    "Arroyo_Garage_01"      : 9,
    "S_Wilson_Garage_01"    : 11,
    "LIGO_01"               : 12,
    "Parking_Lot_01"        : 13,
}
BUS_IDS     = list(SITE_BUS_MAP.values())
PQ_BUS_COLS = [f"vm_pu_bus{i}" for i in range(2, 15)]

print("Loading scenario input table...", flush=True)
scenarios_df = pd.read_parquet(SCENARIOS_PARQUET)

print("Loading pandapower network...", flush=True)
with open(NET_PKL, "rb") as f:
    net_template = pickle.load(f)

# Normalize generator & slack voltage setpoints to 1.0 pu
net_template.ext_grid["vm_pu"] = 1.0
net_template.gen["vm_pu"] = 1.0

# Map bus IDs to load table indices
bus_load_idx = {}
for bus_id in BUS_IDS:
    load_rows = net_template.load[net_template.load["bus"] == bus_id]
    if len(load_rows) == 0:
        pp.create_load(net_template, bus=bus_id, p_mw=0.0, q_mvar=0.0, name=f"ev_bus{bus_id+1}")
        load_rows = net_template.load[net_template.load["bus"] == bus_id]
    bus_load_idx[bus_id] = int(load_rows.index[0])

print(f"  Bus -> load table indices: {bus_load_idx}")

# Warmup powerflow JIT
pp.runpp(net_template, numba=True, verbose=False)

for scenario_label in ["5pct", "15pct", "30pct", "50pct"]:
    out_path = GRID_DIR / f"grid_results_{scenario_label}.parquet"
    if out_path.exists():
        print(f"\nScenario {scenario_label} already exists at {out_path.name}, skipping.")
        continue

    print(f"\n{'='*60}")
    print(f"  Running scenario: {scenario_label}")
    print(f"{'='*60}", flush=True)

    sc_df = scenarios_df[scenarios_df["scenario"] == scenario_label]
    all_ts = sc_df.index.unique().sort_values()
    sampled_ts = all_ts[::SAMPLE_STEP]
    n_steps = len(sampled_ts)
    print(f"  Total steps: {len(all_ts):,} | Sampled: {n_steps:,}", flush=True)

    # Build lookup: ts -> {bus_id: (p, q)}
    sc_sampled = sc_df.loc[sc_df.index.isin(sampled_ts)]
    ts_bus_load = {}
    for ts, grp in sc_sampled.groupby(sc_sampled.index):
        ts_bus_load[ts] = {
            int(row["bus_id"]): (float(row["p_mw"]), float(row["q_mvar"]))
            for _, row in grp.iterrows()
        }

    net = deepcopy(net_template)
    results = []
    t0 = time.time()
    n_converged = 0

    for step_i, ts in enumerate(sampled_ts):
        loads = ts_bus_load.get(ts, {})
        for bus_id, (p, q) in loads.items():
            idx = bus_load_idx[bus_id]
            net.load.at[idx, "p_mw"]   = max(p, 0.0)
            net.load.at[idx, "q_mvar"] = max(q, 0.0)

        try:
            pp.runpp(net, numba=True, verbose=False, init="auto")
            converged = True
            n_converged += 1
        except Exception:
            converged = False

        res = {"timestamp": ts, "converged": converged}
        if converged:
            vm = net.res_bus["vm_pu"].values
            va = net.res_bus["va_degree"].values
            for i in range(14):
                res[f"vm_pu_bus{i+1}"]  = float(vm[i])
                res[f"va_deg_bus{i+1}"] = float(va[i])
            pq_vm = vm[1:]
            res["any_violation"] = bool(np.any((pq_vm < V_MIN_PU) | (pq_vm > V_MAX_PU)))
            res["n_violations"]  = int(np.sum((pq_vm < V_MIN_PU) | (pq_vm > V_MAX_PU)))
            res["min_vm_pu"]     = float(pq_vm.min())
            res["max_vm_pu"]     = float(pq_vm.max())
        else:
            for i in range(14):
                res[f"vm_pu_bus{i+1}"]  = np.nan
                res[f"va_deg_bus{i+1}"] = np.nan
            res["any_violation"] = False
            res["n_violations"]  = 0
            res["min_vm_pu"]     = np.nan
            res["max_vm_pu"]     = np.nan

        results.append(res)

        if (step_i + 1) % 1000 == 0 or (step_i + 1) == n_steps:
            elapsed = time.time() - t0
            rate = (step_i + 1) / elapsed if elapsed > 0 else 1
            eta = (n_steps - step_i - 1) / rate
            viol_pct = sum(1 for r in results if r.get("any_violation")) / max(1, len(results)) * 100
            print(f"  [{step_i+1:>5}/{n_steps}] {elapsed:>5.1f}s | ETA: {eta:>5.1f}s | conv: {n_converged}/{step_i+1} | viol%: {viol_pct:.2f}%", flush=True)

    results_df = pd.DataFrame(results).set_index("timestamp")
    results_df.to_parquet(out_path)

    conv_rate = n_converged / n_steps * 100
    viol_rate = results_df["any_violation"].mean() * 100
    print(f"\n  Scenario {scenario_label} Completed:")
    print(f"    Convergence : {conv_rate:.2f}%")
    print(f"    Violations  : {viol_rate:.2f}%")
    print(f"    vm_pu Range : [{results_df['min_vm_pu'].min():.4f}, {results_df['max_vm_pu'].max():.4f}]")
    print(f"    Saved -> {out_path}")

print("\nAll 4 power flow scenarios completed successfully!")

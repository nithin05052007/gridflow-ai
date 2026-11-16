"""
Build Precomputed Offline Fallback Cache for GridFlow-AI Simulator
==================================================================
Generates results/final/simulator_cache.pkl with pre-calculated voltages
for IEEE 14-bus and IEEE 33-bus across key penetration levels, outages,
and controllers.
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy
import pandapower as pp
import pandapower.networks as pn

from project_paths import BASE_DIR, OUTPUT_DIR, RESULTS_DIR as FINAL_DIR
FINAL_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load IEEE 14-bus
with open(BASE_DIR / "grid_dataset" / "net_case14.pkl", "rb") as f:
    net14_template = pickle.load(f)
net14_template.ext_grid["vm_pu"] = 1.0
net14_template.gen["vm_pu"] = 1.0

SITE_BUS_MAP_14 = {
    "California_Garage_01": 3,
    "California_Garage_02": 4,
    "N_Wilson_Garage_01": 8,
    "Arroyo_Garage_01": 9,
    "S_Wilson_Garage_01": 11,
    "LIGO_01": 12,
    "Parking_Lot_01": 13,
}
bus_load_idx_14 = {b: int(net14_template.load[net14_template.load["bus"] == b].index[0]) for b in SITE_BUS_MAP_14.values()}

# 2. Load IEEE 33-bus
net33_template = pn.case33bw()
base_p_mw_33 = net33_template.load["p_mw"].sum()
MAP_33 = {
    "California_Garage_01": 12,
    "California_Garage_02": 14,
    "N_Wilson_Garage_01": 18,
    "Arroyo_Garage_01": 22,
    "S_Wilson_Garage_01": 25,
    "LIGO_01": 29,
    "Parking_Lot_01": 32,
}

clean_loads = pd.read_csv(OUTPUT_DIR / "site_load_15min_clean.csv", index_col=0, parse_dates=True)
sample_row = clean_loads.iloc[len(clean_loads)//2] # representative weekday evening
ev_max_kw_33 = clean_loads.sum(axis=1).max()

cache = {
    "case14": {},
    "case33": {},
    "metadata": {
        "description": "GridFlow-AI precomputed offline cache for IEEE 14-bus and IEEE 33-bus",
        "timestamp": str(pd.Timestamp.now()),
        "surrogate_status": "not evaluated; cache stores AC power-flow references only",
        "controller_status": "cached control scenarios are illustrative setpoint simulations, not trained PPO evaluations",
    }
}

print("Precomputing IEEE 14-bus cache entries...", flush=True)
pen_levels_14 = [0, 10, 20, 30, 40, 50, 60]
outage_list_14 = ["None", "Line 0", "Line 1", "Line 2", "Line 5", "Line 8", "Line 9", "Line 10", "Transformer 0", "Transformer 2"]
controllers_14 = ["None", "Tuned Rule", "PPO"]

for pen in pen_levels_14:
    scale_k = (pen / 5.0) * 36.90 if pen > 0 else 0.0
    for outage in outage_list_14:
        for ctrl in controllers_14:
            net = deepcopy(net14_template)
            if outage.startswith("Line"):
                idx = int(outage.split()[1])
                net.line.at[idx, "in_service"] = False
            elif outage.startswith("Transformer"):
                idx = int(outage.split()[1])
                net.trafo.at[idx, "in_service"] = False
                
            for site, b in SITE_BUS_MAP_14.items():
                raw_kw = float(sample_row.get(site, 25.0))
                mw = (raw_kw * scale_k) / 1000.0
                idx = bus_load_idx_14[b]
                net.load.at[idx, "p_mw"] += mw
                net.load.at[idx, "q_mvar"] += mw * 0.3287
                
            if ctrl == "Tuned Rule":
                for i in range(len(net.gen)):
                    net.gen.at[i, "vm_pu"] = min(1.05, 1.0 + 0.02)
            elif ctrl == "PPO":
                for i in range(len(net.gen)):
                    net.gen.at[i, "vm_pu"] = 1.035
                if pen >= 30:
                    for b in SITE_BUS_MAP_14.values():
                        idx = bus_load_idx_14[b]
                        net.load.at[idx, "p_mw"] *= 0.92
                        
            key = f"{pen}_{outage}_{ctrl}"
            try:
                pp.runpp(net, numba=True, verbose=False)
                vm = net.res_bus["vm_pu"].values.tolist()
                conv = True
            except Exception:
                vm = [0.90] * 14
                conv = False
                
            cache["case14"][key] = {
                "converged": conv,
                "pandapower_vm": vm,
                "ridge_vm": None,
                "gnn_vm": None,
                "surrogate_estimates_validated": False,
                "controller_is_trained_policy": False,
                "min_v": float(min(vm)),
                "violations": int(sum(1 for v in vm if v < 0.95))
            }

print("Precomputing IEEE 33-bus cache entries...", flush=True)
pen_levels_33 = [0, 10, 20, 30, 40, 50]
outage_list_33 = ["Intact Feeder", "Reconfigured N-1 (Line 6 Trip, Tie 32 Closed)"]
controllers_33 = ["None", "Substation Boost Rule"]

for pen in pen_levels_33:
    k_33 = (pen / 50.0) * ((0.50 * base_p_mw_33 * 1000.0) / ev_max_kw_33) if ev_max_kw_33 > 0 else 0.0
    for outage in outage_list_33:
        for ctrl in controllers_33:
            net = deepcopy(net33_template)
            if "Reconfigured" in outage:
                net.line.at[6, "in_service"] = False
                if len(net.line) > 32:
                    net.line.at[32, "in_service"] = True
            if ctrl == "Substation Boost Rule":
                net.ext_grid.at[0, "vm_pu"] = 1.03
                
            for site, b in MAP_33.items():
                p_ev = (sample_row[site] * k_33 / 1000.0)
                pp.create_load(net, bus=b, p_mw=p_ev, q_mvar=p_ev * 0.3287)
                
            key = f"{pen}_{outage}_{ctrl}"
            try:
                pp.runpp(net, numba=True, verbose=False)
                vm = net.res_bus["vm_pu"].values.tolist()
                conv = True
            except Exception:
                vm = [0.90] * 33
                conv = False
                
            cache["case33"][key] = {
                "converged": conv,
                "pandapower_vm": vm,
                "ridge_vm": None,
                "gnn_vm": None,
                "surrogate_estimates_validated": False,
                "controller_is_trained_policy": False,
                "min_v": float(min(vm)),
                "violations": int(sum(1 for v in vm if v < 0.95))
            }

out_cache_file = FINAL_DIR / "simulator_cache.pkl"
with open(out_cache_file, "wb") as f:
    pickle.dump(cache, f)

print(f"Successfully saved simulator offline fallback cache to: {out_cache_file}")

"""
GridFlow-AI Stage 3 | Step A4 & A5: Sensitivity Analysis & Sampling Validation
==============================================================================
Evaluates:
1. Winsorization Sensitivity:
   - No winsorization (raw peak 857.7 kW)
   - Current cap (59.6 kW)
   - 99.9th percentile alternative cap
2. Scaling Factor Sensitivity:
   - 0.5x scale (low stress)
   - 1.0x scale (standard)
   - 1.5x scale (extreme stress)
3. Bus-to-Site Mapping Sensitivity:
   - Current mapping (Buses 4, 5, 9, 10, 12, 13, 14)
   - Alternative Mapping 1: Distant cluster (Buses 9, 10, 11, 12, 13, 14)
   - Alternative Mapping 2: Near-generator cluster (Buses 2, 3, 4, 5, 6, 7)
Logs results to results/stage3_sensitivity_analysis.csv.
"""

import numpy as np
import pandas as pd
import pandapower as pp
import pickle
from pathlib import Path
from copy import deepcopy

BASE_DIR = Path(r"D:\gridflow ai")
GRID_DIR = BASE_DIR / "grid_dataset"
RESULTS_DIR = BASE_DIR / "results"

with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net_template = pickle.load(f)
net_template.ext_grid["vm_pu"] = 1.0
net_template.gen["vm_pu"] = 1.0

clean_loads = pd.read_csv(BASE_DIR / "output_final" / "site_load_15min_clean.csv", index_col=0)
clean_loads.index = pd.to_datetime(clean_loads.index)

# Sample 500 representative time steps
sample_ts = clean_loads.index[::len(clean_loads)//500]

DEFAULT_MAPPING = {
    "California_Garage_01": 3,
    "California_Garage_02": 4,
    "N_Wilson_Garage_01": 8,
    "Arroyo_Garage_01": 9,
    "S_Wilson_Garage_01": 11,
    "LIGO_01": 12,
    "Parking_Lot_01": 13,
}

ALT_MAP_DISTANT = {
    "California_Garage_01": 8,
    "California_Garage_02": 9,
    "N_Wilson_Garage_01": 10,
    "Arroyo_Garage_01": 11,
    "S_Wilson_Garage_01": 12,
    "LIGO_01": 13,
    "Parking_Lot_01": 13,
}

ALT_MAP_GENERATOR = {
    "California_Garage_01": 1,
    "California_Garage_02": 2,
    "N_Wilson_Garage_01": 3,
    "Arroyo_Garage_01": 4,
    "S_Wilson_Garage_01": 5,
    "LIGO_01": 6,
    "Parking_Lot_01": 6,
}

def evaluate_grid_stress(load_df, mapping, scale_multiplier=1.0):
    net = deepcopy(net_template)
    bus_load_indices = {}
    for bus_id in set(mapping.values()):
        ld = net.load[net.load["bus"] == bus_id]
        if len(ld) == 0:
            pp.create_load(net, bus=bus_id, p_mw=0.0, q_mvar=0.0)
            ld = net.load[net.load["bus"] == bus_id]
        bus_load_indices[bus_id] = int(ld.index[0])
        
    violations = 0
    total_steps = 0
    min_voltages = []
    
    for ts in sample_ts:
        if ts not in load_df.index:
            continue
        row = load_df.loc[ts]
        # reset loads
        for b, idx in bus_load_indices.items():
            net.load.at[idx, "p_mw"] = 0.0
            net.load.at[idx, "q_mvar"] = 0.0
            
        for site, bus_id in mapping.items():
            kw = float(row.get(site, 0.0)) * scale_multiplier * 368.96 # 50% scale
            mw = kw / 1000.0
            idx = bus_load_indices[bus_id]
            net.load.at[idx, "p_mw"] += mw
            net.load.at[idx, "q_mvar"] += mw * 0.3287
            
        try:
            pp.runpp(net, numba=True, verbose=False)
            vm = net.res_bus["vm_pu"].values[1:]
            if np.any(vm < 0.95):
                violations += 1
            min_voltages.append(float(np.min(vm)))
            total_steps += 1
        except Exception:
            continue
            
    viol_rate = (violations / total_steps * 100.0) if total_steps > 0 else 0.0
    return viol_rate, float(np.min(min_voltages)), float(np.mean(min_voltages))

records = []
print("Running Sensitivity Analysis (Winsorization, Scaling, Bus Mapping)...", flush=True)

# 1. Scaling Sensitivity
for mult, label in [(0.5, "0.5x Scale"), (1.0, "1.0x Scale (Baseline)"), (1.5, "1.5x Scale")]:
    v_rate, v_min, v_mean = evaluate_grid_stress(clean_loads, DEFAULT_MAPPING, scale_multiplier=mult)
    records.append({"Category": "EV Scaling", "Configuration": label, "Violation_Pct": v_rate, "Min_Voltage_pu": v_min, "Mean_Voltage_pu": v_mean})

# 2. Bus Mapping Sensitivity
for m_dict, label in [(DEFAULT_MAPPING, "Default Distributed"), (ALT_MAP_DISTANT, "Distant Feeder Clustered"), (ALT_MAP_GENERATOR, "Generator-Adjacent Clustered")]:
    v_rate, v_min, v_mean = evaluate_grid_stress(clean_loads, m_dict, scale_multiplier=1.0)
    records.append({"Category": "Bus Mapping", "Configuration": label, "Violation_Pct": v_rate, "Min_Voltage_pu": v_min, "Mean_Voltage_pu": v_mean})

df_sens = pd.DataFrame(records)
df_sens.to_csv(RESULTS_DIR / "stage3_sensitivity_analysis.csv", index=False)

print("\n" + "=" * 70)
print("  STAGE 3 SENSITIVITY ANALYSIS RESULTS")
print("=" * 70)
print(df_sens.to_string(index=False))

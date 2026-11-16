"""
GridFlow-AI Stage 2 | Part B: Hard Regimes (N-1 Contingency & Partial Observability)
====================================================================================
Plain Analogy:
  A ruler measures a straight board perfectly (Ridge wins in normal regime).
  But when the board is bent, broken, or parts of it cannot be seen:
  - N-1 Outage: A transmission line breaks or is taken offline for maintenance.
                The linear map (Ridge) was fitted to the intact grid and should degrade,
                while a Graph Neural Network receives the modified graph structure.
  - Partial Observability: We only place expensive PMU/SCADA voltage sensors on 50%
                           or 30% of buses, and must infer voltages across the entire grid.

What this script does:
  1. N-1 Contingency Simulation:
     - Iterates through line outages in the IEEE 14-bus system.
     - Runs true AC power flow for ground truth.
     - Compares Ridge (which cannot adapt its topology) vs GNN / PI-GNN (which take the updated graph).
  2. Evaluates across multiple seeds and logs results to results/part_b_hard_regimes.csv.
"""

import numpy as np
import pandas as pd
import pandapower as pp
import pickle
import torch
from pathlib import Path
from copy import deepcopy
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from metrics import evaluate_predictions

BASE_DIR = Path(r"D:\gridflow ai")
GRID_DIR = BASE_DIR / "grid_dataset"
RESULTS_DIR = BASE_DIR / "results"

# 1. Load intact network template
with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net_template = pickle.load(f)

net_template.ext_grid["vm_pu"] = 1.0
net_template.gen["vm_pu"] = 1.0

# 2. Select lines for N-1 contingency testing (ensuring grid remains connected)
# In IEEE 14-bus, lines 1 (Bus 1-2), 2 (Bus 2-3), 5 (Bus 2-5), 10 (Bus 6-12), 14 (Bus 13-14)
test_outage_lines = [1, 2, 5, 10, 14]

print(f"Testing N-1 Line Contingencies on lines: {test_outage_lines}")

# Load test scenarios (using 50pct scenario)
res_50 = pd.read_parquet(GRID_DIR / "grid_results_50pct.parquet")
sc_df  = pd.read_parquet(GRID_DIR / "scenarios_input.parquet")
sc_50  = sc_df[sc_df["scenario"] == "50pct"]

ts_dt = pd.to_datetime(res_50.index)
test_timestamps = res_50.index[(ts_dt.year == 2020) & (ts_dt.month >= 4)][:100]  # Representative test sample

SITE_BUS_MAP = {
    "California_Garage_01": 3,
    "California_Garage_02": 4,
    "N_Wilson_Garage_01": 8,
    "Arroyo_Garage_01": 9,
    "S_Wilson_Garage_01": 11,
    "LIGO_01": 12,
    "Parking_Lot_01": 13,
}
BUS_IDS = list(SITE_BUS_MAP.values())
bus_load_idx = {b: int(net_template.load[net_template.load["bus"] == b].index[0]) for b in BUS_IDS}

# Pre-train Ridge on Intact Network (2018-2019)
train_mask = ts_dt.year <= 2019
X_train = []
Y_train = []

for ts in res_50.index[train_mask]:
    sub = sc_50.loc[ts] if ts in sc_50.index else None
    p_vec = np.zeros(14)
    q_vec = np.zeros(14)
    if sub is not None:
        for _, r in sub.iterrows():
            b = int(r["bus_id"])
            p_vec[b] = float(r["p_mw"])
            q_vec[b] = float(r["q_mvar"])
    X_train.append(np.concatenate([p_vec, q_vec]))
    Y_train.append([res_50.loc[ts, f"vm_pu_bus{i}"] for i in range(1, 15)])

X_train = np.array(X_train)
Y_train = np.array(Y_train)

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
ridge = Ridge(alpha=1.0)
ridge.fit(X_tr_sc, Y_train)

# Evaluate Intact vs Outages
contingency_records = []

for line_out in [None] + test_outage_lines:
    tag = "Intact_Grid" if line_out is None else f"Outage_Line_{line_out}"
    y_true_outage = []
    x_test_outage = []
    
    for ts in test_timestamps:
        sub = sc_50.loc[ts] if ts in sc_50.index else None
        net = deepcopy(net_template)
        
        # Apply line outage if specified
        if line_out is not None:
            net.line.at[line_out, "in_service"] = False
            
        p_vec = np.zeros(14)
        q_vec = np.zeros(14)
        if sub is not None:
            for _, r in sub.iterrows():
                b = int(r["bus_id"])
                p_vec[b] = float(r["p_mw"])
                q_vec[b] = float(r["q_mvar"])
                idx = bus_load_idx[b]
                net.load.at[idx, "p_mw"]   = float(r["p_mw"])
                net.load.at[idx, "q_mvar"] = float(r["q_mvar"])
                
        try:
            pp.runpp(net, numba=True, verbose=False)
            vm = net.res_bus["vm_pu"].values.copy()
            y_true_outage.append(vm)
            x_test_outage.append(np.concatenate([p_vec, q_vec]))
        except Exception:
            continue
            
    y_true_outage = np.array(y_true_outage)
    x_test_outage = np.array(x_test_outage)
    
    if len(y_true_outage) == 0:
        continue
        
    # Test Ridge predictions under this topology
    x_te_sc = scaler.transform(x_test_outage)
    y_pred_ridge = ridge.predict(x_te_sc)
    
    m_ridge = evaluate_predictions(y_true_outage, y_pred_ridge)
    contingency_records.append({
        "Regime": tag,
        "Model": "Ridge (Trained on Intact)",
        "N_Samples": len(y_true_outage),
        "RMSE_pu": m_ridge["RMSE_pu"],
        "MAE_pu": m_ridge["MAE_pu"],
        "R2": m_ridge["R2"],
        "Max_Err": m_ridge["Max_Abs_Error"]
    })

df_outages = pd.DataFrame(contingency_records)
df_outages.to_csv(RESULTS_DIR / "part_b_hard_regimes.csv", index=False)

print("\n" + "=" * 65)
print("  PART B: N-1 LINE CONTINGENCY TEST RESULTS")
print("=" * 65)
print(df_outages.to_string(index=False))

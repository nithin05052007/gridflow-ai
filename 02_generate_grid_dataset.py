import os
import torch
import pandas as pd
import numpy as np
import pandapower as pp
import pandapower.networks as pn
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# 1. Load Cleaned EV Load Data
data_path = r"D:\GridFlow_Project\acn_grid_load_profile.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Missing dataset at {data_path}. Run Phase 1 first.")

df_ev = pd.read_csv(data_path)
ev_power_mw = df_ev['power_kw'].values / 1000.0  # Convert kW to MW

# 2. Initialize Network & Extract Branch Impedances
net = pn.case14()

# Construct Bidirectional Edge Index and Attributes (R, X)
from_buses = list(net.line.from_bus.values) + list(net.trafo.hv_bus.values)
to_buses = list(net.line.to_bus.values) + list(net.trafo.lv_bus.values)

# Calculate resistance (R) and reactance (X)
line_r = list(net.line.r_ohm_per_km * net.line.length_km) + [0.0] * len(net.trafo)
line_x = list(net.line.x_ohm_per_km * net.line.length_km) + list(net.trafo.sn_mva / 100.0)

# Make bidirectional
edges_from = from_buses + to_buses
edges_to = to_buses + from_buses
edge_index = torch.tensor([edges_from, edges_to], dtype=torch.long)

edge_features = np.array(list(zip(line_r, line_x)) * 2)
scaler_e = StandardScaler()
edge_attr = torch.tensor(scaler_e.fit_transform(edge_features), dtype=torch.float)

# Save original base loads
base_p_mw = net.load.p_mw.copy()

# 3. Time-Series AC Power Flow Simulation
data_list = []
print("Generating graph snapshot dataset...")

for t_idx, ev_p in enumerate(tqdm(ev_power_mw)):
    # Inject EV active power demand on Bus 2 and Bus 3
    net.load.loc[net.load.bus == 2, 'p_mw'] = base_p_mw[net.load.bus == 2] + (ev_p * 0.6)
    net.load.loc[net.load.bus == 3, 'p_mw'] = base_p_mw[net.load.bus == 3] + (ev_p * 0.4)

    # Add minor random background load variations (+/- 3%)
    noise = np.random.normal(1.0, 0.03, size=len(net.load))
    net.load['p_mw'] *= noise

    try:
        pp.runpp(net, algorithm='nr', max_iteration=20)
    except Exception:
        continue  # Skip non-convergent power flows

    # Node Features [14, 4]: P_load, Q_load, P_gen, Q_gen
    p_load = np.zeros(14)
    q_load = np.zeros(14)
    for _, row in net.load.iterrows():
        p_load[int(row.bus)] += row.p_mw
        q_load[int(row.bus)] += row.q_mvar

    p_gen = np.zeros(14)
    q_gen = np.zeros(14)
    for _, row in net.gen.iterrows():
        p_gen[int(row.bus)] += row.p_mw
        q_gen[int(row.bus)] += row.q_mvar
    if len(net.res_ext_grid) > 0:
        p_gen[0] += net.res_ext_grid.p_mw.values[0]
        q_gen[0] += net.res_ext_grid.q_mvar.values[0]

    X_node = torch.tensor(np.column_stack([p_load, q_load, p_gen, q_gen]), dtype=torch.float)
    Y_target = torch.tensor(net.res_bus.vm_pu.values, dtype=torch.float).unsqueeze(1)

    graph_snapshot = Data(x=X_node, edge_index=edge_index, edge_attr=edge_attr, y=Y_target)
    data_list.append(graph_snapshot)

# 4. Save Dataset
output_pt = r"D:\GridFlow_Project\grid_snapshots.pt"
torch.save(data_list, output_pt)
print(f"\nSuccessfully generated {len(data_list)} graph snapshots -> {output_pt}")
"""
GridFlow-AI  |  Phase 7 & 8: Graph Neural Network & Physics-Informed Learning
=============================================================================
Analogy:
  The electrical grid is like a social network of 14 people (buses).
  When one person gets a heavy burden (EV load spike), they tell their
  immediate neighbours through the wires connecting them.
  A standard GNN learns how electrical pressure diffuses across the graph.
  A Physics-Informed GNN (PI-GNN) predicts voltage magnitude and phase angle,
  then penalizes AC nodal active/reactive power-balance residuals.

What this script does:
  1. Loads the power-flow scenario datasets from Phase 4 & 5.
  2. Builds the IEEE 14-bus graph structure (14 nodes, 20 branch edges with R, X).
  3. Uses chronological splitting (2018-2019 Train, 2020-Q1 Val, 2020-Q2+ Test).
  4. Trains:
       - Model A: Pure Data-Driven GNN (lambda_p = 0.0)
       - Model B: AC Physics-Informed GNN (lambda_p = 1e-3; selected using validation only)
  5. Computes test RMSE, MAE, R^2, and checks if physics loss improves generalization.
  6. Saves models and results table for comparison with Phase 6 Baselines.
"""

import os
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv
import pandas as pd
import numpy as np
import pickle
import pandapower as pp
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from experiment_config import HELDOUT_OUTAGE_CODE_INDEX

# ── Paths & Setup ─────────────────────────────────────────────────────────────
from project_paths import BASE_DIR, GRID_DIR, MODEL_DIR
RESULTS_DIR = Path(__import__("os").environ.get("GRIDFLOW_RESULTS_DIR", BASE_DIR / "results" / "final")).resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# ── 1. Build Graph Topology (IEEE 14-Bus) ──────────────────────────────────────
print("Building IEEE 14-bus graph topology...", flush=True)
with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net = pickle.load(f)
net.ext_grid["vm_pu"] = 1.0
net.gen["vm_pu"] = 1.0
pp.runpp(net, numba=True, verbose=False)

def admittance_arrays(pf_net):
    """Return real/imaginary Ybus matrices in pandapower bus order."""
    ybus = pf_net._ppc["internal"]["Ybus"].toarray()
    return (torch.tensor(np.asarray(ybus.real, dtype=np.float32)),
            torch.tensor(np.asarray(ybus.imag, dtype=np.float32)))

base_ybus_real, base_ybus_imag = admittance_arrays(net)

from_buses = list(net.line.from_bus.values) + list(net.trafo.hv_bus.values)
to_buses   = list(net.line.to_bus.values) + list(net.trafo.lv_bus.values)

line_r = list(net.line.r_ohm_per_km * net.line.length_km) + [0.0] * len(net.trafo)
line_x = list(net.line.x_ohm_per_km * net.line.length_km) + list(net.trafo.sn_mva / 100.0)

# Bidirectional edges
edges_from = from_buses + to_buses
edges_to   = to_buses + from_buses
edge_index = torch.tensor([edges_from, edges_to], dtype=torch.long)

edge_features = np.array(list(zip(line_r, line_x)) * 2, dtype=np.float32)
scaler_e = StandardScaler()
edge_attr = torch.tensor(scaler_e.fit_transform(edge_features), dtype=torch.float)

# ── 2. Create Graph Dataset from Power Flow Results ───────────────────────────
print("Loading 50pct scenario grid results...", flush=True)
res_df = pd.read_parquet(GRID_DIR / "grid_results_50pct.parquet")
sc_df  = pd.read_parquet(GRID_DIR / "scenarios_input.parquet")
sc_50  = sc_df[sc_df["scenario"] == "50pct"]

# Extract node features (P, Q per bus) and targets (vm_pu)
timestamps = res_df.index
data_list = []

print(f"Constructing {len(timestamps)} graph snapshots...", flush=True)
# Pre-aggregate loads per timestamp
bus_pq = {}
for ts, grp in sc_50.groupby(sc_50.index):
    pq = np.zeros((14, 2), dtype=np.float32)
    for _, row in grp.iterrows():
        b = int(row["bus_id"])
        pq[b, 0] = float(row["p_mw"])
        pq[b, 1] = float(row["q_mvar"])
    bus_pq[ts] = pq

# Base loads for non-EV buses
base_p = np.zeros(14, dtype=np.float32)
base_q = np.zeros(14, dtype=np.float32)
for _, r in net.load.iterrows():
    b = int(r["bus"])
    base_p[b] = float(r["p_mw"])
    base_q[b] = float(r["q_mvar"])

mapped_buses = [3, 4, 8, 9, 11, 12, 13]
unmapped = [b for b in range(14) if b not in mapped_buses]

for ts in timestamps:
    row = res_df.loc[ts]
    pq = bus_pq.get(ts, np.zeros((14, 2), dtype=np.float32)).copy()
    # fill unmapped loads
    for ub in unmapped:
        pq[ub, 0] = base_p[ub]
        pq[ub, 1] = base_q[ub]
    
    # Predict voltage magnitude and phase angle; both are required for an AC
    # nodal power-balance residual.
    v_target = np.array([row[f"vm_pu_bus{i}"] for i in range(1, 15)], dtype=np.float32).reshape(-1, 1)
    a_target = np.deg2rad(np.array([row[f"va_deg_bus{i}"] for i in range(1, 15)], dtype=np.float32)).reshape(-1, 1)
    
    # Node features: [P_inj, Q_inj]
    x_node = torch.tensor(pq, dtype=torch.float)
    y_node = torch.tensor(np.concatenate([v_target, a_target], axis=1), dtype=torch.float)
    
    # Keep the same attribute schema for intact and augmented graphs so PyG's
    # batch collation can combine them reliably.
    data = Data(
        x=x_node, edge_index=edge_index, edge_attr=edge_attr, y=y_node,
        timestamp=str(ts), outage_branch=-1,
        ybus_real=base_ybus_real.clone(), ybus_imag=base_ybus_imag.clone(),
    )
    data_list.append(data)

# ── 3. Chronological Train / Val / Test Split ─────────────────────────────────
ts_dt = pd.to_datetime(timestamps)
train_idx = np.where(ts_dt.year <= 2019)[0]
val_idx   = np.where((ts_dt.year == 2020) & (ts_dt.month <= 3))[0]
test_idx  = np.where((ts_dt.year == 2020) & (ts_dt.month >= 4))[0]

train_dataset = [data_list[i] for i in train_idx]
val_dataset   = [data_list[i] for i in val_idx]
test_dataset  = [data_list[i] for i in test_idx]

# Train the topology-aware model on a small, explicit set of line outages.
# The evaluation step tests both these seen outages and branches held out here.
training_outage_codes = [code for code in range(20) if code not in HELDOUT_OUTAGE_CODE_INDEX]
outage_snapshot_indices = train_idx[np.linspace(0, len(train_idx) - 1, min(50, len(train_idx)), dtype=int)]
mapped_load_idx = {
    bus: int(net.load.index[net.load["bus"] == bus][0]) for bus in mapped_buses
}
for branch_code in training_outage_codes:
    is_trafo = branch_code >= len(net.line)
    branch_idx = branch_code - len(net.line) if is_trafo else branch_code
    keep = np.ones(len(edges_from), dtype=bool)
    keep[branch_code] = False
    keep[branch_code + 20] = False
    masked_edge_index = torch.tensor(
        np.asarray([np.asarray(edges_from)[keep], np.asarray(edges_to)[keep]]), dtype=torch.long
    )
    masked_edge_attr = edge_attr[torch.tensor(keep)]
    valid_branch_samples = 0
    for sample_idx in outage_snapshot_indices:
        sample = data_list[sample_idx]
        outage_net = deepcopy(net)
        if is_trafo:
            outage_net.trafo.at[branch_idx, "in_service"] = False
        else:
            outage_net.line.at[branch_idx, "in_service"] = False
        for bus in mapped_buses:
            load_idx = mapped_load_idx[bus]
            outage_net.load.at[load_idx, "p_mw"] = float(sample.x[bus, 0])
            outage_net.load.at[load_idx, "q_mvar"] = float(sample.x[bus, 1])
        try:
            pp.runpp(outage_net, numba=True, verbose=False)
            target = np.stack([
                outage_net.res_bus["vm_pu"].to_numpy(dtype=np.float32),
                np.deg2rad(outage_net.res_bus["va_degree"].to_numpy(dtype=np.float32)),
            ], axis=1)
            if not np.isfinite(target).all():
                continue
            train_dataset.append(Data(
                x=sample.x.clone(), edge_index=masked_edge_index,
                edge_attr=masked_edge_attr, y=torch.tensor(target),
                timestamp=str(sample.timestamp), outage_branch=branch_code,
                ybus_real=admittance_arrays(outage_net)[0],
                ybus_imag=admittance_arrays(outage_net)[1],
            ))
            valid_branch_samples += 1
        except Exception:
            continue
    print(f"Added {valid_branch_samples} training snapshots for outage code {branch_code}.", flush=True)

print(f"Splits -> Train: {len(train_dataset)} (including outage augmentation), Val: {len(val_dataset)}, Test: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ── 4. Define GNN Architecture ────────────────────────────────────────────────
class PowerGridGNN(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=64, edge_dim=2, out_dim=2):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden_dim, edge_dim=edge_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim, edge_dim=edge_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, edge_attr):
        h = F.gelu(self.conv1(x, edge_index, edge_attr=edge_attr))
        h = self.norm1(h)
        h = h + F.gelu(self.conv2(h, edge_index, edge_attr=edge_attr))
        h = self.norm2(h)
        raw = self.out_proj(h)
        return torch.cat([1.0 + raw[:, :1], raw[:, 1:2]], dim=1)

# ── 5. Loss Function: Data MSE + Physics Loss ──────────────────────────────────
class PhysicsInformedLoss(nn.Module):
    def __init__(self, lambda_p=0.0, s_base=100.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lambda_p = lambda_p
        self.s_base = s_base

    def forward(self, pred_v, batch):
        target = batch.y.view(-1, 2)
        loss_data = self.mse(pred_v, target)
        
        if self.lambda_p == 0.0:
            return loss_data, loss_data.item(), 0.0
            
        # AC nodal equations: S = V * conj(Ybus @ V). Use unscaled physical
        # admittance matrices and voltage magnitude/phase predictions.
        batch_size = batch.num_graphs
        yr = batch.ybus_real.view(batch_size, 14, 14)
        yi = batch.ybus_imag.view(batch_size, 14, 14)
        preds = pred_v.view(batch_size, 14, 2)
        loads = batch.x.view(batch_size, 14, 2)
        residuals = []
        pq_mask = torch.tensor([3, 4, 6, 9, 10, 11, 12, 13], dtype=torch.long)
        for graph_i in range(batch_size):
            vm, va = preds[graph_i, :, 0], preds[graph_i, :, 1]
            vr, vi = vm * torch.cos(va), vm * torch.sin(va)
            ir = yr[graph_i] @ vr - yi[graph_i] @ vi
            ii = yi[graph_i] @ vr + yr[graph_i] @ vi
            p_calc = vr * ir + vi * ii
            q_calc = vi * ir - vr * ii
            # For the PQ buses in this case study, pandapower's calculated
            # network injection is negative consumption.
            p_target = -loads[graph_i, :, 0] / self.s_base
            q_target = -loads[graph_i, :, 1] / self.s_base
            residuals.append(torch.cat([
                p_calc[pq_mask] - p_target[pq_mask],
                q_calc[pq_mask] - q_target[pq_mask],
            ]))
        loss_physics = torch.cat(residuals).square().mean()
        
        total_loss = loss_data + self.lambda_p * loss_physics
        return total_loss, loss_data.item(), loss_physics.item()

# ── 6. Training Routine ───────────────────────────────────────────────────────
def train_model(name, lambda_p=0.0, epochs=25):
    print(f"\nTraining {name} (lambda_p={lambda_p})...", flush=True)
    model = PowerGridGNN(in_dim=2, hidden_dim=64, edge_dim=2, out_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = PhysicsInformedLoss(lambda_p=lambda_p)
    
    best_val_loss = float("inf")
    best_weights = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_data_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            pred_v = model(batch.x, batch.edge_index, batch.edge_attr)
            loss, d_loss, _ = criterion(pred_v, batch)
            loss.backward()
            optimizer.step()
            train_data_loss += d_loss * batch.num_graphs
        train_data_loss /= len(train_dataset)
        
        # Validation
        model.eval()
        val_data_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pred_v = model(batch.x, batch.edge_index, batch.edge_attr)
                _, d_loss, _ = criterion(pred_v, batch)
                val_data_loss += d_loss * batch.num_graphs
        val_data_loss /= len(val_dataset)
        
        if val_data_loss < best_val_loss:
            best_val_loss = val_data_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:2d}/{epochs} | Train MSE: {train_data_loss:.6f} | Val MSE: {val_data_loss:.6f}")
            
    model.load_state_dict(best_weights)
    
    # Test evaluation
    model.eval()
    all_preds, all_targets = [], []
    physical_residual_losses = []
    with torch.no_grad():
        for batch in test_loader:
            pred_v = model(batch.x, batch.edge_index, batch.edge_attr)
            _, _, physical_loss = criterion(pred_v, batch)
            physical_residual_losses.append(physical_loss)
            all_preds.append(pred_v[:, 0].numpy())
            all_targets.append(batch.y[:, 0].numpy())
            
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae  = np.mean(np.abs(y_true - y_pred))
    r2   = 1.0 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    
    print(f"  {name} Test Performance -> RMSE: {rmse:.5f} pu | MAE: {mae:.5f} pu | R²: {r2:.4f}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / f"{name.lower().replace(' ', '_')}.pt")
    physics_rmse = float(np.sqrt(np.mean(physical_residual_losses))) if lambda_p else np.nan
    if lambda_p:
        print(f"  {name} test AC P/Q balance residual RMSE: {physics_rmse:.6f} pu")
    return {"model": name, "lambda_physics": lambda_p, "RMSE_pu": rmse,
            "MAE_pu": mae, "R2": r2, "AC_PQ_balance_RMSE_pu": physics_rmse}

# Run Ablation: Pure GNN vs Physics-Informed GNN
res_gnn = train_model("Standard GNN", lambda_p=0.0, epochs=25)
res_pignn = train_model("Physics-Informed GNN", lambda_p=1e-3, epochs=25)

# Save results
ablation_df = pd.DataFrame([res_gnn, res_pignn])
ablation_df.to_csv(RESULTS_DIR / "gnn_pignn_results.csv", index=False)
print(f"\nSaved GNN/PI-GNN ablation results to {RESULTS_DIR / 'gnn_pignn_results.csv'}")

# Dedicated, predeclared topology holdout evaluation. These six complete
# branch removals were excluded from outage augmentation during training.
heldout_indices = test_idx[np.linspace(0, len(test_idx) - 1,
                                       min(200, len(test_idx)), dtype=int)]
heldout_records = []
eval_models = {}
for name, file_name in [("Standard GNN", "standard_gnn.pt"),
                        ("AC PI-GNN", "physics-informed_gnn.pt")]:
    eval_model = PowerGridGNN()
    eval_model.load_state_dict(torch.load(MODEL_DIR / file_name, map_location="cpu", weights_only=True))
    eval_model.eval()
    eval_models[name] = eval_model

for branch_code in HELDOUT_OUTAGE_CODE_INDEX:
    is_trafo = branch_code >= len(net.line)
    branch_idx = branch_code - len(net.line) if is_trafo else branch_code
    keep = np.ones(len(edges_from), dtype=bool)
    keep[branch_code] = False
    keep[branch_code + 20] = False
    heldout_edge_index = torch.tensor(
        np.asarray([np.asarray(edges_from)[keep], np.asarray(edges_to)[keep]]), dtype=torch.long
    )
    heldout_edge_attr = edge_attr[torch.tensor(keep)]
    targets, preds = [], {name: [] for name in eval_models}
    for sample_idx in heldout_indices:
        sample = data_list[sample_idx]
        outage_net = deepcopy(net)
        if is_trafo:
            outage_net.trafo.at[branch_idx, "in_service"] = False
        else:
            outage_net.line.at[branch_idx, "in_service"] = False
        for bus in mapped_buses:
            load_idx = mapped_load_idx[bus]
            outage_net.load.at[load_idx, "p_mw"] = float(sample.x[bus, 0])
            outage_net.load.at[load_idx, "q_mvar"] = float(sample.x[bus, 1])
        try:
            pp.runpp(outage_net, numba=True, verbose=False)
            target_v = outage_net.res_bus["vm_pu"].to_numpy(dtype=np.float32)
            if not np.isfinite(target_v).all():
                continue
            targets.append(target_v)
            for name, eval_model in eval_models.items():
                with torch.no_grad():
                    prediction = eval_model(sample.x, heldout_edge_index, heldout_edge_attr)[:, 0]
                preds[name].append(prediction.numpy())
        except Exception:
            continue
    y_true = np.asarray(targets)
    for name, values in preds.items():
        y_pred = np.asarray(values)
        mse = float(np.mean((y_true - y_pred) ** 2)) if len(y_true) else float("nan")
        denom = float(np.sum((y_true - np.mean(y_true)) ** 2)) if len(y_true) else float("nan")
        heldout_records.append({
            "outage_code": branch_code,
            "branch_type": "transformer" if is_trafo else "line",
            "branch_index": branch_idx,
            "model": name,
            "test_snapshots": int(len(y_true)),
            "RMSE_pu": float(np.sqrt(mse)) if len(y_true) else float("nan"),
            "MAE_pu": float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else float("nan"),
            "R2": float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan"),
        })
    print(f"Held-out outage {branch_code}: evaluated {len(y_true)} solvable test snapshots.", flush=True)

heldout_path = RESULTS_DIR / "gnn_heldout_topology_results.csv"
pd.DataFrame(heldout_records).to_csv(heldout_path, index=False)
print(f"Saved predeclared held-out topology results to {heldout_path}")

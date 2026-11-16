"""Train and fairly evaluate a Ridge-residual topology-aware GNN.

This is a separate optimization experiment. It preserves the project's existing
checkpoints and result tables. Hyperparameters and correction strength are
selected on intact Q1-2020 data plus three non-test outage topologies; the six
predeclared test outage topologies are excluded from training and tuning.
Their results have been inspected in earlier project development, so this is a
reused benchmark, not a previously unseen external confirmation set.
"""

from __future__ import annotations

import json
import argparse
import hashlib
from datetime import datetime, timezone
import joblib
import pickle
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from experiment_config import HELDOUT_OUTAGE_CODE_INDEX
from project_paths import GRID_DIR, BASE_DIR


SEED_SET = (42, 123, 456)
VALIDATION_OUTAGE_CODES = (1, 7, 16)
TRAIN_OUTAGE_SNAPSHOTS = 250
VALIDATION_SNAPSHOTS = 160
TEST_SNAPSHOTS = 200
UNSOLVABLE_OUTAGE_CODES = (18,)
MAX_EPOCHS = 100
PATIENCE = 16
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_DIR = BASE_DIR / "results" / "runs" / "state-estimation-optimization-20261028"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reuse-models", action="store_true", help="Evaluate saved checkpoints without retraining")
parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
args = parser.parse_args()
RUN_DIR = args.run_dir.resolve()
MODEL_DIR = RUN_DIR / "models"
EVIDENCE_DIR = RUN_DIR / "evidence"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net_template = pickle.load(f)
net_template.ext_grid["vm_pu"] = 1.0
net_template.gen["vm_pu"] = 1.0

res_df = pd.read_parquet(GRID_DIR / "grid_results_50pct.parquet")
scenarios = pd.read_parquet(GRID_DIR / "scenarios_input.parquet")
sc_50 = scenarios[scenarios["scenario"] == "50pct"]
timestamps = pd.to_datetime(res_df.index)
train_ts = res_df.index[timestamps.year <= 2019]
val_ts = res_df.index[(timestamps.year == 2020) & (timestamps.month <= 3)]
test_ts = res_df.index[(timestamps.year == 2020) & (timestamps.month >= 4)]

mapped_buses = (3, 4, 8, 9, 11, 12, 13)
bus_load_idx = {
    b: int(net_template.load.index[net_template.load["bus"] == b][0])
    for b in mapped_buses
}
base_p = np.zeros(14, dtype=np.float32)
base_q = np.zeros(14, dtype=np.float32)
for _, row in net_template.load.iterrows():
    base_p[int(row["bus"])] += float(row["p_mw"])
    base_q[int(row["bus"])] += float(row["q_mvar"])

# Cache scenario bus injections so each topology solve does not rescan the large
# session-level input table.
scenario_by_timestamp: dict[object, dict[int, tuple[float, float]]] = {}
for ts, grp in sc_50.groupby(level=0, sort=False):
    scenario_by_timestamp[ts] = {
        int(row.bus_id): (float(row.p_mw), float(row.q_mvar))
        for row in grp.itertuples(index=False)
    }

branch_from = list(net_template.line.from_bus.values) + list(net_template.trafo.hv_bus.values)
branch_to = list(net_template.line.to_bus.values) + list(net_template.trafo.lv_bus.values)
branch_r = list(net_template.line.r_ohm_per_km * net_template.line.length_km) + [0.0] * len(net_template.trafo)
branch_x = list(net_template.line.x_ohm_per_km * net_template.line.length_km) + list(net_template.trafo.sn_mva / 100.0)
edge_from = np.asarray(branch_from + branch_to, dtype=np.int64)
edge_to = np.asarray(branch_to + branch_from, dtype=np.int64)
raw_edge_attr = np.asarray(list(zip(branch_r, branch_x)) * 2, dtype=np.float32)
edge_scaler = StandardScaler().fit(raw_edge_attr)
base_edge_attr = torch.tensor(edge_scaler.transform(raw_edge_attr), dtype=torch.float32)
base_edge_index = torch.tensor(np.stack([edge_from, edge_to]), dtype=torch.long)
N_LINES = len(net_template.line)


def outage_graph(code: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    if code is None:
        return base_edge_index, base_edge_attr
    keep = np.ones(len(edge_from), dtype=bool)
    keep[code] = False
    keep[code + 20] = False
    edge_index = torch.tensor(np.stack([edge_from[keep], edge_to[keep]]), dtype=torch.long)
    edge_attr = torch.tensor(edge_scaler.transform(raw_edge_attr[keep]), dtype=torch.float32)
    return edge_index, edge_attr


def inputs_for_timestamp(ts: object) -> np.ndarray:
    p, q = base_p.copy(), base_q.copy()
    for bus, (p_mw, q_mvar) in scenario_by_timestamp.get(ts, {}).items():
        p[bus], q[bus] = p_mw, q_mvar
    return np.concatenate([p, q]).astype(np.float32)


def observed_target(ts: object) -> np.ndarray:
    row = res_df.loc[ts]
    return np.asarray([row[f"vm_pu_bus{i}"] for i in range(1, 15)], dtype=np.float32)


def solve_outage(ts: object, code: int) -> tuple[np.ndarray, np.ndarray] | None:
    net = deepcopy(net_template)
    if code >= N_LINES:
        net.trafo.at[code - N_LINES, "in_service"] = False
    else:
        net.line.at[code, "in_service"] = False
    feature = inputs_for_timestamp(ts)
    for bus, load_idx in bus_load_idx.items():
        net.load.at[load_idx, "p_mw"] = float(feature[bus])
        net.load.at[load_idx, "q_mvar"] = float(feature[14 + bus])
    try:
        pp.runpp(net, numba=True, verbose=False)
        target = net.res_bus.vm_pu.to_numpy(dtype=np.float32)
        if not np.isfinite(target).all():
            return None
        return feature, target
    except Exception:
        return None


def sample_indices(index: pd.Index, count: int) -> pd.Index:
    if not len(index):
        return index
    selected = np.linspace(0, len(index) - 1, min(count, len(index)), dtype=int)
    return index[selected]


def assemble_rows(ts_index: pd.Index, code: int | None, count: int) -> list[tuple[np.ndarray, np.ndarray, int | None]]:
    chosen = sample_indices(ts_index, count)
    rows = []
    for ts in chosen:
        if code is None:
            feature, target = inputs_for_timestamp(ts), observed_target(ts)
        else:
            solved = solve_outage(ts, code)
            if solved is None:
                continue
            feature, target = solved
        rows.append((feature, target, code))
    return rows


print(f"Preparing data on {DEVICE}; train timestamps={len(train_ts)}, validation={len(val_ts)}, test={len(test_ts)}", flush=True)
train_intact = assemble_rows(train_ts, None, len(train_ts))
val_intact = assemble_rows(val_ts, None, len(val_ts))
test_index = sample_indices(test_ts, TEST_SNAPSHOTS)
test_intact = assemble_rows(test_index, None, TEST_SNAPSHOTS)

# Tune a small, declared Ridge alpha set on the chronological intact validation
# period only. The final test period is not used to pick it.
X_train_intact = np.stack([x for x, _, _ in train_intact])
Y_train_intact = np.stack([y for _, y, _ in train_intact])
X_val_intact = np.stack([x for x, _, _ in val_intact])
Y_val_intact = np.stack([y for _, y, _ in val_intact])
x_scaler = StandardScaler().fit(X_train_intact)
X_train_scaled = x_scaler.transform(X_train_intact)
X_val_scaled = x_scaler.transform(X_val_intact)
ridge_candidates = []
for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
    candidate = Ridge(alpha=alpha).fit(X_train_scaled, Y_train_intact)
    val_pred = candidate.predict(X_val_scaled)
    rmse = float(np.sqrt(mean_squared_error(Y_val_intact.ravel(), val_pred.ravel())))
    ridge_candidates.append((rmse, alpha, candidate))
_, ridge_alpha, ridge_model = min(ridge_candidates, key=lambda item: item[0])
print(f"Selected Ridge alpha={ridge_alpha:g} using intact validation RMSE", flush=True)

train_codes = [
    code for code in range(20)
    if code not in HELDOUT_OUTAGE_CODE_INDEX
    and code not in VALIDATION_OUTAGE_CODES
    and code not in UNSOLVABLE_OUTAGE_CODES
]
train_outage_rows: list[tuple[np.ndarray, np.ndarray, int | None]] = []
val_outage_rows: list[tuple[np.ndarray, np.ndarray, int | None]] = []
print(f"Training topology codes: {train_codes}; validation topology codes: {VALIDATION_OUTAGE_CODES}", flush=True)
start = time.time()
cache_path = RUN_DIR / "scenario_cache.joblib"
cache_signature = {
    "input_hashes": {name: hashlib.sha256((GRID_DIR / name).read_bytes()).hexdigest()
                     for name in ("net_case14.pkl", "scenarios_input.parquet", "grid_results_50pct.parquet")},
    "train_codes": train_codes, "val_codes": list(VALIDATION_OUTAGE_CODES),
    "test_codes": list(HELDOUT_OUTAGE_CODE_INDEX),
    "counts": [TRAIN_OUTAGE_SNAPSHOTS, VALIDATION_SNAPSHOTS, TEST_SNAPSHOTS],
}
cached = joblib.load(cache_path) if cache_path.exists() else None
if cached is not None and cached["signature"] != cache_signature:
    raise ValueError("Cached scenario inputs differ; use a fresh run directory")
for code in train_codes:
    rows = [r for r in cached["train_outages"] if r[2] == code] if cached else assemble_rows(train_ts, code, TRAIN_OUTAGE_SNAPSHOTS)
    train_outage_rows.extend(rows)
    print(f"  outage {code}: {len(rows)} training snapshots", flush=True)
for code in VALIDATION_OUTAGE_CODES:
    rows = [r for r in cached["val_outages"] if r[2] == code] if cached else assemble_rows(val_ts, code, VALIDATION_SNAPSHOTS)
    val_outage_rows.extend(rows)
    print(f"  outage {code}: {len(rows)} validation snapshots", flush=True)
test_outage_rows: dict[int, list[tuple[np.ndarray, np.ndarray, int | None]]] = {}
for code in HELDOUT_OUTAGE_CODE_INDEX:
    rows = cached["test_outages"][code] if cached else assemble_rows(test_index, code, TEST_SNAPSHOTS)
    test_outage_rows[code] = rows
    print(f"  held-out outage {code}: {len(rows)} final test snapshots", flush=True)
print(f"Power-flow scenario preparation took {time.time() - start:.1f}s", flush=True)
joblib.dump({"signature": cache_signature, "train_intact": train_intact, "val_intact": val_intact,
             "test_intact": test_intact, "train_outages": train_outage_rows,
             "val_outages": val_outage_rows, "test_outages": test_outage_rows}, cache_path)


def feature_matrix(x: np.ndarray, baseline_v: np.ndarray) -> np.ndarray:
    p = x[:14]
    q = x[14:]
    return np.column_stack([p, q, baseline_v, np.eye(14, dtype=np.float32)]).astype(np.float32)


# Normalize each continuous node input with statistics from training intact
# snapshots. One-hot bus identity remains unchanged.
intact_node_inputs = np.concatenate([
    np.stack([feature_matrix(x, ridge_model.predict(x_scaler.transform(x[None, :]))[0]) for x, _, _ in train_intact])
])
node_mean = np.zeros(intact_node_inputs.shape[2], dtype=np.float32)
node_scale = np.ones(intact_node_inputs.shape[2], dtype=np.float32)
node_mean[:3] = intact_node_inputs[:, :, :3].reshape(-1, 3).mean(axis=0)
node_scale[:3] = intact_node_inputs[:, :, :3].reshape(-1, 3).std(axis=0).clip(min=1e-6)

residual_scale = 0.01


def as_graph(row: tuple[np.ndarray, np.ndarray, int | None], edge_index: torch.Tensor, edge_attr: torch.Tensor) -> Data:
    feature, target, code = row
    base_v = ridge_model.predict(x_scaler.transform(feature[None, :]))[0].astype(np.float32)
    node_x = feature_matrix(feature, base_v)
    node_x[:, :3] = (node_x[:, :3] - node_mean[:3]) / node_scale[:3]
    residual = ((target - base_v) / residual_scale).astype(np.float32)
    return Data(
        x=torch.tensor(node_x, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(residual[:, None], dtype=torch.float32),
        base_v=torch.tensor(base_v, dtype=torch.float32),
        target=torch.tensor(target, dtype=torch.float32),
        outage_code=-1 if code is None else int(code),
    )


train_graphs = [as_graph(row, *outage_graph(None)) for row in train_intact]
for row in train_outage_rows:
    train_graphs.append(as_graph(row, *outage_graph(row[2])))
val_graphs = [as_graph(row, *outage_graph(None)) for row in val_intact]
for row in val_outage_rows:
    val_graphs.append(as_graph(row, *outage_graph(row[2])))


class ResidualTopologyGNN(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.conv1 = GATv2Conv(17, hidden, edge_dim=2, dropout=0.05)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = GATv2Conv(hidden, hidden, edge_dim=2, dropout=0.05)
        self.norm2 = nn.LayerNorm(hidden)
        self.conv3 = GATv2Conv(hidden, hidden, edge_dim=2, dropout=0.05)
        self.norm3 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.norm1(F.gelu(self.conv1(x, edge_index, edge_attr=edge_attr)))
        h = self.norm2(h + F.gelu(self.conv2(h, edge_index, edge_attr=edge_attr)))
        h = self.norm3(h + F.gelu(self.conv3(h, edge_index, edge_attr=edge_attr)))
        return self.head(h)


train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)


def predict_residuals(model: nn.Module, graphs: list[Data], shrink: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False)
    pred_rows, true_rows, base_rows = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            correction = model(batch.x, batch.edge_index, batch.edge_attr).view(-1, 14) * residual_scale
            base = batch.base_v.view(-1, 14)
            pred_rows.append((base + shrink * correction).cpu().numpy())
            true_rows.append(batch.target.view(-1, 14).cpu().numpy())
            base_rows.append(base.cpu().numpy())
    return np.concatenate(pred_rows), np.concatenate(true_rows), np.concatenate(base_rows)


def metric_row(name: str, target: np.ndarray, prediction: np.ndarray) -> dict[str, float | str]:
    truth, pred = target.ravel(), prediction.ravel()
    variable = np.var(target.astype(np.float64), axis=0) > 1e-10
    return {
        "model": name,
        "RMSE_pu": float(np.sqrt(mean_squared_error(truth, pred))),
        "MAE_pu": float(mean_absolute_error(truth, pred)),
        "R2": float(r2_score(truth, pred)),
        "mean_variable_bus_R2": float(r2_score(target[:, variable], prediction[:, variable])),
        "max_abs_error_pu": float(np.max(np.abs(truth - pred))),
    }


seed_models = []
seed_history = []
for seed in SEED_SET:
    print(f"Training residual GNN seed {seed}...", flush=True)
    seed_everything(seed)
    model = ResidualTopologyGNN().to(DEVICE)
    if args.reuse_models:
        model.load_state_dict(torch.load(MODEL_DIR / f"residual_gnn_seed_{seed}.pt", map_location=DEVICE, weights_only=True))
        model.eval()
        seed_models.append(model)
        previous = pd.read_csv(EVIDENCE_DIR / "training_seeds.csv")
        seed_history.append(previous[previous.seed == seed].iloc[0].to_dict())
        continue
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    best_state, best_val, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch.x, batch.edge_index, batch.edge_attr)
            loss = F.smooth_l1_loss(pred, batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        val_pred, val_true, _ = predict_residuals(model, val_graphs)
        val_rmse = float(np.sqrt(mean_squared_error(val_true.ravel(), val_pred.ravel())))
        if val_rmse < best_val - 1e-7:
            best_val, best_epoch, stale = val_rmse, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}: validation RMSE={val_rmse:.6f} pu", flush=True)
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    seed_models.append(model)
    seed_history.append({"seed": seed, "best_epoch": best_epoch, "best_validation_rmse_pu": best_val})
    torch.save(best_state, MODEL_DIR / f"residual_gnn_seed_{seed}.pt")


def ensemble_prediction(graphs: list[Data], shrink: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_preds, truth, base = [], None, None
    for model in seed_models:
        pred, truth, base = predict_residuals(model, graphs, shrink=shrink)
        all_preds.append(pred)
    return np.mean(all_preds, axis=0), truth, base


# Correction shrink is selected using validation topologies and validation dates.
val_candidates = []
for shrink in (0.0, 0.25, 0.5, 0.75, 1.0):
    val_pred, val_true, val_base = ensemble_prediction(val_graphs, shrink)
    val_candidates.append((float(np.sqrt(mean_squared_error(val_true.ravel(), val_pred.ravel()))), shrink))
selected_val_rmse, selected_shrink = min(val_candidates)
print(f"Selected correction shrink={selected_shrink:g} from validation RMSE={selected_val_rmse:.6f} pu", flush=True)
validation_intact_graphs = val_graphs[:len(val_intact)]
vi_pred, vi_true, vi_base = ensemble_prediction(validation_intact_graphs, selected_shrink)
gate_intact = np.mean((vi_true - vi_base) ** 2) <= np.mean((vi_true - vi_pred) ** 2)
pd.DataFrame([metric_row("Ridge", vi_true, vi_base), metric_row("Always-on hybrid", vi_true, vi_pred)]).to_csv(
    EVIDENCE_DIR / "intact_routing_validation.csv", index=False)
print(f"Validation selects Ridge for intact operation: {gate_intact}", flush=True)

# Final, one-time evaluation on the untouched later-period split and six
# predeclared outage topologies.
test_graphs = [as_graph(row, *outage_graph(None)) for row in test_intact]
test_predictions, test_targets, test_baseline = ensemble_prediction(test_graphs, selected_shrink)
records = [metric_row("Ridge baseline", test_targets, test_baseline),
           metric_row("Ridge + topology GNN (always applied)", test_targets, test_predictions),
           metric_row("Gated hybrid", test_targets, test_baseline if gate_intact else test_predictions)]
np.savez_compressed(EVIDENCE_DIR / "intact_predictions.npz", target=test_targets, ridge=test_baseline, hybrid=test_predictions)
per_topology = []
for code, rows in test_outage_rows.items():
    graphs = [as_graph(row, *outage_graph(code)) for row in rows]
    prediction, truth, baseline = ensemble_prediction(graphs, selected_shrink)
    np.savez_compressed(EVIDENCE_DIR / f"outage_{code}_predictions.npz", target=truth, ridge=baseline, hybrid=prediction)
    pair = net_template.line.iloc[code] if code < N_LINES else net_template.trafo.iloc[code - N_LINES]
    if code < N_LINES:
        bus_pair = f"{int(pair.from_bus) + 1}-{int(pair.to_bus) + 1}"
        branch_type = "line"
    else:
        bus_pair = f"{int(pair.hv_bus) + 1}-{int(pair.lv_bus) + 1}"
        branch_type = "transformer"
    for name, pred in (("Ridge baseline", baseline), ("Gated hybrid (GNN correction on outages)", prediction)):
        row = metric_row(name, truth, pred)
        per_topology.append({"outage_code": code, "branch_type": branch_type,
                             "branch": bus_pair, **row, "test_snapshots": len(rows)})
    print(f"held-out outage {code} ({bus_pair}): Ridge R2={r2_score(truth.ravel(), baseline.ravel()):.4f}; "
          f"hybrid R2={r2_score(truth.ravel(), prediction.ravel()):.4f}", flush=True)

pd.DataFrame(records).to_csv(EVIDENCE_DIR / "intact_test_metrics.csv", index=False)
topology_df = pd.DataFrame(per_topology)
topology_df.to_csv(EVIDENCE_DIR / "heldout_topology_metrics.csv", index=False)
topology_summary = topology_df.groupby("model").agg(
    mean_outage_R2=("R2", "mean"),
    median_outage_R2=("R2", "median"),
    positive_R2_outages=("R2", lambda x: int((x > 0).sum())),
    outage_count=("R2", "count"),
    mean_outage_RMSE_pu=("RMSE_pu", "mean"),
).reset_index()
topology_summary.to_csv(EVIDENCE_DIR / "heldout_topology_summary.csv", index=False)
pd.DataFrame(seed_history).to_csv(EVIDENCE_DIR / "training_seeds.csv", index=False)
pd.DataFrame([{"alpha": a, "validation_RMSE_pu": rmse} for rmse, a, _ in ridge_candidates]).to_csv(
    EVIDENCE_DIR / "ridge_validation_tuning.csv", index=False)
pd.DataFrame([{"shrink": s, "validation_RMSE_pu": rmse} for rmse, s in val_candidates]).to_csv(
    EVIDENCE_DIR / "correction_validation_tuning.csv", index=False)

import joblib
joblib.dump({
    "ridge_model": ridge_model,
    "input_scaler": x_scaler,
    "node_mean": node_mean,
    "node_scale": node_scale,
    "residual_scale": residual_scale,
    "correction_shrink": selected_shrink,
    "gate_intact": bool(gate_intact),
    "edge_from": edge_from,
    "edge_to": edge_to,
    "raw_edge_attr": raw_edge_attr,
    "edge_mean": edge_scaler.mean_,
    "edge_scale": edge_scaler.scale_,
    "validation_outage_codes": VALIDATION_OUTAGE_CODES,
    "heldout_test_outage_codes": HELDOUT_OUTAGE_CODE_INDEX,
    "unsupported_islanded_outage_codes": UNSOLVABLE_OUTAGE_CODES,
}, MODEL_DIR / "hybrid_preprocessing.joblib")

manifest = {
    "status": "complete",
    "objective": "Validation-selected Ridge residual GNN for voltage estimation; Ridge is retained for intact-grid operation",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "evaluation_note": "Test topologies are excluded from training and validation, but this benchmark was inspected in earlier project development. Routing was proposed after first test inspection and then checked on validation; new external evaluation remains necessary.",
    "input_hashes": cache_signature["input_hashes"],
    "source_hashes": {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
                      for name in ("optimize_state_estimation.py", "hybrid_voltage_estimator.py")},
    "device": str(DEVICE),
    "training_outage_codes": train_codes,
    "validation_outage_codes": list(VALIDATION_OUTAGE_CODES),
    "heldout_test_outage_codes": list(HELDOUT_OUTAGE_CODE_INDEX),
    "excluded_unsolvable_outage_codes": list(UNSOLVABLE_OUTAGE_CODES),
    "training_outage_snapshots_per_topology_max": TRAIN_OUTAGE_SNAPSHOTS,
    "validation_outage_snapshots_per_topology_max": VALIDATION_SNAPSHOTS,
    "final_test_snapshots_per_topology_max": TEST_SNAPSHOTS,
    "ridge_alpha_selected_on_validation": ridge_alpha,
    "correction_shrink_selected_on_validation": selected_shrink,
    "seed_results": seed_history,
    "files": [str(p.relative_to(RUN_DIR)) for p in EVIDENCE_DIR.glob("*.csv")],
}
(RUN_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("\nIntact test metrics:")
print(pd.DataFrame(records).to_string(index=False))
print("\nHeld-out topology summary:")
print(topology_summary.to_string(index=False))
print(f"\nSaved isolated experiment to {RUN_DIR}", flush=True)

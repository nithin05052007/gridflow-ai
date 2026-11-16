"""Train an electrically informed GNN residual on training/validation only.

Reuses the previous experiment's fixed chronology and topology split. Physical
features require topology and inputs but never the target voltage of a scenario.
The previously inspected internal test benchmark is evaluated after selection.
"""
import argparse
import hashlib
import json
import pickle
import random
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score
from physics_voltage_estimator import LinearizedAC, ElectricalResidualGNN
from project_paths import BASE_DIR, GRID_DIR, IMPROVED_RUN_DIR

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, default=BASE_DIR / "results/runs/outage-physics-20261028")
parser.add_argument("--reuse-models", action="store_true")
args = parser.parse_args()
run = args.run_dir.resolve()
evidence, models = run / "evidence", run / "models"
evidence.mkdir(parents=True, exist_ok=True)
models.mkdir(exist_ok=True)
data = joblib.load(IMPROVED_RUN_DIR / "scenario_cache.joblib")
for name, expected in data["signature"]["input_hashes"].items():
    assert hashlib.sha256((GRID_DIR / name).read_bytes()).hexdigest() == expected, f"Changed input: {name}"
assert not set(data["signature"]["train_codes"]) & set(data["signature"]["test_codes"])
assert not set(data["signature"]["val_codes"]) & set(data["signature"]["test_codes"])
res = pd.read_parquet(GRID_DIR / "grid_results_50pct.parquet")
train = res[pd.to_datetime(res.index).year <= 2019]
with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net = pickle.load(f)
physics = LinearizedAC(net, train[[f"vm_pu_bus{i}" for i in range(1, 15)]].mean().values,
                       np.deg2rad(train[[f"va_deg_bus{i}" for i in range(1, 15)]].mean().values))

train_groups = {None: data["train_intact"]}
val_groups = {None: data["val_intact"]}
for code in data["signature"]["train_codes"]:
    train_groups[code] = [r for r in data["train_outages"] if r[2] == code]
for code in data["signature"]["val_codes"]:
    val_groups[code] = [r for r in data["val_outages"] if r[2] == code]
train_features = np.concatenate([physics.features(np.stack([r[0] for r in rows]), code)[1]
                                 for code, rows in train_groups.items()])
node_mean, node_scale = np.zeros(20), np.ones(20)
node_mean[:6] = train_features[:, :, :6].reshape(-1, 6).mean(axis=0)
node_scale[:6] = train_features[:, :, :6].reshape(-1, 6).std(axis=0).clip(min=1e-6)
train_edges = np.concatenate([physics.topology(code)["edge_attr"] for code in train_groups])
edge_mean, edge_scale = train_edges.mean(axis=0), train_edges.std(axis=0).clip(min=1e-6)
CORRECTION_SCALE = 0.01
SEEDS = (42, 123, 456)


def graphs_for(rows, code):
    x = np.stack([r[0] for r in rows])
    y = np.stack([r[1] for r in rows])
    base, features = physics.features(x, code)
    features = (features - node_mean) / node_scale
    topology = physics.topology(code)
    edge_index = torch.tensor(topology["edge_index"], dtype=torch.long)
    edge_attr = torch.tensor((topology["edge_attr"] - edge_mean) / edge_scale, dtype=torch.float32)
    mask = torch.tensor(~topology["fixed"], dtype=torch.float32)
    return [Data(x=torch.tensor(f, dtype=torch.float32), edge_index=edge_index, edge_attr=edge_attr,
                 y=torch.tensor((target - baseline) / CORRECTION_SCALE, dtype=torch.float32),
                 base=torch.tensor(baseline), truth=torch.tensor(target), pq_mask=mask)
            for f, target, baseline in zip(features, y, base)]


training = [graph for code, rows in train_groups.items() for graph in graphs_for(rows, code)]
validation = {code: graphs_for(rows, code) for code, rows in val_groups.items()}
loader = DataLoader(training, batch_size=128, shuffle=True)


def predict(model, graphs):
    all_pred, all_true, all_base = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=256, shuffle=False):
            correction = model(batch.x, batch.edge_index, batch.edge_attr, batch.pq_mask)
            all_pred.append((batch.base + correction * CORRECTION_SCALE).view(-1, 14).numpy())
            all_true.append(batch.truth.view(-1, 14).numpy())
            all_base.append(batch.base.view(-1, 14).numpy())
    return tuple(np.concatenate(x) for x in (all_pred, all_true, all_base))


def validation_score(model):
    scores = []
    for graphs in validation.values():
        pred, truth, _ = predict(model, graphs)
        scores.append(np.mean((pred - truth) ** 2))
    return float(np.sqrt(np.mean(scores)))


seed_models, histories = [], []
for seed in SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ElectricalResidualGNN()
    if args.reuse_models:
        model.load_state_dict(torch.load(models / f"gnn_seed_{seed}.pt", weights_only=True))
        history = pd.read_csv(evidence / "training.csv")
        histories.append(history[history.seed == seed].iloc[0].to_dict())
        seed_models.append(model.eval())
        continue
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=7, factor=0.5, min_lr=1e-5)
    best, best_epoch, stale = validation_score(model), 0, 0
    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"Seed {seed}; physical baseline validation RMSE: {best:.6f}", flush=True)
    for epoch in range(1, 121):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch.x, batch.edge_index, batch.edge_attr, batch.pq_mask)
            loss = ((pred - batch.y) ** 2 * batch.pq_mask).sum() / batch.pq_mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        score = validation_score(model)
        scheduler.step(score)
        if score < best - 1e-7:
            best, best_epoch, stale = score, epoch, 0
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"  epoch {epoch}: validation RMSE={score:.6f}", flush=True)
        if stale >= 22:
            break
    model.load_state_dict(weights)
    model.eval()
    torch.save(weights, models / f"gnn_seed_{seed}.pt")
    histories.append(dict(seed=seed, best_epoch=best_epoch, validation_rmse=best))
    seed_models.append(model)
pd.DataFrame(histories).to_csv(evidence / "training.csv", index=False)


def ensemble(graphs, shrink):
    predictions = []
    for model in seed_models:
        pred, truth, base = predict(model, graphs)
        predictions.append(pred)
    return base + shrink * (np.mean(predictions, axis=0) - base), truth, base


tuning = []
for shrink in (0.0, 0.25, 0.5, 0.75, 1.0):
    scores = []
    for graphs in validation.values():
        pred, truth, _ = ensemble(graphs, shrink)
        scores.append(np.mean((pred - truth) ** 2))
    tuning.append(dict(shrink=shrink, validation_rmse=float(np.sqrt(np.mean(scores)))))
selected = min(tuning, key=lambda row: row["validation_rmse"])
pd.DataFrame(tuning).to_csv(evidence / "validation_selection.csv", index=False)
print(f"Selected only on validation: {selected}", flush=True)


def metrics(truth, pred):
    variable = np.var(truth.astype(float), axis=0) > 1e-10
    return dict(R2=float(r2_score(truth.ravel(), pred.ravel())),
                mean_variable_bus_R2=float(r2_score(truth[:, variable], pred[:, variable])),
                RMSE_pu=float(np.sqrt(np.mean((truth - pred) ** 2))),
                MAE_pu=float(np.mean(np.abs(truth - pred))),
                max_abs_error_pu=float(np.max(np.abs(truth - pred))))


records, seed_records = [], []
test_groups = {None: data["test_intact"], **data["test_outages"]}
for code, rows in test_groups.items():
    graphs = graphs_for(rows, code)
    pred, truth, base = ensemble(graphs, selected["shrink"])
    old_path = "intact_predictions.npz" if code is None else f"outage_{code}_predictions.npz"
    old = np.load(IMPROVED_RUN_DIR / "evidence" / old_path)
    assert np.array_equal(truth, old["target"])
    old_prediction = old["ridge"] if code is None else old["hybrid"]
    np.savez_compressed(evidence / f"predictions_{code}.npz", target=truth, old_hybrid=old_prediction,
                        linear_ac=base, physics_gnn=pred, loads=np.stack([r[0] for r in rows]))
    for name, values in (("Previous hybrid", old_prediction), ("Linear AC approximation", base),
                         ("Linear AC + residual GNN", pred)):
        records.append(dict(outage_code=-1 if code is None else code, model=name, samples=len(rows), **metrics(truth, values)))
    for seed, model in zip(SEEDS, seed_models):
        values, _, _ = predict(model, graphs)
        values = base + selected["shrink"] * (values - base)
        seed_records.append(dict(seed=seed, outage_code=-1 if code is None else code, **metrics(truth, values)))
    print(f"Test {code}: previous R2={metrics(truth, old_prediction)['R2']:.4f}, linear AC={metrics(truth, base)['R2']:.4f}, "
          f"new hybrid={metrics(truth, pred)['R2']:.4f}; temporal R2={metrics(truth, pred)['mean_variable_bus_R2']:.4f}", flush=True)
pd.DataFrame(records).to_csv(evidence / "model_metrics.csv", index=False)
pd.DataFrame(seed_records).to_csv(evidence / "seed_metrics.csv", index=False)
summary = pd.DataFrame(records).query("outage_code >= 0").groupby("model").agg(
    mean_outage_R2=("R2", "mean"), mean_temporal_R2=("mean_variable_bus_R2", "mean"),
    mean_outage_RMSE_pu=("RMSE_pu", "mean"), worst_absolute_error_pu=("max_abs_error_pu", "max"))
summary.to_csv(evidence / "outage_summary.csv")
joblib.dump(dict(physics=physics, node_mean=node_mean, node_scale=node_scale, edge_mean=edge_mean,
                 edge_scale=edge_scale, seeds=SEEDS, correction_scale=CORRECTION_SCALE, shrink=selected["shrink"]),
            models / "physics_preprocessing.joblib")
manifest = dict(status="complete", evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
                input_signature=data["signature"], selected=selected, seed_results=histories,
                reference="Mean intact training-period voltages and angles; no outage labels used in electrical feature construction",
                test_status="Reused internal benchmark; excluded from this run's fitting and numerical selection",
                source_sha256={name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
                               for name in ("optimize_outage_models.py", "physics_voltage_estimator.py")})
(run / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(summary.to_string(), flush=True)

"""Validation-selected nodewise residual MLP ablation using the GNN's fixed inputs."""

from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import joblib
import numpy as np
import torch
from torch import nn
from gridflow_evaluation.metrics import voltage_metrics
from physics_voltage_estimator import PhysicsHybridEstimator
from project_paths import IMPROVED_RUN_DIR, OUTAGE_RUN_DIR


class ResidualMLP(nn.Module):
    """Shared nodewise network: same 20 features, no edge message passing."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(20, 96), nn.Linear(96, 96), nn.Linear(96, 96)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(96) for _ in range(3)])
        self.head = nn.Linear(96, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, mask):
        h = x
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            z = torch.nn.functional.gelu(layer(h))
            h = norm(z if i == 0 else h + z)
        return self.head(h).squeeze(-1) * mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    estimator = PhysicsHybridEstimator()
    b = estimator.bundle
    data = joblib.load(IMPROVED_RUN_DIR / "scenario_cache.joblib")
    if set(data["signature"]["train_codes"]) & set(data["signature"]["test_codes"]):
        raise ValueError("topology overlap")
    if set(data["signature"]["val_codes"]) & set(data["signature"]["test_codes"]):
        raise ValueError("topology overlap")
    protocol = {
        "seeds": [42, 123, 456],
        "hidden": 96,
        "max_epochs": 120,
        "patience": 22,
        "batch_size": 128,
        "lr": 0.0005,
        "weight_decay": 0.00001,
        "gradient_clip": 2.0,
        "selection": "Equal-weight validation-topology RMSE; shrink multiplier selected only on validation.",
        "scope": "Shared per-node residual MLP with identical normalized physics/node-identity features. No message passing or edge attributes. Same training rows, loss, optimizer schedule, max epochs, seeds and early stopping rule as original GNN. Width differs; counts reported. Reused internal test benchmark, not independent validation.",
    }
    files = [
        Path(__file__),
        Path("physics_voltage_estimator.py"),
        IMPROVED_RUN_DIR / "scenario_cache.joblib",
        OUTAGE_RUN_DIR / "models/physics_preprocessing.joblib",
    ]
    manifest = {
        "status": "running",
        "protocol": protocol,
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "dirty_worktree": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "versions": {
            k: importlib.metadata.version(k)
            for k in ["torch", "numpy", "pandapower", "torch-geometric"]
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    def prepare(rows, code):
        x = np.stack([r[0] for r in rows])
        y = np.stack([r[1] for r in rows])
        base, nodes = b["physics"].features(x, code)
        nodes = (nodes - b["node_mean"]) / b["node_scale"]
        mask = np.broadcast_to(~b["physics"].topology(code)["fixed"], base.shape).copy()
        return tuple(
            torch.tensor(a, dtype=torch.float32)
            for a in [nodes, (y - base) / b["correction_scale"], mask, base, y]
        )

    train = [prepare(data["train_intact"], None)] + [
        prepare([r for r in data["train_outages"] if r[2] == code], code)
        for code in data["signature"]["train_codes"]
    ]
    training = tuple(torch.cat([a[i] for a in train]) for i in range(5))
    validation = [prepare(data["val_intact"], None)] + [
        prepare([r for r in data["val_outages"] if r[2] == code], code)
        for code in data["signature"]["val_codes"]
    ]

    @torch.no_grad()
    def score(model):
        model.eval()
        scores = []
        for x, y, mask, base, truth in validation:
            pred = base + b["correction_scale"] * model(x, mask)
            scores.append(float(torch.mean((pred - truth) ** 2)))
        return float(np.sqrt(np.mean(scores)))

    models = []
    history = []
    start = time.perf_counter()
    for seed in protocol["seeds"]:
        torch.manual_seed(seed)
        model = ResidualMLP()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=protocol["lr"], weight_decay=protocol["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=7, factor=0.5, min_lr=1e-5
        )
        best = score(model)
        best_epoch = 0
        stale = 0
        weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for epoch in range(1, protocol["max_epochs"] + 1):
            model.train()
            order = torch.randperm(len(training[0]))
            for ids in order.split(protocol["batch_size"]):
                x, y, mask, _, _ = [a[ids] for a in training]
                optimizer.zero_grad(set_to_none=True)
                loss = (((model(x, mask) - y) ** 2) * mask).sum() / mask.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            current = score(model)
            scheduler.step(current)
            history.append(dict(seed=seed, epoch=epoch, validation_rmse=current))
            if current < best - 1e-7:
                best = current
                best_epoch = epoch
                stale = 0
                weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"seed={seed} epoch={epoch} validation_rmse={current:.7f}",
                    flush=True,
                )
            if stale >= protocol["patience"]:
                break
        model.load_state_dict(weights)
        model.eval()
        models.append(model)
        torch.save(weights, args.output / f"mlp_seed_{seed}.pt")
        print(
            f"seed={seed} selected_epoch={best_epoch} validation_rmse={best:.7f}",
            flush=True,
        )
    tuning = []
    with torch.no_grad():
        for shrink in [0.0, 0.25, 0.5, 0.75, 1.0]:
            scores = []
            for x, y, mask, base, truth in validation:
                correction = torch.stack([model(x, mask) for model in models]).mean(
                    dim=0
                )
                pred = base + b["correction_scale"] * shrink * correction
                scores.append(float(torch.mean((pred - truth) ** 2)))
            tuning.append(
                dict(shrink=shrink, validation_rmse=float(np.sqrt(np.mean(scores))))
            )
    selected = min(tuning, key=lambda r: r["validation_rmse"])
    (args.output / "validation_selection.json").write_text(
        json.dumps(tuning, indent=2), encoding="utf-8"
    )
    # Freeze checkpoints and selection before reading test prediction files.
    (args.output / "selection.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    results = []
    for code in [None, 0, 4, 8, 12, 15, 19]:
        with np.load(OUTAGE_RUN_DIR / "evidence" / f"predictions_{code}.npz") as z:
            base, nodes = b["physics"].features(z["loads"], code)
            x = torch.tensor(
                (nodes - b["node_mean"]) / b["node_scale"], dtype=torch.float32
            )
            mask = torch.tensor(
                ~b["physics"].topology(code)["fixed"], dtype=torch.float32
            )
            with torch.no_grad():
                correction = (
                    torch.stack([model(x, mask) for model in models])
                    .mean(dim=0)
                    .numpy()
                )
            pred = base + b["correction_scale"] * selected["shrink"] * correction
            np.savez_compressed(
                args.output / f"predictions_{code}.npz",
                target=z["target"],
                loads=z["loads"],
                residual_mlp=pred,
                physics_gnn=z["physics_gnn"],
                linear_ac=z["linear_ac"],
            )
            for name, values in [
                ("residual_mlp", pred),
                ("physics_gnn", z["physics_gnn"]),
                ("linear_ac", z["linear_ac"]),
            ]:
                results.append(
                    dict(
                        outage_code=code,
                        model=name,
                        **voltage_metrics(z["target"], values),
                    )
                )
    manifest.update(
        status="complete",
        selected=selected,
        training_seconds=time.perf_counter() - start,
        mlp_parameters=sum(p.numel() for p in models[0].parameters()),
        gnn_parameters=sum(p.numel() for p in estimator.models[0].parameters()),
    )
    for name, value in [
        ("manifest", manifest),
        ("training", history),
        ("metrics", results),
    ]:
        (args.output / f"{name}.json").write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

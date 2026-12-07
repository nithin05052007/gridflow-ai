"""Fresh, frozen load-shift evaluation of the existing physics/GNN estimator."""

from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
import joblib
import numpy as np
import pandapower as pp
import torch
from gridflow_evaluation.metrics import voltage_metrics
from physics_voltage_estimator import PhysicsHybridEstimator
from project_paths import IMPROVED_RUN_DIR, OUTAGE_RUN_DIR

PROTOCOL = {
    "seed": 20261207,
    "samples_per_topology_per_regime": 32,
    "codes": [None, 0, 4, 8, 12, 15, 19],
    "regimes": {"mild": [0.9, 1.1], "moderate": [0.75, 1.25], "high_load": [1.2, 1.5]},
    "lower_pu": 0.95,
    "upper_pu": 1.05,
    "scope": "New synthetic loads on the same IEEE 14-bus grid. No external or cross-grid validation. Frozen existing GNN; no tuning from stress results.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol", type=Path, default=Path("docs/stress_protocol.json")
    )
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol != PROTOCOL:
        raise ValueError("Protocol differs from the predeclared experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    estimator = PhysicsHybridEstimator()
    data = joblib.load(IMPROVED_RUN_DIR / "scenario_cache.joblib")
    source = np.stack([r[0] for r in data["train_intact"]])
    template = deepcopy(estimator.bundle["physics"].template)
    template.gen["vm_pu"] = 1.0
    template.ext_grid["vm_pu"] = 1.0
    files = [
        *sorted((OUTAGE_RUN_DIR / "models").glob("*")),
        IMPROVED_RUN_DIR / "scenario_cache.joblib",
        Path(__file__),
        args.protocol,
    ]
    manifest = {
        "status": "running",
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "dirty_worktree": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "protocol": protocol,
        "platform": platform.platform(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in [
                "numpy",
                "torch",
                "torch-geometric",
                "pandapower",
                "scipy",
                "pandas",
            ]
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    rng = np.random.default_rng(protocol["seed"])
    rows = []
    exclusions = []
    for regime, (lo, hi) in protocol["regimes"].items():
        n = protocol["samples_per_topology_per_regime"]
        indices = rng.integers(0, len(source), n)
        factors = rng.uniform(lo, hi, (n, 14))
        loads = source[indices].astype(float) * np.c_[factors, factors]
        for code in protocol["codes"]:
            truth = []
            linear = []
            learned = []
            kept = []
            latency = []
            for i, x in enumerate(loads):
                net = deepcopy(template)
                if code is not None:
                    if code < len(net.line):
                        net.line.at[code, "in_service"] = False
                    else:
                        net.trafo.at[code - len(net.line), "in_service"] = False
                for bus, ids in net.load.groupby("bus").groups.items():
                    net.load.loc[ids, "p_mw"] = x[int(bus)] / len(ids)
                    net.load.loc[ids, "q_mvar"] = x[14 + int(bus)] / len(ids)
                try:
                    pp.runpp(net, numba=False)
                    target = net.res_bus.vm_pu.to_numpy().copy()
                    if not np.isfinite(target).all():
                        raise ValueError("nonfinite reference")
                except (pp.LoadflowNotConverged, ValueError) as exc:
                    exclusions.append(
                        dict(
                            regime=regime,
                            outage_code=code,
                            sample_id=i,
                            source_row=int(indices[i]),
                            reason=type(exc).__name__,
                        )
                    )
                    continue
                start = time.perf_counter()
                predicted = estimator.predict(x[:14], x[14:], code)
                latency.append((time.perf_counter() - start) * 1000)
                truth.append(target)
                learned.append(predicted)
                linear.append(estimator.bundle["physics"].features(x, code)[0][0])
                kept.append(i)
            np.savez_compressed(
                args.output / f"{regime}_{code}.npz",
                loads=loads,
                target=np.array(truth),
                linear_ac=np.array(linear),
                physics_gnn=np.array(learned),
                valid_sample_ids=kept,
                source_indices=indices,
                factors=factors,
            )
            for name, pred in [
                ("Linear AC approximation", linear),
                ("Linear AC + residual GNN", learned),
            ]:
                metrics = voltage_metrics(truth, pred) if kept else None
                rows.append(
                    dict(
                        regime=regime,
                        outage_code=code,
                        model=name,
                        attempted=n,
                        valid=len(kept),
                        excluded=n - len(kept),
                        metrics=metrics,
                    )
                )
            print(
                f"{regime} outage={code}: {len(kept)}/{n} solved; GNN RMSE={rows[-1]['metrics']['rmse_pu'] if kept else None}",
                flush=True,
            )
    (args.output / "metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.output / "exclusions.json").write_text(
        json.dumps(exclusions, indent=2), encoding="utf-8"
    )
    manifest.update(
        status="complete",
        attempted=len(protocol["regimes"]) * len(protocol["codes"]) * n,
        excluded=len(exclusions),
    )
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

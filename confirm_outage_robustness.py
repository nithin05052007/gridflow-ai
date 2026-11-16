"""One-shot post-selection confirmation on newly simulated load perturbations.

These are synthetic confirmation cases, not external real-world measurements.
No candidate is tuned or selected using these results.
"""
import json
import pickle
from copy import deepcopy
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pandapower as pp
from sklearn.metrics import r2_score
from physics_voltage_estimator import PhysicsHybridEstimator
from hybrid_voltage_estimator import HybridVoltageEstimator
from project_paths import GRID_DIR, IMPROVED_RUN_DIR, BASE_DIR

run = BASE_DIR / "results/runs/outage-physics-20261028"
data = joblib.load(IMPROVED_RUN_DIR / "scenario_cache.joblib")
SEED, N_PER_TOPOLOGY = 20261028, 100
codes = [None, 0, 4, 8, 12, 15, 19]
protocol = dict(seed=SEED, samples_per_topology=N_PER_TOPOLOGY, codes=codes,
                source="Random training-period intact load rows, multiplied per bus by independent Uniform(0.9,1.1) factors shared by P and Q",
                selection="Models and correction multiplier frozen before generating confirmation targets",
                scope="Fresh synthetic load stress, not a new grid or real-world dataset")
(run / "confirmation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
estimator, old = PhysicsHybridEstimator(run), HybridVoltageEstimator()
with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    template = pickle.load(f)
template.gen["vm_pu"] = 1.0
template.ext_grid["vm_pu"] = 1.0
rng = np.random.default_rng(SEED)
training_loads = np.stack([r[0] for r in data["train_intact"]])
source_indices = rng.integers(0, len(training_loads), N_PER_TOPOLOGY)
factor = rng.uniform(0.9, 1.1, (N_PER_TOPOLOGY, 14))
loads = training_loads[source_indices].astype(float) * np.c_[factor, factor]
records = []
for code in codes:
    targets, previous, approximate, new, valid_ids = [], [], [], [], []
    for i, x in enumerate(loads):
        net = deepcopy(template)
        if code is not None:
            if code < len(net.line):
                net.line.at[code, "in_service"] = False
            else:
                net.trafo.at[code - len(net.line), "in_service"] = False
        for bus, indices in net.load.groupby("bus").groups.items():
            net.load.loc[indices, "p_mw"] = x[int(bus)] / len(indices)
            net.load.loc[indices, "q_mvar"] = x[14 + int(bus)] / len(indices)
        try:
            pp.runpp(net, numba=True)
            truth = net.res_bus.vm_pu.to_numpy().copy()
            if not np.isfinite(truth).all():
                continue
        except pp.LoadflowNotConverged:
            continue
        targets.append(truth)
        previous.append(old.predict(x[:14], x[14:], code))
        approximate.append(estimator.bundle["physics"].features(x, code)[0][0])
        new.append(estimator.predict(x[:14], x[14:], code))
        valid_ids.append(i)
    targets = np.asarray(targets)
    for name, predictions in (("Previous hybrid", previous), ("Linear AC approximation", approximate),
                               ("Linear AC + residual GNN", new)):
        predictions = np.asarray(predictions)
        variable = np.var(targets, axis=0) > 1e-10
        records.append(dict(outage_code=-1 if code is None else code, model=name, valid_cases=len(targets),
                            invalid_cases=N_PER_TOPOLOGY - len(targets),
                            R2=r2_score(targets.ravel(), predictions.ravel()),
                            mean_variable_bus_R2=r2_score(targets[:, variable], predictions[:, variable]),
                            RMSE_pu=float(np.sqrt(np.mean((targets - predictions) ** 2))),
                            max_abs_error_pu=float(np.max(np.abs(targets - predictions)))))
    np.savez_compressed(run / "evidence" / f"confirmation_{code}.npz", loads=loads[valid_ids], target=targets,
                        previous=previous, linear_ac=approximate, physics_gnn=new, source_indices=source_indices[valid_ids])
    print(f"Confirmation {code}: {len(targets)} solved; new R2={records[-1]['R2']:.4f}", flush=True)
frame = pd.DataFrame(records)
frame.to_csv(run / "evidence/confirmation_metrics.csv", index=False)
summary = frame.query("outage_code >= 0").groupby("model")[["R2", "mean_variable_bus_R2", "RMSE_pu"]].mean()
summary.to_csv(run / "evidence/confirmation_summary.csv")
print(summary.to_string(), flush=True)

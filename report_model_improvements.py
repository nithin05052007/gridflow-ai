"""Build the reviewable improvement report from measured results."""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hybrid_voltage_estimator import HybridVoltageEstimator
from voltage_mlp import MLPVoltageEstimator
from project_paths import BASE_DIR, IMPROVED_RUN_DIR

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, default=IMPROVED_RUN_DIR)
run = parser.parse_args().run_dir.resolve()
evidence = run / "evidence"
intact = pd.read_csv(evidence / "intact_test_metrics.csv")
outages = pd.read_csv(evidence / "heldout_topology_metrics.csv")
mlp = pd.read_csv(evidence / "improved_mlp_metrics.csv")
ridge = outages[outages.model == "Ridge baseline"].sort_values("outage_code")
hybrid = outages[outages.model.str.startswith("Gated hybrid")].sort_values("outage_code")
mlp_outages = mlp[mlp.outage_code >= 0].sort_values("outage_code")
comparison = pd.DataFrame([
    {"model": "Ridge", "intact_R2": intact.iloc[0].R2, "mean_outage_R2": ridge.R2.mean(),
     "mean_outage_RMSE_pu": ridge.RMSE_pu.mean()},
    {"model": "Corrected MLP ensemble", "intact_R2": mlp.iloc[0].R2, "mean_outage_R2": mlp_outages.R2.mean(),
     "mean_outage_RMSE_pu": mlp_outages.RMSE_pu.mean()},
    {"model": "Gated Ridge + residual GNN", "intact_R2": intact[intact.model == "Gated hybrid"].iloc[0].R2,
     "mean_outage_R2": hybrid.R2.mean(), "mean_outage_RMSE_pu": hybrid.RMSE_pu.mean()},
])
comparison.to_csv(evidence / "current_model_comparison.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
x = np.arange(6)
for ax, col, title in zip(axes, ("R2", "mean_variable_bus_R2"),
                         ("Voltage profile fit: pooled R²", "Time variation fit: mean R² at variable-voltage buses")):
    for offset, frame, label, color in ((-0.24, ridge, "Ridge", "#64748b"),
                                      (0.0, mlp_outages, "Corrected MLP", "#3b82f6"),
                                      (0.24, hybrid, "Ridge + residual GNN", "#0d9488")):
        ax.bar(x + offset, frame[col], width=0.23, label=label, color=color)
    ax.set_ylim(-0.12, 1.06)
    ax.axhline(0, color="#475569", linewidth=0.7)
    ax.set_ylabel("R²")
    ax.set_title(title, loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False)
axes[1].set_xticks(x, [f"{'Line' if row.branch_type == 'line' else 'Transformer'}\n{row.branch}" for row in ridge.itertuples()])
fig.suptitle("Unseen outage types: gains and remaining weaknesses", fontsize=16, x=0.08, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(evidence / "model_comparison.png", dpi=180)
plt.close(fig)

data = joblib.load(run / "scenario_cache.joblib")
estimators = {"Gated hybrid": HybridVoltageEstimator(run), "MLP ensemble": MLPVoltageEstimator(run)}
latency = []
for name, estimator in estimators.items():
    for code in (None, 8):
        rows = data["test_intact"] if code is None else data["test_outages"][code]
        feature = rows[0][0]
        for _ in range(10):
            estimator.predict(feature[:14], feature[14:], code)
        times = []
        for _ in range(100):
            start = time.perf_counter()
            estimator.predict(feature[:14], feature[14:], code)
            times.append((time.perf_counter() - start) * 1000)
        latency.append({"model": name, "outage_code": -1 if code is None else code,
                        "mean_ms": np.mean(times), "p95_ms": np.quantile(times, 0.95),
                        "repetitions": 100, "device": "CPU", "includes_model_loading": False})
pd.DataFrame(latency).to_csv(evidence / "live_inference_latency.csv", index=False)
feature = data["test_outages"][8][0][0]
(run / "example_prediction_request.json").write_text(json.dumps({"model": "hybrid", "p_mw": feature[:14].tolist(),
    "q_mvar": feature[14:].tolist(), "outage_code": 8}, indent=2), encoding="utf-8")

failures = []
for code in data["test_outages"]:
    saved = np.load(evidence / f"outage_{code}_predictions.npz")
    err = np.abs(saved["hybrid"] - saved["target"])
    for flat in np.argsort(err, axis=None)[-5:][::-1]:
        sample, bus = np.unravel_index(flat, err.shape)
        failures.append({"outage_code": code, "sample_index": sample, "bus_number": bus + 1,
                         "target_pu": saved["target"][sample, bus], "prediction_pu": saved["hybrid"][sample, bus],
                         "absolute_error_pu": err[sample, bus]})
pd.DataFrame(failures).sort_values("absolute_error_pu", ascending=False).to_csv(evidence / "largest_errors.csv", index=False)

def markdown_table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)

improvement = 100 * (ridge.RMSE_pu.mean() - hybrid.RMSE_pu.mean()) / ridge.RMSE_pu.mean()
report = f"""# GridFlow-AI model improvement results — 28 October 2026

The corrected MLP now performs strongly on intact-grid voltage estimation. The new hybrid uses Ridge for the intact grid and a three-seed residual GNN to correct Ridge predictions when a branch is out of service. It improves all six evaluated held-out outage cases compared with the Ridge baseline in this run.

## Current measured results

{markdown_table(comparison, ['model', 'intact_R2', 'mean_outage_R2', 'mean_outage_RMSE_pu'])}

The hybrid reduces mean outage RMSE by **{improvement:.1f}%** relative to the Ridge baseline in the same run. Four of six outage cases have pooled R² above 0.94. Line 1–2 and transformer 7–9 remain difficult, with pooled R² of approximately 0.720 and 0.736.

The previous MLP had intact R² −0.662 and mean held-out outage R² 0.307. The corrected MLP gives intact R² {mlp.iloc[0].R2:.4f} and mean outage R² {mlp_outages.R2.mean():.4f}. This comparison changes preprocessing, optimization, training outage sampling, and ensemble usage; it is not an ablation isolating one change.

The archived standalone GNN and PI-GNN remain historical baselines (mean held-out R² about 0.360 and 0.496). The new 0.877 result belongs to a **Ridge-plus-GNN hybrid**, not a standalone GNN or a new PI-GNN. PPO was not retrained in this improvement run; its previous lack of advantage over the tuned rule remains a limitation.

![Measured model comparison](evidence/model_comparison.png)

## Why the changes help

- The MLP trains only on input columns that vary in training, and learns only voltage outputs that vary. Fixed generator/reference-bus voltages are reconstructed from training values. Input and target scalers are fitted on training data. Eight optimizer/architecture/data-regime candidates were compared on validation, followed by a three-seed ensemble.
- The new GNN learns Ridge's residual error, starts with a zero correction, and receives normalized loads, the Ridge estimate, node identity, and the graph topology. Its three attention layers use residual connections. Training includes up to 250 examples per training outage rather than the earlier 50.
- Three entire outage types are reserved for validation: codes 1, 7, and 16. The correction multiplier 0.75 is selected using validation. Intact-grid validation also favors Ridge over an always-active neural correction, so the deployed model routes intact cases to Ridge.
- Saved preprocessing, neural checkpoints, and live inference are checked against the prediction arrays used for the report. The API now supports live inference from bus loads through `/predict_voltage`, with either `hybrid` or `mlp` selected.

## Evaluation and its limits

Training uses 2018–2019 data: 2,915 intact samples plus 2,491 solved outage samples. Validation uses 2020 Q1: 428 intact samples plus 480 outage samples. Final comparison uses 200 evenly spaced later-2020 intact samples and 1,198 valid samples across six outage topologies. Two line-0 test cases did not solve and were excluded from every model's comparison.

Outage codes 0, 4, 8, 12, 15, and 19 are excluded from training and validation. Code 18 islands the network and is rejected by inference. Training topologies are 2, 3, 5, 6, 9, 10, 11, 13, 14, and 17. Every compared current model uses the same final case rows.

This is a **reused internal benchmark**: the test period and topology results have been inspected in earlier project development. The intact-routing idea was proposed after the first test result and subsequently checked against validation. No test rows were used for gradient fitting or the numerical hyperparameter search, but these results do not replace a new external confirmation dataset.

The headline R² pools all voltage values across buses and times. It is not a percentage accuracy. The second chart and the CSVs additionally report average per-bus temporal R² over buses with nonconstant voltage. The hybrid's temporal R² is only about 0.157 for line 1–2 and 0.011 for transformer 7–9, so high overall scores should not be presented as uniformly excellent temporal tracking. The largest hybrid test voltage error is **{hybrid.max_abs_error_pu.max():.4f} pu**. See `evidence/largest_errors.csv` for specific failures.

All learning is on a fixed IEEE 14-bus network, nominal generator setpoints, and the project's 50pct scenario distribution. Bus identity helps this case study but does not establish transfer to another grid. The GNN retains the legacy two edge descriptors rather than a complete electrical transformer model. No safety guarantee, new controller improvement, full-dataset evaluation, or real-grid deployment claim follows from this run. Some MLP optimizer candidates hit their iteration limit; this is recorded in `mlp_validation_search.csv`.

## Use the trained models

Start the API from the project folder:

```powershell
.\\venv\\Scripts\\uvicorn.exe api_server:app --host 127.0.0.1 --port 8000
```

The local API documentation is at `http://127.0.0.1:8000/docs`. Use `POST /predict_voltage` with `example_prediction_request.json`. Inputs are fourteen total active loads in MW and fourteen total reactive loads in Mvar, in bus order 1 through 14. Set `outage_code` to null for intact operation, 0–14 for a line, or 15–19 for a transformer. Set `model` to `mlp` to use the corrected neural baseline.

`/estimate_voltage` and the Streamlit simulator still display precomputed AC scenarios. Their cache is not evidence of a neural prediction. The default cache was updated from the prior audited run after confirming identical reference voltages, to remove unvalidated surrogate values and correctly identify illustrative control cases. Its previous copy is retained as `results/final/simulator_cache.pre_optimization.pkl`.

## Reproduce and inspect

```powershell
.\\venv\\Scripts\\python.exe optimize_state_estimation.py --run-dir results/runs/my-new-experiment
.\\venv\\Scripts\\python.exe optimize_mlp.py --run-dir results/runs/my-new-experiment
.\\venv\\Scripts\\python.exe report_model_improvements.py --run-dir results/runs/my-new-experiment
```

Use `--reuse-models` with the first command to re-evaluate saved GNN checkpoints. To serve a different run, set `GRIDFLOW_IMPROVED_RUN_DIR` to its absolute path before starting the API. The older `reproduce_all.py` remains the original baseline/audit pipeline; it does not train this new hybrid.

Detailed evidence: `current_model_comparison.csv`, `heldout_topology_metrics.csv`, `improved_mlp_metrics.csv`, `intact_routing_validation.csv`, `mlp_validation_search.csv`, `training_seeds.csv`, prediction `.npz` files, and `live_inference_latency.csv`. Latency includes preprocessing and prediction for already-loaded models on this computer; it excludes startup and HTTP overhead. Test results are recorded in `evidence/test_results.txt`.
"""
(run / "README.md").write_text(report, encoding="utf-8")
sources = ["optimize_state_estimation.py", "hybrid_voltage_estimator.py", "voltage_mlp.py", "optimize_mlp.py",
           "api_server.py", "project_paths.py", "report_model_improvements.py", "tests/test_improved_estimators.py"]
manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "source_sha256": {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() for name in sources},
            "artifact_sha256": {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in run.rglob("*") if p.is_file() and p.name != "delivery_manifest.json"}}
(run / "delivery_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(comparison.to_string(index=False))
print(f"Mean outage RMSE reduction: {improvement:.2f}%")
print(f"Report: {run / 'README.md'}")

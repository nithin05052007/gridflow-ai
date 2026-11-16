"""Publish measured outage-estimation results and reproducibility metadata."""
import hashlib
import json
import platform
from importlib.metadata import version
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from physics_voltage_estimator import PhysicsHybridEstimator
from project_paths import BASE_DIR, OUTAGE_RUN_DIR

run, evidence = OUTAGE_RUN_DIR, OUTAGE_RUN_DIR / "evidence"
metrics = pd.read_csv(evidence / "model_metrics.csv")
summary = pd.read_csv(evidence / "outage_summary.csv").set_index("model")
confirmation = pd.read_csv(evidence / "confirmation_metrics.csv")
new = metrics.query("model == 'Linear AC + residual GNN' and outage_code >= 0").sort_values("outage_code")
old = metrics.query("model == 'Previous hybrid' and outage_code >= 0").sort_values("outage_code")
physical = metrics.query("model == 'Linear AC approximation' and outage_code >= 0").sort_values("outage_code")
names = {0: "Line 1–2", 4: "Line 2–5", 8: "Line 6–12", 12: "Line 10–11", 15: "Transformer 4–7", 19: "Transformer 7–9"}
comparison = pd.DataFrame({"Outage": [names[c] for c in new.outage_code],
                           "Previous pooled R2": old.R2.values, "New pooled R2": new.R2.values,
                           "Previous temporal R2": old.mean_variable_bus_R2.values,
                           "New temporal R2": new.mean_variable_bus_R2.values})
comparison.to_csv(evidence / "before_after.csv", index=False)
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
x = np.arange(6)
for ax, column, title in zip(axes, ("R2", "mean_variable_bus_R2"),
                            ("Overall voltage profile: pooled R²", "Tracking over time: mean R² at variable-voltage buses")):
    for offset, frame, label, color in ((-0.24, old, "Previous Ridge + GNN", "#64748b"),
                                      (0, physical, "Linear AC approximation", "#e4a044"),
                                      (0.24, new, "Linear AC + residual GNN", "#0d9488")):
        ax.bar(x + offset, frame[column], width=0.23, color=color, label=label)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("R²")
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False)
axes[1].set_xticks(x, [names[c].replace(" ", "\n", 1) for c in new.outage_code])
fig.suptitle("Outage prediction improves with electrical structure", x=0.08, ha="left", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(evidence / "outage_comparison.png", dpi=180)
plt.close(fig)

estimator = PhysicsHybridEstimator(run)
latency = []
for code in (None, 0, 19):
    saved = np.load(evidence / f"predictions_{code}.npz")
    sample = saved["loads"][0]
    for _ in range(10):
        estimator.predict(sample[:14], sample[14:], code)
    durations = []
    for _ in range(100):
        start = time.perf_counter()
        estimator.predict(sample[:14], sample[14:], code)
        durations.append((time.perf_counter() - start) * 1000)
    latency.append(dict(outage_code=-1 if code is None else code, mean_ms=np.mean(durations),
                        p95_ms=np.quantile(durations, 0.95), repetitions=100, device="CPU", model_loading_included=False))
pd.DataFrame(latency).to_csv(evidence / "inference_latency.csv", index=False)
sample = np.load(evidence / "predictions_19.npz")["loads"][0]
(run / "example_prediction_request.json").write_text(json.dumps(dict(model="physics", p_mw=sample[:14].tolist(),
    q_mvar=sample[14:].tolist(), outage_code=19), indent=2), encoding="utf-8")

def table(frame):
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)

outage_reduction = 100 * (1 - new.RMSE_pu.mean() / old.RMSE_pu.mean())
neural_reduction = 100 * (1 - new.RMSE_pu.mean() / physical.RMSE_pu.mean())
confirm_new = confirmation.query("model == 'Linear AC + residual GNN' and outage_code >= 0")
seed_metrics = pd.read_csv(evidence / "seed_metrics.csv")
seed_means = seed_metrics.query("outage_code >= 0").groupby("seed").R2.mean()
intact = metrics.query("model == 'Linear AC + residual GNN' and outage_code == -1").iloc[0]
report = f"""# GridFlow-AI: improved outage predictions — 28 October 2026

The new estimator combines a topology-specific linear AC approximation with a three-seed residual graph neural network. It improves both the overall voltage profile and tracking over time on the fixed six-outage benchmark. It is now the default model for the live `/predict_voltage` API.

## Measured improvement

| Measure | Previous Ridge + GNN | New electrical approximation + GNN |
| --- | ---: | ---: |
| Mean outage pooled R² | {old.R2.mean():.4f} | {new.R2.mean():.4f} |
| Mean outage per-bus temporal R² | {old.mean_variable_bus_R2.mean():.4f} | {new.mean_variable_bus_R2.mean():.4f} |
| Mean outage RMSE (pu) | {old.RMSE_pu.mean():.6f} | {new.RMSE_pu.mean():.6f} |
| Largest individual test voltage error (pu) | {old.max_abs_error_pu.max():.6f} | {new.max_abs_error_pu.max():.6f} |

Mean outage RMSE falls by **{outage_reduction:.1f}%**. Intact-grid pooled R² is **{intact.R2:.4f}** with RMSE **{intact.RMSE_pu:.6f} pu**. The three individual seed models have mean outage pooled R² from {seed_means.min():.4f} to {seed_means.max():.4f}; the headline result uses their averaged predictions.

{table(comparison)}

![Outage performance comparison](evidence/outage_comparison.png)

R² is not percentage accuracy. Pooled R² measures fit across buses and times together. Temporal R² is calculated separately at each variable-voltage bus and then averaged; buses fixed by generator/reference setpoints are excluded from this temporal metric. Reporting both avoids hiding poor time tracking behind a good static voltage profile.

## Contribution of physics and learning

The electrical approximation alone achieves mean outage pooled R² **{physical.R2.mean():.4f}**, temporal R² **{physical.mean_variable_bus_R2.mean():.4f}**, and mean RMSE **{physical.RMSE_pu.mean():.6f} pu**. The GNN correction further reduces its mean outage RMSE by **{neural_reduction:.1f}%**. This separates the neural contribution from the improvement supplied by the physical starting estimate.

The approximation uses the network admittance matrix, including transformer and shunt effects, and a Jacobian linearization around mean intact voltages and angles from 2018–2019 training data. An outage changes that electrical model. At inference the precomputed affine map produces a voltage/angle estimate; no iterative AC solver is run and no scenario target voltage is read.

The GNN receives loads, approximate voltage magnitudes and angles, the resulting nodal power mismatch, and node identity. Edges use electrical conductance/susceptance in per-unit form. The network learns only the remaining voltage error. Known generator/reference voltage setpoints are enforced exactly. This is a physics-assisted residual GNN; it is separate from the project's older PI-GNN loss experiment.

## Splits and selection

The chronological split and case rows match the preceding optimization run: 2018–2019 training, 2020 Q1 validation, and later-2020 test. Training contains 2,915 intact cases plus 2,491 solved outage cases. Validation uses 428 intact cases plus 480 outage cases.

Training outage codes are 2, 3, 5, 6, 9, 10, 11, 13, 14, 17. Entire outage codes 1, 7, 16 are reserved for validation. Codes 0, 4, 8, 12, 15, 19 remain excluded from fitting and numerical selection. The final comparison uses 200 intact cases and 1,198 solved outage cases. Two original line-0 cases did not converge and are excluded identically for all compared models. Islanding code 18 is unsupported and rejected explicitly.

Three seeds (42, 123, 456) use early stopping on equal-weight validation-topology mean squared error. The correction multiplier is selected from 0, 0.25, 0.5, 0.75, 1.0 using validation only; the chosen value is 1.0. The original internal test period has been inspected in prior project development. It is a reused benchmark, not an untouched external test set.

## Fresh synthetic confirmation

After model selection, a fixed random seed generated 100 new load vectors from random training-period source rows, with independent per-bus factors between 0.9 and 1.1 applied to active and reactive demand together. The same 100 inputs were attempted for each of the six test outages and the intact topology. AC reference values were generated only for this evaluation, after the model and multiplier were frozen. No tuning followed these results.

The new model achieves mean outage pooled R² **{confirm_new.R2.mean():.4f}**, temporal R² **{confirm_new.mean_variable_bus_R2.mean():.4f}**, and mean RMSE **{confirm_new.RMSE_pu.mean():.6f} pu** on the newly simulated valid cases. Of 600 attempted outage cases, **{int(confirm_new.valid_cases.sum())} solved and {int(confirm_new.invalid_cases.sum())} did not**; all failures occurred for line 1–2. The intact confirmation set had 100 valid cases. This is additional synthetic evidence on the same network, not real-world external validation.

## Remaining limits

Line 1–2 is still the hardest case: pooled R² approximately 0.931 and temporal R² 0.759 on the original test. Its worst individual error is about 0.061 pu. A small average error therefore does not establish safety near a voltage limit. The estimator does not detect or certify power-flow solvability; unconverged reference cases are reported as exclusions, not counted as accurate predictions.

The model assumes the same IEEE 14-bus network, nominal 1.0 pu generator/reference setpoints, fixed generation dispatch, known topology, and observed bus loads. This run does not establish transfer to a different network, generator-control settings, unknown topology, missing measurements, or real hardware. PPO and hosting-capacity results were not changed.

## Run and reproduce

```powershell
.\\venv\\Scripts\\uvicorn.exe api_server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` and use `POST /predict_voltage`. The default `model` is `physics`; `hybrid` still selects the previous Ridge-plus-GNN and `mlp` the corrected MLP. `example_prediction_request.json` contains a valid request. The cached simulator and `/estimate_voltage` remain AC scenario lookups.

```powershell
.\\venv\\Scripts\\python.exe optimize_outage_models.py
.\\venv\\Scripts\\python.exe confirm_outage_robustness.py
.\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\venv\\Scripts\\python.exe report_outage_improvements.py
```

The trainer requires the scenario cache from the earlier optimization run. It supports `--run-dir` and `--reuse-models`. Set `GRIDFLOW_OUTAGE_RUN_DIR` to serve another artifact directory. The older audit/reproduction pipeline does not automatically train these new estimators.

Evidence files contain per-topology metrics, individual seed scores, validation choices, all evaluated load/target/prediction arrays, confirmation exclusions, and measured CPU inference latency. Latency includes prediction and preprocessing for already-loaded models with cached topology matrices; it excludes startup and HTTP overhead. Tests verify saved-versus-live prediction agreement, API routing, Jacobians against numerical differentiation, exact fixed-voltage boundaries, bad-input/island rejection, and absence of a full power-flow solver call during inference. Full check output is in `evidence/test_results.txt`.
"""
(run / "README.md").write_text(report, encoding="utf-8")
sources = ["physics_voltage_estimator.py", "optimize_outage_models.py", "confirm_outage_robustness.py",
           "report_outage_improvements.py", "project_paths.py", "api_server.py", "tests/test_physics_estimator.py"]
manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                package_versions={name: version(name) for name in ("torch", "torch-geometric", "pandapower", "numpy", "pandas", "scikit-learn")},
                source_sha256={name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() for name in sources},
                artifact_sha256={str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in run.rglob("*") if p.is_file() and p.name != "delivery_manifest.json"})
(run / "delivery_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Mean outage RMSE reduction vs previous: {outage_reduction:.2f}%")
print(f"Neural correction RMSE reduction vs physical baseline: {neural_reduction:.2f}%")
print(f"Report saved: {run / 'README.md'}")

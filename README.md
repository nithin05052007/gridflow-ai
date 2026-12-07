# GridFlow-AI

**Physics-assisted graph learning for voltage estimation under power-grid outages.**

GridFlow predicts bus voltages from active/reactive loads and known topology on an IEEE 14-bus network. A linearized electrical model supplies a strong starting estimate; a residual graph neural network learns its remaining error. The project exposes inference through FastAPI and retains a separate cached scenario dashboard.

## Measured evidence

| Model | Mean outage RMSE (pu) |
|---|---:|
| Linear electrical approximation | 0.0026151 |
| New residual MLP, same physics/node features | 0.0014455 |
| Linear electrical approximation + residual GNN | **0.0011943** |

The GNN reduces mean outage RMSE by **54.3%** versus the electrical approximation and **17.4%** versus the new MLP ablation. These are equal-weight averages across six outage topologies on a **reused internal simulation benchmark**, not independent real-world accuracy. R² is not percentage accuracy.

The new frozen 672-case load-stress evaluation includes voltage-violation detection, tail errors and explicit reference-solver failures. High-load cases remain difficult. Read the [evidence report](docs/EVIDENCE.md) for full results, comparison fairness, exclusions and limitations.

![Measured comparisons](docs/evidence/comparison.png)

## Verify the main result in a clean clone

This path needs only Python 3.10 and NumPy; it does not retrain models, execute pickle files or require the original 58.7 GB raw CSV.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements/evidence.txt
python -m gridflow_evaluation.evaluate_saved
python -m unittest discover -s tests -p test_evaluation_metrics.py -v
```

The command recomputes every saved topology score and checks it against the original results CSV. It also reports per-bus and per-snapshot voltage-limit confusion counts and P95/P99 errors. CI runs the same evidence checks.

## Model inference and full tests

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/inference.txt
python -m unittest discover -s tests -v
python -m uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. `POST /predict_voltage` accepts 14 active loads, 14 reactive loads and an optional outage code. The bundled [example request](results/runs/outage-physics-20261028/example_prediction_request.json) gives the schema. Models and preprocessing are loaded locally from the committed experiment artifacts; only load trusted pickle/joblib artifacts.

`/estimate_voltage` is a cached AC-scenario lookup. It is not live neural inference. The existing Streamlit dashboard visualizes cached scenarios; its animations do not establish controller performance.

## Reproduce the new experiments

```bash
python -m gridflow_evaluation.stress --output results/portfolio/new-stress
python -m gridflow_evaluation.residual_mlp --output results/portfolio/new-mlp
```

Each output directory must be new. Stress conditions are [fixed in advance](docs/stress_protocol.json). The MLP uses training/validation data for fitting and selection, then evaluates the saved test cases. Three training seeds, parameter counts, selection scores, prediction arrays and source/input hashes are recorded. Both comparisons preserve the existing GNN checkpoint.

The older `reproduce_all.py` runs the original baseline/PPO audit, using the active Python interpreter. It does not reproduce the newer residual estimator. Training the GNN itself still uses `optimize_outage_models.py` and its documented scenario cache.

## Scope

- Known IEEE 14-bus topology, fixed dispatch and nominal generator voltage setpoints.
- Chronological training/validation separation and held-out outage codes; previous development inspected the internal test set.
- No demonstrated cross-grid transfer, field deployment, missing-sensor robustness or safety certification.
- Reference nonconvergence is recorded as exclusion, not prediction success. Worst-case error matters alongside average fit.
- PPO and hosting-capacity experiments are historical; this work does not establish improved control.

Start with [EVIDENCE.md](docs/EVIDENCE.md), [portfolio/interview guidance](docs/PORTFOLIO.md), and the [original outage experiment](results/runs/outage-physics-20261028/README.md). The [historical overview](README_RESEARCH_HISTORY.md) and older reports are retained for provenance and should not override current evidence.

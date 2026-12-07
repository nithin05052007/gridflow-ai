> Historical overview. Use [current README](README.md) and [evidence report](docs/EVIDENCE.md) for supported portfolio claims.

# GridFlow-AI: Physics-Informed GNNs & Deep Reinforcement Learning for Real-Time Voltage Security

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Pandapower](https://img.shields.io/badge/pandapower-2.14.11-orange.svg)](https://www.pandapower.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

**GridFlow-AI** is an end-to-end framework integrating Graph Attention Networks (GATv2), Physics-Informed GNNs (PI-GNN), and Proximal Policy Optimization (PPO) reinforcement learning for real-time voltage monitoring and control under dynamic EV load injections and $N-1$ branch outages.

## Latest model improvement results — 28 October 2026

The newest estimator combines a topology-specific electrical approximation with a residual GNN. Read the [current outage improvement report](results/runs/outage-physics-20261028/README.md) for measured results, limitations, and reproduction commands. The [preceding MLP and Ridge/GNN report](results/runs/state-estimation-optimization-20261028/README.md) documents the earlier improvement round.

| Current estimator | Intact pooled R² | Mean pooled R² across six unseen outage types |
|---|---:|---:|
| Ridge baseline | 0.9976 | 0.8334 |
| Corrected MLP ensemble | 0.9974 | 0.8249 |
| Gated Ridge + residual GNN | 0.9976 | 0.8766 |
| Linear AC approximation + residual GNN (default) | **0.9995** | **0.9881** |

The newest model reduces mean outage RMSE by 78.8% compared with the previous Ridge/GNN hybrid, and by 54.3% compared with its electrical approximation alone. Mean per-bus temporal R² rises from 0.5643 to 0.9554. Fresh simulated load perturbations give mean outage pooled R² 0.9870. Line 1–2 remains difficult, with occasional large errors and nonconvergent reference cases. These results do not establish industrial reliability. Historical standalone GNN, PI-GNN, and PPO results remain separate experiments.

The API offers `POST /predict_voltage` for actual model inference from fourteen active and reactive bus loads. The default is `model: "physics"`; `"hybrid"` selects the preceding Ridge/GNN and `"mlp"` selects the corrected MLP. An example request is saved in the current run directory. Start the API with `.\venv\Scripts\uvicorn.exe api_server:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000/docs`.

---

## ⚡ Quick Start: Reproduce Everything in One Command

Run the original baseline/audit pipeline into a new, traceable results directory. The new hybrid and corrected MLP have separate reproduction commands in the current report above.

```powershell
# 1. Activate Virtual Environment
& 'D:\gridflow ai\venv\Scripts\Activate.ps1'

# 2. Reproduce into results/runs/<run-id>/
python reproduce_all.py

# The pipeline records inputs, source hashes, package versions, commands, logs,
# model checkpoints, evidence tables, and a comparison with the handoff claims.
# Regression and API contract checks run at the end of the pipeline.

# 3. Launch the cached multi-grid simulator
streamlit run app_simulator.py
```

---

## Evidence status

The older handoff documents and `results/final/` tables contain conflicting state-estimation and PPO metrics. Do not cite their historical headline scores as verified results. Cite a specific completed experiment and its evidence under `results/runs/`. The current improvement report above describes the newly trained estimators; the original baseline audit is in `results/runs/20261027T175116Z/`.

The simulator cache contains AC power-flow reference points. Its Ridge/GNN comparison values are intentionally omitted unless validated predictions are available; its control scenarios are illustrative and are not live PPO rollouts. The API uses the trained PPO checkpoint for advisory actions and does not dispatch them to a grid.

---

## 📁 Repository Structure

```
D:\gridflow ai\
├── app_simulator.py               # Streamlit multi-grid digital twin (14-bus & 33-bus)
├── build_simulator_cache.py       # Offline fallback cache generator
├── generate_claims_register.py    # Claims audit extractor
├── generate_final_slides.py       # 12-slide widescreen presentation compiler
├── generate_ieee_paper_6pages.py  # 6-page IEEE conference paper PDF & LaTeX compiler
├── paper/
│   ├── gridflow_paper.tex         # Complete IEEEtran LaTeX source code
│   └── gridflow_paper.pdf         # Compiled 6-page 2-column IEEE conference paper
├── slides/
│   └── final.pptx                 # 12-slide widescreen PowerPoint presentation
├── tests/
│   └── test_simulator.py          # 20 programmatic regression unit tests
├── viva/
│   └── qa_bank.md                 # Complete PhD/MS viva defense examination questions & answers
├── results/final/                 # Historical tables and default simulator cache
│   ├── branch_table.csv           # 20-branch IEEE 14-bus contingency registry
│   ├── case33_hosting_capacity.csv# IEEE 33-bus hosting capacity benchmark
│   ├── case33_models.csv          # IEEE 33-bus intact vs reconfigured model comparison
│   ├── case33_variability.csv     # IEEE 33-bus variability & lateral drop gate
│   ├── claims_register.csv        # Audited register of all quantitative claims
│   ├── controllers.csv            # 6-controller 200-episode benchmark & Wilcoxon test
│   ├── data_definitions.md        # Telemetry decimation & winsorization documentation
│   ├── hosting_capacity.csv       # 1-point step sweeps for all 19 solved outages
│   ├── latency.csv                # Hardware inference timing benchmarks (CPU batch 1 & 64)
│   ├── leave_branches_out.csv     # 5-fold leave-branches-out cross validation
│   ├── outage_models.csv          # 19 solved outage branches x 6 models with 95% CIs
│   ├── partial_obs_noise.csv      # 50/30/20% partial bus observability & 1% noise tests
│   ├── reconciliation.md          # Complete audit & reconciliation of early report drafts
│   ├── sensitivity.csv            # Winsorization, offset, scaling, and placement sweeps
│   └── simulator_cache.pkl        # Precomputed offline simulation fallback cache
└── README.md                      # Master documentation
```

---

## 🔬 Scientific Transparency & Negative Results
Ridge remains a strong intact-grid baseline. The newest GNN corrects a topology-specific electrical approximation, and its contribution is measured against that approximation alone. Pooled R², per-bus temporal R², absolute errors, convergence exclusions, validation choices, and source hashes are recorded. The fixed IEEE 14-bus experiment does not establish performance on other grids. PPO has not demonstrated a reliable advantage over the tuned rule in the latest controller audit. Historical claims of universal GNN superiority, large PPO hosting-capacity gains, or fixed inference speedups should not be repeated without the corresponding current evidence.

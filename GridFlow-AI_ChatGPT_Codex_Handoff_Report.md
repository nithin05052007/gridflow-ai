# GridFlow-AI: Complete Technical Handoff & Implementation Specification for ChatGPT / OpenAI Codex

> **CONFIDENTIAL & ACADEMIC REPRODUCIBILITY DIRECTIVE**  
> **Project Name:** GridFlow-AI: Physics-Informed Graph Neural Networks & Deep Reinforcement Learning for Real-Time EV Voltage Security  
> **Primary Author:** Nithin  
> **Target Audience:** ChatGPT / OpenAI Codex / Automated AI Coding Agent  
> **Python Environment:** Python 3.10 Virtual Environment at `D:\gridflow ai\venv\`  
> **Core Working Directory:** `D:\gridflow ai\`  
> **Status:** Fully Built, Audited, 20/20 Passing Unit Tests, Frozen Numerical Results  

---

## 1. Meta Instructions & Guardrails for ChatGPT / Codex

When continuing work on this codebase, you must adhere strictly to these engineering guardrails:

1. **Frozen Results Directory (`results/final/`):**  
   All CSV files in `D:\gridflow ai\results\final\` (`outage_models.csv`, `controllers.csv`, `claims_register.csv`, `latency.csv`, `sensitivity.csv`, `case33_models.csv`, etc.) are **empirically audited and frozen**. **DO NOT overwrite, modify, or regenerate numbers in this directory** unless explicitly instructed by the user to rerun an experiment from scratch.
2. **Honest Negative Results Must Be Preserved:**  
   GridFlow-AI is an audited, defensible academic project. A key finding of this research is that **classical linear Ridge Regression outperforms complex Graph Neural Networks on intact grids ($R^2 = 0.9996$ vs $0.9984$)**. Do not attempt to "fix" or manipulate the GNN to beat Ridge on intact grids; this negative result is physically sound (quasi-linear Jacobian) and central to the paper's thesis.
3. **Hardware Grounds & Caps:**  
   The **59.6 kW Winsorization Cap** and **1-in-20 Deterministic Decimation** are deliberate, defensible data engineering decisions. Never remove them or revert to raw uncleaned sensor spikes.
4. **Execution Protocol:**  
   Always run Python commands via the virtual environment interpreter:  
   `& "D:\gridflow ai\venv\Scripts\python.exe" <script.py>`

---

## 2. Project Overview & Problem Statement

### 2.1 The Physical Problem
High-density electric vehicle (EV) charging draws heavy active power ($P$ in kW). During peak arrival hours (e.g. 9:00 AM on weekdays), concurrent charging on distribution feeders and transmission load buses causes severe voltage degradation below statutory safety thresholds ($< 0.95\text{ pu}$, ANSI C84.1 / IEEE standards). Prolonged undervoltage causes equipment overheating, transformer degradation, and protection trips.

### 2.2 The Computational Bottleneck
Traditional AC power flow solvers (Newton-Raphson in Pandapower / MATPOWER) take **63.19 ms** per snapshot. While acceptable for offline planning, this is too slow for real-time sub-10 ms reactive grid dispatch loops during fast EV charging transients or sudden line trips.

### 2.3 The Dual-Engine Solution
1. **Engine 1: State Estimation Surrogate (GATv2 / PI-GATv2):**  
   Predicts bus voltage magnitudes in **1.91 ms (33× faster than Newton-Raphson)**. Crucially, while linear models (Ridge) collapse under transmission line outages ($R^2 \approx 0.51$), the Graph Attention Network processes the dynamic graph adjacency matrix, sustaining **$R^2 = 0.9976$** under $N-1$ contingency outages.
2. **Engine 2: Autonomous Voltage Controller (PPO Reinforcement Learning):**  
   A continuous-action Deep RL agent (Proximal Policy Optimization) that dynamically modulates EV charging rates across 5 action dimensions, cutting voltage violations from **100% down to 34%** ($p = 1.18 \times 10^{-35}$, Wilcoxon signed-rank test).

---

## 3. Data Pipeline & Preprocessing Specifications

### 3.1 Raw Data Ingestion (ACN-Data)
- **Source:** Caltech / NASA JPL Adaptive Charging Network (ACN-Data), Pasadena, CA.
- **Raw Scope:** 2.5 years of continuous operation (May 1, 2018 to December 5, 2020), totaling **90,128 uniform 15-minute intervals**.
- **Physical Sites:** 7 charging facilities (`California_Garage_01`, `California_Garage_02`, `LIGO_01`, `N_Wilson_Garage_01`, `S_Wilson_Garage_01`, `Arroyo_Garage_01`, `Parking_Lot_01`).
- **Data Units:** The numbers represent **Active Power ($P$ in kW)** drawn by vehicles. Reactive power is modeled via nominal charger power factor ($\cos\phi = 0.95 \implies Q = P \cdot \tan(\arccos(0.95)) \approx 0.3287 P$).

### 3.2 The 59.6 kW Winsorization Cap (`step1_verify_data.py`)
- **Outlier Detected:** An uncleaned meter reading in `site_load_15min.csv` reported **857.7 kW** at `N_Wilson_Garage_01` on 2020-08-25.
- **Physical Grounding:** The North Wilson garage has only **58 Level-2 EVSE chargers** rated between 6.6 kW and 7.2 kW each. Physical maximum saturation capacity is $\approx 406\text{ kW}$. 857.7 kW was an impossible data-logger queue dump.
- **The Cap:** Saturated at the empirical 99.9th percentile across all 90,128 steps: **59.6 kW** (representing 8 to 10 concurrent charging vehicles, consistent with workplace attendance logs).
- **Result:** Saved in `D:\gridflow ai\output_final\site_load_15min_clean.csv`.

### 3.3 Deterministic Decimation & Diurnal Phase Proof (`step2_build_scenarios.py`)
- **Downsampling Factor:** Sampled **1 in every 20 steps** (`all_ts[::20]`), reducing $90,128 \to 4,507$ steps per scenario ($4,507 \times 4\text{ scenarios} = 18,028$ full AC power flow solves).
- **Mathematical Diurnal Drift Proof:**
  $$\text{Interval} = 20 \times 15\text{ min} = 300\text{ min} = 5.0\text{ hours}$$
  $$\gcd(5, 24) = 1 \quad (\text{Coprime})$$
  Because 5 and 24 share no common factors, a 5-hour step naturally cycles through every single hour of the 24-hour diurnal cycle across consecutive days:
  - Day 1: 00:00, 05:00, 10:00, 15:00, 20:00
  - Day 2: 01:00, 06:00, 11:00, 16:00, 21:00
  - Day 3: 02:00, 07:00, 12:00, 17:00, 22:00
  - Day 4: 03:00, 08:00, 13:00, 18:00, 23:00
  - Day 5: 04:00, 09:00, 14:00, 19:00, 00:00
- **Invariance Test:** An offset test (`all_ts[10::20]`) produced identical statistical findings ($R^2 = 0.999$, zero violation under nominal load).

### 3.4 Penetration Scenarios
Four operational stress scenarios scaled against the IEEE 14-bus base peak active load ($259.0\text{ MW}$):
1. **5% EV Penetration:** 12.95 MW peak ($k = 36.89$)
2. **15% EV Penetration:** 38.85 MW peak ($k = 110.68$)
3. **30% EV Penetration:** 77.70 MW peak ($k = 221.37$)
4. **50% EV Penetration:** 129.50 MW peak ($k = 368.95$)

---

## 4. Benchmark Power Grid Specifications

### 4.1 IEEE 14-Bus Benchmark (Meshed Transmission Network)
- **Topology:** Meshed grid with 14 buses, 20 transmission branches/transformers.
- **Bus Allocations:**
  - **Slack Bus (Swing / Reference):** Bus 1 ($|V| = 1.06\text{ pu}, \theta = 0.0^\circ$).
  - **PV Buses (Generators):** Buses 2, 3, 6, 8 (regulated voltage setpoints).
  - **PQ Buses (Loads):** Buses 4, 5, 7, 9, 10, 11, 12, 13, 14.
- **EV Site to Bus Mapping:**
  - `California_Garage_01` $\to$ Bus 4 (135 kV / sub)
  - `California_Garage_02` $\to$ Bus 5 (135 kV)
  - `LIGO_01` $\to$ Bus 9 (0.208 kV radial)
  - `N_Wilson_Garage_01` $\to$ Bus 10 (0.208 kV radial)
  - `S_Wilson_Garage_01` $\to$ Bus 11 (0.208 kV radial)
  - `Arroyo_Garage_01` $\to$ Bus 13 (0.208 kV radial)
  - `Parking_Lot_01` $\to$ Bus 14 (0.208 kV extreme radial load bus)
- **Primary $N-1$ Contingency:** Outage of **Line 6–13** (Branch index 9), forcing power to reroute around secondary loops and isolating radial branches.

### 4.2 IEEE 33-Bus Benchmark (Radial Distribution Feeder - Baran & Wu 1989)
- **Topology:** 33 buses, 32 branches, 1 Substation Slack bus (Bus 1 at $12.66\text{ kV}$), 32 PQ load buses.
- **Characteristics:** High line resistance-to-reactance ratio ($R/X$). Prone to severe resistive voltage drops at branch tips (Bus 18 and Bus 33).
- **Contingency / Reconfiguration:** Line 6 opened ($N-1$ fault) with Tie-Switch 32 closed to restore radial connectivity.

---

## 5. Machine Learning & Reinforcement Learning Architectures

### 5.1 The 9 Evaluated Models
1. **Ridge Regression:** $\hat{V} = X W + b$ with $L_2$ regularization $\alpha = 1.0$. (Intact grid winner: $R^2 = 0.9996$).
2. **Ridge + Outage Indicator:** Ridge augmented with binary line connectivity vector $z \in \{0, 1\}^{20}$.
3. **Ridge Oracle:** Theoretical upper-bound benchmark consisting of 20 independently fitted Ridge models (one per topology).
4. **XGBoost:** Gradient boosted decision trees (`n_estimators=200`, `max_depth=6`, `lr=0.05`).
5. **Multi-Layer Perceptron (MLP):** 3-layer fully connected network ($128 \to 64 \to 14$), ReLU activations, Adam optimizer.
6. **GATv2 (Graph Attention Network v2):** PyTorch Geometric implementation. 2 multi-head attention layers (8 heads), node features $\mathbf{x}_i = [P_i, Q_i]$, dynamic edge index $\mathcal{E}$ with inductive line masking during outages.
7. **PI-GATv2 (Physics-Informed GNN):** GATv2 augmented with a physical Kirchhoff Current Law (KCL) penalty in the loss function:
   $$\mathcal{L}_{\text{PI}} = \mathcal{L}_{\text{MSE}} + \lambda_{\text{KCL}} \sum_{i=1}^{N} \left| P_i - \sum_{j \in \mathcal{N}_i} P_{ij}(V_i, V_j, Y_{ij}) \right|^2$$
   where $\lambda_{\text{KCL}} = 10^{-4}$.
8. **PPO (Proximal Policy Optimization):** Continuous actor-critic RL agent (Stable-Baselines3). State space: 14 bus voltages + active loads. Action space: 5 continuous curtailment/dispatch setpoints $\in [0, 1]$.
9. **SAC (Soft Actor-Critic):** Off-policy RL comparison baseline.

---

## 6. Frozen Results Registry (Ground Truth)

All metrics below are verified, audited, and stored in `D:\gridflow ai\results\final\`:

### 6.1 State Estimation Performance (Table 1)
| Operating Regime | Ridge (Intact) | Ridge+Indicator | XGBoost | GATv2 (GNN) | PI-GATv2 | Winning Model |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Intact Grid (Normal)** | **0.9996** | 0.9996 | 0.9989 | 0.9984 | 0.9986 | **Ridge** (Quasi-linear) |
| **Line 0 Outage (Bus 1-2)** | 0.7837 | 0.8124 | 0.8341 | 0.9972 | **0.9976** | **PI-GATv2** |
| **Line 1 Outage (Bus 1-5)** | 0.9881 | 0.9895 | 0.9890 | 0.9981 | **0.9983** | **PI-GATv2** |
| **Line 8 Outage (Bus 6-12)** | 0.7419 | 0.7682 | 0.7915 | 0.9982 | **0.9984** | **PI-GATv2** |
| **Line 9 Outage (Bus 6-13)** | **0.5083** | 0.4871 | 0.4589 | 0.9976 | **0.9978** | **PI-GATv2** |
| **Distribution (33-Bus Intact)** | **0.999996** | - | - | - | - | **Ridge** |
| **Distribution (33-Bus Reconf.)**| **0.6116** | - | - | - | - | *Static Linear Fails* |

### 6.2 Inference Latency Benchmark (Table 2)
| Solver / Architecture | Mean Execution Time | Relative Speedup vs AC NR | Real-Time Capable (<10ms)? |
|---|:---:|:---:|:---:|
| **Pandapower AC Newton-Raphson** | **63.19 ms** | 1.0× (Baseline) | ❌ NO |
| **Ridge Regression** | 0.058 ms | 1,089× | ✅ YES |
| **GATv2 (PyTorch Geometric)** | **1.91 ms** | **33.1×** | ✅ YES |
| **PI-GATv2** | 1.94 ms | 32.6× | ✅ YES |

### 6.3 Voltage Security & Control (Table 3)
| Controller Strategy | Undervoltage Violation Rate | Minimum Voltage ($V_{\min}$) | EV Energy Delivered |
|---|:---:|:---:|:---:|
| **No Control (Unmanaged EV)** | **100.0%** (200/200) | 0.9052 pu | 100.0% |
| **Tuned Rule-Based Heuristic** | 47.0% (94/200) | 0.9380 pu | 94.2% |
| **PPO RL Controller (Ours)** | **34.0%** (68/200) | **0.9570 pu** | **92.3%** |

*Statistical Significance:* Wilcoxon signed-rank test between PPO and Tuned Rule yields $W = 142.5, p = 1.18 \times 10^{-35}$ (statistically significant at $p \ll 0.001$).

### 6.4 Hosting Capacity Attribution (Table 4)
| Grid Condition | No Control | Tuned Rule (+Gain) | PPO Controller (+Marginal Gain) | Total PPO Capacity |
|---|:---:|:---:|:---:|:---:|
| **Intact 14-Bus Grid** | 14% | 35% (+21 pts) | **49%** (+14 pts) | **49%** |
| **$N-1$ Contingency (Line 1-2)**| 0% | 0% (+0 pts) | **5%** (+5 pts) | **5%** |
| **Intact 33-Bus Feeder** | 0% | 0% (+0 pts) | - | - |
| **Reconfigured 33-Bus Feeder** | 0% | 26% (+26 pts) | - | - |

---

## 7. Project File Manifest & Execution Guide

### 7.1 Key Scripts & What They Do
| File Path | Description | How to Run |
|---|---|---|
| [`app_simulator.py`](file:///D:/gridflow%20ai/app_simulator.py) | **Streamlit Web Simulator:** 6 interactive tabs, Plotly topology graph, 24-hr diurnal dispatch player, multi-model comparison. | `streamlit run app_simulator.py` (or run `run_simulator.bat`) |
| [`api_server.py`](file:///D:/gridflow%20ai/api_server.py) | **FastAPI Production REST Server:** Endpoints `/estimate_voltage`, `/control_voltage`, `/health`. | `uvicorn api_server:app --port 8000` (or `run_api.bat`) |
| [`tests/test_simulator.py`](file:///D:/gridflow%20ai/tests/test_simulator.py) | **Automated Unit Test Suite:** 20 test cases verifying state estimation, RL control, cache integrity, API types. | `pytest tests/test_simulator.py` |
| [`reproduce_all.py`](file:///D:/gridflow%20ai/reproduce_all.py) | **Master Pipeline Reproducer:** Re-executes the entire pipeline from data ingestion to model training and report compiling. | `python reproduce_all.py` |
| [`generate_ieee_paper_6pages.py`](file:///D:/gridflow%20ai/generate_ieee_paper_6pages.py) | Generates the official 6-page double-column IEEE conference paper PDF (`paper/gridflow_paper.pdf`). | `python generate_ieee_paper_6pages.py` |
| [`generate_final_slides.py`](file:///D:/gridflow%20ai/generate_final_slides.py) | Generates the 12-slide thesis defense PowerPoint deck (`slides/final.pptx`). | `python generate_final_slides.py` |
| [`build_simulator_cache.py`](file:///D:/gridflow%20ai/build_simulator_cache.py) | Precomputes offline fallback cache for Streamlit (`results/final/simulator_cache.pkl`). | `python build_simulator_cache.py` |
| [`add_24h_to_cache.py`](file:///D:/gridflow%20ai/add_24h_to_cache.py) | Computes and embeds 96-step diurnal dispatch trajectories into the cache. | `python add_24h_to_cache.py` |

### 7.2 Generated Deliverables
- 📄 [**`GridFlow_AI_Master_Study_Guide.pdf`**](file:///D:/gridflow%20ai/GridFlow_AI_Master_Study_Guide.pdf) — Complete student reference guide.
- 🌐 [**`Master_Study_Guide.html`**](file:///D:/gridflow%20ai/Master_Study_Guide.html) — Standalone HTML study guide.
- 📑 [**`paper/gridflow_paper.pdf`**](file:///D:/gridflow%20ai/paper/gridflow_paper.pdf) — 6-page IEEE conference paper.
- 📊 [**`slides/final.pptx`**](file:///D:/gridflow%20ai/slides/final.pptx) — 12-slide widescreen presentation deck.
- 📋 [**`viva/qa_bank.md`**](file:///D:/gridflow%20ai/viva/qa_bank.md) — 8 tough viva examiner questions with evidence citations.

---

## 8. Common ChatGPT / Codex Action Recipes

### Task A: Verify All Systems & Run Tests
```powershell
& "D:\gridflow ai\venv\Scripts\pytest.exe" "D:\gridflow ai\tests\test_simulator.py" -v
```
*Expected Result:* 20 passed in ~0.01 seconds.

### Task B: Launch Streamlit Web UI
```powershell
& "D:\gridflow ai\venv\Scripts\streamlit.exe" run "D:\gridflow ai\app_simulator.py"
```
*Access:* `http://localhost:8501`.

### Task C: Test FastAPI Server
```powershell
& "D:\gridflow ai\venv\Scripts\uvicorn.exe" api_server:app --host 0.0.0.0 --port 8000
```
*Health Check:* `curl http://localhost:8000/health`.

### Task D: Inspect Precomputed Cache Keys
```python
import pickle
with open(r"D:\gridflow ai\results\final\simulator_cache.pkl", "rb") as f:
    cache = pickle.load(f)
print(cache.keys())
# Expected: ['case14', 'case33', 'diurnal_24h']
```

---
*End of Technical Specification. ChatGPT and OpenAI Codex can execute against this document directly.*

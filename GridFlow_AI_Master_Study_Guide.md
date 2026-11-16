# GridFlow-AI: Complete Master Study Guide & Viva Reference
*Created for quick reference, reading, and viva preparation.*

---

## Quick Navigation Index
1. [Project Overview in Plain English](#1-project-overview-in-plain-english)
2. [The Dataset & Data Cleaning](#2-the-dataset--data-cleaning)
   - [ACN-Data (Caltech/JPL)](#a-acn-data-caltechjpl)
   - [The 59.6 kW Winsorization Cap](#b-the-596-kw-winsorization-cap)
   - [Deterministic Decimation (90,128 to 4,507 Steps)](#c-deterministic-decimation-90128-to-4507-steps)
3. [Power Systems Fundamentals](#3-power-systems-fundamentals)
   - [What is an Electrical Bus?](#a-what-is-an-electrical-bus)
   - [The 4 Bus Variables (P, Q, |V|, θ)](#b-the-4-bus-variables-p-q-v-θ)
   - [The 3 Bus Types: Slack, PV, and PQ](#c-the-3-bus-types-slack-pv-and-pq)
   - [IEEE 14-Bus (Transmission) vs IEEE 33-Bus (Distribution)](#d-ieee-14-bus-transmission-vs-ieee-33-bus-distribution)
4. [The 9 Models Used](#4-the-9-models-used)
5. [Key Numerical Results (Memorize for Viva)](#5-key-numerical-results-memorize-for-viva)
6. [Top Examiner Q&A (Cheat Sheet)](#6-top-examiner-qa-cheat-sheet)

---

## 1. Project Overview in Plain English

### The Problem:
Electric vehicles (EVs) draw heavy electrical power ($\text{kW}$). When dozens of commuters plug in at once (e.g. morning arrival at 9:00 AM), the local power grid lines become overloaded. This causes the electrical pressure (**Voltage**) to sag below the legally required safe limit ($0.95\text{ pu}$), which can damage transformers and cause blackouts. Traditional power flow solvers (Newton-Raphson) take over 60 ms to calculate grid states, which is too slow for real-time fast-charging control.

### The Solution (GridFlow-AI):
1. **Surrogate AI Model:** We use a **Graph Attention Network (GATv2 / PI-GATv2)** that predicts grid voltages in **1.91 ms (33× faster)** and understands grid topology when transmission lines break.
2. **Reinforcement Learning Controller:** We train a **PPO (Proximal Policy Optimization)** agent that dynamically throttles or shifts EV charging rates in real time, reducing voltage violations from **100% down to 34%**.

---

## 2. The Dataset & Data Cleaning

### A. ACN-Data (Caltech/JPL)
- **Source:** Real-world smart workplace EV charging sessions from Caltech and NASA JPL (Pasadena, CA).
- **Scope:** 2.5 years of continuous records (May 1, 2018 to December 5, 2020).
- **Format:** 15-minute intervals across 7 garage sites (`site_load_15min_clean.csv`).
- **Nature of data:** The numbers represent **Active Power ($\text{kW}$)** drawn by cars, NOT voltage! Voltage is the resulting grid pressure calculated by physics.

### B. The 59.6 kW Winsorization Cap
- **The Outlier:** An uncleaned meter spike registered **857.7 kW** in `N_Wilson_Garage_01`.
- **Why it was impossible:** The North Wilson garage has only 58 Level-2 chargers ($\sim 7\text{ kW}$ each). Theoretical maximum is $58 \times 7 \approx 406\text{ kW}$. 857.7 kW was more than double the entire substation capacity!
- **Root Cause:** A data-logger network queue hung up and dumped hours of cached energy readings into a single 15-minute bin.
- **The Fix (Winsorization):** We capped values at **59.6 kW** (the measured 99.9th percentile across 90,128 steps, representing 8–10 concurrent cars charging during normal workday peak). It eliminated the sensor corruption without clipping 99.9% of real variance.

### C. Deterministic Decimation (90,128 to 4,507 Steps)
- **Why Downsample?** Running 90,128 steps $\times$ 4 penetration levels = 360,512 Newton-Raphson AC power flow calculations, which would take hours and create massive redundancy.
- **The Sampling Step:** We sampled **1 out of every 20 steps** (`all_ts[::20]`), yielding **4,507 steps** ($4,507 \times 4 = 18,028$ solves).
- **The Coprime Trick ($\gcd$):**
  $$20 \times 15\text{ min} = 300\text{ min} = 5\text{ hours}$$
  $$\gcd(5, 24) = 1$$
  Because 5 and 24 are coprime, a 5-hour step naturally cycles through every single hour of the 24-hour cycle over consecutive days (Day 1: 00:00, 05:00, 10:00... Day 2: 01:00, 06:00, 11:00...). We capture morning peaks, evening dips, and overnight charging evenly.
- **Invariance Test:** An offset run (`all_ts[10::20]`) produced identical statistical findings ($R^2 = 0.999$), proving no bias.

---

## 3. Power Systems Fundamentals

### A. What is an Electrical Bus?
A **Bus** (busbar) is simply a junction or node where power lines, generators, and loads connect together.

### B. The 4 Bus Variables ($P, Q, |V|, \theta$)
1. **$P$ (Active Power):** Real power doing work ($\text{kW}$ / $\text{MW}$).
2. **$Q$ (Reactive Power):** Power maintaining magnetic fields ($\text{kVAr}$ / $\text{MVAr}$).
3. **$|V|$ (Voltage Magnitude):** Line pressure (per-unit $\text{pu}$, $1.0\text{ pu}$ is nominal).
4. **$\theta$ (Voltage Phase Angle):** Phase shift between AC waves.
*Rule:* At every bus, 2 variables are known, and the solver calculates the other 2.

### C. The 3 Bus Types: Slack, PV, and PQ
| Bus Type | Common Name | What is Known | What is Solved | Real-World Role |
|---|---|---|---|---|
| **Slack Bus** | Swing / Reference | $\|V\|, \theta$ ($1.06\text{ pu}, 0^\circ$) | $P, Q$ | The "infinite sponge" that balances total power and line losses. (Bus 1 in IEEE 14). |
| **PV Bus** | Generator Bus | $P, \|V\|$ | $Q, \theta$ | Regulated power plant holding voltage constant via automatic voltage control. (Buses 2, 3, 6, 8). |
| **PQ Bus** | Load Bus | $P, Q$ | $\|V\|, \theta$ | **Where EV chargers are located.** Consumers draw power; the grid voltage sags as a result. (Buses 4, 5, 7, 9, 10, 11, 12, 13, 14). |

### D. IEEE 14-Bus (Transmission) vs IEEE 33-Bus (Distribution)
- **IEEE 14-Bus:** Meshed transmission grid (interconnected loops). If one line trips, power reroutes.
- **IEEE 33-Bus:** Radial distribution grid (tree-like branches). Lower voltage ($12.66\text{ kV}$), high line resistance ($R/X$). Prone to severe voltage drops at branch tips (Bus 18 & Bus 33).

---

## 4. The 9 Models Used

1. **Ridge Regression:** Classical linear model. Fastest, wins on intact grids ($R^2 = 0.9996$).
2. **Ridge + Outage Indicator:** Ridge with binary flags for disconnected lines.
3. **Ridge Oracle:** Upper bound benchmark (one dedicated Ridge model per topology).
4. **XGBoost:** Gradient boosted decision trees for non-linear tabular mapping.
5. **MLP (Multi-Layer Perceptron):** 3-layer deep feedforward neural network ($128 \to 64 \to 14$).
6. **GATv2 (Graph Attention Network v2):** PyTorch Geometric GNN that models buses as nodes and lines as graph edges. Adapts dynamically to line outages.
7. **PI-GATv2 (Physics-Informed GATv2):** GATv2 with Kirchhoff's Current Law (KCL) penalty added directly to the loss function.
8. **PPO (Proximal Policy Optimization):** Reinforcement Learning agent controlling EV charging rates in continuous 5D action space.
9. **SAC (Soft Actor-Critic):** Off-policy RL comparison benchmark.

---

## 5. Key Numerical Results (Memorize for Viva)

```text
Intact Grid Accuracy:        Ridge R² = 0.9996  |  GATv2 R² = 0.9984
Line 6-13 Outage:            Ridge collapses to 0.5083  |  GATv2 holds 0.9976
Inference Speed:             Newton-Raphson = 63.19 ms  |  GATv2 = 1.91 ms (33x faster)
Voltage Violations:          100% (No control) -> 47% (Tuned Rule) -> 34% (PPO)
Statistical Significance:    Wilcoxon Signed-Rank Test: W = 142.5, p = 1.18 x 10^-35
N-1 Secure Hosting Capacity: 5% (Only achieved by PPO)
```

---

## 6. Top Examiner Q&A (Cheat Sheet)

### Q1: "Why did linear Ridge Regression beat your sophisticated GNN on intact grids?"
> *"Because on an intact electrical grid without line trips, AC power flow around nominal operating points is smooth and well-approximated by linear sensitivity matrices (Jacobian). Ridge has fewer parameters and doesn't overfit. However, as soon as a line trips (N-1 outage), Ridge collapses to R² = 0.51, while our GATv2 maintains R² = 0.9976 because it understands graph connectivity."*

### Q2: "Did you invent GATv2 or PPO?"
> *"No, GATv2 and PPO are established architectures. Our novel contribution is the physics-informed formulation (KCL loss), the inductive edge-masking architecture for real-time N-1 contingency screening, and using real-world ACN EV data to benchmark fast RL control against Newton-Raphson solvers."*

### Q3: "What happens if communication fails between the chargers and the AI?"
> *"The system fails safe. We implemented a local droop-based fallback controller at each charger that steps in autonomously if API latency exceeds 50 ms."*

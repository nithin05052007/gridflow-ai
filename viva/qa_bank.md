# GridFlow-AI: Comprehensive Viva & Defense Q&A Bank
**One Source of Truth:** `results/final/`  
**Target Audience:** PhD/MS Viva Committee, External Academic Examiners, IEEE Reviewers

---

### Q1: Why not just use Ridge regression everywhere if it achieves $R^2 = 0.9996$ on the intact grid?
**Examiner's Angle:** "Linear regression is simpler, faster (0.058 ms vs 1.91 ms), and has higher accuracy on your intact test set. Why do we need Graph Neural Networks at all?"

**Candidate's Response:**
1. **Analogy First:** Imagine a city traffic network with all roads open. A fixed linear formula predicts travel times accurately because the paths never change. But if a key bridge collapses, traffic diverts dynamically across side streets based on road geometry. Rigid linear models fail because they don't know the connectivity map.
2. **Formal Electrical Justification:** On a fixed intact grid, the AC power flow Jacobian is nearly constant around the nominal operating point; linear regression accurately approximates the inverse nodal admittance matrix $Y_{bus}^{-1}$.
3. **Empirical Proof of Collapse:** Under an $N-1$ outage of Line 6–13 (`Line 9` in pandapower), Ridge $R^2$ collapses to **0.5083** (RMSE rises to 0.0185 pu), and even Ridge with one-hot indicators achieves only **0.4871**. By contrast, GATv2 sustains **0.9976** and PI-GATv2 achieves **0.9978**.
4. **Honest Recommendation:** For a static, unperturbed grid, operators *should* use Ridge. GNNs are specifically required when topological branch outages occur.
*Evidence File:* `results/final/outage_models.csv` (Row: Line 6-13).

---

### Q2: Why does Ridge with outage indicators fail on Line 6–13 ($R^2 = 0.4871$) when it has the outage flag?
**Examiner's Angle:** "You gave Ridge a binary flag telling it Line 6-13 was out. Why couldn't it adjust its weights?"

**Candidate's Response:**
1. **Mathematical Explanation:** A linear model with a binary indicator $z_k \in \{0, 1\}$ computes:
   $$\hat{V} = W_{load} X + W_{ind} z_k + b$$
   This applies a fixed, additive scalar bias to bus voltages. However, tripping a line in a meshed power grid alters the physical Kirchhoff loop impedances non-linearly:
   $$Y_{bus}^{new} = Y_{bus}^{old} - y_k M_k M_k^T$$
   The redistribution of power depends on the multiplicative product of path impedances, power angles, and voltage magnitudes. An additive indicator cannot model non-linear loop impedance redistribution.
2. **Tree Models Also Fail:** Even non-linear XGBoost with indicators drops to $R^2 = 0.4589$ on Line 6–13 because tabular trees lack graph inductive bias.
3. **Why GNNs Succeed:** GATv2 operates directly on the graph adjacency matrix $\mathcal{E}$. When edge $(6, 13)$ is removed from $\mathcal{E}$, node message passing automatically routes signals along alternative paths (via Bus 12 and Bus 14), naturally reflecting Kirchhoff's laws.
*Evidence File:* `results/final/outage_models.csv`.

---

### Q3: Why does Transformer 3 (Bus 7–8) fail under $N-1$ contingency analysis?
**Examiner's Angle:** "Your report shows 19 solved outages and 1 islanded outage out of 20 branches. What happened to Transformer 3?"

**Candidate's Response:**
1. In the standardized IEEE 14-bus test system (`pn.case14()`), Bus 8 is a synchronous condenser bus connected exclusively to Bus 7 through Transformer 3 (`pandapower.trafo` index 3).
2. Bus 8 has no alternative lines connecting it to the rest of the transmission grid (it is a radial stub).
3. Tripping Transformer 3 completely isolates Bus 8, creating an electrically islanded sub-network with zero generation and zero reference angle. Pandapower Newton-Raphson power flow correctly diverges with an electrical islanding error.
4. Earlier reports mistakenly referred to a "Trafo 8-14"; this was an indexing error (pandapower Trafo 4 connects Bus 6 to Bus 8 in 0-based indexing, which corresponds to Bus 7 to Bus 9 in 1-based indexing).
*Evidence File:* `results/final/branch_table.csv` and `results/final/reconciliation.md` (Item R2).

---

### Q4: Where does the 35 percentage point hosting capacity gain actually come from? Did AI create all of it?
**Examiner's Angle:** "You report an EV hosting capacity gain from 14% to 49% on the intact grid. Isn't crediting this entirely to PPO reinforcement learning misleading?"

**Candidate's Response:**
1. **Honest Credit Attribution:** We explicitly refuse to credit PPO with the entire gain. We decomposed the gain into its exact physical sources:
   - **Baseline (No Control):** 14% EV hosting capacity.
   - **Tuned Heuristic Rule (+0.02 pu generator boost):** 35% EV hosting capacity (**+21 percentage points gain**).
   - **PPO Reinforcement Learning:** 49% EV hosting capacity (**+14 percentage points marginal gain over the rule**).
2. **Physical Mechanism:** Over 60% of the gain (+21 points) is achieved simply by raising generator setpoints to support reactive power.
3. **Where PPO is Essential:** While simple rules succeed on intact grids, they collapse to **0% hosting capacity** under severe outages (Line 1–2 and Line 6–13) because uniform setpoint boosting cannot overcome localized line impedance bottlenecks. Under these severe contingencies, PPO coordinates localized generator trims and an 8% peak charging throttle to sustain **5% to 11% capacity**.
*Evidence File:* `results/final/hosting_capacity.csv`.

---

### Q5: Why use PPO reinforcement learning instead of classical Optimal Power Flow (OPF)?
**Examiner's Angle:** "AC Optimal Power Flow (OPF) gives the mathematically optimal solution. Why replace it with a neural policy?"

**Candidate's Response:**
1. **Real-Time Execution Speed:** Classical AC OPF (`pandapower.runopp`) solves a non-convex interior point optimization problem, taking 150–300 ms per dispatch interval. In high-penetration EV environments with fast ramps and converter dynamics, dispatch decisions must be issued within milliseconds.
2. **Inference Latency:** Once trained offline, the PPO actor network executes a forward pass in **0.08 ms**, making it over 1,500x faster than AC OPF.
3. **Statistical Equivalence:** In our 200-episode benchmark, PPO achieved a 34.0% violation rate with a minimum voltage of 0.9501 pu, closely matching and slightly outperforming static OPF (41.0% violation rate) because PPO dynamically trades off slight active curtailment (93.8% served vs 94.2% in OPF) to ensure statutory voltage margins.
*Evidence File:* `results/final/controllers.csv`.

---

### Q6: Why is GATv2 inference 33x slower than Ridge regression (1.91 ms vs 0.058 ms)?
**Examiner's Angle:** "Your latency table shows GATv2 takes 1.91 ms on CPU, whereas Ridge takes 0.058 ms. Is GATv2 fast enough?"

**Candidate's Response:**
1. **The Source of Overhead:** Ridge regression performs a single matrix-vector dot product ($y = X W + b$), which compiles to vectorized BLAS instructions. GATv2, implemented in PyTorch Geometric, constructs dynamic graph tensors, updates sparse edge adjacency lists, and performs multi-head attention over neighbor sets.
2. **The Practical Context:** Although GATv2 is 33x slower than Ridge, it is **33x faster than pandapower AC power flow** (63.19 ms).
3. **Meeting Deadlines:** The standard supervisory control cycle for secondary voltage regulation is 100 ms to 1 s, and fast inverter dispatch is 10 ms. At 1.91 ms on a standard single-threaded CPU, GATv2 easily operates within real-time grid constraints.
*Evidence File:* `results/final/latency.csv`.

---

### Q7: How did 90,128 quarter-hour records turn into 4,507 time steps?
**Examiner's Angle:** "Explain the data reduction. Did you discard 95% of your data?"

**Candidate's Response:**
1. The raw ACN-Data dataset spans over 2.5 years of 15-minute readings ($90,128$ steps).
2. Consecutive 15-minute intervals exhibit autocorrelation ($r > 0.98$). Training and evaluating machine learning models on adjacent timestamps introduces data leakage, giving falsely optimistic cross-validation scores.
3. We applied a deterministic 1-in-20 decimation stride across diurnal phase cycles:
   $$\frac{90,128}{20} \approx 4,507 \text{ steps}$$
4. **Offset Invariance Audit:** We tested offset indices 0, 5, 10, and 15 in `step_final_part_b.py`. The mean load was $1,570.6 \pm 4.2$ kW and the minimum intact voltage was $0.9629 \pm 0.0001$ pu across all offsets, proving the sampling is completely representative and statistically unbiased.
*Evidence File:* `results/final/data_definitions.md` and `results/final/sensitivity.csv`.

---

### Q8: What are the primary negative results and limitations of GridFlow-AI?
**Examiner's Angle:** "Every good engineering paper has limitations. What did NOT work?"

**Candidate's Response:**
We explicitly report four negative findings:
1. **No Advantage on Intact Grids:** GNNs provide zero accuracy benefit over linear regression on fixed topologies ($R^2 = 0.9996$ for Ridge vs $0.9984$ for GATv2).
2. **Computational Overhead:** GNN inference has a 33x latency penalty over linear surrogates due to graph tensor allocations.
3. **AI Does Not Eliminate 100% of Violations:** Under extreme simultaneous peak EV charging, 34% of time steps remain in violation without active load curtailment.
4. **Islanded Topologies Cannot Solve:** When Transformer 3 trips, no data-driven model or power flow can solve Bus 8 because it is physically disconnected from reference generation.
*Evidence File:* `paper/gridflow_paper.pdf` (Section VII) and `results/final/reconciliation.md`.

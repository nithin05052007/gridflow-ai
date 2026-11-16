# GridFlow-AI: A Beginner’s Guide and Independent Model Audit

**Teaching report for teammates with no prior knowledge**  
**Prepared:** 28 October 2026  
**Project scope:** voltage estimation, simulated power-grid outages, control experiments, and their evidence  
**System studied:** the standard IEEE 14-bus transmission network, with a separate, limited IEEE 33-bus example

> **The short, candid answer:** The project’s newest voltage estimator really does reproduce its saved, high scores, and an independent power-flow check confirms almost all evaluation labels. Its strongest results are credible for the stated simulated IEEE 14-bus setup. They are not proof of real-grid accuracy or safe operation. The unusually high scores are explained largely by the physical equations, a nearly deterministic simulator, a narrow test scope, and five of fourteen buses whose voltages are fixed by the model. The audit also found evaluation and presentation problems that should be disclosed and corrected before claiming that the entire project is fully verified.

## 1. Start with the problem

An electric power network carries electricity from generators to places that use it. The points where generators, loads, and wires meet are called **buses**. The wires and transformers connecting buses are **branches**. Grid engineers need each bus’s voltage magnitude and phase angle to understand whether the network is behaving correctly.

When a load increases, it draws more power and often lowers voltage elsewhere in the network. If a line or transformer stops working, electricity has to find a different route. That event is called a **branch outage** or an **N−1 contingency**: the model studies what happens when one branch is out. It does not mean that an actual grid fault is being detected.

The ordinary engineering calculation is **AC power flow**. It takes a network diagram, electrical equipment settings, generators, and loads, then iteratively solves equations to calculate voltage and power throughout the network. In this project, the pandapower package runs that calculation. The resulting values are the reference answers used to train and assess the machine-learning models.

### The essential vocabulary

| Term | Plain-English meaning |
|---|---|
| **P** | Active power: useful electrical energy being consumed or supplied. This project reports loads in MW. |
| **Q** | Reactive power: power associated with the electric and magnetic fields of equipment. The project reports it in Mvar. |
| **Voltage magnitude** | The size of the voltage at a bus. The model predicts this quantity; the newest model keeps the known generator settings fixed. |
| **Phase angle** | How far a bus’s alternating voltage wave is shifted relative to the reference bus. The newest estimator calculates an approximate angle internally but does not present it as a predicted output. |
| **Per unit (pu)** | Voltage divided by the system’s chosen reference voltage. 1.0 pu is nominal; 0.95 pu is 5% below nominal. |
| **AC power-flow label** | A voltage produced by solving the network equations in pandapower. It is a simulated reference, not a physical sensor reading. |
| **Topology** | Which buses, lines, and transformers are connected. Removing a branch changes the topology. |
| **GNN** | A graph neural network: a neural network that sends information along a graph’s connections. Here, the graph represents the grid. |
| **Baseline** | A simpler method used to check whether a more complex model adds value. |
| **Data leakage** | Information from evaluation examples inadvertently affecting training, model selection, or how the evaluation scenarios are prepared. |

### A helpful analogy

Treat the network like a map of water pipes. Buses are junctions, branches are pipes, generators are pumps, and loads are taps. AC power flow solves how pressure and flow settle across the entire map. The predictor tries to estimate the resulting voltage pattern without running that full iterative calculation each time. This analogy describes the structure; electricity is governed by AC equations, not by water-flow equations.

## 2. What this project actually studies

GridFlow-AI joins several useful pieces into one student research prototype:

1. It reads a time series of electric-vehicle charging at seven charging sites and places modeled demand on selected buses in the IEEE 14-bus test system.
2. It solves AC power flow to create simulated voltage examples under different loads and branch outages.
3. It compares Ridge regression, a multilayer perceptron (MLP), graph neural networks (GNNs), a linearized electrical approximation, and a physics-assisted GNN.
4. It includes older experiments with a physics-informed GNN, an IEEE 33-bus network, and a reinforcement-learning controller called PPO.
5. It provides a Streamlit simulator and a FastAPI service. Some interface actions show saved AC results; a separate API route performs live model inference.

These components do **different jobs** and do not share one common performance score. High voltage-prediction R² does not establish that the PPO controller works well. A successful API response does not establish that a prediction is safe. The conclusions need to be attached to the particular model, network, inputs, and evaluation that produced them.

## 3. Where the examples come from

The project’s source material includes ACN charging-session data collected at real locations in California. A preprocessing script condenses sessions into 15-minute site-load readings, removes very short or tiny sessions, smooths readings, fills short gaps, caps individual session power, and limits a reported North Wilson site spike. This is real-world charging data after substantial processing.

The grid voltages used to teach the models are **not ACN voltage measurements**. The project takes those charging traces, scales them into imagined grid-load scenarios, places the resulting demand on a standard IEEE test network, and solves the network equations. Those solved voltages are synthetic labels. So the data has a real charging input and a simulated power-grid output.

The four load-scenario levels are labelled 5%, 15%, 30%, and 50% EV penetration. A simplified assumption sets charging reactive power to roughly 0.3287 times active EV power, corresponding to a 0.95 power factor. The 50% scenario is used for most of the newest estimator comparisons. Bus mapping, generator dispatch, and voltage setpoints are chosen by the project; they are not measurements of an operating utility grid.

The main 50% dataset has 4,507 timestamps from May 2018 through December 2020. The newest work makes a chronological split:

| Split | Period | Intact cases used by the estimator | Purpose |
|---|---|---:|---|
| Training | 2018–2019 | 2,915 | Fit the model and training-only preprocessing |
| Validation | January–March 2020 | 428 | Select neural checkpoints and correction strength |
| Test | April–December 2020 | 1,164 available; 200 sampled in the principal comparison | Report later-period results |

For outage estimation, the principal test comparison has 200 cases for each of six outage types, except line 1–2, where two AC solves did not converge and 198 valid cases remain. The report excludes these two failed cases for every model in that topology comparison. Across the six outage types, it evaluates 1,198 solved examples.

The newest estimator trains on intact examples and ten outage types; three separate outage types are reserved for validation. Its six headline test outage types are excluded from that run’s fitting and numeric selection. They had, however, been examined in earlier project development. The final test set is therefore a **reused internal benchmark**, not an independently locked external exam.

## 4. How the model learns and is tested

The project prepares an input vector containing the total active and reactive load at each of the 14 buses. For an outage task it also needs to know which branch is out. The target is a vector of fourteen voltage magnitudes generated by the reference AC solver. The model sees a load and network configuration and learns to produce the voltage vector.

The basic workflow is:

**Processed charging data → modeled bus loads → AC power-flow simulation → training examples → model fitting on training examples → checkpoint and setting selection on validation examples → final score on later examples.**

[[FLOW:WORKFLOW]]

The newest physics-assisted estimator adds an electrical calculation before the neural network. It linearizes the AC power-flow equations around average intact-grid voltages from training data. For each known topology, the branch admittance and power-flow Jacobian produce an approximate voltage response to a changed load. A graph neural network then learns the remaining error. The model’s load data, network parameters, graph, and saved weights determine the prediction; at inference, it does not read the answer or run pandapower’s iterative AC solver.

That is a sensible reason a model can be fast and accurate within this specific simulation. It also narrows the claim: it knows the IEEE 14-bus network, its bus order, branch topology, generator settings, and load convention. The method has not demonstrated transfer to another grid.

## 5. What the evaluation numbers mean

### R²

R² compares model error with the error from a simple predictor that always uses the test-set average. In simplified form, R² = 1 − (squared prediction errors ÷ squared variation in the true answers). A score of 1 is a perfect match, 0 is about as useful as the test-set-average predictor, and a negative score is worse than that simple predictor.

**R² is not “percentage accuracy.”** A score of 0.99 does not mean that 99% of readings are right, that the error is 1%, or that the model is safe near a limit. R² depends on how much the target values vary. It can be very high when small errors are compared with a broadly varying set of voltages.

This project reports more than one kind of R². **Pooled R²** combines bus and time values into one score. **Per-bus temporal R²** calculates R² for each bus across examples and averages over buses with varying target voltages. Pooled R² can be dominated by buses whose voltage is fixed. Reporting per-bus temporal R² gives a better view of tracking at the changing buses, although it too is an average and can hide an individual weak bus.

### Error and limit metrics

**RMSE** is the square root of the mean squared voltage error. It gives larger mistakes more influence than smaller ones. **MAE** is the mean absolute voltage error. **Maximum error** shows the worst individual mismatch in the evaluated examples. These values are in pu. Multiply a voltage error in pu by 100 to express it as a percentage of the reference voltage: 0.001 pu is 0.1% of nominal voltage.

For a voltage-security decision, the project should also count under-voltage and over-voltage cases against the stated 0.95–1.05 pu range. This produces true positives (violations correctly predicted), false positives, and false negatives (actual violations missed). A high R² can coexist with false negatives because average numeric error and near-threshold classification answer different questions.

## 6. Current voltage-model results

The following table summarizes the saved principal benchmark for the fixed IEEE 14-bus simulation. “Normal” means the network has no outage. “Mean outage” is the average of the six held-out outage-specific scores. Higher R² is better; lower RMSE is better.

| Model | Normal pooled R² | Mean outage pooled R² | Mean outage per-bus temporal R² | Mean outage RMSE (pu) |
|---|---:|---:|---:|---:|
| Ridge regression | 0.9976 | 0.8334 | 0.4389 in the independent all-PQ recheck | 0.006576 |
| Corrected MLP ensemble | 0.9974 | 0.8249 | 0.4271 in the independent all-PQ recheck | 0.006771 |
| Previous Ridge + residual GNN | 0.9976 | 0.8766 | 0.5466 in the independent all-PQ recheck | 0.005644 |
| Electrical approximation alone | 0.9972 | 0.9527 | 0.8287 in the independent all-PQ recheck | 0.002615 |
| **Linear AC + residual GNN (current best)** | **0.9995** | **0.9881** | **0.9370 in the independent all-PQ recheck** | **0.001194** |

[[FIGURE:OUTAGES]]

The saved report’s per-bus temporal R² for the current model is **0.9554 averaged over genuinely variable buses**. The audit’s supplemental 0.9370 figure includes all nine PQ buses on every topology, including a bus that becomes constant under one evaluated outage. These are different averaging rules; 0.9554 is the published variable-bus metric, while the all-PQ result is a stricter comparability check. Do not present both as if they were the same definition.

On the six individual outages, the current model’s pooled R² is 0.9312, 0.9998, 0.9998, 0.9997, 0.9989, and 0.9991. The first result is for line 1–2 and is clearly the weakest. Its average error is still much higher than in the other five outage types, and its largest individual error is **0.0606 pu**. Its correct detection rate for bus-time voltage-limit violations is only **136 of 252** in the principal test set.

The physics calculation on its own achieves mean outage R² 0.9527. Adding the learned residual correction reduces the average outage RMSE from 0.002615 pu to 0.001194 pu, a 54.3% reduction under this benchmark’s per-outage averaging. Relative to the previous Ridge + GNN model, the latest model reduces mean outage RMSE by 78.8%. This comparison supports the claim that the electrical starting estimate matters and that the GNN improves it on the tested simulation.

## 7. Independent checks of the high scores

The independent audit was written into this audit folder and did not edit existing project source, dataset, model, or result files. It loaded the saved checkpoints and cached cases, recalculated predictions, and independently regenerated selected AC reference voltages.

### What checked out

- The saved load, network, and scenario-file hashes match the run’s recorded inputs.
- The saved Ridge feature scaler is an exact match for the corresponding training-load means. The newest electrical model’s reference voltages exactly match intact training-period averages.
- Recomputed batched results match the saved prediction arrays to at most about **1.2 × 10⁻⁷ pu**, which is ordinary numerical rounding. Single-case API predictions also match the saved batch outputs.
- A separate solve with a flat initial voltage reproduced each of the 1,198 saved outage labels to below **1.6 × 10⁻⁸ pu RMSE** on converged cases. The outage labels do not appear to contain the model’s predictions.
- For the original intact test set, the new model’s normal-operation score is still R² **0.9995** when compared with signed-reactive-power AC labels from the independent solver.
- Extending the intact test from the 200 sampled examples to all **1,164** later-period examples gives R² **0.9995** and RMSE **0.000283 pu** for the newest model.
- Thirty-three of the 200 intact test input vectors also appear in intact training. Removing those repeated load vectors leaves **167** cases and barely changes the newest model’s R²: 0.999530 becomes 0.999541. Exact repeated inputs therefore do not explain away its score.
- A deliberately shuffled prediction control has intact R² **0.5187**, much worse than the actual model. The metric is responsive to incorrect predictions rather than simply returning a high score for any output.
- The 37 project regression and API tests pass. Those checks cover saved-versus-live output agreement, fixed voltage setpoints, Jacobian finite differences, input rejection, and calling the solver-free inference path. Passing software tests checks code behavior; it is not an independent model benchmark.

### Why an R² near 1 is plausible here

The model predicts outputs from a fixed, fully specified electrical simulation. Its target is generated by deterministic AC equations at fixed generator settings and known topology. The newest estimator directly incorporates the network admittance and a linearized power-flow solution, so much of the answer is already encoded in its physical starting estimate. The GNN only needs to learn the leftover error.

Five of fourteen buses—buses 1, 2, 3, 6, and 8—have fixed voltages in the underlying dataset. They contribute 35.7% of the individual values to pooled R² but cannot test whether the model learned changing bus voltage. For normal operation, the new model’s R² drops from 0.999530 pooled to 0.996509 when measured only as the project’s variable-bus temporal score. That is still excellent for this simulation; it is more informative than describing pooled R² as accuracy.

A simple predictor that always outputs the training voltage mean obtains intact test pooled R² **0.7697** and mean outage pooled R² **0.6277**. That illustrates why pooled R² may already appear impressive before a useful model exists. The actual model’s low voltage RMSE and its improvement over the electrical approximation and mean predictor matter more than the R² headline alone.

Charging traces also repeat the smooth daily pattern of EV demand and power-flow voltage responds smoothly over the tested load range. The test distribution is easier in load magnitude than training: in the preprocessed time series, training mean EV load is 46.3 kW and maximum is 321.9 kW; test mean is 26.5 kW and maximum is 178.6 kW. The new model scores similarly when all intact test cases are evaluated, so the smaller 200-case sample is not why its intact R² is high. The outage benchmark is still six topologies on the same standard 14-bus grid.

Taken together, the high score has a technically sensible explanation and is reproduced. It should be described as high accuracy against a specified synthetic reference on a fixed test network—not verified field accuracy.

## 8. Problems to fix or disclose before presenting

### A. Normal and outage cases were generated using different reactive-load conventions

The power-flow generation script clips reactive load values at zero for the saved intact-grid reference cases. The outage-scenario builder preserves the network’s negative reactive base load at bus 3, which is valid as a capacitive reactive-power injection in the network’s consumer-sign convention. Independent re-solves found that all 200 intact reference cases match when that negative Q is clipped; 199 of the 200 have signed negative Q in this bus input. If Q is left signed, the saved intact labels differ by as much as **0.00169 pu**, with **0.000495 pu RMSE** across the 200 test examples.

This is a dataset-consistency defect. It does not explain the high scores—the independently evaluated models still score highly on signed intact labels—but one experiment changes the load convention between intact and outage cases. The training and evaluation data generator should use one intentional, documented reactive-power convention, then retrain and re-evaluate. Do not silently call negative capacitive Q invalid: pandapower allows reactive power with a sign, and its documentation says to observe the correct Q sign.

### B. A future maximum is used to build the entire load-scenario scaling factor

The scenario builder scales charging relative to the maximum across the full charging record. The observed global maximum is dated **13 January 2020**, which falls in the validation period, after model training ends in 2019. That future-derived maximum is used when constructing training and later evaluation scenarios. It does not place target voltages directly in the model inputs, and the independent evaluation still shows high R². It is nevertheless look-ahead into the source-load distribution during scenario design. For a strict forecast-style evaluation, choose the scale using training data only, record the rule, then rebuild the scenarios and report the new distribution.

### C. The main test results have already been examined during project development

Holding out an outage code from one training run is useful, but the same six outage scores have been inspected by earlier runs in this project and used to guide later improvements. Therefore, code 0, 4, 8, 12, 15, or 19 was absent from the latest run’s model-fitting and validation selection, yet those final scores are no longer virgin test results for the overall development process. The fresh 100-example-per-topology confirmation is also synthetic and comes from perturbed training-period loads on the same network. Call it a **fresh synthetic confirmation**, not external validation.

### D. High R² does not mean reliable voltage-limit warnings

The 1,198 outage cases contain **620 bus-time voltage-limit violations**. At the 0.95–1.05 pu threshold, the current model detects 501, misses 119, and flags 9 nonviolations as violations. Overall recall is **80.8%**. For line 1–2, it detects 136 of 252 violations (54.0%) and misses 116. Thus the mean numeric error is excellent on most outages, but this model must not be presented as a dependable safety alarm or used for automatic grid dispatch.

### E. Other model scores are not interchangeable

The MLP’s pooled R² is high on normal operation but its mean held-out outage R² is 0.8249. All six outage-indicator inputs for held-out codes were constant zero during its fitting, so those indicator columns were excluded from its neural input. It cannot learn a separate adjustment from examples of an unseen code. It also reaches its 1,200-iteration optimizer limit on all three fitted seeds. This is a weaker outage generalization model, not evidence that the main physical estimator is fraudulent.

The older standalone GNN and PI-GNN give much lower results on the same held-out outage benchmark: mean R² around 0.360 and 0.496 in the independent replay. Their intact R² is also much lower than Ridge. The headline 0.988 result belongs to a new **electrical approximation plus residual GNN**, not to those older GNNs or the older physics-informed loss experiment. A topology-specific Ridge “oracle” in the archived report is trained on the same outage topology at training time, so it is a useful upper-bound comparison but not a model tested on a never-before-seen topology.

### F. The IEEE 33-bus R² is a small, easy-scope result

The archived IEEE 33-bus Ridge score of 0.999996 is reproducible for its stated 75-example test portion. But the model is trained and tested on the same fixed intact topology and only the first 150 downsampled load examples are used. Repeating with a training-only scaler gives R² 0.999998, so the scaler’s use of all 150 points does not explain the high score. A training-mean predictor already has pooled R² 0.9888, because most bus voltages change very little over these cases. On the reconfigured outage, Ridge R² falls to about 0.612. The large intact score does not establish outage robustness or transfer to an independently sampled feeder.

### G. Current API controller and audited PPO checkpoint differ

The policy weights loaded by the API from the project-root PPO file are not identical to the checkpoint stored with the audited run. Their action-space lower bounds also differ: the root checkpoint permits a negative fifth action, while the audited training environment allowed only a nonnegative curtailment action. Replaying both in the audited test harness yields two violating episodes out of 200 for either policy; the fixed +0.01 pu rule yields zero in these same cases and the unmodified baseline yields five. This small benchmark does not prove the PPO is useless, but it does not demonstrate a PPO advantage, and the API checkpoint needs a clear provenance decision.

### H. Some old metrics and reports are not valid evaluation evidence

The original “zero-shot” demo and contingency script calculates a voltage offset using the **test target’s mean voltage**, then reports error on that same target. This is target leakage; those demo errors are not honest holdout estimates. A day-block bootstrap helper also samples dates and then uses membership in a set; repeated sampled dates are not repeated in the bootstrap sample, so its confidence intervals do not implement a proper with-replacement day bootstrap. Several PDFs and slide generators retain older 0.9976 outage scores, PPO gains, or an SAC comparison that do not match the final current evidence. The current README warns against quoting these claims. Use the completed-run evidence and this report; retire or update inconsistent presentation materials before a defense.

## 9. What each model is for

| Model | How it works | What the audit shows |
|---|---|---|
| **Ridge regression** | Fits a regularized straight-line mapping from bus loads to voltages. | A strong normal-operation baseline; outage performance drops on several branch changes. |
| **MLP ensemble** | Fits a fully connected neural network with no grid-graph message passing. Three trained copies are averaged. | Strong intact result; weaker mean held-out outage result; its held-out topology indicators are all zero. |
| **Previous Ridge + residual GNN** | Adds a GNN-learned voltage correction to a Ridge starting estimate on outages. The API routes intact cases to Ridge. | Better average outage score than Ridge in that earlier benchmark; substantially weaker than the new electrical model. |
| **Linearized AC approximation** | Uses the network equations and a local Jacobian approximation to estimate voltage changes for a known topology and load. | A strong, transparent physical baseline; it proves that much of the outage accuracy comes from electrical structure. |
| **Linear AC + residual GNN** | Uses the linearized electrical answer, then a topology-aware GNN predicts the remaining correction. Three random seeds are averaged. | Current best estimator. Strong simulated average scores, with the line 1–2 weakness and threshold misses described above. |
| **Historical standalone GNN** | Predicts voltage directly with a GNN trained on load and graph features. | Much weaker on the held-out topologies in this project’s refinement benchmark. |
| **Historical PI-GNN** | Adds a power-balance penalty to an older GNN’s voltage-prediction loss. | Also weaker on held-out topologies; its name does not make it the latest electrical approximation plus residual GNN. |
| **PPO** | A reinforcement-learning policy that proposes generator voltage adjustments and EV curtailment. | A separate control experiment. It has not shown a reliable advantage over the rule in the latest evidence. |
| **Ridge on IEEE 33-bus** | Fits load-to-voltage regression on the separate radial distribution test network. | Near-perfect pooled R² on its small fixed-topology split but a simple mean predictor is already very strong; outage performance falls sharply. |

Historical XGBoost, original MLP, Ridge variants, and topology-specific Ridge were recreated from the recorded settings where the saved code and data allowed. The original tabular checkpoints were not retained, so recreated results are reconstruction evidence rather than bit-for-bit reproductions of those historical model files. The newest five-model comparison uses saved, verified checkpoints.

## 10. Where the models appear in the software

The active live-estimation route is **POST `/predict_voltage`** in `api_server.py`. It accepts fourteen active-load values, fourteen reactive-load values, an optional outage code, and a model choice. With no model choice, it loads the newest physics-assisted estimator. Its response explicitly says that this is live learned-model inference and that AC convergence was not checked.

**POST `/estimate_voltage`** is a lookup in saved AC scenarios. It reports pandapower reference values; it does not call the GNN. The Streamlit simulator also displays precomputed scenario values for its grid comparisons. Its PPO-labelled scenario is documented as an illustrative setpoint simulation, not a live PPO rollout. The API’s `/control_voltage` endpoint does load and query a PPO policy, but the action is advisory and does not run a fresh AC validation before returning it.

The main source modules are:

| File | Role in the project |
|---|---|
| `step1_verify_data.py` and `condense_acn_v*.py` | Clean EV session data and produce time-series site loads. |
| `step2_build_scenarios.py` | Map and scale EV demand to the IEEE 14-bus test network. |
| `step3_run_powerflow.py` | Make normal-operation AC reference voltages. |
| `step5_baselines.py`, `step6_train_pignn.py`, `step7_train_rl.py` | Earlier baseline, GNN/PI-GNN, and PPO experiments. |
| `optimize_state_estimation.py`, `optimize_mlp.py` | Later Ridge/GNN and MLP experiments. |
| `physics_voltage_estimator.py`, `optimize_outage_models.py`, `confirm_outage_robustness.py` | Current electrical approximation, residual GNN, training, and synthetic confirmation. |
| `hybrid_voltage_estimator.py`, `voltage_mlp.py` | Runtime versions of the previous hybrid and corrected MLP. |
| `build_simulator_cache.py`, `add_24h_to_cache.py`, `app_simulator.py` | Precomputed interactive scenarios and the Streamlit interface. |
| `api_server.py` | Cached lookup, live estimator, and advisory controller API endpoints. |
| `results/runs/...` | Run-specific checkpoints, configuration, metrics, predictions, and validation records. |
| `tests/` | API, estimator, simulator, and regression checks. |
| `generate_*report*.py`, presentation and paper generators | Human-readable project documents. Check their claims against run evidence because several older generators preserve obsolete numbers. |

## 11. What to say in a class presentation

An accurate summary is:

> “We built a simulated voltage-estimation study using ACN-derived EV charging profiles and the IEEE 14-bus power-flow model. For the latest estimator, the network equations produce an initial topology-specific voltage estimate and a GNN learns the residual. It achieved mean pooled R² 0.988 and mean RMSE 0.00119 pu across six benchmark outages, and our independently re-solved outage labels matched the saved targets. The strongest result applies to this fixed simulated system: the branch test has previously been inspected during development, line 1–2 remains difficult, negative reactive-load handling differs between the intact and outage data-generation paths, and line-limit warnings miss some violations. We have not established real-grid performance or shown that PPO beats a simple rule.”

If asked why the number is high, explain the deterministic AC simulator, the physics-based first estimate, the fixed IEEE network and dispatch, and the fact that five buses are held at fixed setpoints. Then give RMSE and per-bus temporal R² alongside pooled R². That answer is much more credible than calling 0.988 “98.8% accuracy.”

## 12. Short viva questions and clear answers

**Is R² = 0.988 an accuracy of 98.8%?**  No. R² measures improvement against the average-voltage baseline. Report error in pu, bus-wise performance, and threshold detection too.

**Is the output measured on a live electricity grid?**  No. The load profile is derived from charging data; output voltage targets are produced by pandapower on a standard test network.

**Why is the best model more accurate than Ridge?**  It uses the actual test topology’s electrical admittance and a linearized AC solution as a strong starting estimate. Its GNN learns remaining error. It has more relevant physical information than a plain load-only regression.

**Does it generalize to any network?**  Not established. All main results use the same IEEE 14-bus system and known bus order, generator settings, and topology.

**Does a high R² mean it never misses an undervoltage?**  No. In the outage test the current model misses 119 of 620 bus-time threshold violations, especially on line 1–2.

**Did the tests prove there is no data leakage?**  No. The saved prediction arrays and outage labels check out, and the final model scalers match training data. The original intact/outage reactive-load convention differs, the scenario scale uses a validation-period maximum, the final benchmark was previously inspected, and one old demonstration uses targets to bias predictions. These issues need separate handling.

**Is the PPO controller the best model?**  It is not a voltage estimator and must not be compared using estimator R². In the latest 200-point replay, the PPO has two violation cases and the fixed rule has none. The current root API checkpoint also differs from the audited checkpoint.

## 13. Recommended next steps

1. Choose and document the bus-3 reactive-power sign convention. Rebuild intact and outage AC cases under exactly that convention, retrain the models, and preserve a new untouched final evaluation split.
2. Choose the EV scenario scale from the training period only. Regenerate the scenarios so the validation or test record cannot set the training scenario’s global scale.
3. Select one canonical PPO checkpoint and bind the API, training action bounds, and performance report to that exact file and hash.
4. Remove test-target bias correction from the old demonstration and withdraw its reported holdout error. Repair the day-block bootstrap implementation before reporting the resulting uncertainty intervals.
5. Report the new model’s pooled R², variable-bus temporal R², MAE, RMSE, largest error, and voltage-violation recall for every outage. Give line 1–2 its own highlighted row. Use external measured voltage data only if available; otherwise describe conclusions as simulation results.
6. Update the paper, PDFs, slides, and viva notes that quote the earlier 0.9976 outage score, inflated PPO gains, unsupported SAC results, or oracle results as if they represented the current model.

These steps are a reasoned audit recommendation, not a claim that the project is unusable. The current voltage model is the strongest and most physically informative estimator in the project. The accurate academic claim is narrower than “all the project’s models work perfectly.”

## 14. Audit procedure and evidence

The independent scripts and supporting evidence are stored in `results/audits/model-integrity-20261028/`. The audit recreated current saved predictions, recomputed normal and outage metrics, tested repeated intact load vectors, regenerated the principal test outage labels using pandapower with a flat start, evaluated all 1,164 later intact cases, examined threshold misses, replayed the two PPO artifacts, and recreated the IEEE 33-bus scaler check. Source and input hashes taken before analysis were checked at the end; the existing project sources, original data, and saved model artifacts were unchanged. Audit scripts and outputs were added only inside this audit folder.

All 37 automated tests passed. That result validates software behavior already covered by the tests; it does not resolve the data-generation and evaluation caveats listed in this guide. The legacy model files used for the GNN replay come from the topology-refinement run, rather than the different checkpoints copied at the project root. Historical tabular models were recreated from their saved scripts where possible because their exact training artifacts were not saved.

### Supporting evidence in the audit folder

- `independent_metrics.csv` — train, validation, test, alternative-label, and baseline metrics.
- `per_bus_metrics.csv` — bus-specific test errors and R².
- `label_verification.csv` and `ac_recheck_*.npz` — independently solved test labels and predictions.
- `prediction_consistency.csv` — saved-versus-recomputed and batch-versus-single inference checks.
- `duplicate_loads.csv` — unique loads and repetitions across splits.
- `full_intact_holdout.csv` — all 1,164 later intact examples.
- `classical_reconstruction_metrics.csv` — recreated Ridge, Ridge-indicator, XGBoost, and topology-specific oracle baselines.
- `controller_replay_summary.csv` and `ppo_checkpoint_routing.json` — matched controller replay and checkpoint differences.
- `case33_scaler_recheck.csv` — original all-sample scaling versus training-only scaling.
- `integrity_checks.json` and `source_hashes_before.json` — input signatures, split periods, preprocessing checks, and unchanged-file verification.
- `unit_tests.txt` — 37 passed tests.

### Project references

1. `README.md` — current run entry points and caution about old report claims.
2. `results/runs/outage-physics-20261028/README.md` and its `evidence/` folder — current estimator method, saved primary scores, topology table, and synthetic confirmation.
3. `results/runs/state-estimation-optimization-20261028/README.md` and its `evidence/` folder — Ridge, MLP, and previous hybrid experiments.
4. `results/runs/topology-refinement-20261028/README.md` and its `evidence/` folder — historical standalone GNN and PI-GNN benchmark.
5. `step2_build_scenarios.py`, `step3_run_powerflow.py`, and `optimize_outage_models.py` — scenario construction, AC target generation, and newest estimator setup.
6. `api_server.py`, `app_simulator.py`, `build_simulator_cache.py`, and `add_24h_to_cache.py` — live estimator/API behavior, display behavior, and AC-reference cache.
7. Official documentation: [scikit-learn R² definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html) and [pandapower load signs](https://pandapower.readthedocs.io/en/latest/elements/load.html).

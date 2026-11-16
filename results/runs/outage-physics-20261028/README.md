# GridFlow-AI: improved outage predictions — 28 October 2026

The new estimator combines a topology-specific linear AC approximation with a three-seed residual graph neural network. It improves both the overall voltage profile and tracking over time on the fixed six-outage benchmark. It is now the default model for the live `/predict_voltage` API.

## Measured improvement

| Measure | Previous Ridge + GNN | New electrical approximation + GNN |
| --- | ---: | ---: |
| Mean outage pooled R² | 0.8766 | 0.9881 |
| Mean outage per-bus temporal R² | 0.5643 | 0.9554 |
| Mean outage RMSE (pu) | 0.005644 | 0.001194 |
| Largest individual test voltage error (pu) | 0.083312 | 0.060618 |

Mean outage RMSE falls by **78.8%**. Intact-grid pooled R² is **0.9995** with RMSE **0.000278 pu**. The three individual seed models have mean outage pooled R² from 0.9789 to 0.9922; the headline result uses their averaged predictions.

| Outage | Previous pooled R2 | New pooled R2 | Previous temporal R2 | New temporal R2 |
| --- | --- | --- | --- | --- |
| Line 1–2 | 0.7199 | 0.9312 | 0.1575 | 0.7593 |
| Line 2–5 | 0.9588 | 0.9998 | 0.6912 | 0.9986 |
| Line 6–12 | 0.9420 | 0.9998 | 0.6995 | 0.9979 |
| Line 10–11 | 0.9524 | 0.9997 | 0.9573 | 0.9979 |
| Transformer 4–7 | 0.9506 | 0.9989 | 0.8701 | 0.9929 |
| Transformer 7–9 | 0.7358 | 0.9991 | 0.0105 | 0.9860 |

![Outage performance comparison](evidence/outage_comparison.png)

R² is not percentage accuracy. Pooled R² measures fit across buses and times together. Temporal R² is calculated separately at each variable-voltage bus and then averaged; buses fixed by generator/reference setpoints are excluded from this temporal metric. Reporting both avoids hiding poor time tracking behind a good static voltage profile.

## Contribution of physics and learning

The electrical approximation alone achieves mean outage pooled R² **0.9527**, temporal R² **0.8472**, and mean RMSE **0.002615 pu**. The GNN correction further reduces its mean outage RMSE by **54.3%**. This separates the neural contribution from the improvement supplied by the physical starting estimate.

The approximation uses the network admittance matrix, including transformer and shunt effects, and a Jacobian linearization around mean intact voltages and angles from 2018–2019 training data. An outage changes that electrical model. At inference the precomputed affine map produces a voltage/angle estimate; no iterative AC solver is run and no scenario target voltage is read.

The GNN receives loads, approximate voltage magnitudes and angles, the resulting nodal power mismatch, and node identity. Edges use electrical conductance/susceptance in per-unit form. The network learns only the remaining voltage error. Known generator/reference voltage setpoints are enforced exactly. This is a physics-assisted residual GNN; it is separate from the project's older PI-GNN loss experiment.

## Splits and selection

The chronological split and case rows match the preceding optimization run: 2018–2019 training, 2020 Q1 validation, and later-2020 test. Training contains 2,915 intact cases plus 2,491 solved outage cases. Validation uses 428 intact cases plus 480 outage cases.

Training outage codes are 2, 3, 5, 6, 9, 10, 11, 13, 14, 17. Entire outage codes 1, 7, 16 are reserved for validation. Codes 0, 4, 8, 12, 15, 19 remain excluded from fitting and numerical selection. The final comparison uses 200 intact cases and 1,198 solved outage cases. Two original line-0 cases did not converge and are excluded identically for all compared models. Islanding code 18 is unsupported and rejected explicitly.

Three seeds (42, 123, 456) use early stopping on equal-weight validation-topology mean squared error. The correction multiplier is selected from 0, 0.25, 0.5, 0.75, 1.0 using validation only; the chosen value is 1.0. The original internal test period has been inspected in prior project development. It is a reused benchmark, not an untouched external test set.

## Fresh synthetic confirmation

After model selection, a fixed random seed generated 100 new load vectors from random training-period source rows, with independent per-bus factors between 0.9 and 1.1 applied to active and reactive demand together. The same 100 inputs were attempted for each of the six test outages and the intact topology. AC reference values were generated only for this evaluation, after the model and multiplier were frozen. No tuning followed these results.

The new model achieves mean outage pooled R² **0.9870**, temporal R² **0.9479**, and mean RMSE **0.001314 pu** on the newly simulated valid cases. Of 600 attempted outage cases, **588 solved and 12 did not**; all failures occurred for line 1–2. The intact confirmation set had 100 valid cases. This is additional synthetic evidence on the same network, not real-world external validation.

## Remaining limits

Line 1–2 is still the hardest case: pooled R² approximately 0.931 and temporal R² 0.759 on the original test. Its worst individual error is about 0.061 pu. A small average error therefore does not establish safety near a voltage limit. The estimator does not detect or certify power-flow solvability; unconverged reference cases are reported as exclusions, not counted as accurate predictions.

The model assumes the same IEEE 14-bus network, nominal 1.0 pu generator/reference setpoints, fixed generation dispatch, known topology, and observed bus loads. This run does not establish transfer to a different network, generator-control settings, unknown topology, missing measurements, or real hardware. PPO and hosting-capacity results were not changed.

## Run and reproduce

```powershell
.\venv\Scripts\uvicorn.exe api_server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` and use `POST /predict_voltage`. The default `model` is `physics`; `hybrid` still selects the previous Ridge-plus-GNN and `mlp` the corrected MLP. `example_prediction_request.json` contains a valid request. The cached simulator and `/estimate_voltage` remain AC scenario lookups.

```powershell
.\venv\Scripts\python.exe optimize_outage_models.py
.\venv\Scripts\python.exe confirm_outage_robustness.py
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe report_outage_improvements.py
```

The trainer requires the scenario cache from the earlier optimization run. It supports `--run-dir` and `--reuse-models`. Set `GRIDFLOW_OUTAGE_RUN_DIR` to serve another artifact directory. The older audit/reproduction pipeline does not automatically train these new estimators.

Evidence files contain per-topology metrics, individual seed scores, validation choices, all evaluated load/target/prediction arrays, confirmation exclusions, and measured CPU inference latency. Latency includes prediction and preprocessing for already-loaded models with cached topology matrices; it excludes startup and HTTP overhead. Tests verify saved-versus-live prediction agreement, API routing, Jacobians against numerical differentiation, exact fixed-voltage boundaries, bad-input/island rejection, and absence of a full power-flow solver call during inference. Full check output is in `evidence/test_results.txt`.

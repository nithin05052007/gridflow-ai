# GridFlow-AI model improvement results — 28 October 2026

The corrected MLP now performs strongly on intact-grid voltage estimation. The new hybrid uses Ridge for the intact grid and a three-seed residual GNN to correct Ridge predictions when a branch is out of service. It improves all six evaluated held-out outage cases compared with the Ridge baseline in this run.

## Current measured results

| model | intact_R2 | mean_outage_R2 | mean_outage_RMSE_pu |
| --- | --- | --- | --- |
| Ridge | 0.9976 | 0.8334 | 0.0066 |
| Corrected MLP ensemble | 0.9974 | 0.8249 | 0.0068 |
| Gated Ridge + residual GNN | 0.9976 | 0.8766 | 0.0056 |

The hybrid reduces mean outage RMSE by **14.2%** relative to the Ridge baseline in the same run. Four of six outage cases have pooled R² above 0.94. Line 1–2 and transformer 7–9 remain difficult, with pooled R² of approximately 0.720 and 0.736.

The previous MLP had intact R² −0.662 and mean held-out outage R² 0.307. The corrected MLP gives intact R² 0.9974 and mean outage R² 0.8249. This comparison changes preprocessing, optimization, training outage sampling, and ensemble usage; it is not an ablation isolating one change.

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

The headline R² pools all voltage values across buses and times. It is not a percentage accuracy. The second chart and the CSVs additionally report average per-bus temporal R² over buses with nonconstant voltage. The hybrid's temporal R² is only about 0.157 for line 1–2 and 0.011 for transformer 7–9, so high overall scores should not be presented as uniformly excellent temporal tracking. The largest hybrid test voltage error is **0.0833 pu**. See `evidence/largest_errors.csv` for specific failures.

All learning is on a fixed IEEE 14-bus network, nominal generator setpoints, and the project's 50pct scenario distribution. Bus identity helps this case study but does not establish transfer to another grid. The GNN retains the legacy two edge descriptors rather than a complete electrical transformer model. No safety guarantee, new controller improvement, full-dataset evaluation, or real-grid deployment claim follows from this run. Some MLP optimizer candidates hit their iteration limit; this is recorded in `mlp_validation_search.csv`.

## Use the trained models

Start the API from the project folder:

```powershell
.\venv\Scripts\uvicorn.exe api_server:app --host 127.0.0.1 --port 8000
```

The local API documentation is at `http://127.0.0.1:8000/docs`. Use `POST /predict_voltage` with `example_prediction_request.json`. Inputs are fourteen total active loads in MW and fourteen total reactive loads in Mvar, in bus order 1 through 14. Set `outage_code` to null for intact operation, 0–14 for a line, or 15–19 for a transformer. Set `model` to `mlp` to use the corrected neural baseline.

`/estimate_voltage` and the Streamlit simulator still display precomputed AC scenarios. Their cache is not evidence of a neural prediction. The default cache was updated from the prior audited run after confirming identical reference voltages, to remove unvalidated surrogate values and correctly identify illustrative control cases. Its previous copy is retained as `results/final/simulator_cache.pre_optimization.pkl`.

## Reproduce and inspect

```powershell
.\venv\Scripts\python.exe optimize_state_estimation.py --run-dir results/runs/my-new-experiment
.\venv\Scripts\python.exe optimize_mlp.py --run-dir results/runs/my-new-experiment
.\venv\Scripts\python.exe report_model_improvements.py --run-dir results/runs/my-new-experiment
```

Use `--reuse-models` with the first command to re-evaluate saved GNN checkpoints. To serve a different run, set `GRIDFLOW_IMPROVED_RUN_DIR` to its absolute path before starting the API. The older `reproduce_all.py` remains the original baseline/audit pipeline; it does not train this new hybrid.

Detailed evidence: `current_model_comparison.csv`, `heldout_topology_metrics.csv`, `improved_mlp_metrics.csv`, `intact_routing_validation.csv`, `mlp_validation_search.csv`, `training_seeds.csv`, prediction `.npz` files, and `live_inference_latency.csv`. Latency includes preprocessing and prediction for already-loaded models on this computer; it excludes startup and HTTP overhead. Test results are recorded in `evidence/test_results.txt`.

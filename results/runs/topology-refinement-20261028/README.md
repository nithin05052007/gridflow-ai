# GNN topology refinement (2026-10-28)

This focused follow-up evaluates whether broader outage training improves the models on entirely held-out network topologies. It uses the same dataset, later-period test timestamps, and training outage set for the GNNs and tabular baselines. Six outages were predeclared in `experiment_config.py` (codes 0, 4, 8, 12, 15, 19) and excluded from outage augmentation.

## Training split

The initial full run added 50 training snapshots for four line outages. This refinement adds 50 snapshots for each solved non-held-out outage: 13 topologies (11 lines and 2 transformers). Candidate code 18 did not solve and contributed no samples. Each held-out topology is evaluated on up to 200 later-period snapshots.

## Intact-grid test results

- Ridge: R² 0.9976.
- XGBoost: R² 0.9856.
- Standard GNN: R² 0.6727.
- AC PI-GNN (physics weight 0.001): R² 0.6948.
- MLP: R² -0.6622.

## Held-out topology results

Mean R² across the six held-out outages:

| Model | Mean R² | Positive-R² outages |
|---|---:|---:|
| Ridge trained on intact data | 0.824 | 6/6 |
| Ridge with outage indicator | 0.822 | 6/6 |
| XGBoost | 0.776 | 6/6 |
| Standard GNN | 0.360 | 5/6 |
| AC PI-GNN | 0.496 | 5/6 |
| MLP | 0.307 | 6/6 |

Broader outage training raised the GNN held-out mean R² from 0.064 to 0.360 and the PI-GNN from 0.204 to 0.496. The PI-GNN still trails Ridge and XGBoost on the held-out mean, and its R² ranges from -0.005 to 0.716. Its intact-test active/reactive balance residual RMSE is 0.196 pu, so predictions retain substantial physical mismatch. This is evidence of improvement, not industrial-grade reliability.

See `evidence/outage_models.csv` for per-model metrics, `evidence/gnn_heldout_topology_results.csv` for direct held-out GNN results, and `evidence/leave_branches_out.csv` for the tabular-model folds. The fold table intentionally omits the GNN score because the global GNN was not retrained separately inside each fold.

# GridFlow evidence review — 7 December 2026

## Reused internal benchmark

Scores below are recomputed from saved predictions. They are not a new independent test set. Every topology R²/RMSE pair was checked against the original experiment CSV.

| Model | Mean outage RMSE (pu) |
|---|---:|
| linear_ac | 0.0026151 |
| residual_mlp | 0.0014455 |
| physics_gnn | 0.0011943 |

The GNN reduces mean outage RMSE by 54.3% relative to the linear electrical approximation and by 17.4% relative to the new residual MLP.

The MLP has 21,313 parameters per seed versus 20,545 for the GNN. It uses the same normalized node/physics features, rows, seeds, residual target, fixed-voltage mask, optimizer schedule, maximum epochs and validation selection rule. It has no edge attributes or message passing, and its width is 96 versus GNN width 64. This is a practical architecture comparison, not a perfectly isolated causal test of graph structure. The GNN is the previously frozen checkpoint; the MLP was trained now. No test row selected MLP weights or the correction multiplier.

See [MLP protocol](evidence/residual-mlp-20261207/protocol.json), [selection](evidence/residual-mlp-20261207/selection.json), [training history](evidence/residual-mlp-20261207/training.json) and [metrics](evidence/residual-mlp-20261207/metrics.json).

## New frozen synthetic load stress

The existing GNN was frozen before generating 32 load vectors per regime, applied to six outage codes and the intact network: 672 attempted cases. A seeded draw selected training-period base loads; independent per-bus factors multiplied P and Q together. Mild factors are 0.9–1.1, moderate 0.75–1.25, and high-load 1.2–1.5. These are new synthetic cases on the same grid, not real-world or cross-grid validation.

| Regime | Solved outage cases / attempted | Linear mean RMSE | GNN mean RMSE | GNN missed violating snapshots |
|---|---:|---:|---:|---:|
| mild | 186/192 | 0.0046770 | 0.0014106 | 3 |
| moderate | 190/192 | 0.0031485 | 0.0013775 | 7 |
| high_load | 169/192 | 0.0109419 | 0.0061425 | 0 |

All 96 intact references solved. Across all 672 attempts, 31 reference solves were excluded; every exclusion is recorded. High-load line 1–2 solved only 9/32 cases. Nonconvergence is not counted as a correct prediction, and zero missed violations among solved high-load cases does not certify safety.

Metrics include strict voltage-limit detection outside [0.95, 1.05] pu, both per bus and per snapshot; undefined precision/recall are null. P95/P99 and maximum errors accompany averages. Mean outage RMSE averages topology RMSEs equally, rather than pooling unequal topology case counts.

See [frozen protocol](stress_protocol.json), [complete stress metrics](evidence/stress-20261207/metrics.json), [exclusions](evidence/stress-20261207/exclusions.json) and [provenance](evidence/stress-20261207/manifest.json). Do not tune on this stress set and then call it untouched.

![Measured model and stress comparisons](evidence/comparison.png)

## Reproduction and limits

The NumPy-only saved benchmark check is `python -m gridflow_evaluation.evaluate_saved`. The stress runner and residual-MLP trainer require the inference environment. They require a new output directory and preserve previous evidence. See the root README for commands.

The source was modified during this engineering task. Manifests record the parent Git SHA, dirty status and exact source/input hashes; measured script snapshots are included. Do not interpret the parent SHA alone as the complete source revision. Subsequent report formatting does not change model results.

The fixed IEEE 14-bus model assumes known topology, observed P/Q loads, nominal generator setpoints and fixed dispatch. Unsupported islanding is rejected. The API reports advisory surrogate predictions; no grid control or power-flow solvability certification is established. Historical PPO results are separate and have not been improved by this work.

# Portfolio and interview guide

## Resume wording (only if it reflects your own contribution)

Built a physics-assisted residual GNN for IEEE 14-bus voltage estimation, reducing mean outage RMSE by 54.3% versus a linear AC baseline and 17.4% versus a similarly sized residual MLP on a reused internal six-outage simulation benchmark.

Added a reproducible 672-case synthetic load-stress evaluation with voltage-limit detection metrics, tail errors, and explicit nonconvergence exclusions; exposed model inference through FastAPI.

Do not call R² percentage accuracy, claim real-grid deployment, or imply improved PPO control. Describe inherited/team/AI-assisted work accurately.

## Explain these decisions

1. Why was Ridge difficult to beat on the intact network?
2. What does the electrical approximation supply, and what does the GNN learn?
3. What do held-out outage codes test, and why do they not prove cross-grid transfer?
4. Why are per-bus temporal R² and tail errors needed alongside pooled R²?
5. What does the MLP ablation share with the GNN, and what remains different?
6. How are nonconvergent references and undefined precision/recall handled?
7. Why is cached scenario lookup different from model inference?

## Next research work

Reserve a truly independent external/grid dataset before further architecture selection. Evaluate missing measurements and changed generator controls separately. The current fixed bus-identity representation requires design changes before variable-size cross-grid inference. Do not silently reuse the new stress data for tuning and still call it untouched.

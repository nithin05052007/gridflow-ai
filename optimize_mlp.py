"""Select a corrected MLP using only chronological and topology validation."""
import json
import warnings
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.exceptions import ConvergenceWarning
from voltage_mlp import VoltageMLP, features_for_rows
from project_paths import IMPROVED_RUN_DIR

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, default=IMPROVED_RUN_DIR)
run = parser.parse_args().run_dir.resolve()
cache = joblib.load(run / "scenario_cache.joblib")
validation = cache["val_intact"] + cache["val_outages"]
x_val = features_for_rows(validation)
y_val = np.stack([r[1] for r in validation])
history = []
best = None
for regime in ("intact", "intact_plus_training_outages"):
    rows = cache["train_intact"] + ([] if regime == "intact" else cache["train_outages"])
    x, y = features_for_rows(rows), np.stack([r[1] for r in rows])
    for hidden in ((32,), (64, 32)):
        for alpha in (0.001, 0.1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model = VoltageMLP(hidden=hidden, alpha=alpha).fit(x, y)
            pred = model.predict(x_val)
            rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
            entry = {"regime": regime, "hidden": str(hidden), "alpha": alpha,
                     "validation_RMSE_pu": rmse, "iterations": model.model.n_iter_,
                     "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught)}
            history.append(entry)
            print(entry, flush=True)
            if best is None or rmse < best[0]:
                best = (rmse, model, entry, rows)
selected = best[1]
models = [selected]
for seed in (123, 456):
    rows = best[3]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = VoltageMLP(hidden=selected.hidden, alpha=selected.alpha, seed=seed).fit(
            features_for_rows(rows), np.stack([r[1] for r in rows]))
    models.append(model)
    history.append({**best[2], "seed": seed, "iterations": model.model.n_iter_,
                    "validation_RMSE_pu": float(np.sqrt(np.mean((model.predict(x_val) - y_val) ** 2))),
                    "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught)})
for seed, model in zip((42, 123, 456), models):
    joblib.dump(model, run / "models" / f"mlp_seed_{seed}.joblib")
records = []
for code, rows in [(None, cache["test_intact"]), *cache["test_outages"].items()]:
    x, y = features_for_rows(rows), np.stack([r[1] for r in rows])
    pred = np.mean([m.predict(x) for m in models], axis=0)
    variable = np.var(y.astype(float), axis=0) > 1e-10
    record = {"outage_code": -1 if code is None else code, "samples": len(rows),
              "model": "Scaled MLP ensemble", "R2": r2_score(y.ravel(), pred.ravel()),
              "mean_variable_bus_R2": r2_score(y[:, variable], pred[:, variable]),
              "RMSE_pu": float(np.sqrt(np.mean((y - pred) ** 2))),
              "MAE_pu": float(np.mean(np.abs(y - pred)))}
    records.append(record)
    np.savez_compressed(run / "evidence" / f"mlp_{code}_predictions.npz", target=y, prediction=pred)
pd.DataFrame(history).to_csv(run / "evidence/mlp_validation_search.csv", index=False)
pd.DataFrame(records).to_csv(run / "evidence/improved_mlp_metrics.csv", index=False)
(run / "mlp_selection.json").write_text(json.dumps({"selection": best[2],
    "seeds": [42, 123, 456], "constant_outputs_fixed_from_training": np.flatnonzero(~selected.output_mask).tolist(),
    "test_not_used_for_selection": True}, indent=2), encoding="utf-8")
print(pd.DataFrame(records).to_string(index=False), flush=True)

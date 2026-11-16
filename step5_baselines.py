"""
GridFlow-AI  |  Step 5: Baseline Models
=======================================
Plain-English analogy:
  Before building the fancy GNN, we establish "dumb" baselines.  If the
  GNN can't beat these, something is wrong.  Think of it like:
    - Persistence: "Pressure right now = pressure 15 min ago."
    - Ridge regression: "Draw a straight-line formula from all inputs."
    - MLP: "A small neural net, but no graph awareness."

What this script does:
  1.  Loads the worst-scenario grid results (50pct — most informative).
  2.  Builds a flat feature matrix: per-bus base loads, EV loads, time
      features (sin/cos hour, sin/cos day-of-week).
  3.  Chronological train/val/test split (2018-2019 train, 2020-Q1 val,
      2020-Q2+ test) — NO random shuffling (would cause time leakage).
  4.  Trains and evaluates:
        a. Persistence (previous step)
        b. Ridge regression
        c. MLP (2 hidden layers, scikit-learn MLPRegressor)
  5.  Evaluates with RMSE, MAE, R² per bus and overall.
  6.  Saves a results CSV and prints a compact table.

Run:
    pip install scikit-learn  (if not installed)
    python step5_baselines.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from copy import deepcopy

# ── Dependency check ──────────────────────────────────────────────────────────
try:
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "-q"])
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── Paths ─────────────────────────────────────────────────────────────────────
GRID_DIR   = Path(r"D:\gridflow ai\grid_dataset")
OUTPUT_DIR = Path(r"D:\gridflow ai\output_final")
RESULTS_DIR = Path(r"D:\gridflow ai\results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_LOAD_CSV = OUTPUT_DIR / "site_load_15min_clean.csv"
SCENARIO_LABEL = "50pct"   # use the highest-penetration scenario (most variability)

# Sites mapped to buses
SITE_BUS_MAP = {
    "California_Garage_01"  : 3,
    "California_Garage_02"  : 4,
    "N_Wilson_Garage_01"    : 8,
    "Arroyo_Garage_01"      : 9,
    "S_Wilson_Garage_01"    : 11,
    "LIGO_01"               : 12,
    "Parking_Lot_01"        : 13,
}

PQ_BUS_COLS = [f"vm_pu_bus{i}" for i in range(2, 15)]   # 13 target buses

# ── 1. Load data ───────────────────────────────────────────────────────────────
print(f"Loading grid results ({SCENARIO_LABEL}) …", flush=True)
grid_df = pd.read_parquet(GRID_DIR / f"grid_results_{SCENARIO_LABEL}.parquet")
grid_df = grid_df[grid_df["converged"]].copy()    # keep only converged steps

print(f"Loading EV site load …", flush=True)
site_load = pd.read_csv(CLEAN_LOAD_CSV, index_col=0, parse_dates=True)
if site_load.index.tz is None:
    site_load.index = site_load.index.tz_localize("UTC")

# Align indices
common_idx = grid_df.index.intersection(site_load.index)
grid_df    = grid_df.loc[common_idx]
site_load  = site_load.loc[common_idx]
print(f"  Aligned steps: {len(common_idx):,}")

# ── 2. Build feature matrix ───────────────────────────────────────────────────
print("Building feature matrix …", flush=True)

# Time features (in LA time)
ts_la = common_idx.tz_convert("America/Los_Angeles")
hour_sin  = np.sin(2 * np.pi * (ts_la.hour + ts_la.minute/60) / 24)
hour_cos  = np.cos(2 * np.pi * (ts_la.hour + ts_la.minute/60) / 24)
dow_sin   = np.sin(2 * np.pi * ts_la.dayofweek / 7)
dow_cos   = np.cos(2 * np.pi * ts_la.dayofweek / 7)
month_sin = np.sin(2 * np.pi * ts_la.month / 12)
month_cos = np.cos(2 * np.pi * ts_la.month / 12)

# EV load features (7 sites → kW)
ev_features = site_load[[c for c in site_load.columns]].values  # (T, 7)

# Combine into feature matrix X
X_parts = [
    ev_features,
    hour_sin.values.reshape(-1, 1),
    hour_cos.values.reshape(-1, 1),
    dow_sin.values.reshape(-1, 1),
    dow_cos.values.reshape(-1, 1),
    month_sin.values.reshape(-1, 1),
    month_cos.values.reshape(-1, 1),
]
X = np.hstack(X_parts).astype(np.float32)   # (T, 13)

# Target matrix Y: vm_pu for PQ buses (buses 2-14 = 13 targets)
Y = grid_df[PQ_BUS_COLS].values.astype(np.float32)   # (T, 13)

print(f"  X shape: {X.shape}   Y shape: {Y.shape}")
print(f"  Y mean: {Y.mean():.4f}  std: {Y.std():.4f}  min: {Y.min():.4f}  max: {Y.max():.4f}")

# ── 3. Chronological split ─────────────────────────────────────────────────────
# Train: 2018-05 to 2019-12   Val: 2020-01 to 2020-03   Test: 2020-04 to 2020-12
dates = pd.DatetimeIndex(common_idx)
mask_train = dates.year <= 2019
mask_val   = (dates.year == 2020) & (dates.month <= 3)
mask_test  = (dates.year == 2020) & (dates.month >= 4)

X_train, Y_train = X[mask_train], Y[mask_train]
X_val,   Y_val   = X[mask_val],   Y[mask_val]
X_test,  Y_test  = X[mask_test],  Y[mask_test]

print(f"\n  Train: {mask_train.sum():,}  Val: {mask_val.sum():,}  Test: {mask_test.sum():,}")

# ── 4. Evaluation helper ──────────────────────────────────────────────────────
def evaluate(name, Y_true, Y_pred):
    rmse = np.sqrt(mean_squared_error(Y_true, Y_pred))
    mae  = mean_absolute_error(Y_true, Y_pred)
    r2   = r2_score(Y_true, Y_pred)
    print(f"  {name:<22}  RMSE={rmse:.5f} pu   MAE={mae:.5f} pu   R²={r2:.4f}")
    return {"model": name, "RMSE_pu": rmse, "MAE_pu": mae, "R2": r2}

results = []

# ── 5a. Persistence baseline ──────────────────────────────────────────────────
print("\n── Persistence baseline ─────────────────────────────────────────────")
# Predict test[t] = test[t-1] using the last known value
# (shift by 1 step — the previous 15-min reading)
Y_test_shifted = np.vstack([Y_val[-1:], Y_test[:-1]])  # use last val step as t=0
results.append(evaluate("Persistence", Y_test, Y_test_shifted))

# ── 5b. Ridge regression ──────────────────────────────────────────────────────
print("\n── Ridge regression ─────────────────────────────────────────────────")
scaler_ridge = StandardScaler()
X_train_sc = scaler_ridge.fit_transform(X_train)
X_val_sc   = scaler_ridge.transform(X_val)
X_test_sc  = scaler_ridge.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_sc, Y_train)
Y_pred_ridge = ridge.predict(X_test_sc)
results.append(evaluate("Ridge", Y_test, Y_pred_ridge))

# Also check val
Y_pred_ridge_val = ridge.predict(X_val_sc)
print(f"    Val RMSE: {np.sqrt(mean_squared_error(Y_val, Y_pred_ridge_val)):.5f} pu")

# ── 5c. MLP ───────────────────────────────────────────────────────────────────
print("\n── MLP (2 hidden layers) ────────────────────────────────────────────")
scaler_mlp = StandardScaler()
X_train_sc = scaler_mlp.fit_transform(X_train)
X_val_sc   = scaler_mlp.transform(X_val)
X_test_sc  = scaler_mlp.transform(X_test)

mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    max_iter=200,
    learning_rate_init=1e-3,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15,
    verbose=False,
)
print("  Training MLP …", flush=True)
mlp.fit(X_train_sc, Y_train)
Y_pred_mlp = mlp.predict(X_test_sc)
results.append(evaluate("MLP (128-64, ReLU)", Y_test, Y_pred_mlp))

# ── 6. Summary table ──────────────────────────────────────────────────────────
print("\n── Baseline summary ─────────────────────────────────────────────────")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

results_df.to_csv(RESULTS_DIR / "baseline_results.csv", index=False)
print(f"\n  Saved → {RESULTS_DIR / 'baseline_results.csv'}")

# ── 7. Per-bus breakdown for MLP (worst buses) ────────────────────────────────
print("\n── MLP per-bus RMSE (worst 5) ───────────────────────────────────────")
per_bus_rmse = {}
for j, col in enumerate(PQ_BUS_COLS):
    bus_rmse = np.sqrt(mean_squared_error(Y_test[:, j], Y_pred_mlp[:, j]))
    per_bus_rmse[col] = bus_rmse
per_bus_series = pd.Series(per_bus_rmse).sort_values(ascending=False)
print(per_bus_series.head(5).to_string())

print("\nStep 5 complete.  Next: build GNN (Step 6) on Google Colab GPU.")
print("Upload to Colab:")
print("  D:\\gridflow ai\\output_final\\site_load_15min_clean.csv")
print("  D:\\gridflow ai\\grid_dataset\\grid_results_50pct.parquet  (and other scenarios)")

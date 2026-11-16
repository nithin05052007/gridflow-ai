"""
GridFlow-AI: Unified Metrics & Evaluation Module (Step A2)
==========================================================
Provides ONE standardized evaluation function used by ALL models:
- Pooled RMSE and MAE across all buses and time steps
- Per-bus RMSE and MAE
- Standardized R^2 computed strictly on the true test distribution:
    R^2 = 1 - (SS_res / SS_tot)
- Voltage Violation Precision, Recall, and F1 at the 0.95 pu boundary
- Worst-case voltage error (Max Absolute Error)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Union

V_MIN_PU = 0.95
V_MAX_PU = 1.05

def evaluate_predictions(
    y_true: Union[np.ndarray, pd.DataFrame],
    y_pred: Union[np.ndarray, pd.DataFrame],
    bus_names: list = None
) -> Dict[str, Any]:
    """
    Standardized evaluation protocol for all state estimation models.
    y_true, y_pred: shape (N_samples, N_buses)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
    
    # 1. Pooled metrics
    diff = y_true - y_pred
    pooled_mse  = np.mean(diff ** 2)
    pooled_rmse = np.sqrt(pooled_mse)
    pooled_mae  = np.mean(np.abs(diff))
    max_error   = np.max(np.abs(diff))
    
    # Standard R2 on total pooled variance
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    pooled_r2 = 1.0 - (ss_res / (ss_tot + 1e-12))
    
    # 2. Per-bus metrics
    n_buses = y_true.shape[1]
    if bus_names is None:
        bus_names = [f"Bus_{i+1}" for i in range(n_buses)]
        
    per_bus_rmse = {}
    per_bus_mae  = {}
    per_bus_r2   = {}
    
    for i, name in enumerate(bus_names):
        b_true = y_true[:, i]
        b_pred = y_pred[:, i]
        b_diff = b_true - b_pred
        per_bus_rmse[name] = float(np.sqrt(np.mean(b_diff ** 2)))
        per_bus_mae[name]  = float(np.mean(np.abs(b_diff)))
        b_ss_tot = np.sum((b_true - np.mean(b_true)) ** 2)
        if b_ss_tot < 1e-10:
            per_bus_r2[name] = 1.0 if np.mean(b_diff**2) < 1e-10 else 0.0
        else:
            per_bus_r2[name] = float(1.0 - (np.sum(b_diff ** 2) / b_ss_tot))
            
    # 3. Violation Detection (Binary classification: True if V < 0.95 pu)
    true_violations = (y_true < V_MIN_PU)
    pred_violations = (y_pred < V_MIN_PU)
    
    tp = np.sum(true_violations & pred_violations)
    fp = np.sum((~true_violations) & pred_violations)
    fn = np.sum(true_violations & (~pred_violations))
    tn = np.sum((~true_violations) & (~pred_violations))
    
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    recall    = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1        = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    
    return {
        "RMSE_pu": float(pooled_rmse),
        "MAE_pu": float(pooled_mae),
        "R2": float(pooled_r2),
        "Max_Abs_Error": float(max_error),
        "Violation_Precision": precision,
        "Violation_Recall": recall,
        "Violation_F1": f1,
        "True_Violations_Count": int(np.sum(true_violations)),
        "Pred_Violations_Count": int(np.sum(pred_violations)),
        "Per_Bus_RMSE": per_bus_rmse,
        "Per_Bus_R2": per_bus_r2
    }

"""
GridFlow-AI Stage 3: Operational Metrics & Day-Block Bootstrap (Step A2 & A3)
=============================================================================
Extends the evaluation protocol to meet rigorous power systems & ML standards:
1. Standardized Pooled & Per-Bus RMSE, MAE, R²
2. Operational Violation Metrics:
   - Precision, Recall, F1 at V < 0.95 pu
   - Miss Rate (False Negative Rate = 1 - Recall)
   - PR-AUC (Area under Precision-Recall Curve)
3. Near-Limit Band RMSE:
   - Evaluates prediction error specifically on critical voltages near the limit:
     |V_true - 0.95| <= 0.01 pu (i.e. [0.94, 0.96] pu)
4. Worst-Case Absolute Error (L_inf norm)
5. Day-Block Bootstrap (A3):
   - Resamples whole calendar days (preserving intra-day autocorrelation)
   - Computes empirical 95% Confidence Intervals [2.5%, 97.5%]
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Union, List
from sklearn.metrics import precision_recall_curve, auc

V_MIN_PU = 0.95
V_MAX_PU = 1.05

def evaluate_predictions_stage3(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: Union[pd.DatetimeIndex, List] = None,
    n_bootstrap: int = 0
) -> Dict[str, Any]:
    """
    Standardized operational evaluation protocol.
    y_true, y_pred: shape (N_samples, N_buses)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
    
    diff = y_true - y_pred
    pooled_mse  = np.mean(diff ** 2)
    pooled_rmse = float(np.sqrt(pooled_mse))
    pooled_mae  = float(np.mean(np.abs(diff)))
    max_error   = float(np.max(np.abs(diff)))
    
    # Standard R2 on total pooled variance
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    pooled_r2 = float(1.0 - (ss_res / (ss_tot + 1e-12)))
    
    # Near-limit band RMSE (|V_true - 0.95| <= 0.01 pu)
    near_limit_mask = np.abs(y_true - V_MIN_PU) <= 0.01
    if np.sum(near_limit_mask) > 0:
        near_limit_rmse = float(np.sqrt(np.mean(diff[near_limit_mask] ** 2)))
        near_limit_count = int(np.sum(near_limit_mask))
    else:
        near_limit_rmse = 0.0
        near_limit_count = 0
        
    # Violation Detection (Binary classification: True if V < 0.95 pu)
    true_viol = (y_true < V_MIN_PU).flatten()
    pred_viol = (y_pred < V_MIN_PU).flatten()
    
    tp = np.sum(true_viol & pred_viol)
    fp = np.sum((~true_viol) & pred_viol)
    fn = np.sum(true_viol & (~pred_viol))
    tn = np.sum((~true_viol) & (~pred_viol))
    
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    recall    = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if np.sum(true_viol) == 0 else 0.0)
    f1        = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    miss_rate = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    
    # PR-AUC using continuous predicted margin (0.95 - y_pred)
    try:
        if np.sum(true_viol) > 0 and np.sum(~true_viol) > 0:
            p_curve, r_curve, _ = precision_recall_curve(true_viol, (V_MIN_PU - y_pred.flatten()))
            pr_auc = float(auc(r_curve, p_curve))
        else:
            pr_auc = 1.0 if np.sum(true_viol) == 0 else 0.0
    except Exception:
        pr_auc = 0.0
        
    metrics = {
        "RMSE_pu": pooled_rmse,
        "MAE_pu": pooled_mae,
        "R2": pooled_r2,
        "NearLimit_RMSE_pu": near_limit_rmse,
        "NearLimit_Samples": near_limit_count,
        "Max_Abs_Error": max_error,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Miss_Rate": miss_rate,
        "PR_AUC": pr_auc,
        "True_Violations": int(np.sum(true_viol)),
        "Pred_Violations": int(np.sum(pred_viol))
    }
    
    # Day-block bootstrap if timestamps provided
    if n_bootstrap > 0 and timestamps is not None:
        dates = pd.to_datetime(timestamps).date
        unique_days = np.unique(dates)
        n_days = len(unique_days)
        
        boot_rmse, boot_r2, boot_f1 = [], [], []
        
        for _ in range(n_bootstrap):
            sampled_days = np.random.choice(unique_days, size=n_days, replace=True)
            day_mask = np.isin(dates, sampled_days)
            
            b_true = y_true[day_mask]
            b_pred = y_pred[day_mask]
            b_diff = b_true - b_pred
            
            b_rmse = np.sqrt(np.mean(b_diff ** 2))
            b_ss_res = np.sum(b_diff ** 2)
            b_ss_tot = np.sum((b_true - np.mean(b_true)) ** 2)
            b_r2 = 1.0 - (b_ss_res / (b_ss_tot + 1e-12))
            
            b_tv = (b_true < V_MIN_PU).flatten()
            b_pv = (b_pred < V_MIN_PU).flatten()
            b_tp = np.sum(b_tv & b_pv)
            b_fp = np.sum((~b_tv) & b_pv)
            b_fn = np.sum(b_tv & (~b_pv))
            b_prec = b_tp / (b_tp + b_fp) if (b_tp + b_fp) > 0 else 1.0
            b_rec  = b_tp / (b_tp + b_fn) if (b_tp + b_fn) > 0 else (1.0 if np.sum(b_tv) == 0 else 0.0)
            b_f1_val = (2 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0
            
            boot_rmse.append(b_rmse)
            boot_r2.append(b_r2)
            boot_f1.append(b_f1_val)
            
        metrics["RMSE_95CI"] = (float(np.percentile(boot_rmse, 2.5)), float(np.percentile(boot_rmse, 97.5)))
        metrics["R2_95CI"]   = (float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5)))
        metrics["F1_95CI"]   = (float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5)))
        
    return metrics

"""Voltage regression and limit-detection metrics with explicit undefined values."""

from __future__ import annotations
import numpy as np


def classification_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Binary confusion counts; undefined ratios are None, never fabricated zeros."""
    y, p = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("Expected nonempty matching arrays")
    tp, fp = int(np.sum(y & p)), int(np.sum(~y & p))
    fn, tn = int(np.sum(y & ~p)), int(np.sum(~y & ~p))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        false_negative_rate=fn / (tp + fn) if tp + fn else None,
    )


def voltage_metrics(target, prediction, lower=0.95, upper=1.05) -> dict:
    """Evaluate snapshots x buses; values exactly on the limits are compliant."""
    y, p = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 2 or y.shape != p.shape or not y.size:
        raise ValueError("Expected matching nonempty snapshots-by-buses arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError(
            "Nonfinite values must be reported as exclusions before evaluation"
        )
    if not lower < upper:
        raise ValueError("lower must be below upper")
    error = np.abs(y - p)
    denom = float(np.sum((y - y.mean()) ** 2))
    variable = np.var(y, axis=0) > 1e-10
    temporal = 1 - np.sum((y[:, variable] - p[:, variable]) ** 2, axis=0) / np.sum(
        (y[:, variable] - y[:, variable].mean(axis=0)) ** 2, axis=0
    )
    actual_violation = (y < lower) | (y > upper)
    predicted_violation = (p < lower) | (p > upper)
    return dict(
        samples=len(y),
        buses=y.shape[1],
        lower_pu=lower,
        upper_pu=upper,
        pooled_r2=1 - float(np.sum(error**2)) / denom if denom else None,
        mean_variable_bus_r2=float(temporal.mean()) if variable.any() else None,
        rmse_pu=float(np.sqrt(np.mean(error**2))),
        mae_pu=float(error.mean()),
        p95_abs_error_pu=float(np.quantile(error, 0.95)),
        p99_abs_error_pu=float(np.quantile(error, 0.99)),
        max_abs_error_pu=float(error.max()),
        bus_violation=classification_metrics(actual_violation, predicted_violation),
        snapshot_violation=classification_metrics(
            actual_violation.any(axis=1), predicted_violation.any(axis=1)
        ),
    )

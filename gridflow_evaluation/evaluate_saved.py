"""Verify and summarize committed predictions without PyTorch or retraining."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from gridflow_evaluation.metrics import voltage_metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/runs/outage-physics-20261028"
MODELS = {
    "old_hybrid": "Previous hybrid",
    "linear_ac": "Linear AC approximation",
    "physics_gnn": "Linear AC + residual GNN",
}


def evaluate(run_dir: Path) -> dict:
    """Recalculate every topology, verifying agreement with the original CSV."""
    evidence = run_dir / "evidence"
    original = {
        (int(r["outage_code"]), r["model"]): r
        for r in csv.DictReader((evidence / "model_metrics.csv").open())
    }
    rows = []
    hashes = {}
    for code in [None, 0, 4, 8, 12, 15, 19]:
        path = evidence / f"predictions_{code}.npz"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as z:
            for key, name in MODELS.items():
                metrics = voltage_metrics(z["target"], z[key])
                expected = original[(-1 if code is None else code, name)]
                if not np.isclose(
                    metrics["pooled_r2"], float(expected["R2"]), atol=2e-6, rtol=0
                ):
                    raise ValueError(f"Prediction/CSV R2 mismatch: {code} {name}")
                if not np.isclose(
                    metrics["rmse_pu"], float(expected["RMSE_pu"]), atol=1e-8, rtol=0
                ):
                    raise ValueError(f"Prediction/CSV RMSE mismatch: {code} {name}")
                rows.append(dict(outage_code=code, model=name, **metrics))
    summary = []
    for name in MODELS.values():
        subset = [
            r for r in rows if r["model"] == name and r["outage_code"] is not None
        ]
        summary.append(
            dict(
                model=name,
                mean_outage_r2=float(np.mean([r["pooled_r2"] for r in subset])),
                mean_outage_rmse_pu=float(np.mean([r["rmse_pu"] for r in subset])),
                worst_error_pu=max(r["max_abs_error_pu"] for r in subset),
            )
        )
    return dict(
        scope="Recalculation of reused internal benchmark; not new independent validation.",
        npz_sha256=hashes,
        summary=summary,
        per_topology=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.run_dir)
    print(
        "Verified saved predictions against all original per-topology R2 and RMSE values."
    )
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

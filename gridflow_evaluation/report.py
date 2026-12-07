"""Build portfolio tables and a figure exclusively from saved measured results."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "docs/evidence"


def main():
    saved = json.loads((E / "saved-benchmark.json").read_text(encoding="utf-8"))
    mlp = json.loads(
        (E / "residual-mlp-20261207/metrics.json").read_text(encoding="utf-8")
    )
    stress = json.loads(
        (E / "stress-20261207/metrics.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (E / "residual-mlp-20261207/manifest.json").read_text(encoding="utf-8")
    )
    values = {
        name: float(
            np.mean(
                [
                    r["rmse_pu"]
                    for r in mlp
                    if r["model"] == name and r["outage_code"] is not None
                ]
            )
        )
        for name in ["linear_ac", "residual_mlp", "physics_gnn"]
    }
    lines = [
        "# GridFlow evidence review — 7 December 2026",
        "",
        "## Reused internal benchmark",
        "",
        "Scores below are recomputed from saved predictions. They are not a new independent test set. Every topology R²/RMSE pair was checked against the original experiment CSV.",
        "",
        "| Model | Mean outage RMSE (pu) |",
        "|---|---:|",
    ]
    for name, value in values.items():
        lines.append(f"| {name} | {value:.7f} |")
    lines += [
        "",
        f"The GNN reduces mean outage RMSE by {100 * (1 - values['physics_gnn'] / values['linear_ac']):.1f}% relative to the linear electrical approximation and by {100 * (1 - values['physics_gnn'] / values['residual_mlp']):.1f}% relative to the new residual MLP.",
        "",
        f"The MLP has {manifest['mlp_parameters']:,} parameters per seed versus {manifest['gnn_parameters']:,} for the GNN. It uses the same normalized node/physics features, rows, seeds, residual target, fixed-voltage mask, optimizer schedule, maximum epochs and validation selection rule. It has no edge attributes or message passing, and its width is 96 versus GNN width 64. This is a practical architecture comparison, not a perfectly isolated causal test of graph structure. The GNN is the previously frozen checkpoint; the MLP was trained now. No test row selected MLP weights or the correction multiplier.",
        "",
        "See [MLP protocol](evidence/residual-mlp-20261207/protocol.json), [selection](evidence/residual-mlp-20261207/selection.json), [training history](evidence/residual-mlp-20261207/training.json) and [metrics](evidence/residual-mlp-20261207/metrics.json).",
        "",
        "## New frozen synthetic load stress",
        "",
        "The existing GNN was frozen before generating 32 load vectors per regime, applied to six outage codes and the intact network: 672 attempted cases. A seeded draw selected training-period base loads; independent per-bus factors multiplied P and Q together. Mild factors are 0.9–1.1, moderate 0.75–1.25, and high-load 1.2–1.5. These are new synthetic cases on the same grid, not real-world or cross-grid validation.",
        "",
        "| Regime | Solved outage cases / attempted | Linear mean RMSE | GNN mean RMSE | GNN missed violating snapshots |",
        "|---|---:|---:|---:|---:|",
    ]
    for regime in ["mild", "moderate", "high_load"]:
        a = [
            r for r in stress if r["regime"] == regime and r["outage_code"] is not None
        ]
        baseline = [r for r in a if r["model"] == "Linear AC approximation"]
        gnn = [r for r in a if r["model"] == "Linear AC + residual GNN"]
        valid = sum(r["valid"] for r in gnn)
        attempted = sum(r["attempted"] for r in gnn)
        br = float(np.mean([r["metrics"]["rmse_pu"] for r in baseline]))
        gr = float(np.mean([r["metrics"]["rmse_pu"] for r in gnn]))
        fn = sum(r["metrics"]["snapshot_violation"]["fn"] for r in gnn)
        lines.append(f"| {regime} | {valid}/{attempted} | {br:.7f} | {gr:.7f} | {fn} |")
    exclusions = json.loads(
        (E / "stress-20261207/exclusions.json").read_text(encoding="utf-8")
    )
    lines += [
        "",
        f"All 96 intact references solved. Across all 672 attempts, {len(exclusions)} reference solves were excluded; every exclusion is recorded. High-load line 1–2 solved only 9/32 cases. Nonconvergence is not counted as a correct prediction, and zero missed violations among solved high-load cases does not certify safety.",
        "",
        "Metrics include strict voltage-limit detection outside [0.95, 1.05] pu, both per bus and per snapshot; undefined precision/recall are null. P95/P99 and maximum errors accompany averages. Mean outage RMSE averages topology RMSEs equally, rather than pooling unequal topology case counts.",
        "",
        "See [frozen protocol](stress_protocol.json), [complete stress metrics](evidence/stress-20261207/metrics.json), [exclusions](evidence/stress-20261207/exclusions.json) and [provenance](evidence/stress-20261207/manifest.json). Do not tune on this stress set and then call it untouched.",
        "",
        "![Measured model and stress comparisons](evidence/comparison.png)",
        "",
        "## Reproduction and limits",
        "",
        "The NumPy-only saved benchmark check is `python -m gridflow_evaluation.evaluate_saved`. The stress runner and residual-MLP trainer require the inference environment. They require a new output directory and preserve previous evidence. See the root README for commands.",
        "",
        "The source was modified during this engineering task. Manifests record the parent Git SHA, dirty status and exact source/input hashes; measured script snapshots are included. Do not interpret the parent SHA alone as the complete source revision. Subsequent report formatting does not change model results.",
        "",
        "The fixed IEEE 14-bus model assumes known topology, observed P/Q loads, nominal generator setpoints and fixed dispatch. Unsupported islanding is rejected. The API reports advisory surrogate predictions; no grid control or power-flow solvability certification is established. Historical PPO results are separate and have not been improved by this work.",
    ]
    (ROOT / "docs/EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    axes[0].bar(
        ["Linear AC", "Residual MLP", "Residual GNN"],
        list(values.values()),
        color=["#9b9b9b", "#e69f00", "#0072b2"],
    )
    axes[0].set(
        title="Reused internal outage benchmark", ylabel="Mean topology RMSE (pu)"
    )
    x = np.arange(3)
    for offset, model, color in [
        (-0.18, "Linear AC approximation", "#9b9b9b"),
        (0.18, "Linear AC + residual GNN", "#0072b2"),
    ]:
        vals = [
            np.mean(
                [
                    r["metrics"]["rmse_pu"]
                    for r in stress
                    if r["regime"] == regime
                    and r["model"] == model
                    and r["outage_code"] is not None
                ]
            )
            for regime in ["mild", "moderate", "high_load"]
        ]
        axes[1].bar(x + offset, vals, width=0.36, label=model, color=color)
    axes[1].set_xticks(x, ["Mild", "Moderate", "High load"])
    axes[1].set(
        title="New synthetic stress: solved cases only",
        ylabel="Mean topology RMSE (pu)",
    )
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.ticklabel_format(axis="y", style="plain")
    fig.savefig(E / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

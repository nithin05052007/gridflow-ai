"""Compare run outputs with the headline values in the Oct. 24 handoff."""

from datetime import datetime, timezone

import pandas as pd

from project_paths import RESULTS_DIR


def main():
    out = pd.read_csv(RESULTS_DIR / "outage_models.csv")
    ctrl = pd.read_csv(RESULTS_DIR / "controllers.csv")
    intact = out.loc[out["Branch"].eq("Intact")].iloc[0]
    outage = out.loc[out["Bus_Pair"].astype(str).eq("6-13")].iloc[0]
    ppo = ctrl.loc[ctrl["Controller"].str.contains("PPO RL Controller", na=False)].iloc[0]
    rule = ctrl.loc[ctrl["Controller"].str.contains("Tuned Grid-Search Rule", na=False)].iloc[0]

    observed = {
        "Intact Ridge R2": (float(intact["Ridge_Intact_R2"]), 0.9996, 0.001),
        "Intact GATv2 R2": (float(intact["GATv2_R2"]), 0.9984, 0.001),
        "Line 6-13 GATv2 R2": (float(outage["GATv2_R2"]), 0.9976, 0.005),
        "PPO violation rate percent": (float(ppo["Violation_Rate_Pct"]), 34.0, 5.0),
        "Tuned rule violation rate percent": (float(rule["Violation_Rate_Pct"]), 47.0, 5.0),
    }
    lines = [
        "# Run Evidence Audit",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Evidence directory: `{RESULTS_DIR}`",
        "",
        "These comparisons check whether this run resembles the headline values in the supplied handoff. A mismatch is reported, not silently corrected.",
        "",
        "| Metric | Run value | Handoff value | Status |",
        "|---|---:|---:|---|",
    ]
    mismatch_count = 0
    for metric, (actual, expected, tolerance) in observed.items():
        matches = abs(actual - expected) <= tolerance
        status = "Within tolerance" if matches else "MISMATCH"
        mismatch_count += int(not matches)
        lines.append(f"| {metric} | {actual:.6f} | {expected:.6f} | {status} |")
    lines += [
        "",
        f"Mismatch count: **{mismatch_count} / {len(observed)}**.",
        "",
        "A result within tolerance is not proof of independent replication; inspect the run manifest, configuration, and source evidence before citing it.",
    ]
    path = RESULTS_DIR / "audit_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote handoff comparison to {path}; mismatches={mismatch_count}")


if __name__ == "__main__":
    main()


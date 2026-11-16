"""Build claims only from the CSV evidence in the active run directory."""

import pandas as pd

from project_paths import RESULTS_DIR


def value(frame, column, mask):
    rows = frame.loc[mask, column]
    if rows.empty:
        raise ValueError(f"Evidence row not found for {column}")
    return float(rows.iloc[0])


def main():
    outages = pd.read_csv(RESULTS_DIR / "outage_models.csv")
    controllers = pd.read_csv(RESULTS_DIR / "controllers.csv")
    latency = pd.read_csv(RESULTS_DIR / "latency.csv")
    hosting = pd.read_csv(RESULTS_DIR / "hosting_capacity.csv")
    case33 = pd.read_csv(RESULTS_DIR / "case33_models.csv")

    intact = outages.loc[outages["Branch"].eq("Intact")].iloc[0]
    line_6_13 = outages.loc[outages["Bus_Pair"].astype(str).eq("6-13")].iloc[0]
    rule = controllers.loc[controllers["Controller"].str.contains("Tuned Grid-Search Rule", na=False)].iloc[0]
    ppo = controllers.loc[controllers["Controller"].str.contains("PPO RL Controller", na=False)].iloc[0]
    gnn_latency = latency.loc[latency["Model"].str.contains("GATv2 Graph", na=False) & latency["Batch_Size"].eq(1)].iloc[0]
    nr_latency = latency.loc[latency["Model"].str.contains("Newton-Raphson", na=False) & latency["Batch_Size"].eq(1)].iloc[0]
    ridge_latency = latency.loc[latency["Model"].eq("Ridge Regression") & latency["Batch_Size"].eq(1)].iloc[0]
    intact_capacity = hosting.loc[hosting["Regime"].eq("Intact Grid")].iloc[0]
    c33_intact = case33.loc[case33["Regime"].str.contains("Intact 33-Bus", na=False)].iloc[0]
    c33_reconfig = case33.loc[case33["Regime"].str.contains("Reconfigured", na=False)].iloc[0]

    records = [
        ("State estimation / intact", f"Ridge R2={intact['Ridge_Intact_R2']:.6f}; GATv2 R2={intact['GATv2_R2']:.6f}", "outage_models.csv"),
        ("State estimation / line 6-13", f"Ridge R2={line_6_13['Ridge_Intact_R2']:.6f}; GATv2 R2={line_6_13['GATv2_R2']:.6f}; PI-GATv2 R2={line_6_13['PI_GATv2_R2']:.6f}", "outage_models.csv"),
        ("Controller comparison", f"Rule violation episodes={int(rule['Violation_Episodes'])}/{int(rule['Episodes_Tested'])}; PPO={int(ppo['Violation_Episodes'])}/{int(ppo['Episodes_Tested'])}; PPO p={ppo['Paired_P_Value_vs_Rule']}", "controllers.csv"),
        ("CPU latency, batch 1", f"AC NR={nr_latency['Latency_ms']:.6f} ms; Ridge={ridge_latency['Latency_ms']:.6f} ms; GATv2={gnn_latency['Latency_ms']:.6f} ms", "latency.csv"),
        ("Intact hosting capacity", f"No control={int(intact_capacity['DefA_Peak_NoControl_Pct'])}%; rule={int(intact_capacity['DefA_Peak_TunedRule_Pct'])}%; PPO={int(intact_capacity['DefA_Peak_PPO_Pct'])}%", "hosting_capacity.csv"),
        ("IEEE 33-bus transfer", f"Intact Ridge R2={float(c33_intact['R2']):.6f}; reconfigured Ridge R2={float(c33_reconfig['R2']):.6f}", "case33_models.csv"),
    ]
    claims = pd.DataFrame([
        {
            "Claim_ID": f"RUN-{i:02d}",
            "Category": category,
            "Claim_Statement": statement,
            "Exact_Value": statement,
            "Evidence_File": evidence,
            "Producing_Script": "Derived from active run evidence",
            "Verification_Status": "Derived from CSV; not an independent replication",
        }
        for i, (category, statement, evidence) in enumerate(records, 1)
    ])
    path = RESULTS_DIR / "claims_register.csv"
    claims.to_csv(path, index=False)
    print(f"Wrote evidence-derived claims to {path}")


if __name__ == "__main__":
    main()


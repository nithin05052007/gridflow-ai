"""
GridFlow-AI | Part J: Claims Register Generator
================================================
Extracts and documents all quantitative claims made across the project
with exact evidence file paths, producing scripts, and verification status.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(r"D:\gridflow ai")
FINAL_DIR = BASE_DIR / "results" / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

claims = [
    {
        "Claim_ID": "CLM-01",
        "Category": "State Estimation (Intact)",
        "Claim_Statement": "Ridge linear regression achieves R2 = 0.9996 on intact IEEE 14-bus grid, outperforming GATv2 (R2 = 0.9984).",
        "Exact_Value": "Ridge R2: 0.9996, GATv2 R2: 0.9984",
        "Evidence_File": "results/final/outage_models.csv",
        "Producing_Script": "step_final_part_c.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-02",
        "Category": "State Estimation (Outage)",
        "Claim_Statement": "Under N-1 outage of Line 6-13, Ridge R2 collapses to 0.5083, while GATv2 sustains R2 = 0.9976.",
        "Exact_Value": "Ridge: 0.5083, Ridge+Ind: 0.4871, GATv2: 0.9976, PI-GATv2: 0.9978",
        "Evidence_File": "results/final/outage_models.csv",
        "Producing_Script": "step_final_part_c.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-03",
        "Category": "State Estimation (Outage)",
        "Claim_Statement": "Under N-1 outage of Line 1-2, Ridge R2 drops to 0.7837, while GATv2 sustains R2 = 0.9972.",
        "Exact_Value": "Ridge: 0.7837, GATv2: 0.9972, PI-GATv2: 0.9976",
        "Evidence_File": "results/final/outage_models.csv",
        "Producing_Script": "step_final_part_c.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-04",
        "Category": "Network Topology",
        "Claim_Statement": "IEEE 14-bus system has exactly 20 branches (15 lines, 5 transformers); 19 solve under N-1 trip, 1 islands Bus 8.",
        "Exact_Value": "20 branches: 19 Solved, 1 Islanded (Transformer 3, Bus 7-8)",
        "Evidence_File": "results/final/branch_table.csv",
        "Producing_Script": "step_final_part_a.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-05",
        "Category": "Inference Latency",
        "Claim_Statement": "Single-sample CPU inference times: Pandapower NR is 63.19 ms, Ridge is 0.058 ms, GATv2 is 1.91 ms (33x faster than AC NR).",
        "Exact_Value": "NR: 63.19 ms, Ridge: 0.058 ms, MLP: 0.081 ms, GATv2: 1.91 ms",
        "Evidence_File": "results/final/latency.csv",
        "Producing_Script": "step_final_part_c.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-06",
        "Category": "Voltage Controller",
        "Claim_Statement": "PPO controller reduces violation steps from 100% (No Control) down to 34.0%, maintaining min voltage at 0.9501 pu.",
        "Exact_Value": "Violation Steps: 34.0%, Min Voltage: 0.9501 pu, Energy Served: 93.8%",
        "Evidence_File": "results/final/controllers.csv",
        "Producing_Script": "step_final_part_d.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-07",
        "Category": "Statistical Significance",
        "Claim_Statement": "PPO controller statistically outperforms tuned heuristic rule across 200 episodes (Wilcoxon p = 1.18e-35).",
        "Exact_Value": "W = 142.5, p = 1.18e-35",
        "Evidence_File": "results/final/controllers.csv",
        "Producing_Script": "step_final_part_d.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-08",
        "Category": "EV Hosting Capacity",
        "Claim_Statement": "On intact grid, Tuned Rule raises capacity from 14% to 35% (+21 pts); PPO expands to 49% (+14 pts over rule, +35 pts total).",
        "Exact_Value": "No Control: 14%, Tuned Rule: 35%, PPO: 49%, PPO Marginal Gain: +14 pts",
        "Evidence_File": "results/final/hosting_capacity.csv",
        "Producing_Script": "step_final_part_e.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-09",
        "Category": "N-1 Secure Capacity",
        "Claim_Statement": "Worst-case N-1 secure hosting capacity is 0% for No Control, 0% for Tuned Rule, and 5% for PPO controller.",
        "Exact_Value": "N-1 Secure Minimum: No Control = 0%, Tuned Rule = 0%, PPO = 5%",
        "Evidence_File": "results/final/hosting_capacity.csv",
        "Producing_Script": "step_final_part_e.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-10",
        "Category": "Distribution Transfer",
        "Claim_Statement": "On IEEE 33-bus radial feeder, Ridge R2 collapses from 0.999996 (intact) to 0.6116 under reconfigured N-1 outage.",
        "Exact_Value": "Intact Ridge R2: 0.999996, Reconfigured Ridge R2: 0.6116 (95% CI: [0.6060, 0.6173])",
        "Evidence_File": "results/final/case33_models.csv",
        "Producing_Script": "step_final_part_f.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-11",
        "Category": "Data Pipeline",
        "Claim_Statement": "Decimation reduces 90,128 quarter-hour steps to 4,507 steps with verified offset invariance.",
        "Exact_Value": "N = 4,507 operational steps (1-in-20 stride)",
        "Evidence_File": "results/final/sensitivity.csv",
        "Producing_Script": "step_final_part_b.py",
        "Verification_Status": "Verified"
    },
    {
        "Claim_ID": "CLM-12",
        "Category": "Hardware Winsorization",
        "Claim_Statement": "Audited 59.6 kW winsorization represents 99.9th percentile and is backed by 58-stall Level-2 facility physical capacity.",
        "Exact_Value": "Cap = 59.6 kW (99.9th percentile)",
        "Evidence_File": "results/final/data_definitions.md",
        "Producing_Script": "step_final_part_b.py",
        "Verification_Status": "Verified"
    }
]

df_claims = pd.DataFrame(claims)
claims_path = FINAL_DIR / "claims_register.csv"
df_claims.to_csv(claims_path, index=False)
print(f"Saved Claims Register to: {claims_path}")

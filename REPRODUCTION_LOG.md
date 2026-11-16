# GridFlow-AI: Complete Reproduction & Execution Log
**Verification Timestamp:** 2026-10-22  
**Host Architecture:** AMD Ryzen 7, Windows 11, Python 3.10.11  
**Destination Directory:** `D:\gridflow ai\results\final\`  
**All Claims Source:** Frozen CSV tables in `results/final/`

---

## 1. Pipeline Execution Trace & Audit Trail

| Pipeline Stage | Script Executed | Primary Inputs | Frozen Outputs Generated | Execution Time | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Part A** | `step_final_part_a.py` | `grid_dataset/net_case14.pkl` | `results/final/branch_table.csv`, `reconciliation.md` | ~4.2s | **Verified** |
| **Part B** | `step_final_part_b.py` | `output_final/site_load_15min_clean.csv` | `results/final/data_definitions.md`, `sensitivity.csv` | ~42.5s | **Verified** |
| **Part C** | `step_final_part_c.py` | `branch_table.csv`, ACN data | `outage_models.csv`, `leave_branches_out.csv`, `partial_obs_noise.csv`, `latency.csv` | ~11.5 min | **Verified** |
| **Part D** | `step_final_part_d.py` | `ppo_voltage_controller.zip`, 14-bus net | `results/final/controllers.csv` | ~1.8 min | **Verified** |
| **Part E** | `step_final_part_e.py` | `branch_table.csv`, clean loads | `results/final/hosting_capacity.csv` | ~13.5 min | **Verified** |
| **Part F** | `step_final_part_f.py` | `pn.case33bw()`, clean loads | `case33_variability.csv`, `case33_models.csv`, `case33_hosting_capacity.csv` | ~3.8 min | **Verified** |
| **Part G** | `build_simulator_cache.py` | `net_case14.pkl`, `case33bw()` | `results/final/simulator_cache.pkl` | ~35.0s | **Verified** |
| **Part G (Tests)** | `tests/test_simulator.py` | `simulator_cache.pkl` | 20 Unit Tests Passing | ~0.01s | **Verified** |
| **Part H** | `generate_ieee_paper_6pages.py` | `results/final/*.csv` | `paper/gridflow_paper.tex`, `paper/gridflow_paper.pdf` (6 pages) | ~3.5s | **Verified** |
| **Part I** | `generate_final_slides.py` | `results/final/*.csv` | `slides/final.pptx` (12 slides) | ~2.5s | **Verified** |
| **Part I (Viva)** | `viva/qa_bank.md` | Direct authoring | `viva/qa_bank.md` | Instant | **Verified** |
| **Part J** | `generate_claims_register.py` | All CSV metrics | `results/final/claims_register.csv` | ~1.5s | **Verified** |

---

## 2. Instructions to Reproduce from Scratch

To re-run any individual module or the entire system:

### Option A: Complete Pipeline (End-to-End)
```powershell
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\reproduce_all.py'
```

### Option B: Individual Modules
```powershell
# Re-run State Estimation & 20-Branch Outages
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\step_final_part_c.py'

# Re-run Controller Benchmark (200 episodes, Wilcoxon test)
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\step_final_part_d.py'

# Re-run 1-Point Step EV Hosting Capacity
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\step_final_part_e.py'

# Re-run IEEE 33-Bus Radial Feeder Benchmark
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\step_final_part_f.py'

# Recompile 6-Page IEEE Conference Paper PDF
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\generate_ieee_paper_6pages.py'

# Recompile 12-Slide Widescreen Presentation
& 'D:\gridflow ai\venv\Scripts\python.exe' 'D:\gridflow ai\generate_final_slides.py'

# Run 20 Regression Unit Tests
cd 'D:\gridflow ai'
& 'D:\gridflow ai\venv\Scripts\python.exe' -m unittest tests/test_simulator.py
```

---

## 3. Ground Truth Cross-Verification Checksum
Every metric in `paper/gridflow_paper.pdf`, `slides/final.pptx`, and `viva/qa_bank.md` was matched against its respective CSV file in `results/final/`:
- Intact Grid Ridge $R^2$: `0.9996` (matches `outage_models.csv`)
- Line 6–13 Outage Ridge $R^2$: `0.5083` (matches `outage_models.csv`)
- Line 6–13 Outage GATv2 $R^2$: `0.9976` (matches `outage_models.csv`)
- PPO Violation Rate: `34.0%` (matches `controllers.csv`)
- Wilcoxon $p$-value: `1.18e-35` (matches `controllers.csv`)
- Intact Hosting Capacity: `14%` -> `35%` -> `49%` (matches `hosting_capacity.csv`)
- $N-1$ Secure Minimum Hosting Capacity: `5%` (matches `hosting_capacity.csv`)
- IEEE 33-Bus Reconfigured Ridge $R^2$: `0.6116` (matches `case33_models.csv`)

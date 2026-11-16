"""
GridFlow-AI  |  Step 4: Verify Grid Voltage Variability
=======================================================
Plain-English analogy:
  After running all the power-flow simulations, we check: "Did the pressure
  vary enough that some taps actually went out of the safe zone?"
  This answers the professor's original objection (first dataset was too
  flat / never went out of the safe band).

What this script does:
  1.  Loads all 4 scenario result Parquets from Step 3.
  2.  Computes per-bus statistics: std, min, max of vm_pu.
  3.  Computes violation rate: fraction of time steps where ANY bus is
      outside [0.95, 1.05] pu — the key professor metric.
  4.  Plots: (A) voltage vs time for worst bus in worst scenario,
             (B) histogram of vm_pu distribution across all buses/times,
             (C) violation rate bar chart per scenario.
  5.  Prints a publication-ready summary table.

Run:
    python step4_verify_variability.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
GRID_DIR = Path(r"D:\gridflow ai\grid_dataset")
PLOT_DIR = Path(r"D:\gridflow ai\plots_step4")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

V_MIN_PU = 0.95
V_MAX_PU = 1.05
BUS_COLS = [f"vm_pu_bus{i}" for i in range(1, 15)]
# Skip slack bus (bus 1) in variability stats
PQ_BUS_COLS = [f"vm_pu_bus{i}" for i in range(2, 15)]

SCENARIOS = ["5pct", "15pct", "30pct", "50pct"]

# ── 1. Load results ───────────────────────────────────────────────────────────
print("Loading power-flow results …", flush=True)
all_results = {}
for sc in SCENARIOS:
    path = GRID_DIR / f"grid_results_{sc}.parquet"
    if not path.exists():
        print(f"  WARNING: {path.name} not found — skipping.")
        continue
    df = pd.read_parquet(path)
    all_results[sc] = df
    print(f"  {sc}: {len(df):,} rows, convergence {df['converged'].mean()*100:.1f}%")

if not all_results:
    raise FileNotFoundError("No result files found. Run step3_run_powerflow.py first.")

# ── 2. Per-bus statistics table ───────────────────────────────────────────────
print("\n── Per-scenario voltage variability (PQ buses only) ─────────────────")
summary_rows = []
for sc, df in all_results.items():
    conv = df[df["converged"]]
    pq_vm = conv[PQ_BUS_COLS]
    viol_rate = df["any_violation"].mean() * 100

    row = {
        "scenario"       : sc,
        "n_steps"        : len(df),
        "converged_pct"  : df["converged"].mean() * 100,
        "violation_pct"  : viol_rate,
        "vm_std_mean"    : pq_vm.std().mean(),        # mean std across buses
        "vm_std_max"     : pq_vm.std().max(),         # worst bus std
        "vm_min"         : pq_vm.min().min(),
        "vm_max"         : pq_vm.max().max(),
        "vm_mean"        : pq_vm.mean().mean(),
    }
    summary_rows.append(row)
    print(f"\n  Scenario {sc}:")
    print(f"    Steps           : {row['n_steps']:,}")
    print(f"    Converged       : {row['converged_pct']:.1f}%")
    print(f"    Violation rate  : {row['violation_pct']:.2f}%  ← key metric")
    print(f"    vm_pu range     : [{row['vm_min']:.4f}, {row['vm_max']:.4f}]")
    print(f"    vm_pu std (avg) : {row['vm_std_mean']:.4f}")
    print(f"    vm_pu std (max) : {row['vm_std_max']:.4f}  (worst bus)")

summary_df = pd.DataFrame(summary_rows)
print("\n── Compact summary table ────────────────────────────────────────────")
print(summary_df[["scenario","violation_pct","vm_min","vm_max","vm_std_max"]].to_string(index=False))

# ── 3. Identify worst bus in worst scenario ───────────────────────────────────
worst_sc = summary_df.sort_values("violation_pct", ascending=False).iloc[0]["scenario"]
df_worst = all_results[worst_sc]
conv_worst = df_worst[df_worst["converged"]]
bus_viol_count = {}
for bc in PQ_BUS_COLS:
    viol = ((conv_worst[bc] < V_MIN_PU) | (conv_worst[bc] > V_MAX_PU)).sum()
    bus_viol_count[bc] = viol
worst_bus_col = max(bus_viol_count, key=bus_viol_count.get)
print(f"\n  Worst scenario : {worst_sc}")
print(f"  Worst bus col  : {worst_bus_col}  ({bus_viol_count[worst_bus_col]:,} violations)")

# ── 4. Plot A: Voltage vs time for worst bus, worst scenario ──────────────────
print("\nGenerating plots …", flush=True)

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
vm_series = conv_worst[worst_bus_col]
# Resample weekly for readability
vm_weekly_mean = vm_series.resample("7D").mean()
vm_weekly_min  = vm_series.resample("7D").min()

ax = axes[0]
ax.plot(vm_weekly_mean.index, vm_weekly_mean.values, color="steelblue", lw=1.5, label="Weekly mean vm_pu")
ax.fill_between(vm_weekly_mean.index, vm_weekly_min.values, vm_weekly_mean.values,
                alpha=0.3, color="steelblue", label="Weekly min")
ax.axhline(V_MIN_PU, color="red", ls="--", lw=1, label="0.95 pu limit")
ax.axhline(V_MAX_PU, color="orange", ls="--", lw=1, label="1.05 pu limit")
ax.set_ylabel("Voltage (pu)")
ax.set_title(f"GridFlow-AI | Voltage at {worst_bus_col} — Scenario {worst_sc}")
ax.legend(fontsize=8)
ax.set_ylim(0.88, 1.08)

# EV load total for context
site_load_clean = pd.read_csv(
    Path(r"D:\gridflow ai\output_final\site_load_15min_clean.csv"),
    index_col=0, parse_dates=True)
total_ev = site_load_clean.sum(axis=1).resample("7D").mean()
ax2 = axes[1]
ax2.fill_between(total_ev.index, total_ev.values, alpha=0.5, color="orange")
ax2.set_ylabel("Total EV load (kW)")
ax2.set_xlabel("Date (UTC)")
ax2.set_title("Total EV site load (weekly mean) — reference")

plt.tight_layout()
fig.savefig(PLOT_DIR / "A_voltage_vs_time_worst.png", dpi=150)
plt.close()
print("  Saved: A_voltage_vs_time_worst.png")

# ── 5. Plot B: vm_pu histogram across all buses and scenarios ─────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for i, (sc, df) in enumerate(all_results.items()):
    ax = axes[i]
    conv = df[df["converged"]]
    all_vm = conv[PQ_BUS_COLS].values.flatten()
    all_vm = all_vm[~np.isnan(all_vm)]
    ax.hist(all_vm, bins=80, color="steelblue", alpha=0.8, edgecolor="none")
    ax.axvline(V_MIN_PU, color="red", ls="--", lw=1.5, label="0.95 pu")
    ax.axvline(V_MAX_PU, color="orange", ls="--", lw=1.5, label="1.05 pu")
    viol_pct = summary_df[summary_df["scenario"]==sc]["violation_pct"].values[0]
    ax.set_title(f"Scenario {sc}  (violation {viol_pct:.1f}%)")
    ax.set_xlabel("vm_pu")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
plt.suptitle("GridFlow-AI | vm_pu distribution across all PQ buses", fontsize=13)
plt.tight_layout()
fig.savefig(PLOT_DIR / "B_voltage_histogram_all_scenarios.png", dpi=150)
plt.close()
print("  Saved: B_voltage_histogram_all_scenarios.png")

# ── 6. Plot C: Violation rate bar chart ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#4CAF50","#FFC107","#FF5722","#9C27B0"]
viol_vals = summary_df["violation_pct"].values
sc_labels  = summary_df["scenario"].values
bars = ax.bar(sc_labels, viol_vals, color=colors[:len(sc_labels)], alpha=0.85)
ax.axhline(5,  color="green", ls="--", lw=1, label="5% threshold (target min)")
ax.axhline(30, color="red",   ls="--", lw=1, label="30% threshold (target max)")
for bar, val in zip(bars, viol_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Fraction of time steps with voltage violation (%)")
ax.set_xlabel("EV Penetration Scenario")
ax.set_title("GridFlow-AI | Voltage violation rate vs EV penetration")
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(PLOT_DIR / "C_violation_rate_by_scenario.png", dpi=150)
plt.close()
print("  Saved: C_violation_rate_by_scenario.png")

# ── 7. Per-bus std table for worst scenario ───────────────────────────────────
print(f"\n── Per-bus std(vm_pu) in scenario '{worst_sc}' ─────────────────────")
conv_worst2 = all_results[worst_sc][all_results[worst_sc]["converged"]]
bus_stats = conv_worst2[PQ_BUS_COLS].agg(["mean","std","min","max"]).T
bus_stats.index = [f"Bus {i}" for i in range(2,15)]
print(bus_stats.round(4).to_string())

# Save summary CSV for the paper
summary_df.to_csv(Path(r"D:\gridflow ai\output_final\variability_summary.csv"), index=False)
print(f"\n  Saved variability summary → D:\\gridflow ai\\output_final\\variability_summary.csv")
print("\nStep 4 complete.  Next: run  python step5_baselines.py")

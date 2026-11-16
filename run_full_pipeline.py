"""
GridFlow-AI: Master End-to-End Reproduction Pipeline
=====================================================
Executes the full Stage 1 and Stage 2 pipeline from scratch with one command:
  python run_full_pipeline.py

Stages executed:
  1. Data verification and cleaning (Winsorizing N_Wilson outlier)
  2. IEEE 14-bus EV load scenario construction
  3. AC power-flow simulations (pandapower Newton-Raphson)
  4. Variability gate verification
  5. Multi-split baselines (Persistence, Ridge, Fixed MLP across 5 seeds)
  6. Graph Neural Network and Physics-Informed GNN training
  7. N-1 Line contingency testing
  8. PPO Reinforcement Learning voltage controller training
  9. PDF handoff reports and 10-slide PowerPoint presentation generation
"""

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

stages = [
    ("Step 1: Clean and verify ACN data", "step1_verify_data.py"),
    ("Step 2: Build IEEE 14-bus EV load scenarios", "step2_build_scenarios.py"),
    ("Step 3: Run AC power-flow simulations (18k solves)", "step3_run_powerflow.py"),
    ("Step 4: Verify variability gate (Professor check)", "step4_verify_variability.py"),
    ("Step 5: Multi-split baselines & fixed MLP", "step_a_audit_baselines.py"),
    ("Step 6: Train GNN & Physics-Informed GNN", "step6_train_pignn.py"),
    ("Step 7: Run Part B N-1 line contingency tests", "step_b_hard_regimes.py"),
    ("Step 8: Train & evaluate PPO RL controller", "step7_train_rl.py"),
    ("Step 9: Generate Stage 2 Handoff PDF", "generate_stage2_pdf.py"),
    ("Step 10: Generate 10-Slide Defense PowerPoint Deck", "generate_presentation_pptx.py"),
]

print("=" * 70)
print("  GRIDFLOW-AI: MASTER ONE-COMMAND END-TO-END REPRODUCTION PIPELINE")
print("=" * 70)

t_start = time.time()

for i, (name, script) in enumerate(stages, 1):
    script_path = BASE_DIR / script
    print(f"\n[{i}/{len(stages)}] Running {name} ({script})...", flush=True)
    t0 = time.time()
    res = subprocess.run([sys.executable, str(script_path)], cwd=str(BASE_DIR), capture_output=True, text=True)
    elapsed = time.time() - t0
    
    if res.returncode == 0:
        print(f"  --> PASSED in {elapsed:.1f}s")
    else:
        print(f"  --> FAILED in {elapsed:.1f}s!")
        print("Error output:\n", res.stderr[-1000:])
        sys.exit(1)

total_elapsed = time.time() - t_start
print("\n" + "=" * 70)
print(f"  ALL 10 STAGES COMPLETED SUCCESSFULLY IN {total_elapsed/60:.1f} MINUTES!")
print("  All models, parquets, results, presentation slides, and PDFs generated.")
print("=" * 70)

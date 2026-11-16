"""Reproduce GridFlow-AI into a new, isolated results run.

The historical results/final directory is never overwritten. Each run stores
its evidence, trained checkpoints, logs, manifest, and claim audit together.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

BASE_DIR = Path(__file__).resolve().parent
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RUN_DIR = BASE_DIR / "results" / "runs" / RUN_ID
MODEL_DIR = RUN_DIR / "models"
LOG_DIR = RUN_DIR / "logs"
PYTHON = BASE_DIR / "venv" / "Scripts" / "python.exe"

PIPELINE = [
    ("A: branch audit", "step_final_part_a.py"),
    ("B: data sensitivity", "step_final_part_b.py"),
    ("C0: train GNN checkpoints", "step6_train_pignn.py"),
    ("C: outage, robustness, and latency evaluation", "step_final_part_c.py"),
    ("D0: train PPO checkpoint", "step7_train_rl.py"),
    ("D/E: controller and hosting-capacity evaluation", "step_final_part_d_e.py"),
    ("F: IEEE 33-bus evaluation", "step_final_part_f.py"),
    ("G: simulator cache", "build_simulator_cache.py"),
    ("G2: 24-hour cache profile", "add_24h_to_cache.py"),
    ("H: evidence-derived claims", "generate_claims_register_from_results.py"),
    ("I: compare with handoff claims", "audit_run.py"),
    ("J: regression and API contract checks", "run_project_tests.py"),
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(manifest):
    (RUN_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    if not PYTHON.exists():
        raise FileNotFoundError(f"Project Python environment not found: {PYTHON}")
    RUN_DIR.mkdir(parents=True, exist_ok=False)
    MODEL_DIR.mkdir()
    LOG_DIR.mkdir()
    results_dir = RUN_DIR / "evidence"
    results_dir.mkdir()

    input_names = [
        "output_final/site_load_15min_clean.csv",
        "grid_dataset/net_case14.pkl",
        "grid_dataset/scenarios_input.parquet",
        "grid_dataset/grid_results_50pct.parquet",
    ]
    source_names = [
        "config.py", "project_paths.py", "experiment_config.py", "step_final_part_a.py", "step_final_part_b.py",
        "step6_train_pignn.py", "step_final_part_c.py", "step7_train_rl.py",
        "step_final_part_d_e.py", "step_final_part_f.py", "build_simulator_cache.py",
        "add_24h_to_cache.py", "generate_claims_register_from_results.py", "audit_run.py",
        "run_project_tests.py", "tests/test_simulator.py", "tests/test_api_server.py",
        "refresh_run_models.py", "api_server.py", "app_simulator.py", "README.md",
    ]
    packages = ["pandapower", "pandas", "numpy", "scikit-learn", "torch", "torch-geometric", "stable-baselines3", "xgboost"]
    package_versions = {}
    for package in packages:
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None

    manifest = {
        "run_id": RUN_ID,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "python_executable": str(PYTHON),
        "python_version": sys.version,
        "platform": platform.platform(),
        "random_seeds": [42, 123, 456, 789, 2026],
        "ppo_training_seeds": [42, 123, 456],
        "heldout_outage_code_indices": [0, 4, 8, 12, 15, 19],
        "package_versions": package_versions,
        "inputs": {name: {"sha256": sha256(BASE_DIR / name), "bytes": (BASE_DIR / name).stat().st_size} for name in input_names},
        "source_scripts": {name: {"sha256": sha256(BASE_DIR / name), "bytes": (BASE_DIR / name).stat().st_size} for name in source_names},
        "steps": [],
    }
    write_manifest(manifest)

    child_env = os.environ.copy()
    child_env["GRIDFLOW_RESULTS_DIR"] = str(results_dir)
    child_env["GRIDFLOW_MODEL_DIR"] = str(MODEL_DIR)
    child_env["PYTHONUTF8"] = "1"

    try:
        for label, script_name in PIPELINE:
            script = BASE_DIR / script_name
            if not script.exists():
                raise FileNotFoundError(f"Required pipeline script missing: {script_name}")
            print(f"\n=== {label} ({script_name}) ===", flush=True)
            completed = subprocess.run(
                [str(PYTHON), str(script)], cwd=BASE_DIR, env=child_env,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            log_path = LOG_DIR / f"{script.stem}.log"
            log_path.write_text(completed.stdout + "\n--- STDERR ---\n" + completed.stderr, encoding="utf-8")
            manifest["steps"].append({
                "name": label, "script": script_name, "exit_code": completed.returncode,
                "log": str(log_path.relative_to(RUN_DIR)),
            })
            write_manifest(manifest)
            if completed.stdout:
                print("\n".join(completed.stdout.splitlines()[-8:]))
            if completed.returncode:
                raise RuntimeError(f"Pipeline step failed: {script_name}; see {log_path}")

        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["outputs"] = {
            str(path.relative_to(RUN_DIR)): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted(RUN_DIR.rglob("*")) if path.is_file() and path.name != "run_manifest.json"
        }
        write_manifest(manifest)
        print(f"\nRun complete: {RUN_DIR}")
        print("Historical results/final files were left untouched.")
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(manifest)
        raise


if __name__ == "__main__":
    main()

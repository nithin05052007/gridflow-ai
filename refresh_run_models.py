"""Retrain models and refresh model-dependent evidence in an existing run."""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python refresh_run_models.py <run-id>")
    run_dir = BASE_DIR / "results" / "runs" / sys.argv[1]
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence_dir = run_dir / "evidence"
    model_dir = run_dir / "models"
    log_dir = run_dir / "logs"
    child_env = os.environ.copy()
    child_env["GRIDFLOW_RESULTS_DIR"] = str(evidence_dir)
    child_env["GRIDFLOW_MODEL_DIR"] = str(model_dir)
    child_env["PYTHONUTF8"] = "1"

    scripts = [
        "step6_train_pignn.py", "step_final_part_c.py", "step_final_part_d_e.py",
        "step_final_part_f.py", "build_simulator_cache.py", "add_24h_to_cache.py",
        "generate_claims_register_from_results.py", "audit_run.py", "run_project_tests.py",
    ]
    refresh = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "scripts": []}
    for name in scripts:
        completed = subprocess.run(
            [str(BASE_DIR / "venv" / "Scripts" / "python.exe"), str(BASE_DIR / name)],
            cwd=BASE_DIR, env=child_env, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        log_path = log_dir / f"refresh_{Path(name).stem}.log"
        log_path.write_text(completed.stdout + "\n--- STDERR ---\n" + completed.stderr, encoding="utf-8")
        refresh["scripts"].append({
            "script": name, "sha256": digest(BASE_DIR / name),
            "exit_code": completed.returncode, "log": str(log_path.relative_to(run_dir)),
        })
        if completed.stdout:
            print("\n".join(completed.stdout.splitlines()[-8:]))
        if completed.returncode:
            refresh["status"] = "failed"
            refresh["failure"] = f"{name} failed; see {log_path}"
            refresh["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
            manifest.setdefault("refreshes", []).append(refresh)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise RuntimeError(refresh["failure"])

    refresh["status"] = "complete"
    refresh["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest.setdefault("refreshes", []).append(refresh)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = refresh["completed_at_utc"]
    for script in scripts:
        p = BASE_DIR / script
        manifest.setdefault("source_scripts", {})[script] = {"sha256": digest(p), "bytes": p.stat().st_size}
    for name in ("api_server.py", "app_simulator.py", "README.md", "refresh_run_models.py"):
        p = BASE_DIR / name
        manifest.setdefault("source_scripts", {})[name] = {"sha256": digest(p), "bytes": p.stat().st_size}
    manifest["outputs"] = {
        str(p.relative_to(run_dir)): {"sha256": digest(p), "bytes": p.stat().st_size}
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name != "run_manifest.json"
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Refreshed model-dependent evidence in {evidence_dir}")


if __name__ == "__main__":
    main()


"""Shared paths for reproducible GridFlow-AI runs.

Set GRIDFLOW_RESULTS_DIR and GRIDFLOW_MODEL_DIR to write a run into an isolated
directory. Defaults preserve the historical project locations for compatibility.
"""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
GRID_DIR = BASE_DIR / "grid_dataset"
OUTPUT_DIR = BASE_DIR / "output_final"
RESULTS_DIR = Path(os.environ.get("GRIDFLOW_RESULTS_DIR", BASE_DIR / "results" / "final")).resolve()
MODEL_DIR = Path(os.environ.get("GRIDFLOW_MODEL_DIR", BASE_DIR)).resolve()
IMPROVED_RUN_DIR = Path(os.environ.get(
    "GRIDFLOW_IMPROVED_RUN_DIR", BASE_DIR / "results" / "runs" / "state-estimation-optimization-20261028"
)).resolve()
OUTAGE_RUN_DIR = Path(os.environ.get(
    "GRIDFLOW_OUTAGE_RUN_DIR", BASE_DIR / "results" / "runs" / "outage-physics-20261028"
)).resolve()


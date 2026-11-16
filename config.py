"""
GridFlow-AI: Centralized Configuration File
Matches Stage 2 rules: single config source, fixed seeds, reproducible paths.
"""

from pathlib import Path

# Paths
BASE_DIR = Path(r"D:\gridflow ai")
DATASET_RAW_DIR = Path(r"D:\yourfile\ACN-Data-Static-main\time series data")
OUTPUT_DIR = BASE_DIR / "output_final"
GRID_DIR = BASE_DIR / "grid_dataset"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots_final"

for d in [OUTPUT_DIR, GRID_DIR, RESULTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Grid Parameters
BASE_MVA = 100.0
NOMINAL_VOLTAGE_PU = 1.0
V_MIN_PU = 0.95
V_MAX_PU = 1.05

# Site to IEEE 14-bus mapping
SITE_BUS_MAP = {
    "California_Garage_01": 3,
    "California_Garage_02": 4,
    "N_Wilson_Garage_01": 8,
    "Arroyo_Garage_01": 9,
    "S_Wilson_Garage_01": 11,
    "LIGO_01": 12,
    "Parking_Lot_01": 13,
}

# EV Scaling factors
EV_SCALE_FACTORS = {
    "5pct": 36.90,
    "15pct": 110.69,
    "30pct": 221.37,
    "50pct": 368.96,
}

# Subsampling
SAMPLE_STEP = 20  # 1 in 20 15-min intervals (4,507 per scenario)

# Splits definition
SPLIT_RULES = {
    "train": {"end_year": 2019},
    "val": {"year": 2020, "max_month": 3},
    "test_normal": {"year": 2019, "min_month": 10}, # Held-out late 2019
    "test_shift_2020": {"year": 2020, "min_month": 4}, # Post-lockdown shift
}

# Reproducibility Seeds
SEEDS = [42, 123, 456, 789, 2026]

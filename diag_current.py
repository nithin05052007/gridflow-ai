"""
1) For files with NO usable energy and NO usable power: do they have current data?
2) For good files: what 'effective volts' links current (A) to measured power?
Usage: python diag_current.py "<data_folder>" [N]     (samples every Nth file)
"""
import sys, glob, os, re, warnings
from collections import Counter
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ENERGY, POWER = "Energy Delivered (kWh)", "Power (kW)"
CUR, PILOT, VOLT, STATE = "Charging Current (A)", "Actual Pilot (A)", "Voltage (V)", "Charging State"

root = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 20
files = sorted(glob.glob(os.path.join(root, "**", "*.csv.gz"), recursive=True))[::step]
print(f"checking {len(files)} sampled files...")


def n(df, col):
    return int(pd.to_numeric(df[col], errors="coerce").notna().sum()) if col in df.columns else 0


blank, blank_year, blank_with_current, cur_max, volts = 0, Counter(), 0, [], []
blank_cols = Counter()
for f in files:
    try:
        df = pd.read_csv(f)
        if len(df) < 2:
            continue
        m = re.search(r"-(\d{4})-\d{2}-\d{2}T", os.path.basename(f))
        year = m.group(1) if m else "?"
        has_e, has_p = n(df, ENERGY) >= 2, n(df, POWER) >= 2
        if not has_e and not has_p:
            blank += 1
            blank_year[year] += 1
            blank_cols[(n(df, CUR) >= 2, n(df, PILOT) >= 2, n(df, VOLT) >= 2)] += 1
            if n(df, CUR) >= 2:
                blank_with_current += 1
                cur_max.append(pd.to_numeric(df[CUR], errors="coerce").max())
        elif has_e and CUR in df.columns:
            t = pd.to_datetime(df.iloc[:, 0], utc=True, errors="coerce")
            e = pd.to_numeric(df[ENERGY], errors="coerce")
            c = pd.to_numeric(df[CUR], errors="coerce")
            dt = t.diff().dt.total_seconds()
            dE = e.diff()
            mask = (dt >= 2) & (dt <= 120) & (dE >= 0) & (c > 1)
            if mask.sum() >= 5:
                v = (dE[mask] / (dt[mask] / 3600)) * 1000 / c[mask]
                volts.append(float(v.median()))
    except Exception:
        pass

print(f"\nFILES WITH NO ENERGY AND NO POWER: {blank}")
print("  by year:", dict(blank_year))
print(f"  of these, with usable Charging Current: {blank_with_current}")
print("  (current, pilot, voltage) availability:", dict(blank_cols))
if cur_max:
    print(f"  their max current: median {np.median(cur_max):.1f} A, 90th pct {np.percentile(cur_max, 90):.1f} A")
if volts:
    v = np.array(volts)
    print(f"\nEFFECTIVE VOLTS from {len(v)} good sessions (power*1000/current):")
    print(f"  10th pct {np.percentile(v, 10):.0f} | median {np.median(v):.0f} | 90th pct {np.percentile(v, 90):.0f}")

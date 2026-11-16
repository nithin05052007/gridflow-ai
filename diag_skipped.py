"""
Samples every Nth csv.gz file and reports WHY files would be skipped.
Usage: python diag_skipped.py "<data_folder>" [N]
"""
import sys, glob, os, re, warnings
from collections import Counter, defaultdict
import pandas as pd

warnings.filterwarnings("ignore")
ENERGY = "Energy Delivered (kWh)"

root = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 20
files = sorted(glob.glob(os.path.join(root, "**", "*.csv.gz"), recursive=True))[::step]
print(f"checking {len(files)} sampled files...")

counts, by_year, examples, layouts = Counter(), Counter(), defaultdict(list), Counter()
for f in files:
    m = re.search(r"-(\d{4})-\d{2}-\d{2}T", os.path.basename(f))
    year = m.group(1) if m else "?"
    cat = "ok"
    try:
        with open(f, "rb") as fh:
            head = fh.read(2)
        if head != b"\x1f\x8b":
            cat = "not_gzip"
            if len(examples[cat]) < 3:
                examples[cat].append((os.path.basename(f), os.path.getsize(f), head.hex()))
        else:
            df = pd.read_csv(f)
            if ENERGY not in df.columns:
                cat = "no_energy_column"
                layouts[tuple(df.columns)] += 1
            elif len(df) < 2:
                cat = "fewer_than_2_rows"
            elif pd.to_numeric(df[ENERGY], errors="coerce").dropna().shape[0] < 2:
                cat = "energy_values_blank"
    except Exception as ex:
        cat = "error_" + type(ex).__name__
        if len(examples[cat]) < 3:
            examples[cat].append((os.path.basename(f), str(ex)[:80]))
    counts[cat] += 1
    by_year[(cat, year)] += 1

print("\nRESULTS (share of sampled files):")
for c, n in counts.most_common():
    print(f"  {c:25s} {n:5d}  ({100 * n / len(files):.1f}%)")
print("\nBY YEAR (category, year -> count):")
for k, n in sorted(by_year.items()):
    print(" ", k, n)
if layouts:
    print("\nOTHER COLUMN LAYOUTS:")
    for cols, n in layouts.most_common(3):
        print(" ", n, "files:", list(cols))
print("\nEXAMPLES:")
for c, ex in examples.items():
    print(" ", c, ex)

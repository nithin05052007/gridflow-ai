"""
Condense ACN-Data-Static into two small files:
  sessions_summary.csv - one row per charging session (with 'source' column)
  site_load_15min.csv  - total EV load (kW) per site on a 15-minute grid

v5: if 'Energy Delivered (kWh)' is blank, energy is rebuilt by integrating
'Power (kW)' over time. Files with both blank are skipped and counted.

Usage:
  python condense_acn_v5.py "<data_folder>" "<output_folder>" --every 20   (quick test)
  python condense_acn_v5.py "<data_folder>" "<output_folder>"              (full run)
"""
import sys, glob, os, warnings
from collections import Counter
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ENERGY_COL = "Energy Delivered (kWh)"
POWER_COL = "Power (kW)"
MAX_KW = 20.0  # no single session can physically exceed this


def build_energy(df, t):
    """Return (cumulative energy series, source) or (None, reason)."""
    if ENERGY_COL in df.columns:
        e = pd.Series(pd.to_numeric(df[ENERGY_COL], errors="coerce").values, index=t)
        e = e[~e.index.isna()].dropna().sort_index()
        e = e[~e.index.duplicated(keep="last")]
        if len(e) >= 2:
            return e, "energy"
    if POWER_COL in df.columns:
        p = pd.Series(pd.to_numeric(df[POWER_COL], errors="coerce").values, index=t)
        p = p[~p.index.isna()].sort_index()
        p = p[~p.index.duplicated(keep="last")]
        if p.notna().sum() >= 2:
            p = p.clip(0, MAX_KW).fillna(0)
            dt_h = p.index.to_series().diff().dt.total_seconds() / 3600
            inc = (0.5 * (p + p.shift()) * dt_h).fillna(0)  # trapezoid rule, kW * h = kWh
            return inc.cumsum(), "power"
    return None, "blank_both"


def process(f):
    df = pd.read_csv(f)
    if len(df) < 2:
        return "fewer_than_2_rows"
    t = pd.to_datetime(df.iloc[:, 0], utc=True, errors="coerce")
    e, source = build_energy(df, t)
    if e is None:
        return source
    e = e.rolling(5, center=True, min_periods=1).median().cummax()  # remove spikes

    grid = pd.date_range(e.index[0].floor("15min"), e.index[-1].ceil("15min"), freq="15min")
    e_grid = np.interp(grid.asi8, e.index.asi8, e.values)          # energy spread evenly over gaps
    kw_raw = pd.Series(np.diff(e_grid) / 0.25, index=grid[:-1])    # kWh per 15 min -> average kW
    kw = kw_raw.clip(upper=MAX_KW)

    energy = float(e.iloc[-1] - e.iloc[0])
    dur = (e.index[-1] - e.index[0]).total_seconds() / 3600
    site = os.path.basename(os.path.dirname(f))
    row = dict(site=site, file=os.path.basename(f), start=e.index[0], end=e.index[-1],
               duration_h=dur, energy_kwh=energy, peak_kw=float(kw.max()),
               mean_kw=energy / dur if dur > 0 else 0.0,
               n_capped=int((kw_raw > MAX_KW).sum()), source=source)
    return site, row, kw


def main(root, out, every=1):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv.gz"), recursive=True))
    print(f"{len(files)} session files found")
    if not files:
        print("No csv.gz files found. Check the data folder path.")
        return
    if every > 1:
        files = files[::every]
        print(f"Test mode: using every {every}th file ({len(files)} files)")

    rows, parts, reasons = [], {}, Counter()
    for i, f in enumerate(files):
        try:
            res = process(f)
            if isinstance(res, str):
                reasons[res] += 1
            else:
                site, row, kw = res
                rows.append(row)
                parts.setdefault(site, []).append(kw)
        except Exception as ex:
            reasons["error_" + type(ex).__name__] += 1
        if i % 2000 == 0:
            print(i, "of", len(files), "done")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "sessions_summary.csv"), index=False)
    load = {s: pd.concat(p).groupby(level=0).sum() for s, p in parts.items()}
    pd.DataFrame(load).sort_index().fillna(0).to_csv(os.path.join(out, "site_load_15min.csv"))
    print(f"\nsaved to {out} | kept: {len(rows)} of {len(files)}")
    print("by source:", dict(summary["source"].value_counts()))
    print("skipped reasons:", dict(reasons))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    ev = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    main(sys.argv[1], sys.argv[2], ev)

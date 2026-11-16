"""
Condense ACN-Data-Static into two small files:
  sessions_summary.csv - one row per charging session (with 'source' column)
  site_load_15min.csv  - total EV load (kW) per site on a 15-minute grid

Energy per session is built from, in order of preference:
  1. 'Energy Delivered (kWh)'            (source = energy)
  2. 'Power (kW)', integrated over time  (source = power)
  3. 'Charging Current (A)' * 214 V      (source = current)
     214 V = effective volts measured as the median over 2,749 sessions that
     have both current and measured power (10th-90th pct: 202-223 V).
Energy is spread evenly across gaps between readings, spikes are removed, and
any session is capped at 20 kW.

Usage:
  python condense_acn_v6.py "<data_folder>" "<output_folder>" --every 50   (quick test)
  python condense_acn_v6.py "<data_folder>" "<output_folder>"              (full run)
"""
import sys, glob, os, warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ENERGY_COL = "Energy Delivered (kWh)"
POWER_COL = "Power (kW)"
CURRENT_COL = "Charging Current (A)"
EFF_VOLTS = 214.0   # measured, see docstring
MAX_KW = 20.0       # no single session can physically exceed this
MAX_GAP_H = 0.25    # when integrating power/current, no reading is held for more than 15 min


def clean(series):
    series = series[~series.index.isna()].sort_index()
    return series[~series.index.duplicated(keep="last")]


def build_energy(df, t):
    """Return (cumulative energy series in kWh, source) or (None, reason)."""
    if ENERGY_COL in df.columns:
        e = clean(pd.Series(pd.to_numeric(df[ENERGY_COL], errors="coerce").values, index=t)).dropna()
        if len(e) >= 2:
            return e, "energy"
    for col, name, scale in ((POWER_COL, "power", 1.0), (CURRENT_COL, "current", EFF_VOLTS / 1000)):
        if col in df.columns:
            x = clean(pd.Series(pd.to_numeric(df[col], errors="coerce").values * scale, index=t))
            if x.notna().sum() >= 2:
                p = x.clip(0, MAX_KW).fillna(0)
                dt_h = (p.index.to_series().diff().dt.total_seconds() / 3600).clip(upper=MAX_GAP_H)
                inc = (0.5 * (p + p.shift()) * dt_h).fillna(0)   # trapezoid rule: kW * h = kWh
                return inc.cumsum(), name
    return None, "blank_all"


def process(f):
    df = pd.read_csv(f)
    if len(df) < 2:
        return "fewer_than_2_rows"
    t = pd.to_datetime(df.iloc[:, 0], utc=True, errors="coerce")
    e, source = build_energy(df, t)
    if e is None:
        return source
    e = e.rolling(5, center=True, min_periods=1).median().cummax()       # remove spikes

    grid = pd.date_range(e.index[0].floor("15min"), e.index[-1].ceil("15min"), freq="15min")
    e_grid = np.interp(grid.asi8, e.index.asi8, e.values)                # spread energy over gaps
    kw_raw = pd.Series(np.diff(e_grid) / 0.25, index=grid[:-1])          # kWh per 15 min -> kW
    kw = kw_raw.clip(upper=MAX_KW)

    energy = float(e.iloc[-1] - e.iloc[0])
    dur = (e.index[-1] - e.index[0]).total_seconds() / 3600
    site = os.path.basename(os.path.dirname(f))
    row = dict(site=site, file=os.path.basename(f), start=e.index[0], end=e.index[-1],
               duration_h=dur, energy_kwh=energy, peak_kw=float(kw.max()),
               mean_kw=energy / dur if dur > 0 else 0.0,
               n_capped=int((kw_raw > MAX_KW).sum()), source=source)
    return site, row, kw


def process_safe(f):
    try:
        return process(f)
    except Exception as ex:
        return "error_" + type(ex).__name__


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

    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"using {workers} worker processes")
    rows, parts, reasons = [], {}, Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(process_safe, files, chunksize=50)):
            if isinstance(res, str):
                reasons[res] += 1
            else:
                site, row, kw = res
                rows.append(row)
                parts.setdefault(site, []).append(kw)
            if i % 2000 == 0:
                print(i, "of", len(files), "done", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "sessions_summary.csv"), index=False)
    load = pd.DataFrame({s: pd.concat(p).groupby(level=0).sum() for s, p in parts.items()}).sort_index().fillna(0)
    load.to_csv(os.path.join(out, "site_load_15min.csv"))

    print(f"\nsaved to {out} | kept: {len(rows)} of {len(files)}")
    print("by source:", dict(summary["source"].value_counts()))
    print("skipped reasons:", dict(reasons))
    print("date range:", summary["start"].min(), "->", summary["end"].max())
    print("sessions per year:", dict(pd.to_datetime(summary["start"], utc=True).dt.year.value_counts().sort_index()))
    print("energy_kwh  min/median/max: %.2f / %.2f / %.2f" % (
        summary["energy_kwh"].min(), summary["energy_kwh"].median(), summary["energy_kwh"].max()))
    print("peak_kw     median/max: %.2f / %.2f" % (summary["peak_kw"].median(), summary["peak_kw"].max()))
    print("site load max (kW) per site:", {s: round(float(v), 1) for s, v in load.max().items()})
    print("total load (all sites) median / max kW: %.1f / %.1f" % (load.sum(axis=1).median(), load.sum(axis=1).max()))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    ev = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    main(sys.argv[1], sys.argv[2], ev)

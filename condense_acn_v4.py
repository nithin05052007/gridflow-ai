"""
Condense ACN-Data-Static into two small files:
  sessions_summary.csv - one row per charging session
  site_load_15min.csv  - total EV load (kW) per site on a 15-minute grid

v4: cumulative energy is interpolated onto the 15-min grid, so energy is spread
evenly across gaps between readings (no more fake single-bin spikes).

Usage:
  python condense_acn_v4.py "<data_folder>" "<output_folder>" --limit 500
  python condense_acn_v4.py "<data_folder>" "<output_folder>"
"""
import sys, glob, os
import numpy as np
import pandas as pd

ENERGY_COL = "Energy Delivered (kWh)"
MAX_KW = 20.0  # no single session can physically exceed this


def process(f):
    df = pd.read_csv(f)
    if ENERGY_COL not in df.columns or len(df) < 2:
        return None
    t = pd.to_datetime(df.iloc[:, 0], utc=True, errors="coerce")
    e = pd.Series(pd.to_numeric(df[ENERGY_COL], errors="coerce").values, index=t)
    e = e[~e.index.isna()].dropna().sort_index()
    e = e[~e.index.duplicated(keep="last")]
    if len(e) < 2:
        return None
    e = e.rolling(5, center=True, min_periods=1).median().cummax()  # remove spikes, keep non-decreasing

    grid = pd.date_range(e.index[0].floor("15min"), e.index[-1].ceil("15min"), freq="15min")
    e_grid = np.interp(grid.asi8, e.index.asi8, e.values)          # energy spread evenly over gaps
    kw_raw = pd.Series(np.diff(e_grid) / 0.25, index=grid[:-1])    # kWh per 15 min -> average kW
    kw = kw_raw.clip(upper=MAX_KW)

    energy = float(e.iloc[-1] - e.iloc[0])
    dur = (e.index[-1] - e.index[0]).total_seconds() / 3600
    site = os.path.basename(os.path.dirname(f))
    row = dict(site=site, file=os.path.basename(f), start=e.index[0], end=e.index[-1],
               duration_h=dur, energy_kwh=energy, peak_kw=float(kw.max()),
               mean_kw=energy / dur if dur > 0 else 0.0, n_capped=int((kw_raw > MAX_KW).sum()))
    return site, row, kw


def main(root, out, limit=None):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv.gz"), recursive=True))
    print(f"{len(files)} session files found")
    if not files:
        print("No csv.gz files found. Check the data folder path.")
        return
    if limit:
        files = files[:limit]
        print(f"Test mode: using only the first {limit} files")

    rows, parts, skipped = [], {}, 0
    for i, f in enumerate(files):
        try:
            res = process(f)
            if res is None:
                skipped += 1
            else:
                site, row, kw = res
                rows.append(row)
                parts.setdefault(site, []).append(kw)
        except Exception as ex:
            skipped += 1
            print("skip", f, ex)
        if i % 2000 == 0:
            print(i, "of", len(files), "done")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "sessions_summary.csv"), index=False)
    load = {s: pd.concat(p).groupby(level=0).sum() for s, p in parts.items()}
    pd.DataFrame(load).sort_index().fillna(0).to_csv(os.path.join(out, "site_load_15min.csv"))
    print(f"saved to {out} | kept: {len(rows)} | skipped: {skipped}"
          f" | sessions with capped readings: {int((summary['n_capped'] > 0).sum())}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(sys.argv[1], sys.argv[2], lim)

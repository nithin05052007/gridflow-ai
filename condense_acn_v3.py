"""
Condense ACN-Data-Static (per-session csv.gz time series) into two small files:
  1. sessions_summary.csv - one row per charging session
  2. site_load_15min.csv  - total EV load (kW) per site on a 15-minute grid

v3: removes single-point spikes in the cumulative energy counter (median filter)
and caps implied power at MAX_KW per session, so glitches cannot create
impossible loads. Number of capped readings is logged per session.

Usage:
  python condense_acn_v3.py "<data_folder>" "<output_folder>" --inspect
  python condense_acn_v3.py "<data_folder>" "<output_folder>" --limit 500
  python condense_acn_v3.py "<data_folder>" "<output_folder>"
"""
import sys, glob, os
import pandas as pd

ENERGY_COL = "Energy Delivered (kWh)"
POWER_COL = "Power (kW)"
MAX_KW = 20.0  # no single session can physically exceed this (Level 2 chargers)


def main(root, out, inspect=False, limit=None):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv.gz"), recursive=True))
    print(f"{len(files)} session files found")
    if not files:
        print("No csv.gz files found. Check the data folder path.")
        return

    if inspect:
        for f in files[:3]:
            df = pd.read_csv(f)
            print("\nFILE:", f)
            print(df.head())
            print("Columns:", list(df.columns))
        return

    if limit:
        files = files[:limit]
        print(f"Test mode: using only the first {limit} files")

    rows, parts, skipped = [], {}, 0
    for i, f in enumerate(files):
        try:
            df = pd.read_csv(f)
            if ENERGY_COL not in df.columns or len(df) < 2:
                skipped += 1
                continue
            t = pd.to_datetime(df.iloc[:, 0], utc=True, errors="coerce")
            e = pd.Series(pd.to_numeric(df[ENERGY_COL], errors="coerce").values, index=t)
            e = e[~e.index.isna()].dropna().sort_index()
            if len(e) < 2:
                skipped += 1
                continue

            # 1) remove single-point spikes in the cumulative counter
            e = e.rolling(5, center=True, min_periods=1).median()

            # 2) energy added between readings, never negative, never above MAX_KW
            dt_h = (e.index.to_series().diff().dt.total_seconds() / 3600).clip(lower=1 / 3600)
            raw_inc = e.diff().clip(lower=0).fillna(0)
            cap = MAX_KW * dt_h
            inc = raw_inc.clip(upper=cap).fillna(0)
            n_capped = int((raw_inc > cap).sum())

            energy_kwh = float(inc.sum())
            duration_h = (e.index[-1] - e.index[0]).total_seconds() / 3600

            # robust peak: 99th percentile of reported power, else of derived power
            peak = None
            if POWER_COL in df.columns:
                p = pd.to_numeric(df[POWER_COL], errors="coerce").dropna()
                if len(p):
                    peak = float(min(p.quantile(0.99), MAX_KW))
            if peak is None:
                d = (inc / dt_h).dropna()
                peak = float(d.quantile(0.99)) if len(d) else 0.0

            site = os.path.basename(os.path.dirname(f))
            rows.append(dict(site=site, file=os.path.basename(f),
                             start=e.index[0], end=e.index[-1],
                             duration_h=duration_h, energy_kwh=energy_kwh,
                             peak_kw=peak,
                             mean_kw=energy_kwh / duration_h if duration_h > 0 else 0.0,
                             n_capped=n_capped))

            # kWh per 15-min bin -> average kW in that bin (kWh / 0.25 h)
            parts.setdefault(site, []).append(inc.resample("15min").sum() / 0.25)
        except Exception as ex:
            skipped += 1
            print("skip", f, ex)
        if i % 2000 == 0:
            print(i, "of", len(files), "done")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "sessions_summary.csv"), index=False)
    load = {s: pd.concat(p).groupby(level=0).sum() for s, p in parts.items()}
    pd.DataFrame(load).sort_index().fillna(0).to_csv(os.path.join(out, "site_load_15min.csv"))
    print(f"saved to {out} | sessions kept: {len(rows)} | skipped: {skipped}"
          f" | sessions with capped glitches: {int((summary['n_capped'] > 0).sum())}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(sys.argv[1], sys.argv[2], "--inspect" in sys.argv, lim)

import pandas as pd
d = pd.read_csv(r"D:\gridflow ai\output\sessions_summary.csv")
print(d[["duration_h", "energy_kwh", "peak_kw", "mean_kw"]].describe())
print(d["start"].min(), d["end"].max())
l = pd.read_csv(r"D:\gridflow ai\output\site_load_15min.csv")
print(l.head(8))
print(l.describe())
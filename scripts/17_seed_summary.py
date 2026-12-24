from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "reports" / "experiment_results.csv")
g = df.groupby(["model", "feature_set"])
out = g.agg(runs=("val_ap", "size"),
            ap_mean=("val_ap", "mean"), ap_std=("val_ap", "std"),
            ap_min=("val_ap", "min"), ap_max=("val_ap", "max"),
            auroc_mean=("val_auroc", "mean"), brier_mean=("val_brier", "mean"),
            minutes_mean=("train_seconds", lambda s: s.mean() / 60)).round(4)
pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 60)
print(out.sort_values("ap_mean", ascending=False).to_string())
out.to_csv(ROOT / "reports" / "seed_summary.csv")
print("\nsaved reports/seed_summary.csv  (std is NaN where only one run exists)")
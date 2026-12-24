from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to files, no pop-up windows
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
Y = "target_sae_12h"
DROP = ["patient_id", "minutes_since_sepsis", "map_change_1h_mmhg",
        "target_sae_6h", "target_sae_12h", "target_sae_24h"]

df = pd.read_csv(ROOT / "data" / "raw" / "synthetic_sae_train.csv", dtype={"patient_id": "string"})
df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
ep = df[df.groupby("patient_id").cumcount() >= 71].copy()      # window endpoints only
feats = [c for c in df.columns if c not in DROP]
print("endpoint rows:", len(ep), "| features:", len(feats))

# 1. class balance, at window level and patient level
pos = ep[Y].mean()
pp = ep.groupby("patient_id")[Y].max()
print(f"\nWindow level : {pos:.4f} positive ({int(ep[Y].sum())} of {len(ep)})")
print(f"Patient level: {int(pp.sum())} of {len(pp)} patients ever have a positive window")

# 2. positive vs negative: standardized mean difference per feature
a, b = ep[ep[Y] == 1], ep[ep[Y] == 0]
smd = ((a[feats].mean() - b[feats].mean()) / ep[feats].std()).sort_values(key=abs, ascending=False)
print("\nStandardized mean difference (positive minus negative windows):")
print(smd.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 8))
smd[::-1].plot.barh(ax=ax, color=["#c0392b" if v > 0 else "#2874a6" for v in smd[::-1]])
ax.set_xlabel("standardized mean difference (positive - negative windows)")
ax.set_title("Which features differ before events? (train only)")
plt.tight_layout(); plt.savefig(FIG / "smd_features.png", dpi=150); plt.close()

# 3. correlation of features, highlighting redundant pairs
corr = ep[feats].corr()
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
print("\nMost correlated feature pairs (|r| >= 0.85):")
print(pairs[pairs.abs() >= 0.85].sort_values(key=abs, ascending=False).round(3).to_string())

# 4. sedation changes EEG (confounder check)
print("\nMean EEG delta power and burst suppression by sedation level:")
print(ep.groupby("sedation_level_sim_0_3")[["eeg_delta_rel_power", "eeg_alpha_delta_ratio",
                                              "eeg_burst_suppression_pct", Y]].mean().round(3).to_string())
print("\nFigure saved to reports/figures/smd_features.png")
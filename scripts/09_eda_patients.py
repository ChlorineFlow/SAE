from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
Y = "target_sae_12h"
onset = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}) \
          .set_index("patient_id")["onset_minute_or_zero"]

df = pd.read_csv(ROOT / "data" / "raw" / "synthetic_sae_train.csv", dtype={"patient_id": "string"})
df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
ep = df[df.groupby("patient_id").cumcount() >= 71].copy()

# 1. patient-level outcome groups (EDA only: uses audit.csv)
pat = pd.DataFrame({"onset": onset.loc[ep.patient_id.unique()]})
pat["windows"] = ep.groupby("patient_id").size()
pat["pos_windows"] = ep.groupby("patient_id")[Y].sum()
pat["group"] = np.select(
    [pat.onset == 0, pat.onset > 2880, pat.pos_windows > 0],
    ["no event", "event after minute 2880 (no positive window)", "event with positive windows"],
    default="other")
print("Patients by outcome group:")
print(pat.group.value_counts().to_string())
print("\nPositive windows per patient (patients with any):")
print(pat.loc[pat.pos_windows > 0, "pos_windows"].describe().round(1).to_string())

# 2. share of positive windows contributed by the top patients
share = pat.pos_windows.sort_values(ascending=False).cumsum() / pat.pos_windows.sum()
print(f"\nTop 10% of event patients ({int(0.1 * (pat.pos_windows > 0).sum())}) give "
      f"{share.iloc[int(0.1 * (pat.pos_windows > 0).sum()) - 1]:.1%} of positive windows")

# 3. treatment status vs risk (window level)
for col in ["mechanical_ventilation", "vasopressor_exposure", "sedation_level_sim_0_3"]:
    print(f"\nPositive rate by {col}:")
    print(ep.groupby(col)[Y].agg(["mean", "size"]).round(3).to_string())
print("\nSedation x ventilation, positive rate:")
print(ep.pivot_table(index="sedation_level_sim_0_3", columns="mechanical_ventilation",
                     values=Y, aggfunc="mean").round(3).to_string())

# 4. do treatments change within patients? (matters for the 'latest value' choice)
chg = df.groupby("patient_id")[["mechanical_ventilation", "vasopressor_exposure", "sedation_level_sim_0_3"]].nunique()
print("\nShare of patients whose value changes during the record:")
print((chg > 1).mean().round(3).to_string())

# 5. plot: positive windows per event patient
fig, ax = plt.subplots(figsize=(7, 4))
pat.loc[pat.pos_windows > 0, "pos_windows"].hist(bins=40, ax=ax, color="#c0392b")
ax.set_xlabel("positive windows per patient"); ax.set_ylabel("patients")
ax.set_title("Positive windows are concentrated in few patients (train)")
plt.tight_layout(); plt.savefig(FIG / "positive_windows_per_patient.png", dpi=150); plt.close()
print("\nFigure saved to reports/figures/positive_windows_per_patient.png")
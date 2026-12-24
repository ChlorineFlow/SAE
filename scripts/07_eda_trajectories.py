from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
onset = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}) \
          .set_index("patient_id")["onset_minute_or_zero"]

df = pd.read_csv(ROOT / "data" / "raw" / "synthetic_sae_train.csv", dtype={"patient_id": "string"})
df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)

# --- Retrospective view only (uses audit.csv for EDA, never for model inputs) ---
df["onset"] = df.patient_id.map(onset)
ev = df[(df.onset > 0) & (df.onset <= 2160 + 5)].copy()          # events whose onset is visible
ev["hours_to_onset"] = (ev.onset - ev.minutes_since_sepsis) / 60
ev = ev[ev.hours_to_onset <= 24]

show = ["eeg_spectral_entropy", "eeg_delta_rel_power", "eeg_mean_coherence",
        "heart_rate_bpm", "ecg_rmssd_ms", "map_mmhg", "spo2_pct", "sedation_level_sim_0_3"]

# controls: patients with no event, same elapsed-time range as events
ctrl = df[df.onset == 0]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), show):
    g = ev.groupby(ev.hours_to_onset.round(1))[col].agg(["mean", "std", "size"])
    g = g[g["size"] >= 20]
    ax.plot(-g.index, g["mean"], color="#c0392b", label="events (aligned to onset)")
    ax.axhline(ctrl[col].mean(), color="#2874a6", ls="--", label="never-event mean")
    ax.set_title(col, fontsize=10); ax.set_xlabel("hours before onset")
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "trajectories_before_onset.png", dpi=150); plt.close()

# numbers: mean value at 18-24h, 12-18h, 6-12h, 0-6h before onset vs controls
bins = pd.cut(ev.hours_to_onset, [0, 6, 12, 18, 24])
tab = ev.groupby(bins, observed=True)[show].mean().T
tab["never-event"] = ctrl[show].mean()
print("Mean value by hours before onset (events) vs never-event patients:")
print(tab.round(3).to_string())

# patient-level variability: how many events show a clear trend in the last 6 h?
last6 = ev[ev.hours_to_onset <= 6].groupby("patient_id")["eeg_spectral_entropy"].agg(["first", "last"])
print(f"\nEvents with entropy falling over the last 6 h before onset: "
      f"{(last6['last'] < last6['first']).mean():.1%} of {len(last6)} patients")
print("\nFigure saved to reports/figures/trajectories_before_onset.png")
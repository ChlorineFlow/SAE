from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE = ROOT / "data" / "raw", ROOT / "data" / "live"

RANGES = {  # documented min, max (include replay patients, so modeling data must fit inside)
    "age_years": (18, 94), "comorbidity_count": (0, 4), "sedation_level_sim_0_3": (0, 3),
    "eeg_delta_rel_power": (0.051, 0.912), "eeg_theta_rel_power": (0.0447, 0.6244),
    "eeg_alpha_rel_power": (0.0073, 0.7395), "eeg_beta_rel_power": (0.0166, 0.5041),
    "eeg_alpha_delta_ratio": (0.0083, 12.651), "eeg_burst_suppression_pct": (0, 23.8),
    "eeg_spectral_entropy": (0.19, 0.99), "eeg_mean_coherence": (0.05, 0.92),
    "ecg_mean_rr_ms": (385.1, 1428.6), "ecg_rmssd_ms": (4.3, 130), "ecg_sdnn_ms": (6, 180),
    "heart_rate_bpm": (42, 155.8), "sbp_mmhg": (69.6, 160), "dbp_mmhg": (26.1, 113),
    "map_mmhg": (48, 123), "map_change_1h_mmhg": (-29.1, 25.8), "spo2_pct": (90.5, 100),
    "respiratory_rate_bpm": (7, 33.4), "temperature_c": (35, 39.26),
    "lactate_mmol_l": (0.4, 12), "glucose_mg_dl": (50, 239), "creatinine_mg_dl": (0.35, 7),
}
BINARY = ["sex_male", "mechanical_ventilation", "vasopressor_exposure"]
LABS = {"glucose_mg_dl": (65, 120), "lactate_mmol_l": (185, 240), "creatinine_mg_dl": (665, 720)}

def check(name, ok, detail=""):
    print(f"   {'PASS' if ok else 'FAIL'}  {name} {detail}")
    return bool(ok)

ok_all = True
for s in ["train", "validation", "test"]:
    df = pd.read_csv(RAW / f"synthetic_sae_{s}.csv", dtype={"patient_id": "string"})
    df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
    print(f"\n=== {s} ===")

    for c in BINARY:
        ok_all &= check(f"{c} only 0/1", df[c].isin([0, 1]).all())
    ok_all &= check("sedation in {0,1,2,3}", df.sedation_level_sim_0_3.isin([0, 1, 2, 3]).all())
    for c in ["age_years", "sex_male", "comorbidity_count"]:
        ok_all &= check(f"{c} constant within patient", (df.groupby("patient_id")[c].nunique() == 1).all())

    bad = [c for c, (lo, hi) in RANGES.items() if df[c].min() < lo or df[c].max() > hi]
    ok_all &= check("all columns inside documented ranges", not bad, f"(outside: {bad})" if bad else "")

    eeg_sum = df[["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"]].sum(axis=1)
    err = (eeg_sum - 1).abs().max()
    ok_all &= check("EEG four fractions sum to 1", err < 0.0006, f"(max error {err:.5f})")

    ok_all &= check("SBP > DBP", (df.sbp_mmhg > df.dbp_mmhg).all())
    err = (df.map_mmhg - (df.sbp_mmhg + 2 * df.dbp_mmhg) / 3).abs().max()
    ok_all &= check("MAP = (SBP+2*DBP)/3", err <= 0.0501, f"(max error {err:.4f})")

    adr = df.eeg_alpha_rel_power / df.eeg_delta_rel_power
    rel = ((df.eeg_alpha_delta_ratio - adr).abs() / adr).max()
    ok_all &= check("alpha/delta ratio matches alpha/delta", rel < 0.01, f"(max relative error {rel:.5f})")

    rr = 60000 / df.heart_rate_bpm
    tol = 60000 * 0.06 / df.heart_rate_bpm**2 + 0.06
    viol = int(((df.ecg_mean_rr_ms - rr).abs() > tol).sum())
    ok_all &= check("mean RR = 60000/HR", viol == 0, f"(rows outside tolerance: {viol})")

    # labs change only on the documented refresh minutes
    m = df.minutes_since_sepsis
    for lab, (first, every) in LABS.items():
        changed = df.groupby("patient_id")[lab].diff().fillna(0).ne(0)
        off = int((changed & ((m - first) % every != 0)).sum())
        ok_all &= check(f"{lab} changes only at minute {first}+k*{every}", off == 0, f"(off-schedule changes: {off})")

    # stored MAP change vs recomputation from visible history
    prev = df.groupby("patient_id")["map_mmhg"].shift(12)
    recomputed = df.map_mmhg - prev
    can = m >= 65
    diff = (df.map_change_1h_mmhg - recomputed)[can].abs()
    ok_all &= check("stored MAP change = MAP - MAP 60 min earlier (minute >= 65)",
                    diff.max() <= 0.1001, f"(max diff {diff.max():.3f}, rows off by >0.1: {int((diff > 0.1001).sum())})")
    first12 = df[m <= 60]
    print(f"   info  first 12 rows per patient: {len(first12)} rows have a stored change we cannot verify "
          f"(it is excluded from the model anyway)")

print("\n=== PT2403 live check ===")
live = pd.read_csv(LIVE / "synthetic_live_PT2403.csv", dtype={"patient_id": "string"})
mp = live.set_index("minutes_since_sepsis").map_mmhg
print(f"   rows {len(live)}, last minute {live.minutes_since_sepsis.max()}")
print(f"   MAP at 300 = {mp[300]}, MAP at 360 = {mp[360]}, change = {round(mp[360] - mp[300], 1)}")
ok_all &= check("MAP change at minute 360 is +2.1", round(mp[360] - mp[300], 1) == 2.1)

print("\nOVERALL:", "ALL CHECKS PASSED" if ok_all else "SOMETHING FAILED, see above")
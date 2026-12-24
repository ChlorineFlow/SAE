from pathlib import Path
import platform, sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE = ROOT / "data" / "raw", ROOT / "data" / "live"

COLUMNS = """patient_id minutes_since_sepsis age_years sex_male comorbidity_count
mechanical_ventilation sedation_level_sim_0_3 vasopressor_exposure eeg_delta_rel_power
eeg_theta_rel_power eeg_alpha_rel_power eeg_beta_rel_power eeg_alpha_delta_ratio
eeg_burst_suppression_pct eeg_spectral_entropy eeg_mean_coherence ecg_mean_rr_ms
ecg_rmssd_ms ecg_sdnn_ms heart_rate_bpm sbp_mmhg dbp_mmhg map_mmhg map_change_1h_mmhg
spo2_pct respiratory_rate_bpm temperature_c lactate_mmol_l glucose_mg_dl
creatinine_mg_dl target_sae_6h target_sae_12h target_sae_24h""".split()

# split: (expected rows, expected patients) taken from the documents
EXPECTED = {"train": (736225, 1920), "validation": (93674, 240), "test": (94362, 240)}

print("Python", sys.version.split()[0], "|", platform.system(), platform.release())
print("pandas", pd.__version__)
print("Project root:", ROOT, "\n")

all_ok = True
for split, (rows, patients) in EXPECTED.items():
    path = RAW / f"synthetic_sae_{split}.csv"
    if not path.exists():
        print(f"MISSING {path}")
        all_ok = False
        continue
    df = pd.read_csv(path, dtype={"patient_id": "string"})
    checks = {
        "rows": len(df) == rows,
        "patients": df.patient_id.nunique() == patients,
        "33 columns, correct names/order": list(df.columns) == COLUMNS,
        "all other columns numeric": all(
            pd.api.types.is_numeric_dtype(df[c]) for c in COLUMNS[1:] if c in df.columns),
    }
    mb = df.memory_usage(deep=True).sum() / 1024**2
    print(f"{split}: {df.shape[0]} rows x {df.shape[1]} cols, {df.patient_id.nunique()} patients, {mb:.0f} MB")
    for name, ok in checks.items():
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
        all_ok &= ok

print()
for p in sorted(LIVE.glob("synthetic_live_*.csv")):
    cols = list(pd.read_csv(p, nrows=0).columns)
    ok = cols == COLUMNS[:30]
    print(f"{'PASS' if ok else 'FAIL'}  {p.name}: {len(cols)} columns (expected 30, no targets)")
    all_ok &= ok

print("\nOVERALL:", "ALL CHECKS PASSED" if all_ok else "SOMETHING FAILED, see above")
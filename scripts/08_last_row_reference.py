from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
Y = "target_sae_12h"
DROP = ["patient_id", "minutes_since_sepsis", "map_change_1h_mmhg",
        "target_sae_6h", "target_sae_12h", "target_sae_24h"]

def endpoints(split):
    df = pd.read_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv", dtype={"patient_id": "string"})
    df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
    g = df.groupby("patient_id")
    df["map_change_endpoint"] = df.map_mmhg - g.map_mmhg.shift(12)   # MAP now minus MAP 60 min ago
    return df[g.cumcount() >= 71].copy()                             # rows that end a full 72-row window

tr, va = endpoints("train"), endpoints("validation")
base = [c for c in tr.columns if c not in DROP + ["map_change_endpoint"]]   # 27 features
feats = base + ["map_change_endpoint"]                                      # 28 features
assert len(base) == 27 and len(feats) == 28
assert not tr[feats].isna().any().any()        # every endpoint has the 60-min history

print(f"train windows {len(tr)}, validation windows {len(va)}, features {len(feats)}")
print(f"validation prevalence (AP of a useless model): {va[Y].mean():.4f}\n")

def run(name, cols, model):
    t0 = time.time()
    model.fit(tr[cols], tr[Y])
    p = model.predict_proba(va[cols])[:, 1]
    print(f"{name:42s} AP {average_precision_score(va[Y], p):.4f}  "
          f"AUROC {roc_auc_score(va[Y], p):.4f}  ({time.time() - t0:.0f}s)")

lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
eeg = [c for c in base if c.startswith("eeg_")]
ecg = [c for c in base if c.startswith("ecg_")]
ctx = ["age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
       "sedation_level_sim_0_3", "vasopressor_exposure", "lactate_mmol_l",
       "glucose_mg_dl", "creatinine_mg_dl"]
vit = [c for c in base if c not in eeg + ecg + ctx]

print("Logistic regression on the LAST ROW only (fit on train, scored on validation)")
run("all 28 features", feats, lr())
run("27 features, no MAP change", base, lr())
run("EEG only", eeg, lr())
run("ECG + vitals only (no EEG, no context)", ecg + vit, lr())
run("clinical context only", ctx, lr())
run("EEG + clinical context", eeg + ctx, lr())
print("\nNote: vitals here exclude map_change; ECG-only is not run because mean RR is just 60000/HR.")
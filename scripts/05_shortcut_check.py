from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "metadata"
onset = pd.read_csv(META / "audit.csv", dtype={"patient_id": "string"}).set_index("patient_id")["onset_minute_or_zero"]
Y = "target_sae_12h"

def endpoints(split):
    df = pd.read_csv(RAW / f"synthetic_sae_{split}.csv", dtype={"patient_id": "string"})
    df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
    return df[df.groupby("patient_id").cumcount() >= 71].copy()   # rows that end a full 72-row window

ep = {s: endpoints(s) for s in ["train", "validation", "test"]}

print("=== Check 1: event patients without any positive window ===")
for s, d in ep.items():
    ev = onset.loc[d.patient_id.unique()]
    ev = ev[ev > 0]
    has_pos = d.groupby("patient_id")[Y].max()
    nopos = ev.index[has_pos.loc[ev.index] == 0]
    late = int((ev > 2880).sum())
    ok = len(nopos) == late and (ev.loc[nopos] > 2880).all()
    print(f"   {'PASS' if ok else 'FAIL'}  {s}: event patients {len(ev)}, without positive window {len(nopos)}, onset > 2880: {late}")

print("\n=== Check 2: positive rate by elapsed time (train windows) ===")
edges = [355, 720, 1080, 1440, 1800, 2160]
tr = ep["train"]
print(tr.groupby(pd.cut(tr.minutes_since_sepsis, edges))[Y].agg(["mean", "size"]).round(4).to_string())

print("\n=== Check 3: elapsed time ALONE as a predictor (fit on train, scored on validation) ===")
bins = np.arange(355, 2216, 60)
rate = tr.groupby(pd.cut(tr.minutes_since_sepsis, bins, labels=False))[Y].mean()
va = ep["validation"]
score = pd.cut(va.minutes_since_sepsis, bins, labels=False).map(rate).astype(float)
print(f"   validation prevalence (AP of a useless model): {va[Y].mean():.4f}")
print(f"   time-only AP   : {average_precision_score(va[Y], score):.4f}")
print(f"   time-only AUROC: {roc_auc_score(va[Y], score):.4f}   (0.5 = no information)")
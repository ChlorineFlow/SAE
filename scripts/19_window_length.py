import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from ml import data as D
from ml.preprocess import Preprocessor
from ml.tracking import Run
from ml.models.logistic import fit_logistic

SEED, KS = 42, [1, 6, 12, 24, 48, 72]
pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")      # fitted on train only

def feats(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    S = pre.seq(X).astype("float64")
    C = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, axis=0)])           # C[i] = sum of rows 0..i-1
    d = pre.delta(delta)[:, None].astype("float64")
    last = S[ends]
    out = {}
    for k in KS:
        mean_k = (C[ends + 1] - C[ends + 1 - k]) / k                            # mean of rows e-k+1 .. e
        out[("mean", k)] = np.hstack([mean_k, d]).astype("float32")
        if k > 1:
            out[("last+mean", k)] = np.hstack([last, mean_k, d]).astype("float32")
    return out, y

Ftr, ytr = feats("train")
Fva, yva = feats("validation")
rows = []
for key in Ftr:
    kind, k = key
    t0 = time.time()
    model = fit_logistic(Ftr[key], ytr, C=1.0, seed=SEED)
    train_s = time.time() - t0
    t1 = time.time(); p = model.predict_proba(Fva[key])[:, 1]
    run = Run(ROOT, "WIN_logistic", f"{kind}_last{k}", {"C": 1.0, "k_rows": k, "kind": kind}, SEED,
              notes=f"window-length sensitivity, {k * 5} minutes")
    m = run.finish(yva, p, Ftr[key].shape[1], train_s, round((time.time() - t1) * 1e6 / len(yva), 3))
    rows.append(dict(kind=kind, k_rows=k, minutes=k * 5, n_features=Ftr[key].shape[1],
                     ap=round(m["val_ap"], 4), auroc=round(m["val_auroc"], 4), brier=round(m["val_brier"], 4)))
    print(f"{kind:10s} k={k:2d} ({k * 5:3d} min)  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")

pd.DataFrame(rows).to_csv(ROOT / "reports" / "window_length_validation.csv", index=False)
print("\nsaved reports/window_length_validation.csv")
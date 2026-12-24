import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from ml import data as D, features as F

def tabular(split):
    t0 = time.time()
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    last = X[ends]                                              # (n, 27) latest row
    base = np.column_stack([last, delta])                       # (n, 28)
    eng = F.engineered_for_endpoints(X, ends)                   # (n, 12)
    full = np.column_stack([base, eng])                         # (n, 40)
    print(f"{split}: {len(ends)} windows, base {base.shape}, full {full.shape} ({time.time()-t0:.0f}s)")
    return base, full, y

Btr, Ftr, ytr = tabular("train")
Bva, Fva, yva = tabular("validation")
assert Btr.shape[1] == 28 and Ftr.shape[1] == 40
assert np.isfinite(Ftr).all() and np.isfinite(Fva).all()
print(f"\nvalidation prevalence {yva.mean():.4f}\n")

def run(name, Xtr, Xva):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    print(f"{name:34s} AP {average_precision_score(yva, p):.4f}  AUROC {roc_auc_score(yva, p):.4f}")

run("logistic, 28 baseline features", Btr, Bva)
run("logistic, 40 features (+12 engineered)", Ftr, Fva)
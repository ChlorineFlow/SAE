import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from ml import data as D

def load(pattern):
    d = sorted((ROOT / "runs").glob(pattern))[-1]
    z = np.load(d / "predictions.npz")
    return z["y"], z["p"]

y1, p_k1 = load("WIN_logistic-mean_last1-*")
y2, p_m72 = load("WIN_logistic-mean_last72-*")
y3, p_lm72 = load("WIN_logistic-last+mean_last72-*")
assert (y1 == y2).all() and (y1 == y3).all()
P = {"last row (k=1)": p_k1, "6h mean": p_m72, "last + 6h mean": p_lm72}

df = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_validation.csv")
pid = df.patient_id.to_numpy()[D.endpoint_positions(df)]
assert len(pid) == len(y1)
codes, _ = pd.factorize(pid)
groups = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
n_pat = len(groups)
print(f"{n_pat} validation patients, {len(y1)} windows; 1000 patient-level bootstrap draws")

rng = np.random.default_rng(2026)
B = 1000
aps = {k: np.empty(B) for k in P}
for b in range(B):
    idx = np.concatenate([groups[i] for i in rng.integers(0, n_pat, n_pat)])
    for k, p in P.items():
        aps[k][b] = average_precision_score(y1[idx], p[idx])

def ci(a):
    return np.percentile(a, [2.5, 97.5])

print("\nAP with 95% patient-level interval")
for k, p in P.items():
    lo, hi = ci(aps[k])
    print(f"  {k:16s} {average_precision_score(y1, p):.4f}  [{lo:.4f}, {hi:.4f}]")

print("\nPaired differences (same resampled patients)")
for a, b_ in [("6h mean", "last row (k=1)"), ("last + 6h mean", "last row (k=1)"),
              ("last + 6h mean", "6h mean")]:
    d = aps[a] - aps[b_]
    lo, hi = ci(d)
    print(f"  {a} minus {b_:15s} {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  share of draws > 0: {(d > 0).mean():.1%}")
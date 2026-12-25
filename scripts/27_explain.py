import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from ml import data as D, features as F
from ml.preprocess import Preprocessor

PKG = ROOT / "final_model"
OUT = ROOT / "reports" / "explainability"
OUT.mkdir(parents=True, exist_ok=True)
pre = Preprocessor.load(PKG / "preprocessor.json")
m = json.loads((PKG / "model_coefficients.json").read_text())
coef, intercept, names = np.array(m["coef"]), m["intercept"], m["features"]
assert len(names) == 55 and names[27] == "map_change_endpoint"

def build(path):
    df = D.load_csv(path)
    X, e, delta, y = D.to_arrays(df)
    T = np.hstack([pre.seq(X[e]), pre.delta(delta)[:, None],
                   pre.seq(F.window_mean_for_endpoints(X, e))]).astype("float32")
    return df, e, T, y

rng_ = lambda a, b: list(range(a, b))
GROUPS = {"EEG": rng_(0, 8) + rng_(28, 36),
          "ECG": rng_(8, 11) + rng_(36, 39),
          "Vitals (with MAP change)": rng_(11, 18) + [27] + rng_(39, 46),
          "Clinical context": rng_(18, 27) + rng_(46, 55)}
BLOCKS = {"latest values + MAP change (28)": rng_(0, 28), "six-hour means (27)": rng_(28, 55)}
assert sorted(sum(GROUPS.values(), [])) == list(range(55))

_, _, Tva, yva = build(ROOT / "data" / "raw" / "synthetic_sae_validation.csv")
score = lambda T: 1 / (1 + np.exp(-(T.astype("float64") @ coef + intercept)))
ap = lambda T: average_precision_score(yva, score(T))
base = ap(Tva)
print(f"validation AP of the frozen model: {base:.4f}\n")

rng = np.random.default_rng(2026)
def perm(cols, reps=5):
    d = []
    for _ in range(reps):
        T = Tva.copy()
        T[:, cols] = T[rng.permutation(len(T))][:, cols]      # columns shuffled together across windows
        d.append(base - ap(T))
    return float(np.mean(d)), float(np.std(d, ddof=1))

grp = pd.DataFrame([dict(group=g, n_columns=len(c), ap_drop=perm(c)[0], sd=perm(c)[1]) for g, c in GROUPS.items()])
blk = pd.DataFrame([dict(block=g, n_columns=len(c), ap_drop=perm(c)[0], sd=perm(c)[1]) for g, c in BLOCKS.items()])
single = pd.DataFrame([dict(feature=names[i], coef=coef[i], ap_drop=perm([i], 3)[0]) for i in range(55)])
single = single.sort_values("ap_drop", ascending=False)
print("Group permutation importance (drop in validation AP; larger = the model relies on it more)")
print(grp.sort_values("ap_drop", ascending=False).round(4).to_string(index=False))
print("\nBlock permutation importance")
print(blk.round(4).to_string(index=False))
print("\nTop 12 single-feature permutations (understated: each has a near-copy in the other block)")
print(single.head(12).round(4).to_string(index=False))
coefs = pd.DataFrame(dict(feature=names, coef=coef)).assign(abs=lambda d: d.coef.abs()).sort_values("abs", ascending=False)
print("\nLargest standardized coefficients")
print(coefs.head(12)[["feature", "coef"]].round(3).to_string(index=False))
grp.to_csv(OUT / "group_permutation_importance.csv", index=False)
single.to_csv(OUT / "single_feature_permutation.csv", index=False)
coefs.drop(columns="abs").to_csv(OUT / "standardized_coefficients.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 3.5)); g = grp.sort_values("ap_drop")
ax.barh(g.group, g.ap_drop, xerr=g.sd, color="#117a65")
ax.set(xlabel="drop in validation AP when the group is shuffled", title="Group permutation importance (frozen model)")
fig.tight_layout(); fig.savefig(OUT / "group_importance.png", dpi=150); plt.close(fig)
top = coefs.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.barh(top.feature, top.coef, color=["#c0392b" if c > 0 else "#2874a6" for c in top.coef])
ax.set(xlabel="standardized coefficient (red raises the score)", title="20 largest coefficients (frozen model)")
fig.tight_layout(); fig.savefig(OUT / "coefficients_top20.png", dpi=150); plt.close(fig)

# one worked example: the highest score PT2401 reaches during the replay
df, e, T, _ = build(ROOT / "data" / "live" / "synthetic_live_PT2401.csv")
s = score(T); k = int(np.argmax(s))
c = coef * T[k]
print(f"\nPT2401 at minute {int(df.minutes_since_sepsis.iloc[e[k]])}: highest replay score {s[k]:.3f}")
print("contribution to the logit by group (standardized value x coefficient; intercept "
      f"{intercept:.2f} not included):")
for gname, cols in GROUPS.items():
    print(f"  {gname:28s} {c[cols].sum():+.2f}")
print("largest single contributions:")
for i in np.argsort(-np.abs(c))[:6]:
    print(f"  {names[i]:34s} value {T[k, i]:+.2f} x coef {coef[i]:+.2f} = {c[i]:+.2f}")
print("\nsaved to reports/explainability/")
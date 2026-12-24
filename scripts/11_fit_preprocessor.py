import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from ml import data as D, features as F
from ml.preprocess import Preprocessor

OUT = ROOT / "ml" / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    return X, ends, delta, F.engineered_for_endpoints(X, ends), y

Xtr, etr, dtr, gtr, ytr = build("train")
pre = Preprocessor().fit(Xtr, dtr, gtr)              # TRAIN ONLY
pre.save(OUT / "preprocessor.json")
pre = Preprocessor.load(OUT / "preprocessor.json")   # prove the saved file round-trips

Ttr = pre.tabular(Xtr, etr, dtr, gtr)
print("train scaled: max |mean| of non-binary columns:",
      f"{np.abs(Ttr.mean(0)).max():.3f}", "| std range:", f"{Ttr.std(0).min():.2f} to {Ttr.std(0).max():.2f}")
b = [D.SEQ_FEATURES.index(n) for n in ("sex_male", "mechanical_ventilation", "vasopressor_exposure")]
print("binary columns still 0/1:", all(set(np.unique(Ttr[:, i])) <= {0.0, 1.0} for i in b))

Xva, eva, dva, gva, yva = build("validation")
Tva = pre.tabular(Xva, eva, dva, gva)
print(f"validation scaled with TRAIN stats: mean range {Tva.mean(0).min():.2f} to {Tva.mean(0).max():.2f} (not exactly 0, as expected)")
assert Ttr.shape[1] == 40 and np.isfinite(Ttr).all() and np.isfinite(Tva).all()

m = LogisticRegression(max_iter=2000).fit(Ttr, ytr)  # no StandardScaler inside: data already scaled
p = m.predict_proba(Tva)[:, 1]
print(f"\nlogistic on saved-preprocessor features: AP {average_precision_score(yva, p):.4f}  "
      f"AUROC {roc_auc_score(yva, p):.4f}   (Step 13 gave 0.4163 / 0.8297)")
print("saved:", OUT / "preprocessor.json")
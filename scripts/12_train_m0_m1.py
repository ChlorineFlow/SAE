import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.tracking import Run
from ml.models.constant import fit_constant, predict_constant
from ml.models.logistic import fit_logistic, export_json, predict_json

SEED = 42

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    return X, ends, delta, F.engineered_for_endpoints(X, ends), y

Xtr, etr, dtr, gtr, ytr = build("train")
Xva, eva, dva, gva, yva = build("validation")
pre = Preprocessor().fit(Xtr, dtr, gtr)                       # train only
pre.save(ROOT / "ml" / "artifacts" / "preprocessor.json")
Ttr, Tva = pre.tabular(Xtr, etr, dtr, gtr), pre.tabular(Xva, eva, dva, gva)
print("train", Ttr.shape, "validation", Tva.shape, f"prevalence {yva.mean():.4f}\n")

# M0 constant
t0 = time.time()
rate = fit_constant(ytr)
run = Run(ROOT, "M0_constant", "none", {"rate": rate}, SEED)
t1 = time.time(); p = predict_constant(rate, len(yva)); inf = (time.time() - t1) * 1000 / len(yva) * 1000
m = run.finish(yva, p, 0, time.time() - t0, round(inf, 3))
print(f"M0 constant        AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")

# M1 logistic: 28 vs 40 features, C chosen on validation
names = D.SEQ_FEATURES + ["map_change_endpoint"] + F.ENGINEERED_NAMES
for fs, k in [("baseline28", 28), ("extended40", 40)]:
    for C in [0.1, 1.0, 10.0]:
        t0 = time.time()
        model = fit_logistic(Ttr[:, :k], ytr, C=C, seed=SEED)
        train_s = time.time() - t0
        run = Run(ROOT, "M1_logistic", fs, {"C": C}, SEED)
        export_json(model, run.dir / "model_coefficients.json", names[:k])
        t1 = time.time(); p = model.predict_proba(Tva[:, :k])[:, 1]
        inf = (time.time() - t1) * 1000 / len(yva) * 1000
        m = run.finish(yva, p, k, train_s, round(inf, 3))
        diff = np.abs(predict_json(run.dir / "model_coefficients.json", Tva[:, :k]) - p).max()
        print(f"M1 {fs:11s} C={C:<5} AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  "
              f"Brier {m['val_brier']:.4f}  ({train_s:.0f}s, JSON diff {diff:.1e})")

print("\nEvidence in runs/ ; summary table in reports/experiment_results.csv")
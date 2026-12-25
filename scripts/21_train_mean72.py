import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from xgboost import XGBClassifier
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.tracking import Run
from ml.models.logistic import fit_logistic, export_json

SEED = 42
pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")      # fitted on train only
NAMES = D.SEQ_FEATURES + ["map_change_endpoint"] + F.MEAN_NAMES               # 27 + 1 + 27 = 55

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    last = pre.seq(X[ends])                                    # (n, 27)
    mean = pre.seq(F.window_mean_for_endpoints(X, ends))       # (n, 27), affine so same scaler
    return np.hstack([last, pre.delta(delta)[:, None], mean]).astype("float32"), y

Ttr, ytr = build("train")
Tva, yva = build("validation")
assert Ttr.shape[1] == 55 and np.isfinite(Ttr).all() and np.isfinite(Tva).all()
print("train", Ttr.shape, "validation", Tva.shape, f"prevalence {yva.mean():.4f}\n")

# sanity: this must reproduce the earlier 'last + mean, k=72' logistic result (AP 0.4318)
for C in [0.1, 1.0]:
    t0 = time.time()
    model = fit_logistic(Ttr, ytr, C=C, seed=SEED)
    train_s = time.time() - t0
    t1 = time.time(); p = model.predict_proba(Tva)[:, 1]
    run = Run(ROOT, "M1_logistic", "last+mean72_55", {"C": C}, SEED, notes="post-hoc 55-feature set")
    m = run.finish(yva, p, 55, train_s, round((time.time() - t1) * 1e6 / len(yva), 3))
    export_json(model, run.dir / "model_coefficients.json", NAMES)
    print(f"M1 logistic 55 feats  C={C:<4} AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")

for depth in [3, 4]:
    hyper = dict(max_depth=depth, learning_rate=0.05, n_estimators=500, subsample=0.8,
                 colsample_bytree=0.8, early_stopping_rounds=30, eval_metric="aucpr", n_jobs=4)
    t0 = time.time()
    xg = XGBClassifier(**hyper, tree_method="hist", random_state=SEED)
    xg.fit(Ttr, ytr, eval_set=[(Tva, yva)], verbose=False)
    train_s = time.time() - t0
    t1 = time.time(); p = xg.predict_proba(Tva)[:, 1]
    hyper["best_iteration"] = int(xg.best_iteration)
    run = Run(ROOT, "M3_xgboost", "last+mean72_55", hyper, SEED, notes="post-hoc 55-feature set")
    m = run.finish(yva, p, 55, train_s, round((time.time() - t1) * 1e6 / len(yva), 3))
    xg.save_model(run.dir / "model.json")
    print(f"M3 XGB 55 feats depth={depth}  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  "
          f"Brier {m['val_brier']:.4f}  (best iter {xg.best_iteration})")
import sys, time, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.tracking import Run

SEED = 42
NAMES = D.SEQ_FEATURES + ["map_change_endpoint"] + F.ENGINEERED_NAMES

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    return X, ends, delta, F.engineered_for_endpoints(X, ends), y

Xtr, etr, dtr, gtr, ytr = build("train")
Xva, eva, dva, gva, yva = build("validation")
pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")     # fitted on train only
Ttr, Tva = pre.tabular(Xtr, etr, dtr, gtr), pre.tabular(Xva, eva, dva, gva)
print("train", Ttr.shape, "validation", Tva.shape, f"prevalence {yva.mean():.4f}\n")

def importance(run, k, imp):
    names = NAMES[:k]
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([names[i] for i in order][::-1], imp[order][::-1], color="#117a65")
    ax.set(xlabel="importance", title=f"{run.model} | {run.feature_set}: top 15")
    fig.tight_layout(); fig.savefig(run.dir / "figures" / "feature_importance.png", dpi=150); plt.close(fig)
    (run.dir / "feature_importance.json").write_text(json.dumps(dict(zip(names, map(float, imp))), indent=1))

def score(model, Xv):
    t = time.time(); p = model.predict_proba(Xv)[:, 1]
    return p, round((time.time() - t) * 1e6 / len(Xv), 3)          # ms per 1000 windows

# M2 random forest
for fs, k in [("baseline28", 28), ("extended40", 40)]:
    hyper = dict(n_estimators=200, max_depth=12, min_samples_leaf=20, n_jobs=4)
    t0 = time.time()
    rf = RandomForestClassifier(**hyper, random_state=SEED).fit(Ttr[:, :k], ytr)
    train_s = time.time() - t0
    p, inf = score(rf, Tva[:, :k])
    run = Run(ROOT, "M2_random_forest", fs, hyper, SEED)
    m = run.finish(yva, p, k, train_s, inf)
    joblib.dump(rf, run.dir / "model.joblib")
    importance(run, k, rf.feature_importances_)
    print(f"M2 RF  {fs:11s}         AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  "
          f"Brier {m['val_brier']:.4f}  ({train_s:.0f}s)")

# M3 XGBoost
for fs, k in [("baseline28", 28), ("extended40", 40)]:
    for depth in [3, 4, 5]:
        hyper = dict(max_depth=depth, learning_rate=0.05, n_estimators=500, subsample=0.8,
                     colsample_bytree=0.8, early_stopping_rounds=30, eval_metric="aucpr", n_jobs=4)
        t0 = time.time()
        xg = XGBClassifier(**hyper, tree_method="hist", random_state=SEED)
        xg.fit(Ttr[:, :k], ytr, eval_set=[(Tva[:, :k], yva)], verbose=False)
        train_s = time.time() - t0
        p, inf = score(xg, Tva[:, :k])
        hyper["best_iteration"] = int(xg.best_iteration)
        run = Run(ROOT, "M3_xgboost", fs, hyper, SEED)
        m = run.finish(yva, p, k, train_s, inf)
        xg.save_model(run.dir / "model.json")
        importance(run, k, xg.feature_importances_)
        print(f"M3 XGB {fs:11s} depth={depth}  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  "
              f"Brier {m['val_brier']:.4f}  (best iter {xg.best_iteration}, {train_s:.0f}s)")

print("\nEvidence in runs/ ; summary in reports/experiment_results.csv")
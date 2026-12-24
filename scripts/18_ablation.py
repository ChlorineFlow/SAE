import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from xgboost import XGBClassifier
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.tracking import Run
from ml.models.logistic import fit_logistic

SEED = 42
G = dict(EEG=list(range(0, 8)), ECG=[8, 9, 10], VIT=list(range(11, 18)) + [27], CTX=list(range(18, 27)))
CONFIGS = {
    "all": ["EEG", "ECG", "VIT", "CTX"],
    "EEG_only": ["EEG"], "ECG_only": ["ECG"], "VIT_only": ["VIT"], "CTX_only": ["CTX"],
    "EEG+ECG": ["EEG", "ECG"], "EEG+VIT": ["EEG", "VIT"], "ECG+VIT": ["ECG", "VIT"],
    "no_EEG": ["ECG", "VIT", "CTX"], "no_ECG": ["EEG", "VIT", "CTX"],
    "no_VIT": ["EEG", "ECG", "CTX"], "no_CTX": ["EEG", "ECG", "VIT"],
}

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    return X, ends, delta, F.engineered_for_endpoints(X, ends), y

Xtr, etr, dtr, gtr, ytr = build("train")
Xva, eva, dva, gva, yva = build("validation")
pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")      # fitted on train only
Ttr, Tva = pre.tabular(Xtr, etr, dtr, gtr)[:, :28], pre.tabular(Xva, eva, dva, gva)[:, :28]
rows = []
for name, groups in CONFIGS.items():
    cols = sorted(c for g in groups for c in G[g])
    for mname in ["ABL_logistic", "ABL_xgboost"]:
        t0 = time.time()
        if mname == "ABL_logistic":
            hyper = {"C": 1.0}
            model = fit_logistic(Ttr[:, cols], ytr, C=1.0, seed=SEED)
        else:
            hyper = dict(max_depth=4, learning_rate=0.05, n_estimators=120, subsample=0.8, colsample_bytree=0.8)
            model = XGBClassifier(**hyper, tree_method="hist", n_jobs=4, random_state=SEED).fit(Ttr[:, cols], ytr)
        train_s = time.time() - t0
        t1 = time.time(); p = model.predict_proba(Tva[:, cols])[:, 1]
        inf = (time.time() - t1) * 1e6 / len(yva)
        run = Run(ROOT, mname, name, dict(hyper, columns=cols), SEED, notes="modality ablation, 28 baseline features")
        m = run.finish(yva, p, len(cols), train_s, round(inf, 3))
        rows.append(dict(config=name, model=mname.split("_")[1], n_features=len(cols),
                         ap=round(m["val_ap"], 4), auroc=round(m["val_auroc"], 4), brier=round(m["val_brier"], 4)))
    print("done:", name)

res = pd.DataFrame(rows).pivot(index="config", columns="model", values=["ap", "auroc"])
res = res.loc[list(CONFIGS)]
print("\nValidation results (prevalence 0.114)")
print(res.to_string())
res.to_csv(ROOT / "reports" / "ablation_validation.csv")
print("\nsaved reports/ablation_validation.csv; each run folder under runs/ has its figures")
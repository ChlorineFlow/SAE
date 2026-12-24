"""Metrics and experiment logging. Validation metrics only; test is evaluated once, later."""
import csv, json, subprocess, time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

LOG_COLUMNS = ["experiment_id", "timestamp", "git_commit", "model", "feature_set", "n_features",
               "seed", "hyperparameters", "train_seconds", "val_ap", "val_auroc", "val_brier",
               "val_prevalence", "notes"]


def git_commit(root):
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(val_ap=average_precision_score(y, p), val_auroc=roc_auc_score(y, p),
                val_brier=brier_score_loss(y, p), val_prevalence=float(y.mean()))


def log_experiment(path, root, model, feature_set, n_features, seed, hyper, train_seconds, m, notes=""):
    path = Path(path)
    new = not path.exists()
    row = dict(experiment_id=f"{model}-{feature_set}-{int(time.time())}",
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=git_commit(root),
               model=model, feature_set=feature_set, n_features=n_features, seed=seed,
               hyperparameters=json.dumps(hyper, sort_keys=True), train_seconds=round(train_seconds, 1),
               val_ap=round(m["val_ap"], 4), val_auroc=round(m["val_auroc"], 4),
               val_brier=round(m["val_brier"], 4), val_prevalence=round(m["val_prevalence"], 4),
               notes=notes)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
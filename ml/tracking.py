"""One folder of evidence per run: config, metrics, predictions, figures, plus a master CSV."""
import csv, json, platform, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve
from ml.evaluate import metrics, git_commit

MASTER_COLUMNS = ["run_id", "timestamp", "git_commit", "model", "feature_set", "n_features", "seed",
                  "hyperparameters", "train_seconds", "infer_ms_per_1000", "val_ap", "val_auroc",
                  "val_brier", "val_prevalence", "run_dir", "notes"]


def env_info():
    import numpy, pandas, sklearn
    return dict(python=sys.version.split()[0], platform=platform.platform(), numpy=numpy.__version__,
                pandas=pandas.__version__, sklearn=sklearn.__version__)


class Run:
    def __init__(self, root, model, feature_set, hyper, seed=42, notes=""):
        self.root, self.model, self.feature_set = Path(root), model, feature_set
        self.hyper, self.seed, self.notes = hyper, seed, notes
        self.id = f"{model}-{feature_set}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir = self.root / "runs" / self.id
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)

    def finish(self, y, p, n_features, train_seconds, infer_ms_per_1000=None):
        y, p = np.asarray(y), np.asarray(p)
        m = metrics(y, p)
        m.update(train_seconds=round(train_seconds, 1), infer_ms_per_1000=infer_ms_per_1000)
        cfg = dict(run_id=self.id, model=self.model, feature_set=self.feature_set, n_features=n_features,
                   seed=self.seed, hyperparameters=self.hyper, git_commit=git_commit(self.root),
                   environment=env_info(), notes=self.notes)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=1))
        (self.dir / "metrics.json").write_text(json.dumps(m, indent=1))
        np.savez_compressed(self.dir / "predictions.npz", y=y, p=p)
        self._figures(y, p, m)
        self._append_master(cfg, m)
        return m

    def _figures(self, y, p, m):
        f = self.dir / "figures"
        title = f"{self.model} | {self.feature_set} (validation)"
        pr, rc, _ = precision_recall_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rc, pr, color="#c0392b"); ax.axhline(m["val_prevalence"], ls="--", color="gray")
        ax.set(xlabel="recall", ylabel="precision", title=f"{title}\nAP {m['val_ap']:.3f}")
        fig.tight_layout(); fig.savefig(f / "pr_curve.png", dpi=150); plt.close(fig)

        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(fpr, tpr, color="#2874a6"); ax.plot([0, 1], [0, 1], ls="--", color="gray")
        ax.set(xlabel="false positive rate", ylabel="true positive rate",
               title=f"{title}\nAUROC {m['val_auroc']:.3f}")
        fig.tight_layout(); fig.savefig(f / "roc_curve.png", dpi=150); plt.close(fig)

        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(mean_p, frac, "o-", color="#117a65"); ax.plot([0, 1], [0, 1], ls="--", color="gray")
        ax.set(xlabel="mean predicted score", ylabel="observed positive fraction",
               title=f"{title}\nBrier {m['val_brier']:.3f}")
        fig.tight_layout(); fig.savefig(f / "calibration.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(p[y == 0], bins=50, alpha=.6, label="negative windows", color="#2874a6")
        ax.hist(p[y == 1], bins=50, alpha=.6, label="positive windows", color="#c0392b")
        ax.set(xlabel="score", ylabel="windows", title=title); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f / "score_histogram.png", dpi=150); plt.close(fig)

    def _append_master(self, cfg, m):
        path = self.root / "reports" / "experiment_results.csv"
        path.parent.mkdir(exist_ok=True)
        new = not path.exists()
        row = dict(run_id=self.id, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                   git_commit=cfg["git_commit"], model=self.model, feature_set=self.feature_set,
                   n_features=cfg["n_features"], seed=self.seed,
                   hyperparameters=json.dumps(self.hyper, sort_keys=True),
                   train_seconds=m["train_seconds"], infer_ms_per_1000=m["infer_ms_per_1000"],
                   val_ap=round(m["val_ap"], 4), val_auroc=round(m["val_auroc"], 4),
                   val_brier=round(m["val_brier"], 4), val_prevalence=round(m["val_prevalence"], 4),
                   run_dir=str(self.dir.relative_to(self.root)), notes=self.notes)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MASTER_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
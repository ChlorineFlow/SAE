import sys, json, time, argparse, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml.preprocess import Preprocessor
from ml.torch_data import load_split
from ml.models.lstm import LSTMClassifier
from ml.train import fit, predict
from ml.tracking import Run

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--dropout", type=float, default=0.2)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--frac", type=float, default=1.0, help="share of train windows per 'epoch'")
ap.add_argument("--max-epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--tag", default="", help="short label for this configuration")
args = ap.parse_args()

torch.set_num_threads(4)
SEED = args.seed
cfg = dict(n_in=27, hidden=args.hidden, layers=1, dropout=args.dropout)
hyper = dict(cfg, lr=args.lr, weight_decay=args.wd, batch_size=256, max_epochs=args.max_epochs,
             patience=args.patience, clip=1.0, frac=args.frac, seed=SEED)
if args.smoke:
    hyper.update(max_epochs=2, frac=0.05)

pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")     # fitted on train only
t = time.time()
train, val = load_split(ROOT, "train", pre), load_split(ROOT, "validation", pre)
print(f"data ready: train {len(train)} windows, validation {len(val)} ({time.time() - t:.0f}s)")

torch.manual_seed(SEED)
model = LSTMClassifier(**cfg)
print("parameters:", sum(p.numel() for p in model.parameters()), "| settings:", hyper)
tag = args.tag or "default"
name = "lstm_smoke" if args.smoke else f"lstm_{tag}_seed{SEED}"
hist, best_ep, best_ap, train_s = fit(model, train, val, ROOT / "checkpoints" / name,
                                      lr=args.lr, batch_size=256, max_epochs=hyper["max_epochs"],
                                      patience=hyper["patience"], seed=SEED, frac=hyper["frac"],
                                      clip=1.0, weight_decay=args.wd, resume=args.resume)
print(f"\nbest epoch {best_ep}, val AP {best_ap:.4f}, total training time {train_s / 60:.1f} min")
if args.smoke:
    sys.exit("smoke test finished: pipeline works.")

t1 = time.time(); p = predict(model, val); inf = (time.time() - t1) * 1e6 / len(val)
run = Run(ROOT, "M4_lstm", f"seq72x27+mapchange_{tag}", hyper, SEED, notes=f"config {tag}")
m = run.finish(val.y, p, 28, train_s, round(inf, 3))
torch.save(model.state_dict(), run.dir / "model_state_dict.pth")
(run.dir / "model_config.json").write_text(json.dumps(cfg, indent=1))
(run.dir / "training_history.json").write_text(json.dumps(hist, indent=1))
fig, ax = plt.subplots(figsize=(6, 4)); ax2 = ax.twinx()
e = [h["epoch"] for h in hist]
ax.plot(e, [h["train_loss"] for h in hist], color="#2874a6")
ax2.plot(e, [h["val_ap"] for h in hist], color="#c0392b")
ax.set(xlabel=f"checkpoint (each = {args.frac:.0%} of train windows)", ylabel="train loss (blue)")
ax2.set_ylabel("validation AP (red)"); ax.set_title(f"M4 LSTM learning curve: {tag}")
fig.tight_layout(); fig.savefig(run.dir / "figures" / "learning_curve.png", dpi=150); plt.close(fig)
print(f"M4 LSTM [{tag}]  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")
print("evidence:", run.dir)
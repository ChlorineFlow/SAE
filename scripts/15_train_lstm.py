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
ap.add_argument("--smoke", action="store_true", help="tiny 2-epoch pipeline test, not logged")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

torch.set_num_threads(4)
SEED = args.seed
cfg = dict(n_in=27, hidden=64, layers=1, dropout=0.2)
hyper = dict(cfg, lr=1e-3, batch_size=256, max_epochs=20, patience=3, clip=1.0, frac=1.0, seed=SEED)
if args.smoke:
    hyper.update(max_epochs=2, frac=0.05)

pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")     # fitted on train only
t = time.time()
train, val = load_split(ROOT, "train", pre), load_split(ROOT, "validation", pre)
print(f"data ready: train {len(train)} windows, validation {len(val)} ({time.time() - t:.0f}s)")

torch.manual_seed(SEED)
model = LSTMClassifier(**cfg)
print("parameters:", sum(p.numel() for p in model.parameters()))
name = ("lstm_smoke" if args.smoke else f"lstm_seed{SEED}")
hist, best_ep, best_ap, train_s = fit(model, train, val, ROOT / "checkpoints" / name,
                                      lr=hyper["lr"], batch_size=hyper["batch_size"],
                                      max_epochs=hyper["max_epochs"], patience=hyper["patience"],
                                      seed=SEED, frac=hyper["frac"], clip=hyper["clip"], resume=args.resume)
print(f"\nbest epoch {best_ep}, val AP {best_ap:.4f}, total training time {train_s / 60:.1f} min")
if args.smoke:
    sys.exit("smoke test finished: pipeline works. Run without --smoke for the real run.")

t1 = time.time(); p = predict(model, val); inf = (time.time() - t1) * 1e6 / len(val) / 1000 * 1000
run = Run(ROOT, "M4_lstm", "seq72x27+mapchange", hyper, SEED)
m = run.finish(val.y, p, 28, train_s, round(inf, 3))
torch.save(model.state_dict(), run.dir / "model_state_dict.pth")
(run.dir / "model_config.json").write_text(json.dumps(cfg, indent=1))
(run.dir / "training_history.json").write_text(json.dumps(hist, indent=1))
fig, ax = plt.subplots(figsize=(6, 4)); ax2 = ax.twinx()
e = [h["epoch"] for h in hist]
ax.plot(e, [h["train_loss"] for h in hist], color="#2874a6", label="train loss")
ax2.plot(e, [h["val_ap"] for h in hist], color="#c0392b", label="validation AP")
ax.set(xlabel="epoch", ylabel="train loss"); ax2.set_ylabel("validation AP")
ax.set_title("M4 LSTM learning curve"); fig.tight_layout()
fig.savefig(run.dir / "figures" / "learning_curve.png", dpi=150); plt.close(fig)
print(f"M4 LSTM  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")
print("evidence:", run.dir)
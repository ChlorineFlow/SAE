import sys, json, time, argparse, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml.preprocess import Preprocessor
from ml.torch_data import load_split
from ml.models.cross_attention import CrossAttentionNet
from ml.train import fit, predict
from ml.tracking import Run

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--d", type=int, default=32)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--dropout", type=float, default=0.2)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--frac", type=float, default=0.05)
ap.add_argument("--val-stride", type=int, default=4)
ap.add_argument("--max-epochs", type=int, default=60)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--no-cross", action="store_true")
ap.add_argument("--ctx-in-seq", action="store_true")
ap.add_argument("--tag", default="default")
args = ap.parse_args()

torch.set_num_threads(4)
SEED = args.seed
cfg = dict(d=args.d, heads=args.heads, dropout=args.dropout, cross=not args.no_cross,
           ctx_in_seq=args.ctx_in_seq)
hyper = dict(cfg, lr=args.lr, weight_decay=args.wd, batch_size=256, max_epochs=args.max_epochs,
             patience=args.patience, clip=1.0, frac=args.frac, val_stride=args.val_stride, seed=SEED)
if args.smoke:
    hyper.update(max_epochs=2, frac=0.02)

pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")     # fitted on train only
train, val = load_split(ROOT, "train", pre), load_split(ROOT, "validation", pre)
val_fast = val.every(args.val_stride)
print(f"train {len(train)} windows | validation {len(val)} (checks on {len(val_fast)})")

torch.manual_seed(SEED)
model = CrossAttentionNet(**cfg)
assert model.fused_dim == 2 * args.d + 16 + 1
print("parameters:", sum(p.numel() for p in model.parameters()), "| fused size:", model.fused_dim)
print("settings:", hyper)
name = "xattn_smoke" if args.smoke else f"xattn_{args.tag}_seed{SEED}"
hist, best_ep, best_ap, train_s = fit(model, train, val_fast, ROOT / "checkpoints" / name,
                                      lr=args.lr, batch_size=256, max_epochs=hyper["max_epochs"],
                                      patience=args.patience, seed=SEED, frac=hyper["frac"],
                                      clip=1.0, weight_decay=args.wd, resume=args.resume)
print(f"\nbest checkpoint {best_ep} (val-subsample AP {best_ap:.4f}), training {train_s / 60:.1f} min")
if args.smoke:
    sys.exit("smoke test finished: pipeline works.")

t1 = time.time(); p = predict(model, val); inf = (time.time() - t1) * 1e6 / len(val)
fs = f"{'cross' if cfg['cross'] else 'nocross'}{'_ctxseq' if args.ctx_in_seq else ''}_{args.tag}"
run = Run(ROOT, "M5_cross_attention", fs, hyper, SEED, notes=f"config {args.tag}")
m = run.finish(val.y, p, 28, train_s, round(inf, 3))
torch.save(model.state_dict(), run.dir / "model_state_dict.pth")
(run.dir / "model_config.json").write_text(json.dumps(cfg, indent=1))
(run.dir / "training_history.json").write_text(json.dumps(hist, indent=1))
fig, ax = plt.subplots(figsize=(6, 4)); ax2 = ax.twinx()
e = [h["epoch"] for h in hist]
ax.plot(e, [h["train_loss"] for h in hist], color="#2874a6")
ax2.plot(e, [h["val_ap"] for h in hist], color="#c0392b")
ax.set(xlabel=f"checkpoint (each = {args.frac:.0%} of train windows)", ylabel="train loss (blue)")
ax2.set_ylabel("val AP on subsample (red)"); ax.set_title(f"M5 learning curve: {fs}")
fig.tight_layout(); fig.savefig(run.dir / "figures" / "learning_curve.png", dpi=150); plt.close(fig)
print(f"M5 [{fs}]  AP {m['val_ap']:.4f}  AUROC {m['val_auroc']:.4f}  Brier {m['val_brier']:.4f}")
print("evidence:", run.dir)
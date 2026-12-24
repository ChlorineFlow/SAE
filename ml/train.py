"""Training loop with validation-AP early stopping and resumable checkpoints."""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


def predict(model, data, batch_size=1024):
    """Sigmoid scores in [0, 1]. Sigmoid is applied here only, never inside the loss."""
    model.eval()
    out = []
    with torch.inference_mode():
        for x, d, _ in data.batches(batch_size, np.arange(len(data))):
            out.append(torch.sigmoid(model(x, d)).squeeze(1).numpy())
    return np.concatenate(out)


def fit(model, train, val, ckpt_dir, lr=1e-3, batch_size=256, max_epochs=20, patience=3,
        seed=42, frac=1.0, clip=1.0, weight_decay=0.01, resume=False):
    ckpt = Path(ckpt_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    hist, best_ap, best_ep, start, spent = [], -1.0, 0, 0, 0.0

    if resume and (ckpt / "last.pt").exists():
        s = torch.load(ckpt / "last.pt", weights_only=False)      # our own file only
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        hist, best_ap, best_ep, start, spent = s["hist"], s["best_ap"], s["best_ep"], s["epoch"], s["seconds"]
        rng.bit_generator.state = s["rng"]
        print(f"resumed after epoch {start} (best AP {best_ap:.4f} at epoch {best_ep})")

    t_run = time.time()
    for ep in range(start + 1, max_epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train))[: int(len(train) * frac)]
        tot, cnt = 0.0, 0
        for x, d, y in train.batches(batch_size, order):
            opt.zero_grad()
            loss = loss_fn(model(x, d), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(y); cnt += len(y)
        ap = average_precision_score(val.y, predict(model, val))
        hist.append(dict(epoch=ep, train_loss=tot / cnt, val_ap=float(ap), seconds=round(time.time() - t0, 1)))
        print(f"epoch {ep:2d}  train loss {tot / cnt:.4f}  val AP {ap:.4f}  ({time.time() - t0:.0f}s)")
        if ap > best_ap:
            best_ap, best_ep = float(ap), ep
            torch.save(model.state_dict(), ckpt / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, hist=hist,
                        best_ap=best_ap, best_ep=best_ep, rng=rng.bit_generator.state,
                        seconds=spent + time.time() - t_run), ckpt / "last.pt")
        if ep - best_ep >= patience:
            print(f"early stop: no improvement for {patience} epochs")
            break

    model.load_state_dict(torch.load(ckpt / "best.pt"))
    return hist, best_ep, best_ap, spent + time.time() - t_run
import time
import torch, torch.nn as nn

torch.manual_seed(42)
print("torch", torch.__version__, "| threads", torch.get_num_threads(), "| cuda", torch.cuda.is_available())

class LSTMNet(nn.Module):
    def __init__(self, n_in=27, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hidden + 1, 1)
    def forward(self, x, delta):
        _, (h, _) = self.lstm(x)
        return self.head(torch.cat([self.drop(h[-1]), delta], dim=1))

class AttnNet(nn.Module):                      # rough proxy for one Transformer stream
    def __init__(self, n_in=18, d=32):
        super().__init__()
        self.proj = nn.Linear(n_in, d)
        self.enc = nn.TransformerEncoderLayer(d, 4, 64, 0.2, batch_first=True)
        self.head = nn.Linear(d + 1, 1)
    def forward(self, x, delta):
        h = self.enc(self.proj(x)).mean(dim=1)
        return self.head(torch.cat([h, delta], dim=1))

def bench(name, model, n_in, batch=256, iters=15):
    opt = torch.optim.AdamW(model.parameters(), 3e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    x, d = torch.randn(batch, 72, n_in), torch.randn(batch, 1)
    y = (torch.rand(batch, 1) < 0.14).float()
    for i in range(iters + 3):
        if i == 3:
            t0 = time.time()
        opt.zero_grad(); loss_fn(model(x, d), y).backward(); opt.step()
    s = (time.time() - t0) / iters
    full = s * 599905 / batch / 60
    print(f"{name:28s} {s:.3f} s/batch of {batch} -> full epoch ~{full:.0f} min, every 6th window ~{full/6:.0f} min")

bench("LSTM (27 in, hidden 64)", LSTMNet(), 27)
bench("Attention proxy (18 in, d=32)", AttnNet(), 18)
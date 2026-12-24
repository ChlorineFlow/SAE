"""Lazy window batches for PyTorch. One scaled row array is kept; windows are sliced on demand."""
import numpy as np
import torch
from ml import data as D


class WindowData:
    def __init__(self, X_scaled, ends, delta_scaled, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X_scaled, dtype="float32"))
        self.ends = np.asarray(ends, dtype="int64")
        self.delta = np.asarray(delta_scaled, dtype="float32")
        self.y = np.asarray(y, dtype="float32")
        self.offsets = np.arange(-(D.WINDOW_LEN - 1), 1)           # -71 ... 0

    def __len__(self):
        return len(self.ends)

    def batch(self, idx):
        rows = torch.from_numpy(self.ends[idx][:, None] + self.offsets)     # (B, 72)
        x = self.X[rows]                                                    # (B, 72, 27)
        d = torch.from_numpy(self.delta[idx]).unsqueeze(1)                  # (B, 1)
        y = torch.from_numpy(self.y[idx]).unsqueeze(1)                      # (B, 1)
        return x, d, y

    def batches(self, batch_size, order):
        for s in range(0, len(order), batch_size):
            yield self.batch(order[s:s + batch_size])

    def every(self, k):
        """Every k-th window across all patients (for faster validation checks)."""
        s = object.__new__(WindowData)
        s.X, s.offsets = self.X, self.offsets
        s.ends, s.delta, s.y = self.ends[::k], self.delta[::k], self.y[::k]
        return s

def load_split(root, split, pre):
    """Windows for one split, scaled with the TRAIN-fitted preprocessor."""
    df = D.load_csv(f"{root}/data/raw/synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    return WindowData(pre.seq(X), ends, pre.delta(delta), y)
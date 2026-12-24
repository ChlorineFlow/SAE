"""Train-only scaling for sequence, endpoint MAP change and engineered features. Saved as JSON."""
import json
import numpy as np
from ml.data import SEQ_FEATURES
from ml.features import ENGINEERED_NAMES

BINARY = ["sex_male", "mechanical_ventilation", "vasopressor_exposure"]
VERSION = 1


def _stats(a):
    mean = a.mean(axis=0, dtype="float64")
    std = a.std(axis=0, dtype="float64")
    std = np.where(std < 1e-8, 1.0, std)          # guard against constant columns
    return mean, std


class Preprocessor:
    def fit(self, X, delta, eng):
        """X: all train rows (n, 27). delta: (m,) and eng: (m, 12) at train endpoints."""
        self.seq_mean, self.seq_std = _stats(X)
        for name in BINARY:                        # leave flags as 0/1
            i = SEQ_FEATURES.index(name)
            self.seq_mean[i], self.seq_std[i] = 0.0, 1.0
        d_mean, d_std = _stats(delta.reshape(-1, 1))
        self.delta_mean, self.delta_std = float(d_mean[0]), float(d_std[0])
        self.eng_mean, self.eng_std = _stats(eng)
        return self

    def seq(self, X):
        return ((X - self.seq_mean) / self.seq_std).astype("float32")

    def delta(self, d):
        return ((np.asarray(d) - self.delta_mean) / self.delta_std).astype("float32")

    def eng(self, e):
        return ((e - self.eng_mean) / self.eng_std).astype("float32")

    def tabular(self, X, ends, delta, eng):
        """(n, 40): scaled last row (27) + scaled MAP change (1) + scaled engineered (12)."""
        return np.column_stack([self.seq(X[ends]), self.delta(delta), self.eng(eng)]).astype("float32")

    def save(self, path):
        d = dict(version=VERSION, seq_features=SEQ_FEATURES, engineered=ENGINEERED_NAMES,
                 binary_unscaled=BINARY, seq_mean=self.seq_mean.tolist(), seq_std=self.seq_std.tolist(),
                 delta_mean=self.delta_mean, delta_std=self.delta_std,
                 eng_mean=self.eng_mean.tolist(), eng_std=self.eng_std.tolist())
        with open(path, "w") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        assert d["seq_features"] == SEQ_FEATURES and d["engineered"] == ENGINEERED_NAMES, "feature order changed"
        p = cls()
        p.seq_mean, p.seq_std = np.array(d["seq_mean"]), np.array(d["seq_std"])
        p.delta_mean, p.delta_std = d["delta_mean"], d["delta_std"]
        p.eng_mean, p.eng_std = np.array(d["eng_mean"]), np.array(d["eng_std"])
        return p
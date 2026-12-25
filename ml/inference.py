"""Streaming scorer for the frozen primary model (M1 logistic, 55 features).
Same feature code as training. No scikit-learn needed."""
import json
from collections import deque
from pathlib import Path
import numpy as np
from ml import data as D, features as F
from ml.preprocess import Preprocessor

N_FEATURES = 55
MAP_IDX = D.SEQ_FEATURES.index("map_mmhg")


class StreamingScorer:
    """One instance per patient: keeps the last 72 readings and the alert state."""

    def __init__(self, package_dir):
        pkg = Path(package_dir)
        self.pre = Preprocessor.load(pkg / "preprocessor.json")
        m = json.loads((pkg / "model_coefficients.json").read_text())
        self.coef = np.array(m["coef"], dtype="float64")
        self.intercept = float(m["intercept"])
        pol = json.loads((pkg / "alert_policy.json").read_text())
        self.threshold, self.k, self.cooldown = pol["threshold"], pol["consecutive"], pol["cooldown_minutes"]
        assert self.coef.shape == (N_FEATURES,)
        self.buf = deque(maxlen=D.WINDOW_LEN)
        self.last_minute = None
        self.above = 0
        self.last_alert = None

    def push(self, minute, values):
        row = (np.array([values[c] for c in D.SEQ_FEATURES], dtype="float32")
               if isinstance(values, dict) else np.asarray(values, dtype="float32"))
        if row.shape != (len(D.SEQ_FEATURES),) or not np.isfinite(row).all():
            return dict(status="rejected", reason="row has the wrong shape or non-finite values")
        if self.last_minute is not None and minute <= self.last_minute:
            return dict(status="rejected", reason="duplicate or out-of-order reading")
        note = None
        if self.last_minute is not None and minute - self.last_minute != D.STEP_MINUTES:
            self.buf.clear(); self.above = 0
            note = f"gap of {minute - self.last_minute} min: history restarted"
        self.buf.append(row); self.last_minute = minute
        if len(self.buf) < D.WINDOW_LEN:
            return dict(status="warmup", minute=minute, have=len(self.buf),
                        need=D.WINDOW_LEN - len(self.buf), note=note)
        w = np.stack(self.buf)                                          # (72, 27), raw units
        delta = D.window_map_change(w[:, MAP_IDX])
        x = np.concatenate([self.pre.seq(w[-1]), self.pre.delta([delta]),
                            self.pre.seq(F.window_mean_from_window(w))])
        score = float(1.0 / (1.0 + np.exp(-(x.astype("float64") @ self.coef + self.intercept))))
        self.above = self.above + 1 if score >= self.threshold else 0
        alert = False
        if self.above >= self.k and (self.last_alert is None or minute - self.last_alert >= self.cooldown):
            alert, self.last_alert = True, minute
        return dict(status="ok", minute=minute, score=score, map_change=delta,
                    consecutive_above=self.above, alert=alert, note=note)
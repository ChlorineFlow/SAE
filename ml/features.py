"""12 engineered endpoint features. Causal: each uses only rows up to the window's last row."""
import numpy as np
from ml.data import SEQ_FEATURES, WINDOW_LEN

EPS = 1e-6
SPAN = 12                      # last 12 rows = 55 minutes
IDX = {c: i for i, c in enumerate(SEQ_FEATURES)}

ENGINEERED_NAMES = [
    "hr_mean_12", "hr_std_12", "map_mean_12", "map_std_12", "spo2_min_12",
    "adr_mean_12", "entropy_change_12", "slow_fast_ratio",
    "rmssd_mean_12", "sdnn_mean_12", "shock_index", "pulse_pressure",
]


def engineered_from_window(w):
    """w: (72, 27) array in SEQ_FEATURES order -> (12,) float32. Used live and offline."""
    assert w.shape == (WINDOW_LEN, len(SEQ_FEATURES))
    last = w[-SPAN:]
    c = lambda name: last[:, IDX[name]]
    cur = w[-1]
    out = [
        c("heart_rate_bpm").mean(),
        c("heart_rate_bpm").std(),                       # population std (ddof=0)
        c("map_mmhg").mean(),
        c("map_mmhg").std(),
        c("spo2_pct").min(),
        c("eeg_alpha_delta_ratio").mean(),
        c("eeg_spectral_entropy")[-1] - c("eeg_spectral_entropy")[0],
        (cur[IDX["eeg_delta_rel_power"]] + cur[IDX["eeg_theta_rel_power"]])
        / (cur[IDX["eeg_alpha_rel_power"]] + cur[IDX["eeg_beta_rel_power"]] + EPS),
        c("ecg_rmssd_ms").mean(),
        c("ecg_sdnn_ms").mean(),
        cur[IDX["heart_rate_bpm"]] / (cur[IDX["sbp_mmhg"]] + EPS),
        cur[IDX["sbp_mmhg"]] - cur[IDX["dbp_mmhg"]],
    ]
    return np.asarray(out, dtype="float32")


def engineered_for_endpoints(X, ends):
    """Batch version: one row of 12 features per endpoint position."""
    out = np.empty((len(ends), len(ENGINEERED_NAMES)), dtype="float32")
    for k, e in enumerate(ends):
        out[k] = engineered_from_window(X[e - WINDOW_LEN + 1: e + 1])
    return out

def window_mean_from_window(w):
    """Mean of all 72 rows, (27,) float32. Used live and offline."""
    assert w.shape == (WINDOW_LEN, len(SEQ_FEATURES))
    return w.mean(axis=0, dtype="float64").astype("float32")


def window_mean_for_endpoints(X, ends):
    """Batch version via a running sum. Row e's mean covers rows e-71 .. e."""
    C = np.vstack([np.zeros((1, X.shape[1]), "float64"), np.cumsum(X, axis=0, dtype="float64")])
    return ((C[ends + 1] - C[ends + 1 - WINDOW_LEN]) / WINDOW_LEN).astype("float32")


MEAN_NAMES = [f"mean72_{c}" for c in SEQ_FEATURES]
"""Data loading and window indexing, shared by Colab training and the local app."""
from pathlib import Path
import numpy as np
import pandas as pd

WINDOW_LEN = 72            # 6 h of 5-minute readings
STEP_MINUTES = 5
MAP_LAG_ROWS = 12          # 60 min / 5 min

ID_COL, TIME_COL = "patient_id", "minutes_since_sepsis"
TARGET_COLS = ["target_sae_6h", "target_sae_12h", "target_sae_24h"]
PRIMARY_TARGET = "target_sae_12h"
STORED_MAP_CHANGE = "map_change_1h_mmhg"      # never used as an input

EEG_COLS = ["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power",
            "eeg_beta_rel_power", "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct",
            "eeg_spectral_entropy", "eeg_mean_coherence"]
ECG_COLS = ["ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms"]
VITAL_COLS = ["heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg",
              "spo2_pct", "respiratory_rate_bpm", "temperature_c"]
CONTEXT_COLS = ["age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
                "sedation_level_sim_0_3", "vasopressor_exposure",
                "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl"]
SEQ_FEATURES = EEG_COLS + ECG_COLS + VITAL_COLS + CONTEXT_COLS      # 8 + 3 + 7 + 9 = 27


def load_csv(path):
    """Read a CSV and sort by patient and time. The file on disk is never changed."""
    df = pd.read_csv(path, dtype={ID_COL: "string"})
    return df.sort_values([ID_COL, TIME_COL], kind="stable").reset_index(drop=True)


def run_ids(df):
    """Number each unbroken 5-minute stretch. A new patient or any gap starts a new run."""
    step = df.groupby(ID_COL)[TIME_COL].diff()      # NaN on each patient's first row
    return step.ne(STEP_MINUTES).cumsum()


def endpoint_positions(df):
    """Row positions that end a full 72-row window with no gap and no patient change."""
    pos_in_run = df.groupby(run_ids(df)).cumcount()
    return np.flatnonzero((pos_in_run >= WINDOW_LEN - 1).to_numpy())


def endpoint_map_change(df):
    """MAP now minus MAP 60 min earlier, in mmHg, inside the same unbroken run.
    NaN where that history does not exist. Never filled with zero."""
    earlier = df.groupby(run_ids(df))["map_mmhg"].shift(MAP_LAG_ROWS)
    return (df["map_mmhg"] - earlier).round(1)


def window_map_change(map_values):
    """Live-inference version: takes the MAP values of one window (oldest to newest)."""
    m = np.asarray(map_values, dtype=float)
    if len(m) < MAP_LAG_ROWS + 1:
        raise ValueError("need at least 13 MAP readings")
    return round(float(m[-1] - m[-1 - MAP_LAG_ROWS]), 1)


def to_arrays(df):
    """Return X (rows, 27) float32, endpoint positions, endpoint MAP change, labels or None."""
    missing = [c for c in SEQ_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    X = df[SEQ_FEATURES].to_numpy(dtype="float32")
    ends = endpoint_positions(df)
    delta = endpoint_map_change(df).to_numpy(dtype="float32")[ends]
    y = (df[PRIMARY_TARGET].to_numpy(dtype="float32")[ends]
         if PRIMARY_TARGET in df.columns else None)
    return X, ends, delta, y


def get_window(X, end):
    """The 72 x 27 history ending at row `end` (a view, not a copy)."""
    return X[end - WINDOW_LEN + 1: end + 1]
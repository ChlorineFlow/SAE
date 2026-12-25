from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ml import data as D

ROOT = Path(__file__).resolve().parents[1]


def make_df(spec):
    rows = [{"patient_id": pid, "minutes_since_sepsis": m, "map_mmhg": m / 5.0}
            for pid, minutes in spec.items() for m in minutes]
    return pd.DataFrame(rows).astype({"patient_id": "string"})


SPEC = {"A": list(range(5, 405, 5)),                                   # 80 rows -> 9 windows
        "B": list(range(5, 205, 5)) + list(range(300, 700, 5))}        # 40 rows | gap | 80 rows


def test_feature_lists():
    assert (len(D.EEG_COLS), len(D.ECG_COLS), len(D.VITAL_COLS), len(D.CONTEXT_COLS)) == (8, 3, 7, 9)
    assert len(D.SEQ_FEATURES) == 27 == len(set(D.SEQ_FEATURES))
    assert not set(D.SEQ_FEATURES) & set(D.TARGET_COLS + [D.ID_COL, D.TIME_COL, D.STORED_MAP_CHANGE])


def test_window_count_and_gap_handling():
    df = make_df(SPEC)
    ends = D.endpoint_positions(df)
    assert len(ends) == 9 + 0 + 9          # A: 9, B first run 0, B second run 9


def test_windows_never_cross_patients_or_gaps():
    df = make_df(SPEC)
    for e in D.endpoint_positions(df):
        start = e - D.WINDOW_LEN + 1
        assert df.patient_id[start] == df.patient_id[e]
        assert df.minutes_since_sepsis[e] - df.minutes_since_sepsis[start] == 355


def test_map_change_formula_and_no_fill():
    assert D.window_map_change(np.arange(72, dtype=float)) == 12.0
    ch = D.endpoint_map_change(make_df(SPEC))
    assert ch.isna().sum() == 12 + 12 + 12            # first 12 rows of each of the 3 runs
    ends = D.endpoint_positions(make_df(SPEC))
    assert (ch.to_numpy()[ends] == 12.0).all()


needs_data = pytest.mark.skipif(not (ROOT / "data" / "live" / "synthetic_live_PT2403.csv").exists(),
                                reason="dataset not present")
needs_train = pytest.mark.skipif(not (ROOT / "data" / "raw" / "synthetic_sae_train.csv").exists(),
                                 reason="training CSV not present")


@needs_data
def test_pt2403_map_change_at_minute_360():
    df = D.load_csv(ROOT / "data" / "live" / "synthetic_live_PT2403.csv")
    X, ends, delta, y = D.to_arrays(df)
    assert y is None
    assert df.minutes_since_sepsis[ends[0]] == 360
    assert delta[0] == pytest.approx(2.1, abs=1e-5)
    w = D.get_window(X, ends[0])
    assert w.shape == (72, 27)
    assert df.minutes_since_sepsis[ends[0] - 71] == 5


@needs_train
def test_train_counts():
    df = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_train.csv")
    X, ends, delta, y = D.to_arrays(df)
    assert X.shape == (736225, 27)
    assert len(ends) == 599905 and int(y.sum()) == 81695
    assert not np.isnan(delta).any()

from ml import features as F


def test_engineered_values_and_causality():
    rng = np.random.default_rng(0)
    w = rng.uniform(1, 2, size=(72, 27)).astype("float32")
    f = F.engineered_from_window(w)
    assert f.shape == (12,) and np.isfinite(f).all()
    i = F.IDX
    assert f[0] == pytest.approx(w[-12:, i["heart_rate_bpm"]].mean(), rel=1e-5)
    assert f[11] == pytest.approx(w[-1, i["sbp_mmhg"]] - w[-1, i["dbp_mmhg"]], rel=1e-5)
    w2 = w.copy(); w2[:-12] += 100                       # change only rows older than the last 12
    g = F.engineered_from_window(w2)
    assert np.allclose(f, g)                             # nothing older than 12 rows is used


@needs_data
def test_features_live_equals_batch():
    df = D.load_csv(ROOT / "data" / "live" / "synthetic_live_PT2403.csv")
    X, ends, _, _ = D.to_arrays(df)
    batch = F.engineered_for_endpoints(X, ends[:5])
    for k in range(5):
        assert np.array_equal(batch[k], F.engineered_from_window(D.get_window(X, ends[k])))

def test_model_shapes():
    torch = pytest.importorskip("torch")
    from ml.models.lstm import LSTMClassifier
    from ml.models.cross_attention import CrossAttentionNet
    x, d = torch.randn(4, 72, 27), torch.randn(4, 1)
    assert LSTMClassifier()(x, d).shape == (4, 1)
    for kw in [dict(), dict(cross=False), dict(ctx_in_seq=True)]:
        assert CrossAttentionNet(**kw)(x, d).shape == (4, 1)
    assert CrossAttentionNet().fused_dim == 81

@needs_data
def test_window_mean_live_equals_batch():
    df = D.load_csv(ROOT / "data" / "live" / "synthetic_live_PT2403.csv")
    X, ends, _, _ = D.to_arrays(df)
    batch = F.window_mean_for_endpoints(X, ends[:5])
    for k in range(5):
        live = F.window_mean_from_window(D.get_window(X, ends[k]))
        assert np.allclose(batch[k], live, rtol=1e-5, atol=1e-4)
        assert np.allclose(live, D.get_window(X, ends[k]).mean(axis=0), rtol=1e-5, atol=1e-4)
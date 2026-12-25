import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from backend.api import app
from ml import data as D

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)
PT2403 = ROOT / "data" / "live" / "synthetic_live_PT2403.csv"
needs_data = pytest.mark.skipif(not PT2403.exists(), reason="dataset not present")


@pytest.fixture(autouse=True)
def clean():
    client.post("/simulation/reset")
    yield


def row(pid, minute):
    return dict(patient_id=pid, minutes_since_sepsis=minute, **{c: 1.0 for c in D.SEQ_FEATURES})


def test_health_and_model_info():
    h = client.get("/health").json()
    assert h["status"] == "ok" and "prototype" in h["disclaimer"].lower()
    info = client.get("/model/info").json()
    assert info["window_rows"] == 72 and info["n_features"] == 55
    assert info["alert_policy"]["threshold"] == 0.4 and "disclaimer" in info


def test_unknown_patient_is_404():
    assert client.get("/patients/NOPE/status").status_code == 404
    assert client.post("/patients/NOPE/reset").status_code == 404


def test_missing_or_bad_fields_are_422():
    r = row("A", 5); del r["heart_rate_bpm"]
    assert client.post("/readings", json=r).status_code == 422
    r = row("A", 5); r["spo2_pct"] = "high"
    assert client.post("/readings", json=r).status_code == 422


def test_duplicate_and_out_of_order_are_409():
    assert client.post("/readings", json=row("A", 5)).status_code == 200
    assert client.post("/readings", json=row("A", 5)).status_code == 409
    assert client.post("/readings", json=row("A", 10)).status_code == 200
    assert client.post("/readings", json=row("A", 5)).status_code == 409
    assert client.get("/patients/A/status").json()["readings_received"] == 2


def test_patients_have_separate_histories():
    for m in (5, 10, 15, 20, 25):
        client.post("/readings", json=row("A", m))
    for m in (5, 10, 15):
        client.post("/readings", json=row("B", m))
    a, b = (client.get(f"/patients/{p}/status").json() for p in "AB")
    assert (a["readings_in_window"], b["readings_in_window"]) == (5, 3)
    assert a["warmup_remaining"] == 67 and a["latest_score"] is None and not a["ready"]


def test_gap_restarts_history():
    for m in (5, 10, 15):
        client.post("/readings", json=row("A", m))
    r = client.post("/readings", json=row("A", 115)).json()
    assert r["status"] == "warmup" and r["note"] and r["have"] == 1
    assert client.get("/patients/A/status").json()["readings_in_window"] == 1


def test_create_and_reset():
    assert client.post("/patients", json={"patient_id": "C"}).status_code == 201
    assert client.post("/patients", json={"patient_id": "C"}).status_code == 409
    client.post("/readings", json=row("C", 5))
    assert client.post("/patients/C/reset").json()["reset"]
    s = client.get("/patients/C/status").json()
    assert s["readings_received"] == 0 and s["readings_in_window"] == 0
    client.post("/simulation/reset")
    assert client.get("/health").json()["patients"] == 0


@needs_data
def test_replay_pt2403_matches_offline_reference():
    import pandas as pd
    ref = dict(json.loads((ROOT / "final_model" / "reference_predictions_PT2403.json").read_text()))
    recs = json.loads(pd.read_csv(PT2403, dtype={"patient_id": "string"}).to_json(orient="records"))
    scores = {}
    for i, rec in enumerate(recs):                    # all 30 columns, including the stored MAP change
        r = client.post("/readings", json=rec).json()
        if i < 71:
            assert r["status"] == "warmup" and "score" not in r and r["have"] == i + 1
        else:
            scores[r["minutes_since_sepsis"] if "minutes_since_sepsis" in r else r["minute"]] = r["score"]
            if i == 71:
                assert r["minute"] == 360 and abs(r["map_change"] - 2.1) < 1e-6
    assert set(scores) == set(ref)
    assert max(abs(scores[m] - ref[m]) for m in ref) < 1e-7
    st = client.get("/patients/PT2403/status").json()
    assert st["ready"] and st["readings_received"] == len(recs)
    assert "onset" not in json.dumps(st).lower()
    assert len(client.get("/patients/PT2403/history").json()["history"]) == len(ref)

@needs_data
def test_contributions_add_up_to_the_score():
    import math
    import pandas as pd
    recs = json.loads(pd.read_csv(PT2403, dtype={"patient_id": "string"}).to_json(orient="records"))
    for rec in recs[:72]:
        r = client.post("/readings", json=rec).json()
    logit = sum(r["contributions"].values()) + r["intercept"]
    assert abs(1 / (1 + math.exp(-logit)) - r["score"]) < 1e-9
    assert len(r["top_features"]) == 5
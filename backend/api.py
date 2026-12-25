"""FastAPI backend: one StreamingScorer per patient. Synthetic-data research prototype."""
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import Field, create_model
from ml import data as D
from ml.inference import StreamingScorer

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "final_model"
META = json.loads((PKG / "metadata.json").read_text())
POLICY = json.loads((PKG / "alert_policy.json").read_text())

# patient_id, minute and the 27 model inputs. Extra columns (e.g. the stored MAP change) are ignored.
Reading = create_model(
    "Reading",
    patient_id=(str, Field(min_length=1, max_length=20)),
    minutes_since_sepsis=(int, Field(ge=0, le=100000)),
    **{c: (float, Field(allow_inf_nan=False)) for c in D.SEQ_FEATURES},
)


class Patient:
    def __init__(self):
        self.scorer = StreamingScorer(PKG)
        self.history, self.alerts = [], []
        self.latest, self.received = None, 0
        self.explain = None


patients = {}
app = FastAPI(title="SAE early-warning prototype (synthetic data)", description=META["disclaimer"])


def get_patient(pid):
    if pid not in patients:
        raise HTTPException(404, f"unknown patient {pid}")
    return patients[pid]


@app.get("/health")
def health():
    return dict(status="ok", model_loaded=True, patients=len(patients), disclaimer=META["disclaimer"])


@app.get("/model/info")
def model_info():
    t = META["test_metrics"]
    v = META["validation_metrics"]
    return dict(name=META["name"], model=META["model"], freeze_tag=META["freeze_tag"],
                window_rows=META["window_rows"], step_minutes=META["step_minutes"],
                horizon_minutes=META["horizon_minutes"], n_features=len(META["feature_order"]),
                alert_policy=POLICY,
                validation=dict(ap=v["val_ap"], auroc=v["val_auroc"], brier=v["val_brier"]),
                test=dict(ap=t.get("test_ap"), auroc=t.get("test_auroc"), brier=t.get("test_brier"),
                          ap_95_interval=[t.get("ap_lo"), t.get("ap_hi")], prevalence=t.get("test_prevalence")),
                disclaimer=META["disclaimer"])


@app.post("/patients", status_code=201)
def create_patient(body: dict):
    pid = str(body.get("patient_id", "")).strip()
    if not pid:
        raise HTTPException(422, "patient_id is required")
    if pid in patients:
        raise HTTPException(409, f"patient {pid} already exists")
    patients[pid] = Patient()
    return dict(patient_id=pid, window_rows=D.WINDOW_LEN)


@app.post("/readings")
def post_reading(r: Reading):
    d = r.model_dump()
    pid, minute = d.pop("patient_id"), d.pop("minutes_since_sepsis")
    p = patients.setdefault(pid, Patient())
    res = p.scorer.push(minute, d)
    if res["status"] == "rejected":
        raise HTTPException(409, res["reason"])
    p.received += 1
    p.latest = dict(minute=minute, **d)
    if res["status"] == "ok":
        p.explain = {k: res[k] for k in ("contributions", "intercept", "top_features")}
        p.history.append(dict(minute=minute, score=res["score"], alert=res["alert"]))
        if res["alert"]:
            p.alerts.append(minute)
    return dict(patient_id=pid, readings_received=p.received, **res)


@app.get("/patients/{pid}/status")
def patient_status(pid: str):
    p = get_patient(pid)
    n = len(p.scorer.buf)
    ready = n >= D.WINDOW_LEN
    last = p.history[-1] if (ready and p.history) else None
    return dict(patient_id=pid, readings_received=p.received, readings_in_window=n,
                warmup_remaining=max(0, D.WINDOW_LEN - n), ready=ready,
                simulated_minute=p.scorer.last_minute,
                latest_score=last["score"] if last else None,
                consecutive_above_threshold=p.scorer.above if ready else 0,
                threshold=POLICY["threshold"], alerts=p.alerts, latest_reading=p.latest,
                explanation=p.explain if ready else None,                
                disclaimer=META["disclaimer"])


@app.get("/patients/{pid}/history")
def patient_history(pid: str, last: int = 0):
    h = get_patient(pid).history
    return dict(patient_id=pid, count=len(h), history=h[-last:] if last > 0 else h)


@app.post("/patients/{pid}/reset")
def reset_patient(pid: str):
    get_patient(pid)
    patients[pid] = Patient()
    return dict(patient_id=pid, reset=True)


@app.post("/simulation/reset")
def reset_all():
    patients.clear()
    return dict(reset=True)
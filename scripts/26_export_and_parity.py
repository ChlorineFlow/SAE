import sys, json, hashlib, shutil, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.inference import StreamingScorer
from ml.models.logistic import predict_json

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

PKG = ROOT / "final_model"
PKG.mkdir(exist_ok=True)
man = json.loads((ROOT / "reports" / "freeze_manifest.json").read_text())
prim = man["models"]["M1_55_PRIMARY"]
run = ROOT / "runs" / prim["run_id"]
shutil.copy(run / "model_coefficients.json", PKG / "model_coefficients.json")
shutil.copy(ROOT / "ml" / "artifacts" / "preprocessor.json", PKG / "preprocessor.json")
assert sha(PKG / "model_coefficients.json") == prim["files"]["model_coefficients.json"], "model differs from the freeze"
assert sha(PKG / "preprocessor.json") == man["preprocessor_sha256"], "preprocessor differs from the freeze"
pol = json.loads((ROOT / "reports" / "alert_policy_validation.json").read_text())
policy = dict(threshold=pol["threshold"], consecutive=pol["rule"]["consecutive"],
              cooldown_minutes=pol["rule"]["cooldown_minutes"], horizon_minutes=pol["rule"]["horizon_minutes"],
              window_rows=D.WINDOW_LEN, step_minutes=D.STEP_MINUTES)
(PKG / "alert_policy.json").write_text(json.dumps(policy, indent=1))
print("package files copied; model and preprocessor match the freeze hashes\n")

ok_all = True
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name} {detail}")
    return bool(ok)

def offline_alerts(p, minutes):
    above = (p >= policy["threshold"]).astype(int)
    k, cool = policy["consecutive"], policy["cooldown_minutes"] // D.STEP_MINUTES
    fire = np.flatnonzero(np.convolve(above, np.ones(k, int))[: len(p)] == k)
    out, last = [], -10**9
    for i in fire:
        if i - last >= cool:
            out.append(int(minutes[i])); last = i
    return out

# ---- A: streaming vs stored offline validation scores ----
print("A. streaming vs stored offline validation scores (10 patients)")
val = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_validation.csv")
pid_end = val.patient_id.to_numpy()[D.endpoint_positions(val)]
stored = np.load(run / "predictions.npz")["p"]
max_diff, n_cmp, n_alerts, alerts_equal = 0.0, 0, 0, True
for pid in sorted(val.patient_id.unique())[::24]:
    sub = val[val.patient_id == pid]
    X = sub[D.SEQ_FEATURES].to_numpy("float32"); mins = sub.minutes_since_sepsis.to_numpy()
    sc = StreamingScorer(PKG)
    scores, amins = [], []
    for i in range(len(sub)):
        r = sc.push(int(mins[i]), X[i])
        if r["status"] == "warmup":
            assert r["have"] == i + 1 and i < 71
        else:
            scores.append(r["score"])
            if r["alert"]:
                amins.append(int(mins[i]))
    off = stored[pid_end == pid]
    assert len(off) == len(scores)
    max_diff = max(max_diff, float(np.abs(off - np.array(scores)).max()))
    n_cmp += len(scores); n_alerts += len(amins)
    alerts_equal &= (amins == offline_alerts(off, mins[71:]))
ok_all &= check("scores equal offline scores", max_diff < 1e-5, f"({n_cmp} windows, max difference {max_diff:.1e})")
ok_all &= check("alert times equal the offline alert rule", alerts_equal, f"({n_alerts} alerts compared)")

# ---- B: replay patients, streaming vs offline pipeline ----
print("\nB. six replay patients: streaming vs offline pipeline")
pre = Preprocessor.load(PKG / "preprocessor.json")
ref = None
for f in sorted((ROOT / "data" / "live").glob("synthetic_live_*.csv")):
    df = D.load_csv(f)
    X, e, delta, _ = D.to_arrays(df)
    T55 = np.hstack([pre.seq(X[e]), pre.delta(delta)[:, None], pre.seq(F.window_mean_for_endpoints(X, e))]).astype("float32")
    off = predict_json(PKG / "model_coefficients.json", T55)
    mins = df.minutes_since_sepsis.to_numpy()
    sc = StreamingScorer(PKG)
    res = [r for r in (sc.push(int(mins[i]), X[i]) for i in range(len(df))) if r["status"] == "ok"]
    s = np.array([r["score"] for r in res])
    d = float(np.abs(s - off).max())
    pid = df.patient_id.iloc[0]
    ok_all &= check(f"{pid}: first score at minute {res[0]['minute']}, scores equal offline",
                    res[0]["minute"] == 360 and len(s) == len(off) and d < 1e-5,
                    f"(max difference {d:.1e}, {sum(r['alert'] for r in res)} alerts)")
    if pid == "PT2403":
        ok_all &= check("PT2403 MAP change at minute 360 is +2.1", abs(res[0]["map_change"] - 2.1) < 1e-6)
        ref = [[r["minute"], round(r["score"], 8)] for r in res]

# ---- C: input handling ----
print("\nC. input handling")
df = D.load_csv(ROOT / "data" / "live" / "synthetic_live_PT2403.csv")
X = df[D.SEQ_FEATURES].to_numpy("float32"); mins = df.minutes_since_sepsis.to_numpy()
sc = StreamingScorer(PKG)
ok_all &= check("first reading is warm-up 1 of 72", sc.push(int(mins[0]), X[0])["have"] == 1)
ok_all &= check("duplicate reading rejected", sc.push(int(mins[0]), X[0])["status"] == "rejected")
ok_all &= check("out-of-order reading rejected", sc.push(int(mins[0]) - 5, X[0])["status"] == "rejected")
bad = X[1].copy(); bad[3] = np.nan
ok_all &= check("non-finite row rejected", sc.push(int(mins[1]), bad)["status"] == "rejected")
first_ok = None
for i in range(1, 80):
    r = sc.push(int(mins[i]), X[i])
    if r["status"] == "ok" and first_ok is None:
        first_ok = int(mins[i])
ok_all &= check("first score at minute 360; rejected rows did not disturb the history", first_ok == 360)
r = sc.push(int(mins[79]) + 100, X[80])
ok_all &= check("a 100-minute gap restarts the history",
                r["status"] == "warmup" and r["have"] == 1 and r["note"] is not None)

if not ok_all:
    sys.exit("\nPARITY FAILED: package metadata not written")
(PKG / "reference_predictions_PT2403.json").write_text(json.dumps(ref))
files = {f.name: sha(f) for f in sorted(PKG.iterdir()) if f.is_file() and f.name != "metadata.json"}
test_row = pd.read_csv(ROOT / "reports" / "test_results.csv").set_index("label").loc["M1_55_PRIMARY"]
meta = dict(name="Simulated SAE onset risk model (research prototype)",
            model="M1 logistic regression, 55 features (27 latest + MAP change + 27 six-hour means)",
            freeze_tag="freeze-v1", run_id=prim["run_id"],
            git_head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            window_rows=D.WINDOW_LEN, step_minutes=D.STEP_MINUTES, horizon_minutes=720,
            feature_order=D.SEQ_FEATURES + ["map_change_endpoint"] + F.MEAN_NAMES,
            validation_metrics=prim["validation_metrics"], test_metrics=test_row.to_dict(),
            files_sha256=files,
            disclaimer="Synthetic-data research prototype. Not a medical device. No diagnosis or treatment advice.")
(PKG / "metadata.json").write_text(json.dumps(meta, indent=1, default=float))
print("\nALL PARITY CHECKS PASSED. Package written to final_model/")
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from ml import data as D

STEP, K, COOL, HORIZON = 5, 3, 12, 720          # minutes per row, consecutive scores, cooldown rows, horizon
RUN_PATTERN, KEY, VALUE = "M1_logistic-last+mean72_55-*", "C", 1.0

onset = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}) \
          .set_index("patient_id")["onset_minute_or_zero"]

def find_run():
    for d in sorted((ROOT / "runs").glob(RUN_PATTERN)):
        cfg = json.loads((d / "config.json").read_text())
        if cfg["hyperparameters"].get(KEY) == VALUE:
            return d
    raise FileNotFoundError("run not found")

run = find_run()
print("scores from:", run.name)
z = np.load(run / "predictions.npz"); y, p = z["y"], z["p"]
df = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_validation.csv")
ends = D.endpoint_positions(df)
pid, minute = df.patient_id.to_numpy()[ends], df.minutes_since_sepsis.to_numpy()[ends]
assert len(y) == len(pid) and (df[D.PRIMARY_TARGET].to_numpy()[ends] == y).all()

cuts = np.flatnonzero(pid[1:] != pid[:-1]) + 1
segs = np.split(np.arange(len(y)), cuts)
T = np.array([onset.loc[pid[s[0]]] for s in segs])
has_pos = np.array([y[s].max() > 0 for s in segs])
hours = len(y) * STEP / 60
print(f"{len(segs)} patients, {len(y)} windows, {hours:.0f} monitored hours, "
      f"eligible events (>=1 positive window): {int(has_pos.sum())}\n")

def evaluate(thr):
    false_n = true_n = 0
    detected, leads = 0, []
    for s, t_on, pos in zip(segs, T, has_pos):
        above = (p[s] >= thr).astype(int)
        fire = np.flatnonzero(np.convolve(above, np.ones(K, int))[: len(s)] == K)
        last, kept = -10**9, []
        for i in fire:
            if i - last >= COOL:
                kept.append(i); last = i
        mins = minute[s][kept]
        true_mask = (t_on > 0) & (t_on - mins > 0) & (t_on - mins <= HORIZON)
        true_n += int(true_mask.sum()); false_n += int((~true_mask).sum())
        if pos and true_mask.any():
            detected += 1; leads.append(t_on - mins[true_mask][0])
    n_alerts = true_n + false_n
    return dict(threshold=round(thr, 2), alerts=n_alerts, false_per_24h=false_n / (hours / 24),
                alert_precision=(true_n / n_alerts) if n_alerts else np.nan,
                events_detected=detected, detection_rate=detected / has_pos.sum(),
                median_lead_h=(np.median(leads) / 60) if leads else np.nan,
                window_f1=f1_score(y, p >= thr, zero_division=0))

rows = [evaluate(t) for t in np.arange(0.05, 0.951, 0.05)]
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))

ok = res[res.false_per_24h <= 1.0]
if len(ok):
    best = ok.sort_values("window_f1", ascending=False).iloc[0]
    print(f"\nChosen threshold (<=1 false alert per 24 h, best window F1): {best.threshold}")
    print(f"  detected {int(best.events_detected)} of {int(has_pos.sum())} eligible events "
          f"({best.detection_rate:.1%}), median lead {best.median_lead_h:.1f} h, "
          f"{best.false_per_24h:.2f} false alerts per 24 h")
    (ROOT / "reports" / "alert_policy_validation.json").write_text(json.dumps(
        dict(model_run=run.name, rule=dict(consecutive=K, cooldown_minutes=COOL * STEP, horizon_minutes=HORIZON),
             threshold=float(best.threshold), validation=best.to_dict()), indent=1, default=float))
else:
    print("\nNo threshold meets <=1 false alert per 24 h: show scores only.")
res.to_csv(ROOT / "reports" / "alert_threshold_sweep_validation.csv", index=False)
print("saved reports/alert_threshold_sweep_validation.csv")
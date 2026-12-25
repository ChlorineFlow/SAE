import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from ml import data as D

STEP, K, COOL, HORIZON = 5, 3, 12, 720
policy = json.loads((ROOT / "reports" / "alert_policy_validation.json").read_text())
thr = float(sys.argv[1]) if len(sys.argv) > 1 else policy["threshold"]
z = np.load(ROOT / "runs" / policy["model_run"] / "predictions.npz"); y, p = z["y"], z["p"]
onset = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}) \
          .set_index("patient_id")["onset_minute_or_zero"]
df = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_validation.csv")
ends = D.endpoint_positions(df)
pid, minute = df.patient_id.to_numpy()[ends], df.minutes_since_sepsis.to_numpy()[ends]
assert len(y) == len(pid)
segs = np.split(np.arange(len(y)), np.flatnonzero(pid[1:] != pid[:-1]) + 1)
T = np.array([onset.loc[pid[s[0]]] for s in segs])
has_pos = np.array([y[s].max() > 0 for s in segs])
hours = len(y) * STEP / 60

TRUE, NEVER, LATE, EARLY = ("true: within 12 h before onset", "false: patient never has an event",
                            "false: patient's event is after minute 2880", "false: eligible event, but >12 h early")
cats = dict.fromkeys([TRUE, NEVER, LATE, EARLY], 0)
leads, already_flagged, detected = [], 0, 0
for s, t_on, pos in zip(segs, T, has_pos):
    above = (p[s] >= thr).astype(int)
    fire = np.flatnonzero(np.convolve(above, np.ones(K, int))[: len(s)] == K)
    last, kept = -10**9, []
    for i in fire:
        if i - last >= COOL:
            kept.append(i); last = i
    mins = minute[s][kept]
    for m in mins:
        if t_on == 0: cats[NEVER] += 1
        elif t_on > 2880: cats[LATE] += 1
        elif t_on - m <= HORIZON: cats[TRUE] += 1
        else: cats[EARLY] += 1
    if pos and len(mins):
        d = t_on - mins
        ok = d[(d > 0) & (d <= HORIZON)]
        if len(ok):
            detected += 1; leads.append(ok.max())
            already_flagged += int((d > HORIZON).any())

total = sum(cats.values())
print(f"threshold {thr} | scores from {policy['model_run']}")
print(f"total alerts {total} over {hours:.0f} monitored hours\n")
for k, v in cats.items():
    print(f"  {k:50s} {v:5d}  ({v / total:5.1%})  = {v / (hours / 24):.3f} per 24 h")
L = np.array(leads) / 60
print(f"\ndetected events: {detected} of {int(has_pos.sum())}")
print(f"lead time (h) quartiles 25/50/75: {np.percentile(L, 25):.1f} / {np.percentile(L, 50):.1f} / {np.percentile(L, 75):.1f}")
print(f"share of detected events with lead >= 11 h: {(L >= 11).mean():.1%}")
print(f"detected events already flagged before the 12 h horizon opened: {already_flagged} ({already_flagged / detected:.1%})")
pat_never = int((T == 0).sum())
print(f"\npatients: {pat_never} never have an event, {int((T > 2880).sum())} have a late event, {int(has_pos.sum())} eligible events")
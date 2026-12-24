from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE, META = ROOT / "data" / "raw", ROOT / "data" / "live", ROOT / "data" / "metadata"
HORIZONS = {"target_sae_6h": 360, "target_sae_12h": 720, "target_sae_24h": 1440}

def check(name, ok, detail=""):
    print(f"   {'PASS' if ok else 'FAIL'}  {name} {detail}")
    return bool(ok)

audit = pd.read_csv(META / "audit.csv", dtype={"patient_id": "string"})
print("audit.csv columns:", list(audit.columns), "| rows:", len(audit))
print(audit.head(3).to_string(index=False))
onset_of = audit.set_index("patient_id")["onset_minute_or_zero"]
rows_of = audit.set_index("patient_id")["rows"]
split_of = audit.set_index("patient_id")["split"]

ok_all = True
for s in ["train", "validation", "test"]:
    df = pd.read_csv(RAW / f"synthetic_sae_{s}.csv", dtype={"patient_id": "string"})
    df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
    print(f"\n=== {s} ===")
    pats = df.groupby("patient_id")
    ok_all &= check("patients present in audit.csv", set(df.patient_id) <= set(onset_of.index))
    ok_all &= check("audit split label matches file", (split_of.loc[df.patient_id.unique()] == s).all(),
                    f"(labels: {sorted(set(split_of.loc[df.patient_id.unique()]))})")
    ok_all &= check("audit row counts match CSV", (pats.size() == rows_of.loc[pats.size().index]).all())

    onset = df.patient_id.map(onset_of)
    t = df.minutes_since_sepsis
    for col, h in HORIZONS.items():
        expected = ((onset > 0) & (t < onset) & (onset <= t + h)).astype(int)
        mism = int((expected != df[col]).sum())
        ok_all &= check(f"{col} equals t < onset <= t+{h}", mism == 0, f"(mismatching rows: {mism})")

    ev = pats["minutes_since_sepsis"].max()[lambda x: onset_of.loc[x.index] > 0]
    ev_onset = onset_of.loc[ev.index]
    ok_all &= check("no row at or after onset", (ev < ev_onset).all())
    ok_all &= check("no 1 -> 0 flip of 12h label inside a patient",
                    (df.groupby("patient_id")["target_sae_12h"].diff().fillna(0) >= 0).all())
    n_ev, n_pat = len(ev), df.patient_id.nunique()
    print(f"   info  patients with a simulated event: {n_ev}/{n_pat} ({n_ev / n_pat:.1%})")
    print(f"   info  onset minute (events): min {ev_onset.min()}, median {ev_onset.median():.0f}, max {ev_onset.max()}")
    ok_all &= check("no onset in first 12 h (onset >= 720)", ev_onset.min() >= 720)
    beyond = int((ev_onset > 2160).sum())
    print(f"   info  events with onset after the visible record limit (2160): {beyond}")
    last = pats["minutes_since_sepsis"].max()
    print("   LEAK  mean record length (rows) - events: "
          f"{(last.loc[ev.index] / 5).mean():.0f}, no event: {(last.drop(ev.index) / 5).mean():.0f}")

print("\n=== live replay patients vs audit ===")
for p in sorted(LIVE.glob("synthetic_live_*.csv")):
    live = pd.read_csv(p, dtype={"patient_id": "string"})
    pid = live.patient_id.iloc[0]
    T = int(onset_of.loc[pid])
    last_min = int(live.minutes_since_sepsis.max())
    print(f"   {pid}: onset {T or 'none'}, rows {len(live)}, last minute {last_min}")
    if T:
        ok_all &= check(f"{pid} replay ends before onset", last_min < T)
    if pid == "PT2403":
        label = lambda m: int(m < T <= m + 720)
        ok_all &= check("PT2403 12h label: 0 at 395, 1 at 400", (label(395), label(400)) == (0, 1))

print("\nOVERALL:", "ALL CHECKS PASSED" if ok_all else "SOMETHING FAILED, see above")
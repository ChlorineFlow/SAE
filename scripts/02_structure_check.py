from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE = ROOT / "data" / "raw", ROOT / "data" / "live"
SPLITS = ["train", "validation", "test"]
# documented: windows, positive 12h windows, patients with a positive window
EXPECTED = {"train": (599905, 81695, 698),
            "validation": (76634, 8738, 76),
            "test": (77322, 7880, 68)}
TARGETS = ["target_sae_6h", "target_sae_12h", "target_sae_24h"]

def check(name, ok, detail=""):
    print(f"   {'PASS' if ok else 'FAIL'}  {name} {detail}")
    return ok

ok_all = True
data, ids = {}, {}
for s in SPLITS:
    df = pd.read_csv(RAW / f"synthetic_sae_{s}.csv", dtype={"patient_id": "string"})
    df = df.sort_values(["patient_id", "minutes_since_sepsis"], kind="stable").reset_index(drop=True)
    data[s], ids[s] = df, set(df.patient_id)
    print(f"\n=== {s} ===")

    num = df.drop(columns="patient_id")
    ok_all &= check("no missing values", int(num.isna().sum().sum()) == 0)
    ok_all &= check("no infinite values", bool(np.isfinite(num.to_numpy(dtype="float64")).all()))
    dup = int(df.duplicated(["patient_id", "minutes_since_sepsis"]).sum())
    ok_all &= check("no duplicate patient+minute", dup == 0, f"(found {dup})")

    g = df.groupby("patient_id")["minutes_since_sepsis"]
    dt = g.diff()
    bad_gaps = int((dt.dropna() != 5).sum())
    ok_all &= check("every step is exactly 5 minutes", bad_gaps == 0, f"(irregular steps: {bad_gaps})")
    ok_all &= check("each patient starts at minute 5", bool((g.min() == 5).all()))
    ok_all &= check("max minute <= 2160", int(g.max().max()) <= 2160, f"(max {int(g.max().max())})")
    rows_per = df.groupby("patient_id").size()
    print(f"   info  rows per patient: min {rows_per.min()}, mean {rows_per.mean():.1f}, max {rows_per.max()}")

    # windows: position inside an unbroken run, eligible from the 72nd row on
    run_id = dt.ne(5).cumsum()
    pos = df.groupby(run_id).cumcount()
    elig = pos >= 71
    n_win = int(elig.sum())
    n_pos = int(df.loc[elig, "target_sae_12h"].sum())
    n_pos_pat = df.loc[elig & (df.target_sae_12h == 1), "patient_id"].nunique()
    exp_w, exp_p, exp_pp = EXPECTED[s]
    ok_all &= check("eligible windows", n_win == exp_w, f"({n_win}, expected {exp_w})")
    ok_all &= check("positive 12h windows", n_pos == exp_p, f"({n_pos}, expected {exp_p})")
    ok_all &= check("patients with a positive window", n_pos_pat == exp_pp, f"({n_pos_pat}, expected {exp_pp})")
    print(f"   info  positive rate among windows: {n_pos / n_win:.4f}")

    ok_all &= check("targets are 0/1", bool(df[TARGETS].isin([0, 1]).all().all()))
    ok_all &= check("6h <= 12h <= 24h",
                    bool(((df.target_sae_6h <= df.target_sae_12h) & (df.target_sae_12h <= df.target_sae_24h)).all()))

print("\n=== across files ===")
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    ok_all &= check(f"no patient overlap {a}/{b}", len(ids[a] & ids[b]) == 0)

live_ids = set()
for p in sorted(LIVE.glob("synthetic_live_*.csv")):
    live_ids |= set(pd.read_csv(p, usecols=["patient_id"], dtype="string").patient_id)
print("   info  live patients:", sorted(live_ids))
ok_all &= check("live patients not in any split", not (live_ids & set().union(*ids.values())))

all_df = pd.read_csv(RAW / "synthetic_sae_all.csv", dtype={"patient_id": "string"})
ok_all &= check("'all' rows = sum of splits", len(all_df) == sum(len(d) for d in data.values()),
                f"({len(all_df)})")
ok_all &= check("'all' patients = union of splits", set(all_df.patient_id) == set().union(*ids.values()))

print("\nOVERALL:", "ALL CHECKS PASSED" if ok_all else "SOMETHING FAILED, see above")
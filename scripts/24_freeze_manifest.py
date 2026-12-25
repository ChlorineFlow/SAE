import sys, json, hashlib, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# label, model, feature_set, hyperparameter filters, seed (None = any)
SEL = [
    ("M0_constant", "M0_constant", "none", {}, None),
    ("M1_28", "M1_logistic", "baseline28", {"C": 1.0}, None),
    ("M1_40", "M1_logistic", "extended40", {"C": 1.0}, None),
    ("M1_55_PRIMARY", "M1_logistic", "last+mean72_55", {"C": 1.0}, None),
    ("M2_28", "M2_random_forest", "baseline28", {}, None),
    ("M2_40", "M2_random_forest", "extended40", {}, None),
    ("M3_28_d4", "M3_xgboost", "baseline28", {"max_depth": 4}, None),
    ("M3_40_d3", "M3_xgboost", "extended40", {"max_depth": 3}, None),
    ("M3_55_d3", "M3_xgboost", "last+mean72_55", {"max_depth": 3}, None),
] + [(f"M4_lstm_seed{s}", "M4_lstm", "seq72x27+mapchange_h16_d50_wd01_f5", {}, s) for s in (17, 42, 73)] \
  + [(f"M5_cross_seed{s}", "M5_cross_attention", "cross_d16_cross", {}, s) for s in (17, 42, 73)] \
  + [(f"M5_nocross_seed{s}", "M5_cross_attention", "nocross_d16_nocross", {}, s) for s in (17, 42, 73)]

runs = {d.name: json.loads((d / "config.json").read_text())
        for d in (ROOT / "runs").iterdir() if (d / "config.json").exists()}

manifest, problems = {"models": {}}, False
for label, model, fs, hyp, seed in SEL:
    hits = [n for n, c in runs.items()
            if c["model"] == model and c["feature_set"] == fs
            and (seed is None or c["seed"] == seed)
            and all(c["hyperparameters"].get(k) == v for k, v in hyp.items())]
    if len(hits) != 1:
        print(f"PROBLEM {label}: {len(hits)} matching runs {hits}")
        problems = True
        continue
    d = ROOT / "runs" / hits[0]
    manifest["models"][label] = dict(
        run_id=hits[0], validation_metrics=json.loads((d / "metrics.json").read_text()),
        files={f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file()})
    print(f"ok  {label:22s} {hits[0]}")
if problems:
    sys.exit("fix the problems above before freezing")

manifest["preprocessor_sha256"] = sha(ROOT / "ml" / "artifacts" / "preprocessor.json")
manifest["alert_policy"] = json.loads((ROOT / "reports" / "alert_policy_validation.json").read_text())
manifest["data_sha256"] = {n: sha(ROOT / "data" / "raw" / f"synthetic_sae_{n}.csv")
                           for n in ("train", "validation", "test")}
manifest["data_sha256"]["audit.csv"] = sha(ROOT / "data" / "metadata" / "audit.csv")
git = lambda *a: subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()
manifest["git_head"] = git("rev-parse", "HEAD")
manifest["uncommitted_files_at_freeze"] = git("status", "--porcelain").splitlines()
(ROOT / "reports" / "freeze_manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"\nfrozen {len(manifest['models'])} runs at commit {manifest['git_head'][:7]}; "
      f"uncommitted files: {len(manifest['uncommitted_files_at_freeze'])}")
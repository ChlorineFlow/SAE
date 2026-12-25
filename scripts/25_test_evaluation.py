"""Test-set evaluation, run once. Stage 1 uses validation data only."""
import sys, json, hashlib, argparse, subprocess, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, joblib, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
from xgboost import XGBClassifier
from ml import data as D, features as F
from ml.preprocess import Preprocessor
from ml.torch_data import load_split
from ml.train import predict as nn_predict
from ml.models.lstm import LSTMClassifier
from ml.models.cross_attention import CrossAttentionNet
from ml.models.logistic import predict_json

cli = argparse.ArgumentParser()
cli.add_argument("--check-only", action="store_true")
cli.add_argument("--rerun", action="store_true", help="only to fix a bug; report before and after")
args = cli.parse_args()
torch.set_num_threads(4)

OUT = ROOT / "reports" / "test"
RESULTS = ROOT / "reports" / "test_results.csv"
if not args.check_only and RESULTS.exists() and not args.rerun:
    sys.exit("Test results already exist. The freeze says: evaluate once. Use --rerun only to fix a bug.")

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---- integrity: everything must still match the freeze ----
if subprocess.check_output(["git", "-C", str(ROOT), "tag", "--list", "freeze-v1"], text=True).strip() != "freeze-v1":
    sys.exit("git tag freeze-v1 not found")
man = json.loads((ROOT / "reports" / "freeze_manifest.json").read_text())
LABELS = list(man["models"])
bad = []
for label, info in man["models"].items():
    for fname, h in info["files"].items():
        if sha(ROOT / "runs" / info["run_id"] / fname) != h:
            bad.append(f"{label}/{fname}")
if sha(ROOT / "ml" / "artifacts" / "preprocessor.json") != man["preprocessor_sha256"]:
    bad.append("preprocessor.json")
for n in ("train", "validation", "test"):
    if sha(ROOT / "data" / "raw" / f"synthetic_sae_{n}.csv") != man["data_sha256"][n]:
        bad.append(f"data {n}")
if sha(ROOT / "data" / "metadata" / "audit.csv") != man["data_sha256"]["audit.csv"]:
    bad.append("audit.csv")
if bad:
    sys.exit(f"Files differ from the freeze: {bad}")
print(f"integrity: {len(LABELS)} runs, preprocessor and data match the freeze\n")

pre = Preprocessor.load(ROOT / "ml" / "artifacts" / "preprocessor.json")

def build(split):
    df = D.load_csv(ROOT / "data" / "raw" / f"synthetic_sae_{split}.csv")
    X, ends, delta, y = D.to_arrays(df)
    T40 = pre.tabular(X, ends, delta, F.engineered_for_endpoints(X, ends))
    mean = pre.seq(F.window_mean_for_endpoints(X, ends))
    T55 = np.hstack([pre.seq(X[ends]), pre.delta(delta)[:, None], mean]).astype("float32")
    win = load_split(ROOT, split, pre)
    assert (win.y == y).all() and (win.ends == ends).all()
    return dict(y=y, T40=T40, T55=T55, win=win, pid=df.patient_id.to_numpy()[ends],
                minute=df.minutes_since_sepsis.to_numpy()[ends],
                sed=df.sedation_level_sim_0_3.to_numpy()[ends])

def score(label, d):
    run = ROOT / "runs" / man["models"][label]["run_id"]
    cfg = json.loads((run / "config.json").read_text())
    cols = {"baseline28": d["T40"][:, :28], "extended40": d["T40"],
            "last+mean72_55": d["T55"]}.get(cfg["feature_set"])
    if label == "M0_constant":
        return np.full(len(d["y"]), cfg["hyperparameters"]["rate"])
    if label.startswith("M1"):
        return predict_json(run / "model_coefficients.json", cols)
    if label.startswith("M2"):
        return joblib.load(run / "model.joblib").predict_proba(cols)[:, 1]
    if label.startswith("M3"):
        m = XGBClassifier(); m.load_model(str(run / "model.json"))
        best = cfg["hyperparameters"]["best_iteration"]
        return m.predict_proba(cols, iteration_range=(0, best + 1))[:, 1]
    mcfg = json.loads((run / "model_config.json").read_text())
    net = LSTMClassifier(**mcfg) if label.startswith("M4") else CrossAttentionNet(**mcfg)
    net.load_state_dict(torch.load(run / "model_state_dict.pth", weights_only=True))
    return nn_predict(net, d["win"])

# ---- fast bootstrap AP: whole-patient resampling as integer weights on windows ----
def prep(y, p, codes):
    o = np.argsort(-p, kind="stable")
    ps = p[o]
    group_end = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])      # last window of each distinct score
    return y[o].astype(float), codes[o], group_end

def wap(ys, cs, ge, counts):
    """Weighted average precision with tied scores treated as one threshold (same as sklearn)."""
    w = counts[cs]; wy = w * ys
    cw, cwy = np.cumsum(w)[ge], np.cumsum(wy)[ge]
    tp = np.diff(cwy, prepend=0.0)
    return float((tp * cwy / np.maximum(cw, 1)).sum() / cwy[-1])

def bootstrap(d, P, B=1000, seed=2026):
    codes, uniq = pd.factorize(d["pid"])
    rng = np.random.default_rng(seed)
    S = {k: prep(d["y"], p, codes) for k, p in P.items()}
    out = {k: np.empty(B) for k in P}
    for b in range(B):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        for k, (ys, cs, ge) in S.items():
            out[k][b] = wap(ys, cs, ge, counts)
    return out

# ================= STAGE 1: validation data only =================
print("STAGE 1 (validation data only): scoring code vs stored validation predictions")
val = build("validation")
cv, uv = pd.factorize(val["pid"])
ok = True
for label in LABELS:
    stored = np.load(ROOT / "runs" / man["models"][label]["run_id"] / "predictions.npz")
    assert (stored["y"] == val["y"]).all()
    diff = float(np.abs(score(label, val) - stored["p"]).max())
    wdiff = 0.0
    if label != "M0_constant":
        ys, cs, ge = prep(val["y"], stored["p"], cv)
        wdiff = abs(wap(ys, cs, ge, np.ones(len(uv))) - average_precision_score(val["y"], stored["p"]))
    good = diff < 1e-4 and wdiff < 1e-3
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'} {label:22s} max score difference {diff:.1e}   bootstrap-AP check {wdiff:.1e}")
if not ok:
    sys.exit("Stage 1 failed. Test data was NOT touched. Send me this output.")
print("Stage 1 passed. Test data not touched.")
if args.check_only:
    sys.exit(0)

# ================= STAGE 2: test set, once =================
print("\nSTAGE 2: test set")
(OUT / "predictions").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
test = build("test")
y = test["y"]
P = {}
for label in LABELS:
    P[label] = score(label, test)
    np.savez_compressed(OUT / "predictions" / f"{label}.npz", y=y, p=P[label])
print(f"test windows {len(y)}, positives {int(y.sum())}, prevalence {y.mean():.4f}, patients {len(pd.unique(test['pid']))}\n")

rows = [dict(label=l, run_id=man["models"][l]["run_id"], test_ap=average_precision_score(y, P[l]),
             test_auroc=roc_auc_score(y, P[l]), test_brier=brier_score_loss(y, P[l]),
             val_ap=man["models"][l]["validation_metrics"]["val_ap"]) for l in LABELS]
res = pd.DataFrame(rows).set_index("label")
BS = bootstrap(test, {k: v for k, v in P.items() if k != "M0_constant"})
res["ap_lo"] = [np.percentile(BS[l], 2.5) if l in BS else np.nan for l in res.index]
res["ap_hi"] = [np.percentile(BS[l], 97.5) if l in BS else np.nan for l in res.index]
res["test_prevalence"] = y.mean()
res.reset_index().to_csv(RESULTS, index=False)

print(f"{'model':22s} {'test AP':>8s} {'95% interval (patients)':>24s} {'AUROC':>7s} {'Brier':>7s} {'val AP':>7s}")
for l, r in res.iterrows():
    ci = f"[{r.ap_lo:.3f}, {r.ap_hi:.3f}]" if l in BS else "-"
    print(f"{l:22s} {r.test_ap:8.4f} {ci:>24s} {r.test_auroc:7.4f} {r.test_brier:7.4f} {r.val_ap:7.4f}")

summary = {}
seeds = (17, 42, 73)
print("\nNeural models over 3 seeds (mean +- sd of test AP)")
for g, fmt in [("M4_lstm", "M4_lstm_seed{}"), ("M5 cross", "M5_cross_seed{}"), ("M5 no-cross", "M5_nocross_seed{}")]:
    v = np.array([res.loc[fmt.format(s), "test_ap"] for s in seeds])
    summary[g] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
    print(f"  {g:12s} {v.mean():.4f} +- {v.std(ddof=1):.4f}   seeds {np.round(v, 4)}")

prim = "M1_55_PRIMARY"
cross_b = np.mean([BS[f"M5_cross_seed{s}"] for s in seeds], axis=0)
nocross_b = np.mean([BS[f"M5_nocross_seed{s}"] for s in seeds], axis=0)
ap = res.test_ap
cross_pt = np.mean([ap[f"M5_cross_seed{s}"] for s in seeds]); nocross_pt = np.mean([ap[f"M5_nocross_seed{s}"] for s in seeds])
PAIRS = {"primary minus M1 (28 features)": (BS[prim] - BS["M1_28"], ap[prim] - ap["M1_28"]),
         "primary minus M5 cross-attention (3-seed mean)": (BS[prim] - cross_b, ap[prim] - cross_pt),
         "M5 cross minus M5 no-cross (3-seed mean)": (cross_b - nocross_b, cross_pt - nocross_pt)}
print("\nPaired differences in test AP (same resampled patients)")
summary["paired"] = {}
for name, (b, pt) in PAIRS.items():
    lo, hi = np.percentile(b, [2.5, 97.5])
    summary["paired"][name] = dict(point=float(pt), lo=float(lo), hi=float(hi), share_positive=float((b > 0).mean()))
    print(f"  {name:48s} {pt:+.4f}  [{lo:+.4f}, {hi:+.4f}]  draws > 0: {(b > 0).mean():.0%}")

# ---- event-level, frozen policy ----
policy = json.loads((ROOT / "reports" / "alert_policy_validation.json").read_text())
THR, K = policy["threshold"], policy["rule"]["consecutive"]
COOL, HORIZON = policy["rule"]["cooldown_minutes"] // 5, policy["rule"]["horizon_minutes"]
onset = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}) \
          .set_index("patient_id")["onset_minute_or_zero"]
pid, minute = test["pid"], test["minute"]
SEGS = np.split(np.arange(len(y)), np.flatnonzero(pid[1:] != pid[:-1]) + 1)
T = np.array([onset.loc[pid[s[0]]] for s in SEGS])
HAS_POS = np.array([y[s].max() > 0 for s in SEGS])
HOURS = len(y) * 5 / 60

def run_policy(p, thr):
    c = dict(true=0, never=0, late=0, early=0); leads, det = [], 0
    for s, t_on, pos in zip(SEGS, T, HAS_POS):
        fire = np.flatnonzero(np.convolve((p[s] >= thr).astype(int), np.ones(K, int))[: len(s)] == K)
        last, kept = -10**9, []
        for i in fire:
            if i - last >= COOL:
                kept.append(i); last = i
        mins = minute[s][kept]
        for m in mins:
            if t_on == 0: c["never"] += 1
            elif t_on > 2880: c["late"] += 1
            elif 0 < t_on - m <= HORIZON: c["true"] += 1
            else: c["early"] += 1
        if pos and len(mins):
            d = t_on - mins; ok_ = d[(d > 0) & (d <= HORIZON)]
            if len(ok_):
                det += 1; leads.append(ok_.max())
    return c, det, np.array(leads) / 60

c, det, leads = run_policy(P[prim], THR)
n_alerts = sum(c.values()); days = HOURS / 24
ev = dict(threshold=THR, eligible_events=int(HAS_POS.sum()), detected=det, alerts=n_alerts, **c,
          false_per_24h_strict=(n_alerts - c["true"]) / days,
          false_per_24h_lenient=(c["never"] + c["late"]) / days, monitored_hours=HOURS,
          lead_quartiles_h=[float(np.percentile(leads, q)) for q in (25, 50, 75)] if len(leads) else None)
summary["event_level"] = ev
print(f"\nEvent level, frozen policy (threshold {THR}, {K} consecutive, {COOL * 5} min cooldown), primary model")
print(f"  eligible events {ev['eligible_events']}, detected {det} ({det / ev['eligible_events']:.1%}), monitored {HOURS:.0f} h")
print(f"  alerts {n_alerts}: true {c['true']}, never-event {c['never']}, late-event {c['late']}, >12 h early {c['early']}")
print(f"  false alerts per 24 h: strict {ev['false_per_24h_strict']:.3f}, lenient {ev['false_per_24h_lenient']:.3f}")
if len(leads):
    print(f"  lead time (h) quartiles 25/50/75: {ev['lead_quartiles_h'][0]:.1f} / {ev['lead_quartiles_h'][1]:.1f} / {ev['lead_quartiles_h'][2]:.1f}")
sweep = []
for t in np.arange(0.05, 0.951, 0.05):
    cc, dd, ll = run_policy(P[prim], t)
    sweep.append(dict(threshold=round(t, 2), alerts=sum(cc.values()), false_per_24h=(sum(cc.values()) - cc["true"]) / days,
                      detection_rate=dd / HAS_POS.sum(), median_lead_h=float(np.median(ll)) if len(ll) else np.nan))
sweep = pd.DataFrame(sweep)
sweep.to_csv(OUT / "alert_threshold_sweep_test_INFORMATIONAL.csv", index=False)

# ---- sensitivity analyses ----
print("\nSensitivity analyses (primary model unless stated)")
m720 = test["minute"] >= 720
sens = {"from_minute_720": {}}
for l in (prim, "M1_28"):
    sens["from_minute_720"][l] = dict(ap=float(average_precision_score(y[m720], P[l][m720])),
                                      auroc=float(roc_auc_score(y[m720], P[l][m720])))
sens["from_minute_720"]["prevalence"] = float(y[m720].mean())
print(f"  (a) endpoints at or after minute 720: {int(m720.sum())} windows, prevalence {y[m720].mean():.4f}, "
      f"primary AP {sens['from_minute_720'][prim]['ap']:.4f} AUROC {sens['from_minute_720'][prim]['auroc']:.4f}, "
      f"M1 28-feature AP {sens['from_minute_720']['M1_28']['ap']:.4f}")
dtr = D.load_csv(ROOT / "data" / "raw" / "synthetic_sae_train.csv")
etr = D.endpoint_positions(dtr)
bins = np.arange(355, 2216, 60)
rate = pd.Series(dtr[D.PRIMARY_TARGET].to_numpy()[etr]).groupby(pd.cut(dtr.minutes_since_sepsis.to_numpy()[etr], bins, labels=False)).mean()
t_score = pd.Series(pd.cut(minute, bins, labels=False)).map(rate).to_numpy(float)
sens["time_only"] = dict(ap=float(average_precision_score(y, t_score)), auroc=float(roc_auc_score(y, t_score)))
print(f"  (b) elapsed-time-only baseline (fitted on train): AP {sens['time_only']['ap']:.4f}, AUROC {sens['time_only']['auroc']:.4f} (prevalence {y.mean():.4f})")
sens["by_sedation"] = {}
print("  (c) primary model by latest sedation level:")
for lv in range(4):
    m = test["sed"] == lv
    pos = int(y[m].sum())
    r = dict(windows=int(m.sum()), positives=pos, prevalence=float(y[m].mean()) if m.any() else None)
    if pos > 0 and pos < m.sum():
        r.update(ap=float(average_precision_score(y[m], P[prim][m])), auroc=float(roc_auc_score(y[m], P[prim][m])))
    sens["by_sedation"][str(lv)] = r
    print(f"      level {lv}: {r['windows']} windows, {pos} positive, prevalence {r['prevalence'] if r['prevalence'] is None else round(r['prevalence'], 3)}"
          + (f", AP {r['ap']:.3f}, AUROC {r['auroc']:.3f}" if "ap" in r else ", too few positives for AP"))
summary["sensitivity"] = sens
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

# ---- figures ----
FIG = OUT / "figures"
fig, ax = plt.subplots(figsize=(7, 7)); yy = np.arange(len(LABELS))[::-1]
for yv, l in zip(yy, LABELS):
    col = "#c0392b" if l == prim else "#2874a6"
    if l in BS:
        ax.errorbar(res.loc[l, "test_ap"], yv, xerr=[[res.loc[l, "test_ap"] - res.loc[l, "ap_lo"]], [res.loc[l, "ap_hi"] - res.loc[l, "test_ap"]]],
                    fmt="o", color=col, capsize=2)
    else:
        ax.plot(res.loc[l, "test_ap"], yv, "o", color="gray")
ax.axvline(y.mean(), ls="--", color="gray"); ax.set_yticks(yy); ax.set_yticklabels(LABELS, fontsize=7)
ax.set(xlabel="test average precision (95% patient-level interval)", title="Test AP by model (dashed = prevalence)")
fig.tight_layout(); fig.savefig(FIG / "test_ap_by_model.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
for l in (prim, "M1_28", "M3_55_d3", "M4_lstm_seed42", "M5_cross_seed42", "M5_nocross_seed42"):
    pr, rc, _ = precision_recall_curve(y, P[l]); ax.plot(rc, pr, label=l, lw=1.2)
ax.axhline(y.mean(), ls="--", color="gray"); ax.set(xlabel="recall", ylabel="precision", title="Test precision-recall"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "test_pr_curves.png", dpi=150); plt.close(fig)

fr, mp = calibration_curve(y, P[prim], n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(4.8, 4.5)); ax.plot(mp, fr, "o-", color="#117a65"); ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set(xlabel="mean predicted score", ylabel="observed positive fraction", title=f"Primary model calibration (test)\nBrier {res.loc[prim, 'test_brier']:.3f}")
fig.tight_layout(); fig.savefig(FIG / "test_calibration_primary.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot(sweep.false_per_24h, sweep.detection_rate, "o-", color="#2874a6", ms=3)
chosen = sweep.iloc[(sweep.threshold - THR).abs().argmin()]
ax.plot(chosen.false_per_24h, chosen.detection_rate, "o", color="#c0392b", ms=8, label=f"frozen threshold {THR}")
ax.set(xlabel="false alerts per 24 monitored patient-hours (strict)", ylabel="share of eligible events detected",
       title="Test alert trade-off (informational)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "test_alert_tradeoff.png", dpi=150); plt.close(fig)
print("\nsaved: reports/test_results.csv, reports/test/summary.json, sweep CSV and 4 figures in reports/test/figures")
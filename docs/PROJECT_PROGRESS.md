# Project progress

## Phase 0 and 1 (dataset audit) - done
- Env: Python 3.13.2, numpy 2.5.5, pandas 3.1.2; folders ml/, backend/, frontend/, data/ (ignored by Git)
- Scripts 01-05 in scripts/ all passed: schema, 5-min spacing, window counts (599905/76634/77322),
  patient separation, value formulas, labels vs audit.csv, PT2403 MAP change +2.1
- Findings: record length leaks outcome; 99/15/13 event patients (onset > 2880) have no positive window;
  time-only baseline AP 0.128 vs prevalence 0.114, AUROC 0.546; no events before ~minute 725
- generate.py reviewed: hidden states s, b, a drive signals and hazard; ceiling on achievable AP

## Phase 2 EDA - done
- Patient groups (train): 1123 no event, 698 event with positive windows, 99 late event (no positive window)
- Positive windows per event patient: median 140 of max 144 -> effective n is ~698 patients
- Risk by ventilation 8.7/20.1%, vasopressor 8.8/24.6%, sedation 8.1 -> 31%; ventilation x sedation interaction
- Sedation/ventilation/vasopressor change within patients (90/56/57%) -> M5 latest-context design confounds LSTM vs Transformer; plan a matched variant
- Last-row logistic reference (val): AP 0.408, AUROC 0.827

## Phase 3 (features) - in progress
- ml/data.py: window builder, endpoint MAP change, 27-feature modality order (8 EEG, 3 ECG, 7 vitals, 9 context)
- ml/features.py: 12 causal engineered features (55-min span), live == batch verified
- tests: 8 passing (gap handling, no zero-fill, PT2403 +2.1, causality)
- Step 13 (val, logistic): 28 features AP 0.4077 / AUROC 0.8267; 40 features AP 0.4163 / AUROC 0.8297 (+0.009, within noise). Shared module reproduces Step 9 exactly.

## Phase 4 (preprocessing) - done
- ml/preprocess.py: train-only scaling, JSON artifact (ml/artifacts/preprocessor.json), flags unscaled
- Verified: non-binary |mean| <= 0.028, std 0.96-1.01; logistic AP 0.4163 / AUROC 0.8297 reproduces Step 13

## Phase 6 (Colab setup) - done
- Repo public; Drive: SAE_Project/sae_data.zip (train/val/test, live, audit); code cloned from GitHub each session
- Colab: Python 3.13.18, numpy 2.4.6, pandas 2.2.3, sklearn 1.6.1, CPU, 12 GB RAM; 8/8 tests pass (same as laptop)

## Phase 7 (baselines, local) - done
- All training moved from Colab to the laptop; each run saves config, metrics, figures in runs/<id>/; master table reports/experiment_results.csv
- Validation AP: M0 0.114 | M1 logistic 0.408 (28) / 0.416 (40) | M2 RF 0.385 / 0.391 | M3 XGB 0.407 (28, d4) / 0.411 (40, d3)
- Trees do not beat logistic; engineered features give no clear gain; XGB early-stops at 16-135 rounds (patient memorization suspected)
- M4 LSTM first attempt (lr 1e-3, full epochs): train loss 0.29 -> 0.09, val AP 0.317 -> 0.236 (best 0.317, AUROC 0.772): memorizes patients; smoke test with 117 steps reached AP 0.412, so peak is within the first epoch
- M4 LSTM regularized (hidden 16, dropout 0.5, wd 0.1, lr 3e-4, 5% checkpoints): best val AP 0.4100 / AUROC 0.8245 / Brier 0.0833 at checkpoint 13; smooth curve, mild decline after. Ties logistic and XGBoost. 2,898 params. History adds nothing measurable beyond the latest reading in this simulator. Selected LSTM config for seeds 17/42/73: h16_d50_wd01_f5.
- M5 pair, seed 42, d16/dropout 0.5/wd 0.1: with cross-attention AP 0.4241 / AUROC 0.8239 / Brier 0.0825 (13,313 params, ~46 s/checkpoint); without AP 0.4085 / 0.8231 / 0.0829 (8,865 params, ~21 s). AP gap 0.016 but AUROC/Brier equal; capacity confound (+50% params). Seeds 17 and 73 pending.

- M5 over seeds 17/42/73 (d16, dropout 0.5, wd 0.1): cross AP 0.4164/0.4241/0.4153 (mean 0.4186); no-cross 0.4211/0.4085/0.4192 (mean 0.4163). Mean gap +0.002, one seed in three favours cross. AUROC 0.825 vs 0.823, Brier 0.0842 vs 0.0830; cross costs ~2x time. RQ5: no measurable benefit. Seed-17 cross run had one 684 s checkpoint (laptop stall), so its logged time is inflated.
- All models within ~0.01 AP of 0.41-0.42 on validation; logistic best AUROC/Brier. Latest reading + MAP change carries nearly all signal in this simulator.

## Phase 12 ablations (validation, 28 baseline features, single run each)
- Single group, logistic AP: EEG 0.379, vitals 0.315, ECG 0.285, context 0.276 (prevalence 0.114). All 0.408.
- Remove one (logistic / XGB): EEG -0.082 / -0.108; vitals -0.009 / -0.002; ECG -0.003 / +0.007; context +0.007 / -0.009.
- EEG dominates (generator builds it as a readout of the brain state); ECG redundant with vitals (mean RR = 60000/HR); context adds nothing detectable. Differences <0.01 are noise. No groups dropped.

- Window-length sensitivity (logistic, val): AP 0.4076 (last row) -> 0.4132 (1 h mean) -> 0.4287 (4 h) -> 0.4303 (6 h mean) -> 0.4318 (last + 6 h mean); AUROC 0.827 -> 0.837, Brier 0.0827 -> 0.0808. Monotone gain from averaging (denoising of slow hidden states); trend term adds ~0.001-0.003. Corrects the earlier claim that history adds nothing: true for LSTM/Transformer (overfit), not for a simple 6 h mean.
- tests: 9 passed locally
- Paired patient-level bootstrap (1000 draws, val): 6 h mean vs latest row +0.022 AP [-0.005, +0.051]; latest + 6 h mean vs latest +0.024 [+0.004, +0.045]; trend term +0.002 [-0.012, +0.017]. Gain from averaging likely real but small; chosen post hoc on validation, so only the frozen test can confirm. Proposed 55-feature set (27 latest + MAP change + 27 six-hour means).
- 55-feature set (27 latest + MAP change + 27 six-hour means), val: logistic AP 0.4318 / AUROC 0.8369 / Brier 0.0808 (reproduces window-length result); XGBoost AP 0.428 (d3) / 0.419 (d4), AUROC ~0.823, Brier ~0.09, best iteration 8-11 (patient memorization). Logistic on 55 features is the leading candidate. Chosen post hoc on validation; test must confirm.
- tests: 10 passed
- Alert evaluation (validation, logistic 55 features C=1, rule: 3 consecutive scores >= threshold, 60 min cooldown; true alert = onset 5-720 min later): threshold 0.40 chosen (<=1 false alert/24 h, best window F1): 34/76 eligible events detected (44.7%), median lead 8.5 h, 0.74 false alerts per 24 monitored patient-hours. Threshold 0.20: 79% detected at 3.4 false/24 h. Threshold chosen on validation, so optimistic; lead capped at 12 h by definition.
- Alert breakdown at threshold 0.40 (validation): 232 true alerts, 62 in never-event patients, 13 in late-event patients, 122 in eligible-event patients more than 12 h early; 47% of detected events were already flagged before the 12 h horizon (model separates high-risk patients). Freeze v1 written and tagged (docs/FREEZE.md, reports/freeze_manifest.json, tag freeze-v1): 18 runs hashed, primary model M1 logistic with 55 features.
- Test evaluation stage 1 (validation only) caught a tie-handling error in the fast bootstrap AP (XGBoost 55-feature model, 12 trees, many tied scores; 2e-3 off vs sklearn). Scoring code was correct (score difference 0). Bootstrap AP made tie-aware; test data not touched; freeze unaffected.

## Test evaluation (once, under freeze-v1; tag test-eval-v1)
- Prevalence 0.1019 (68 positive patients). Test AP: constant 0.102; M1 28 feat 0.364; M1 55 feat (primary) 0.360 [0.271, 0.478], AUROC 0.816, Brier 0.0780; XGB 40 feat 0.368; LSTM 3-seed 0.326 +- 0.013; M5 cross 0.336 +- 0.017; M5 no-cross 0.352 +- 0.002.
- Paired AP differences (patient-level bootstrap): primary vs 28 features -0.004 [-0.017, +0.016] (55-feature post-hoc choice NOT confirmed); cross minus no-cross -0.016 [-0.041, +0.010]; primary vs cross +0.024 [-0.005, +0.064].
- Event level (frozen policy): 26/68 detected (38.2%), median lead 8.2 h, false alerts 0.69 per 24 h strict / 0.38 lenient.
- Sensitivity: from minute 720 AP 0.356; time-only AP 0.121 / AUROC 0.557; AUROC within sedation levels 0-2 about 0.77-0.78.
- Stage 1 of the evaluation script caught a tie-handling error in the fast bootstrap AP before the test set was touched; fixed, freeze unaffected.

## Final model export (tag freeze-v1 model)
- final_model/: M1 logistic 55 features, preprocessor, alert policy (0.40, 3 in a row, 60 min cooldown), metadata, PT2403 reference scores. ml/inference.py StreamingScorer (numpy only).
- Parity: streaming == offline (max diff 1.2e-7 over 3074 validation windows; 26 alerts identical); 6 replay patients first score at minute 360; PT2403 MAP change +2.1; duplicates/out-of-order/non-finite rejected; gap restarts history.
- Replay alerts under the frozen policy: PT2401 4, PT2402 7, PT2403 0 (missed event), PT2404-06 0.

## Backend (FastAPI) - done
- backend/api.py: /health, /model/info, /patients, /readings, /patients/{id}/status, /history, /reset, /simulation/reset; one StreamingScorer per patient; 409 for duplicate/out-of-order readings; 422 for non-finite or missing fields; no score during warm-up; audit.csv never loaded by the backend.
- tests: 18 passed (8 API tests including PT2403 replay equal to offline reference)

## Dashboard (Streamlit) - done
- frontend/dashboard.py: replay through the API (start/pause/resume/skip warm-up/reset, 1-20 readings per second, patient switching), warm-up progress with no score until 72 readings, score trend with the alert threshold, 6 h signal panels, alerts, model info, synthetic-data banner; true outcome only read from audit.csv after the replay ends and the reveal box is ticked.
- Verified by running: PT2401 replay to ~31 h with scores below the threshold.

## Explainability (frozen logistic model, validation data only)
- Group permutation importance (AP drop from 0.4318): EEG 0.294, vitals 0.065, context 0.011, ECG 0.007. Blocks: six-hour means 0.184, latest values 0.157 (near-copies, both understated). Top feature: six-hour mean of EEG spectral entropy (coef -0.549).
- Sedation/ventilation means have negative coefficients (conditional on EEG: sedation explains part of the EEG slowing). Logistic log-odds split exactly: PT2401 example EEG +2.44, ECG -0.10, vitals +1.02, context -0.34, intercept -2.32 -> 0.70 -> score 0.668.
- Describes the model in a simulator where EEG is built as a readout of the outcome driver; not causal, not clinical.
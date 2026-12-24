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
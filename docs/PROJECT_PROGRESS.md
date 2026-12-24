# Project progress

## Phase 0 and 1 (dataset audit) - done
- Env: Python 3.13.2, numpy 2.5.5, pandas 3.1.2; folders ml/, backend/, frontend/, data/ (ignored by Git)
- Scripts 01-05 in scripts/ all passed: schema, 5-min spacing, window counts (599905/76634/77322),
  patient separation, value formulas, labels vs audit.csv, PT2403 MAP change +2.1
- Findings: record length leaks outcome; 99/15/13 event patients (onset > 2880) have no positive window;
  time-only baseline AP 0.128 vs prevalence 0.114, AUROC 0.546; no events before ~minute 725
- generate.py reviewed: hidden states s, b, a drive signals and hazard; ceiling on achievable AP

## Phase 2 (EDA, train only) - in progress
- EEG entropy/delta/alpha/coherence separate classes most (SMD 0.75-0.95); sedation confounds EEG
- Redundant pairs: RMSSD/SDNN 0.97, DBP/MAP 0.97, RR/HR -0.96
- Events differ from never-event patients at all times (level effect); drift toward onset is small
- Only 58% of events show falling entropy over last 6 h -> single-step trends are weak
- Step 9 last-row logistic reference (val): all 28 AP 0.408 / AUROC 0.827; EEG-only 0.379; ECG+vitals 0.323;
  context-only 0.276; MAP change adds ~0.001. Prevalence 0.114, time-only AP 0.128.
# Project progress

## Phase 0 and 1 (dataset audit) - done
- Env: Python 3.13.2, numpy 2.5.5, pandas 3.1.2; folders ml/, backend/, frontend/, data/ (ignored by Git)
- Scripts 01-05 in scripts/ all passed: schema, 5-min spacing, window counts (599905/76634/77322),
  patient separation, value formulas, labels vs audit.csv, PT2403 MAP change +2.1
- Findings: record length leaks outcome; 99/15/13 event patients (onset > 2880) have no positive window;
  time-only baseline AP 0.128 vs prevalence 0.114, AUROC 0.546; no events before ~minute 725
- generate.py reviewed: hidden states s, b, a drive signals and hazard; ceiling on achievable AP

## Next
- Phase 2: EDA on training data only
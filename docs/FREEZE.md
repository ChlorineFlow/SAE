# Freeze v1: decisions fixed before any test-set evaluation

Written 2026-12-25. Git tag: freeze-v1. Hashes of all models and data: reports/freeze_manifest.json.

## Test data status
- synthetic_sae_test.csv: 240 patients, 94,362 rows, 77,322 windows, 7,880 positive 12 h windows (68 patients).
- The file was read during the data audit (schema, ranges, label consistency with audit.csv, prevalence).
  No model, feature, hyperparameter, threshold or feature-set decision used it.

## Primary model (fixed)
- M1 logistic regression, 55 features: 27 latest values + endpoint MAP change + 27 six-hour means; C = 1.0;
  scaling fitted on train only (ml/artifacts/preprocessor.json).
- Rule: highest validation AP among the candidates; if within 0.01, prefer the simpler model.
  Validation AP 0.4318, against 0.428 (XGBoost, 55 features), 0.419 (M5 cross-attention, mean of 3 seeds),
  0.412 (LSTM, mean of 3 seeds).
- Disclosure: the 55-feature set and the 6 h averaging were chosen post hoc after window-length comparisons on
  validation. The test set is the first independent check of that choice.

## Models evaluated on test (one evaluation each, no tuning, no retraining)
M0 constant; M1 logistic with 28, 40 and 55 features; M2 random forest (28, 40); M3 XGBoost (28 d4, 40 d3, 55 d3);
M4 LSTM (hidden 16, seeds 17, 42, 73); M5 cross-attention and no-cross (d16, seeds 17, 42, 73).
Neural models use their best validation checkpoint. Exact runs: reports/freeze_manifest.json.

## Window-level metrics
- AP (primary), AUROC, Brier, calibration plot, constant-model AP as the reference.
- 95% intervals: patient-level bootstrap, 1000 draws, seed 2026.
- Paired differences: primary vs M1 28 features; primary vs M5 cross-attention; M5 cross minus no-cross.
- Neural models: mean and standard deviation over the 3 seeds.

## Event-level evaluation (policy fixed from validation)
- Threshold 0.40; alert after 3 consecutive scores >= threshold; 60 min cooldown.
- True alert: onset 5 to 720 min after the alert. Eligible event: patient with at least 1 positive window.
- Report: events detected, lead-time quartiles, false alerts per 24 monitored patient-hours (strict),
  a lenient version counting alerts in eligible-event patients as true (secondary), and the alert-type breakdown.
- A threshold sweep is shown for information only. The threshold is not re-selected on test.

## Sensitivity analyses
(a) endpoints at or after minute 720 only; (b) time-only baseline fitted on train; (c) AP within each sedation level.
Anything else is labelled exploratory.

## Rules
- Report everything, including results worse than validation.
- No retraining, tuning or threshold change after the test evaluation.
- If a bug is found afterwards: fix it, and report the result before and after.
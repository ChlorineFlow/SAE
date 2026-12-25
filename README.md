<div align="center">

# 🧠 Forecasting Simulated Sepsis-Associated Encephalopathy (SAE)

### A multimodal EEG + ECG + ICU time-series early-warning prototype, built and evaluated on synthetic data

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/Models-PyTorch%20%7C%20scikit--learn%20%7C%20XGBoost-EE4C2C)
![Data](https://img.shields.io/badge/Data-100%25%20synthetic-orange)
![Status](https://img.shields.io/badge/Status-research%20prototype-blue)

**Final-year B.Tech (CSE, AI & ML) major project, SRM Institute of Science and Technology, Kattankulathur**

*Team: add names here · Guide: add name here*

</div>

> ⚠️ **SYNTHETIC DATA. RESEARCH PROTOTYPE. NOT A MEDICAL DEVICE.**
> Every patient, signal and outcome in this project comes from a mathematical generator. Nothing here is a clinical
> result, and nothing here gives diagnosis, medication or treatment advice. All performance numbers describe how well
> models recover patterns *built into a simulator*.

---

## 📑 Table of contents

1. [What is this project?](#1-what-is-this-project)
2. [Results at a glance](#2-results-at-a-glance)
3. [Research questions and what we found](#3-research-questions-and-what-we-found)
4. [How one patient is analysed, step by step](#4-how-one-patient-is-analysed-step-by-step)
5. [The dataset in detail](#5-the-dataset-in-detail)
6. [Which features matter, and what influences what](#6-which-features-matter-and-what-influences-what)
7. [The prediction task and the features we build](#7-the-prediction-task-and-the-features-we-build)
8. [Models we trained](#8-models-we-trained)
9. [Results: validation and the final test](#9-results-validation-and-the-final-test)
10. [Which model is best?](#10-which-model-is-best)
11. [Ablations, history length and explainability](#11-ablations-history-length-and-explainability)
12. [The alert system and event-level results](#12-the-alert-system-and-event-level-results)
13. [Backend API and dashboard](#13-backend-api-and-dashboard)
14. [How to run it](#14-how-to-run-it)
15. [Reproducibility, safeguards and tests](#15-reproducibility-safeguards-and-tests)
16. [Repository layout and scripts](#16-repository-layout-and-scripts)
17. [Limitations and ethics](#17-limitations-and-ethics)
18. [Future work](#18-future-work)
19. [References](#19-references)

---

## 1. What is this project?

### The medical background in plain language

**Sepsis** is a life-threatening reaction to an infection that can damage organs. The brain can be affected too. This is
called **sepsis-associated encephalopathy (SAE)**: a patient becomes confused, less attentive, or unusually hard to wake.
In an intensive care unit (ICU) this is hard to judge, because sedation, ventilation, drugs, metabolic problems and other
neurological causes can all look similar.

An **EEG** (electroencephalogram) records the brain's electrical activity, an **ECG** records the heart's, and ICU monitors
record vital signs. Each source tells part of the story. A slow EEG could mean brain dysfunction, or it could simply mean the
patient was just sedated.

### What we built

A system that follows a simulated sepsis patient over time. **Every 5 minutes** it looks at the **previous 6 hours**
(72 readings) of EEG summaries, heart-rate-variability summaries, vital signs, laboratory values and treatment status, and
outputs a **simulated risk score**: *how likely is it that a first simulated SAE episode starts within the next 12 hours?*

A dashboard replays patient records one reading per second and shows the warm-up, the score, the alerts, an explanation of
each score and, at the end, whether the simulated event really happened.

### Why synthetic data?

Real synchronized EEG + ECG + ICU records with clinician-confirmed SAE onset times need ethics approval, institutional
access and de-identification. This project builds and tests the *whole pipeline* (data checks, features, models, honest
evaluation, live scoring) on a simulator first, so that it can later be pointed at approved clinical data.

### The central scientific question

> Can combining brain activity, heartbeat patterns and vital signs over a six-hour history improve the forecast of a
> simulated SAE onset, compared with a model that only sees the latest reading, and do more complex models help?

We treated every part of that as a question needing evidence, not as something to prove. **Some of the answers were
negative**, and they are reported here as they came out.

---

## 2. Results at a glance

| | |
|---|---|
| **Data** | SAE Synthetic Dataset V2: 2,400 modelling patients (split 1,920 / 240 / 240 by patient), 6 replay patients, 924,261 rows of 5-minute readings |
| **Task** | Every 5 min, use the last 72 readings to predict a first simulated SAE onset within 12 h (`target_sae_12h`) |
| **Frozen primary model** | Logistic regression on 55 inputs (latest values, endpoint MAP change, six-hour means), chosen on validation **before** the test set was evaluated |
| **Test average precision** | **0.360** (95% patient-level interval 0.271 to 0.478), against **0.102** for a no-skill model |
| **Test AUROC / Brier** | **0.816** / **0.0780** (no-skill: 0.500 / 0.0927) |
| **Alerts on test** | 26 of 68 eligible simulated events detected (38.2%), median lead time 8.2 h, 0.69 false alerts per 24 monitored patient-hours (0.38 if early alerts in later-event patients count as correct) |
| **Strongest signal group** | EEG (shuffling it cuts validation AP from 0.43 to about 0.14) |

### Headline findings (the honest version)

1. ✅ **Every model that learned anything reached roughly 3 to 3.6 times the no-skill average precision** on the held-out test patients.
2. ✅ **EEG is by far the most informative group.** Removing it costs about 0.08 AP in a refit, shuffling it costs about 0.29. ECG and clinical context add nothing detectable once EEG and vitals are present.
3. ❌ **Deep models did not beat simple ones.** Logistic regression and XGBoost were tied at the top. The LSTM and the cross-attention Transformer were nominally lower on test.
4. ❌ **Cross-attention gave no measurable benefit** over the identical network without it (test AP difference −0.016, interval −0.041 to +0.010), and it cost about twice the training time.
5. ⚠️ **Six hours of history helped on validation but that was not confirmed on test.** On validation, averaging six hours of readings raised logistic AP from 0.408 to 0.432. On test, the 55-input model scored 0.360 against 0.364 for the 28-input model (difference −0.004, interval −0.017 to +0.016).
6. ⚠️ **Accuracy is deliberately not the headline metric.** A model that always says "no event" is about 89.8% accurate on the test windows (86.4% on training) while detecting nothing. We use average precision, AUROC, calibration and event-level alert metrics.

---

## 3. Research questions and what we found

| # | Question | Status | Answer, with evidence |
|---|---|---|---|
| RQ1 | Does a six-hour history help forecast onset within 12 h? | 🟡 Not established | Validation: logistic AP 0.408 (latest row) → 0.432 (latest + 6 h mean), paired difference +0.024 [+0.004, +0.045]. Test: 55 vs 28 inputs −0.004 [−0.017, +0.016]. Sequence networks did no better than latest-row models. |
| RQ2 | Does combining EEG, ECG and vitals beat single groups? | 🟢 Yes, mostly EEG + vitals | EEG alone 0.379 AP, EEG + vitals 0.411, all four groups 0.408 (logistic, validation). ECG and context add nothing detectable. |
| RQ3 | Do engineered temporal features help? | 🔴 No clear gain | The 12 engineered features gave +0.009 (logistic), +0.005 (random forest), +0.004 (XGBoost) on validation. On test, logistic 28 vs 40 inputs: 0.3639 vs 0.3638. |
| RQ4 | Do deep models beat conventional ML here? | 🔴 No | Test AP: LSTM 0.326 ± 0.013, cross-attention 0.336 ± 0.017, no-cross 0.352 ± 0.002, against logistic 0.360 to 0.364 and XGBoost 0.359 to 0.368. |
| RQ5 | Does cross-attention beat simpler fusion? | 🔴 No measurable benefit | Same network with and without cross-attention, 3 seeds each. Validation +0.002; test −0.016 [−0.041, +0.010]. |
| RQ6 | Can the system score continuously on a sliding window? | 🟢 Yes | Streaming scorer, FastAPI service and dashboard. Streaming equals offline to 1.2e-7. |
| RQ7 | How much warning time? | 🟡 Within the simulation only | Test: median lead 8.2 h (quartiles 6.8 / 8.2 / 11.2), 38.2% of events detected, at 0.69 false alerts per 24 h. |
| RQ8 | Which features drive predictions? | 🟡 Partly | Done for the logistic model (coefficients, group permutation, per-score contributions). SHAP, Integrated Gradients and attention maps were **not** done. |
| RQ9 | Sensitivity to modalities, features and window length? | 🟡 Partly | Modality ablation (logistic and XGBoost), history length from 1 to 72 readings via means, and an early-endpoint check were done. Window length for LSTM and Transformer was **not** varied. |
| RQ10 | Export from Colab to a local machine with matching predictions? | 🔁 Replaced | We moved all training to the local laptop, so no export was needed. Instead we verified that the live streaming scorer reproduces offline scores. Colab was used only once, to check that the code and tests behave identically (8 of 8 tests passed). |

---

## 4. How one patient is analysed, step by step

```mermaid
flowchart LR
    A["Replay CSV row<br/>one per second = 5 simulated min"] --> B["FastAPI<br/>POST /readings"]
    B --> C["Validation<br/>schema, finite values,<br/>no duplicates / reversals"]
    C --> D["Per-patient buffer<br/>last 72 readings"]
    D -->|"fewer than 72"| W["Warm-up counter<br/>NO score shown"]
    D -->|"72 reached"| E["Feature builder<br/>latest values + MAP change<br/>+ six-hour means"]
    E --> F["Scale with TRAIN statistics"]
    F --> G["Logistic model<br/>score = sigmoid(w·x + b)"]
    G --> H["Alert rule<br/>3 scores in a row ≥ 0.40,<br/>1 h cooldown"]
    G --> X["Contribution by signal group"]
    H --> UI["Streamlit dashboard"]
    X --> UI
```

1. **A reading arrives.** One row = one patient at the end of a 5-minute interval, with 27 model inputs (EEG, ECG, vitals, context).
2. **Validation.** The backend rejects non-finite or missing fields (HTTP 422), and duplicate or out-of-order timestamps (HTTP 409). A gap in time restarts the history, because 72 readings must span exactly six hours.
3. **Warm-up.** Until 72 readings exist the dashboard shows a progress bar and **no score**. An empty history never appears as "zero risk".
4. **Features.** From the 72 readings we take the latest 27 values, one MAP change (`MAP now − MAP 60 min ago`) and the mean of each of the 27 signals over the window: 55 inputs in total.
5. **Scaling.** Each input is standardized with means and standard deviations learned **only from the training patients**.
6. **Score.** The logistic model combines the 55 inputs into a log-odds value, and the sigmoid turns it into a score between 0 and 1.
7. **Alert rule.** An alert fires after 3 consecutive scores at or above 0.40, and then stays quiet for at least 60 minutes.
8. **Explanation.** Because the model is logistic, each input's contribution to the log-odds is exactly `value × weight`. The dashboard adds them up by group (EEG, ECG, vitals, context).
9. **Outcome hidden.** The true simulated onset is read from `audit.csv` only after a replay finishes and the user ticks "Reveal". The backend never loads it.

### Worked example: PT2403 (a replay patient)

- Simulated onset at **minute 1,120** (18 h 40 min).
- At minute 395 the onset is 725 min away, so the 12-hour label is **0**. At minute 400 it is 720 min away, so the label becomes **1**. A label of 0 does *not* mean "healthy": it means no event inside that 12-hour horizon.
- First score appears at minute **360** (the 72nd reading). MAP at minute 300 is 81.9 and at minute 360 is 84.0, so the endpoint MAP change is **+2.1 mmHg**.
- Under the frozen alert policy PT2403 raises **no alert**, so this case is a **missed event**. The dashboard reveals that at the end.

### Worked example: how one score is explained (PT2401, minute 2,090)

| Group | Contribution to the log-odds |
|---|---|
| EEG | +2.44 |
| ECG | −0.10 |
| Vitals (with MAP change) | +1.02 |
| Clinical context | −0.34 |
| **Sum of groups** | **+3.02** |
| Intercept (baseline) | −2.32 |
| **Log-odds** | **+0.70** |
| **Score = sigmoid(0.70)** | **0.668** |

---

## 5. The dataset in detail

### 5.1 What one row means

One row = one simulated sepsis patient at the end of one 5-minute interval. Rows start at minute 5 after sepsis onset
and run in steps of 5 up to at most minute 2,160 (36 hours). The generator simulates follow-up up to hour 60 so that
events after the visible record can still define the 24-hour label.

### 5.2 Files and splits

The split is **by patient**, never by row. Neighbouring windows share 71 of 72 readings, so a row-wise split would let the
model "see" the test data during training.

| Split | Patients | Rows | Eligible 72-row windows | Positive 12 h windows | Prevalence | Patients with ≥1 positive window |
|---|---|---|---|---|---|---|
| Train | 1,920 | 736,225 | 599,905 | 81,695 | 13.62% | 698 |
| Validation | 240 | 93,674 | 76,634 | 8,738 | 11.40% | 76 |
| Test | 240 | 94,362 | 77,322 | 7,880 | 10.19% | 68 |
| Total | 2,400 | 924,261 | 753,861 | 98,313 | | 842 |

Other files: six replay patients `PT2401` to `PT2406` (30 columns, no targets), `audit.csv` (true onset times, used only for
checking and for the end-of-replay reveal), `counts.csv`, `ranges.csv`, `generate.py`, `replay.py`.

> `synthetic_sae_all.csv` is the union of the three splits. It is only for reconciliation and is never combined with them.

### 5.3 The patients

- **Age:** whole years 18 to 94 (generator centres on about 63 with spread 16). **Sex:** about 56% male. **Comorbidity count:** 0 to 4, more likely with age. These three never change within a patient.
- **Treatments change over time:** sedation changes within 89.9% of patients, mechanical ventilation within 55.6%, vasopressor use within 57.4%.
- **Events:** in training, 797 of 1,920 patients (41.5%) have a simulated event (validation 91 of 240, test 81 of 240). Of those, 698 / 76 / 68 have at least one positive 12-hour window. The rest (99 / 15 / 13) have onset after minute 2,880, so no 12-hour window in the visible record can reach them.
- **No events before about hour 12** (earliest onsets: minute 725, 730, 730), by construction.
- **Records stop just before onset.** Patients with an event average 315 rows, patients without one always have 432. Record length therefore leaks the outcome, and it is never used as an input.

### 5.4 All 33 columns

| Category | Columns | Count |
|---|---|---|
| Identifiers and time | `patient_id`, `minutes_since_sepsis` | 2 |
| Background and treatment | `age_years`, `sex_male`, `comorbidity_count`, `mechanical_ventilation`, `sedation_level_sim_0_3`, `vasopressor_exposure` | 6 |
| Vital signs | `heart_rate_bpm`, `sbp_mmhg`, `dbp_mmhg`, `spo2_pct`, `respiratory_rate_bpm`, `temperature_c` | 6 |
| Laboratory | `lactate_mmol_l`, `glucose_mg_dl`, `creatinine_mg_dl` | 3 |
| Simulated signal summaries | 7 EEG + 2 ECG (see below) | 9 |
| Same-row calculations | `eeg_alpha_delta_ratio`, `ecg_mean_rr_ms`, `map_mmhg` | 3 |
| Time-based | `map_change_1h_mmhg` (**not used**, see 5.6) | 1 |
| Outcome labels | `target_sae_6h`, `target_sae_12h`, `target_sae_24h` | 3 |

<details>
<summary><b>Click to open the full feature dictionary (27 model inputs)</b></summary>

Ranges describe this export only. They are **not** medical reference intervals.

| # | Column | Group | Meaning | Range in V2 | Notes |
|---|---|---|---|---|---|
| 1 | `eeg_delta_rel_power` | EEG | Share of power in slow delta activity | 0.051 – 0.912 | Rises with brain dysfunction and sedation |
| 2 | `eeg_theta_rel_power` | EEG | Share in theta band | 0.0447 – 0.6244 | Weak signal |
| 3 | `eeg_alpha_rel_power` | EEG | Share in alpha band | 0.0073 – 0.7395 | Falls with dysfunction and sedation |
| 4 | `eeg_beta_rel_power` | EEG | Share in beta band | 0.0166 – 0.5041 | Balance left so the four fractions sum to 1 |
| 5 | `eeg_alpha_delta_ratio` | EEG | alpha ÷ delta | 0.0083 – 12.651 | Derived, unitless |
| 6 | `eeg_burst_suppression_pct` | EEG | % of time with suppressed activity | 0 – 23.8 | Driven mainly by deep sedation |
| 7 | `eeg_spectral_entropy` | EEG | How spread out the power is across frequencies | 0.19 – 0.99 | **Strongest single feature** |
| 8 | `eeg_mean_coherence` | EEG | Similarity of activity across sites | 0.05 – 0.92 | Falls with dysfunction |
| 9 | `ecg_mean_rr_ms` | ECG | Mean time between beats | 385.1 – 1428.6 ms | **= 60000 ÷ heart rate**, so redundant |
| 10 | `ecg_rmssd_ms` | ECG | Beat-to-beat variability (short term) | 4.3 – 130 ms | Falls with autonomic stress |
| 11 | `ecg_sdnn_ms` | ECG | Overall variability | 6 – 180 ms | Simulated from RMSSD (r = 0.97) |
| 12 | `heart_rate_bpm` | Vitals | Heart rate | 42 – 155.8 | |
| 13 | `sbp_mmhg` | Vitals | Systolic pressure | 69.6 – 160 | |
| 14 | `dbp_mmhg` | Vitals | Diastolic pressure | 26.1 – 113 | |
| 15 | `map_mmhg` | Vitals | Mean arterial pressure | 48 – 123 | **= (SBP + 2·DBP) ÷ 3**, so redundant |
| 16 | `spo2_pct` | Vitals | Oxygen saturation (98 means 98%) | 90.5 – 100 | |
| 17 | `respiratory_rate_bpm` | Vitals | Breaths per minute | 7 – 33.4 | |
| 18 | `temperature_c` | Vitals | Temperature | 35 – 39.26 °C | |
| 19 | `age_years` | Context | Age | 18 – 94 | Constant per patient |
| 20 | `sex_male` | Context | 1 male, 0 female | 0 / 1 | Constant per patient |
| 21 | `comorbidity_count` | Context | Coexisting conditions | 0 – 4 | Constant per patient |
| 22 | `mechanical_ventilation` | Context | Ventilator on (1) / off (0) | 0 / 1 | Changes over time |
| 23 | `sedation_level_sim_0_3` | Context | Invented sedation scale, 0 none to 3 deepest | 0 – 3 | **Not** a validated bedside scale |
| 24 | `vasopressor_exposure` | Context | Blood-pressure support on / off | 0 / 1 | |
| 25 | `lactate_mmol_l` | Context (lab) | Blood lactate | 0.4 – 12 | Carried value, refreshed every 4 h |
| 26 | `glucose_mg_dl` | Context (lab) | Blood glucose | 50 – 239 | Carried value, refreshed every 2 h |
| 27 | `creatinine_mg_dl` | Context (lab) | Creatinine | 0.35 – 7 | Carried value, refreshed every 12 h |

Plus one input calculated per prediction: **endpoint MAP change** = MAP now − MAP 60 minutes earlier (range −29.1 to +25.8 mmHg).

**Lab schedule.** Labs are not measured every 5 minutes: a value repeats until the generator refreshes it (glucose at minute 65 + 120k, lactate at 185 + 240k, creatinine at 665 + 720k). The same schedule applies to every patient. A new row does not mean a new blood sample.

</details>

### 5.5 What the dataset does *not* contain

No real patients, no raw EEG or ECG waveforms, no individual heartbeats or electrode recordings, no artefacts, no missing
values, and no clinician-confirmed diagnoses. EEG and ECG features are **numbers generated directly**, so electrode
placement, artefact removal or beat detection cannot be tested here.

### 5.6 The MAP-change correction

The CSV's own `map_change_1h_mmhg` was computed from one extra hour of readings that the generator removed before export, so
its first 12 values per patient cannot be reconstructed from the visible record (23,040 rows in training). We therefore:

1. keep the original files untouched and **ignore that column**,
2. use the other 27 signals as the sequence input, and
3. compute **one MAP change per prediction** as `map[-1] − map[-13]` from the 72 visible readings, in original units, before scaling.

We never fill the unavailable values with zero, never copy the endpoint value into earlier steps, and never use future data.
After minute 60 the stored column and our recomputation agree exactly (maximum difference 0.000), so nothing is lost.

### 5.7 Data audit results (all checks passed)

| Check | Result |
|---|---|
| Rows, patients and 33 columns in names and order for every file | ✅ match the documentation |
| Missing / infinite values, duplicate patient + minute pairs | ✅ none |
| Every step exactly 5 minutes, each patient starts at minute 5, maximum minute 2,160 | ✅ |
| Eligible windows, positive windows, positive patients (train / validation / test) | ✅ 599,905 / 76,634 / 77,322; 81,695 / 8,738 / 7,880; 698 / 76 / 68 |
| No patient shared between splits; live patients not in any split | ✅ |
| Binary flags, sedation in {0,1,2,3}, age/sex/comorbidity constant within patient | ✅ |
| EEG fractions sum to 1, SBP > DBP, MAP = (SBP+2DBP)/3, ratio = alpha/delta, mean RR = 60000/HR | ✅ |
| Labs change only on the documented refresh minutes | ✅ |
| All three labels equal `t < onset ≤ t + horizon` recomputed from `audit.csv` (0 mismatching rows) | ✅ |
| PT2403: MAP change at minute 360 = +2.1; label 0 at minute 395, 1 at minute 400 | ✅ |
| Elapsed-time-only shortcut: validation AP 0.128 (prevalence 0.114), AUROC 0.546; test AP 0.121, AUROC 0.557 | ✅ weak |

---

## 6. Which features matter, and what influences what

### 6.1 How the simulator is wired (from `generate.py`)

Three **hidden** quantities drive everything. The models never see them, they only see their noisy effects:

```mermaid
flowchart TD
    AGE["Age, comorbidity count"] --> S
    S["s : hidden illness severity<br/>(drifts slowly over time)"] --> B["b : hidden brain dysfunction"]
    AGE --> B
    S --> A["a : hidden autonomic stress"]
    B --> A
    S --> VENT["Mechanical ventilation"]
    S --> PRESS["Vasopressor use"]
    VENT --> SED["Sedation level"]
    S --> SED
    B --> EEG["EEG: delta, alpha, beta, theta,<br/>entropy, coherence, burst suppression"]
    SED --> EEG
    A --> HRV["HR, RMSSD, SDNN, mean RR"]
    S --> HRV
    SED --> HRV
    S --> VIT["MAP, SpO2, respiratory rate,<br/>temperature"]
    PRESS --> VIT
    VENT --> VIT
    SED --> VIT
    S --> LAB["Lactate, glucose, creatinine"]
    B --> H(("Event hazard"))
    A --> H
    S --> H
    AGE --> H
    H --> EVENT["First simulated SAE onset"]
```

The chance of an event at each 5-minute step is `0.00008 + 0.008 × sigmoid(1.8b + 0.7a + 0.35s + 0.2(comorbidities − 1) − 3.25)`,
and only after about hour 12. Even in the worst state, the chance of an event within 12 hours is only about 69%, so outcomes are
partly random and **no model can reach near-perfect scores**.

### 6.2 What influences what

| Feature | Mainly influenced by (in this generator) | Direction |
|---|---|---|
| EEG delta / alpha / beta fractions | Hidden brain state `b`, **sedation** | More delta, less alpha with higher `b` and more sedation |
| EEG spectral entropy and coherence | `b`, sedation | Both fall |
| EEG burst suppression | Sedation (mostly above level 1), `b` | Rises |
| Heart rate | Severity `s`, autonomic stress `a`, sedation | Up with `s` and `a`, down with sedation |
| RMSSD | `a`, `s` (down), sedation (slightly up) | Falls with stress |
| SDNN | RMSSD plus extra variation | Follows RMSSD |
| MAP, SBP, DBP | `s` (down), vasopressors (up), sedation (down) | |
| SpO₂ | `s` (down), ventilation (up) | |
| Respiratory rate | `s` (up), sedation (down) | |
| Temperature | `s` (up) | |
| Lactate, glucose, creatinine | `s` (creatinine also comorbidities) | Up with severity |
| Ventilation, vasopressors | `s` | More likely when severe |
| Sedation | Ventilation, `s` | Deeper if ventilated and ill |

**Exact (deterministic) relationships** that create redundancy: MAP = (SBP + 2·DBP)/3 · alpha/delta ratio = alpha ÷ delta ·
mean RR = 60000 ÷ heart rate · the four EEG fractions sum to 1 · pulse pressure = SBP − DBP.

**Measured correlations** (training windows): RMSSD ↔ SDNN 0.974, DBP ↔ MAP 0.971, mean RR ↔ heart rate −0.963,
alpha power ↔ alpha/delta ratio 0.880, SBP ↔ MAP 0.871.

> **Sedation is a confounder.** It slows the EEG *and* is linked to higher event rates (8.1%, 14.1%, 23.0%, 31.0% positive
> windows at sedation 0 to 3). So "slow EEG" can mean "sedated" as well as "worsening brain state", and a model has to read
> EEG together with sedation and the other signals.

### 6.3 Which features separate positive from negative windows (exploration on training data)

Standardized mean difference between windows that precede an event and those that do not:

| Feature | Difference | | Feature | Difference |
|---|---|---|---|---|
| EEG spectral entropy | −0.953 | | respiratory rate | +0.623 |
| EEG delta fraction | +0.885 | | mean RR | −0.618 |
| EEG alpha fraction | −0.798 | | vasopressor use | +0.618 |
| EEG coherence | −0.745 | | SpO₂ | −0.588 |
| heart rate | +0.701 | | temperature | +0.587 |
| burst suppression | +0.679 | | lactate | +0.585 |
| EEG beta fraction | −0.668 | | sex (least informative) | +0.064 |

Other observations:
- **Level matters more than trend.** Patients who later have an event differ from never-event patients all along, and drift only slowly toward onset. Only 58.2% of events show falling entropy over the last 6 hours, so a single short slope is a weak feature.
- **Treatments mark risk.** Positive-window rate: 8.7% without ventilation vs 20.1% with; 8.8% without vasopressors vs 24.6% with.
- **Positive windows come in blocks.** Event patients contribute a median of 140 positive windows (maximum 144), so the real sample size is about 698 training patients, not 81,695 windows.

<p align="center">
  <img src="reports/figures/smd_features.png" width="46%" alt="Standardized mean difference by feature">
  <img src="reports/figures/trajectories_before_onset.png" width="53%" alt="Signal trajectories before onset">
</p>

---

## 7. The prediction task and the features we build

### 7.1 Task definition

| Item | Choice |
|---|---|
| Unit of prediction | One patient at one time, using only readings up to that time |
| Observation window | 72 consecutive 5-minute readings (6 hours), stepping one reading at a time |
| First possible prediction | Minute 360 |
| Primary target | `target_sae_12h` on the window's last row: 1 if onset falls in (now, now + 720 min] |
| Secondary targets | 6 h and 24 h (defined, not modelled) |
| Output | A score from 0 to 1, called a *simulated risk score* (not a calibrated clinical probability) |

A window is valid only if all 72 rows belong to one patient with no time gap, so a gap starts a new run and windows never
cross patients. A 12-hour horizon does **not** mean 12 hours of warning: warning time is measured separately.

### 7.2 Feature sets

| Set | Inputs | What it is |
|---|---|---|
| **Sequence input** | 72 × 27 | The 27 signals in order: 8 EEG, 3 ECG, 7 vitals, 9 context |
| **Baseline (28)** | 28 | Latest 27 values + endpoint MAP change |
| **Extended (40)** | 40 | Baseline + 12 engineered features (below) |
| **Mean-72 (55)** | 55 | Baseline + the 6-hour mean of each of the 27 signals. Chosen **after** looking at validation results, so it is a post-hoc choice |

Every transformation is **causal** (uses only rows up to the prediction time) and **patient-specific**.

<details>
<summary><b>The 12 engineered features</b> (calculated over the last 12 readings = 55 minutes)</summary>

| Feature | Formula | Why |
|---|---|---|
| `hr_mean_12`, `hr_std_12` | mean, standard deviation of heart rate | Smooth the noise, measure variability |
| `map_mean_12`, `map_std_12` | same for MAP | Circulatory instability |
| `spo2_min_12` | minimum SpO₂ | Worst oxygenation |
| `adr_mean_12` | mean alpha/delta ratio | Smoothed EEG slowing |
| `entropy_change_12` | last − first spectral entropy | EEG trend (noisy) |
| `slow_fast_ratio` | (delta + theta) ÷ (alpha + beta) at the latest row | Balance of slow vs fast activity |
| `rmssd_mean_12`, `sdnn_mean_12` | mean RMSSD, mean SDNN | Smoothed variability |
| `shock_index` | heart rate ÷ SBP | Circulatory strain |
| `pulse_pressure` | SBP − DBP | Vascular state |

</details>

### 7.3 Preprocessing

Scaling means and standard deviations are fitted **only on the 1,920 training patients**, saved as JSON (portable across
library versions), and reused unchanged for validation, test and the live app. Binary flags stay 0/1. Tree models do not need
scaling, but share the same pipeline for simplicity.

---

## 8. Models we trained

All training ran **locally on a CPU laptop** (Intel Core i5-1155G7, 16 GB RAM, Windows 11, Python 3.13.2, PyTorch CPU build).
Each run saves its own folder in `runs/` (config with git commit and library versions, metrics, four figures, model) and
adds a row to `reports/experiment_results.csv`.

| ID | Model | Inputs | Main settings | Parameters |
|---|---|---|---|---|
| **M0** | Constant baseline | none | Predicts the training positive rate (0.1362) for every window | 0 |
| **M1** | Logistic regression | 28, 40, 55 | L2, scaled inputs, C ∈ {0.1, 1, 10} (results identical to 3 decimals, C = 1 used) | 29, 41, 56 |
| **M2** | Random forest | 28, 40 | 200 trees, depth 12, min leaf 20 | n/a |
| **M3** | XGBoost | 28, 40, 55 | lr 0.05, ≤ 500 trees, early stopping 30 rounds on validation AP, depth 3, 4 or 5, subsample 0.8 | n/a |
| **M4** | LSTM | 72 × 27 + MAP change | 1 layer, hidden 16, dropout 0.5, weight decay 0.1, lr 3e-4 (final); AdamW, BCE-with-logits, gradient clipping | 2,898 |
| **M5** | Cross-attention Transformer | EEG 72 × 8, cardiovascular 72 × 10, context 9, MAP change | d = 16, 4 heads, one self-attention block per stream, cross-attention both ways, mean pooling, dropout 0.5, weight decay 0.1 | 13,313 (49-wide fused vector) |
| **M5-nc** | Same network **without** cross-attention | same | streams encoded and pooled separately, then joined | 8,865 |

### How each model works (short)

- **Constant:** ignores the patient. It sets the floor: its average precision equals the prevalence.
- **Logistic regression:** gives each input a weight, adds them up, and applies a sigmoid. Transparent, fast, exactly explainable.
- **Random forest:** averages many decision trees trained on resamples of the data. Captures non-linear rules and interactions.
- **XGBoost:** adds small trees one after another, each correcting the previous ones' errors. Usually strong on tables.
- **LSTM:** reads the 72 readings in order and keeps a small memory (the hidden state) of what it has seen. The final memory plus the MAP change goes to a classifier.
- **Cross-attention Transformer:** two streams (EEG; ECG + vitals) are each encoded by self-attention. Then *EEG time steps ask questions of the cardiovascular steps and vice versa* ("which moments of the other signal matter for this moment?"). Pooled summaries are joined with a clinical-context embedding and the MAP change, then a small classifier outputs one logit.

### The training story (what we tried and what went wrong)

1. **First LSTM** (hidden 64, lr 1e-3): training loss fell from 0.29 to 0.09 while validation AP fell from 0.317 to 0.236. It **memorised patients**: windows from one patient are near-copies, and age, sex and lab values act as a fingerprint. Result AP 0.317, AUROC 0.772.
2. **Fix:** lower learning rate, much finer validation checks (every 5 to 10% of a pass over the data), then a **smaller, heavily regularised network** (hidden 16, dropout 0.5, weight decay 0.1). The curve became smooth and reached AP 0.41.
3. **Cross-attention, first attempt** (d = 32): peaked after about 70 training steps then declined (AP 0.423, Brier 0.0860, poor calibration). The regularised d = 16 version trained properly.
4. **Fair comparison for RQ5:** identical networks with and without cross-attention, seeds 17, 42 and 73, so a single lucky run could not decide it.

Timing: tabular models take 1 to 12 s (random forest about 100 to 140 s), the small LSTM about 1.5 min, M5 with cross-attention about 12 to 18 min and without about 6 min (one logged cross run includes a laptop stall).

---

## 9. Results: validation and the final test

### 9.1 Validation (used for all choices)

AP = average precision. Prevalence 0.114. Neural rows are means over 3 seeds. Neural and XGBoost numbers are **optimistic**, because their stopping point was chosen on this same data.

| Model | Inputs | Val AP | Val AUROC | Val Brier |
|---|---|---|---|---|
| M0 constant | – | 0.114 | 0.500 | 0.1015 |
| M1 logistic | 28 | 0.408 | 0.827 | 0.0827 |
| M1 logistic | 40 | 0.416 | 0.830 | 0.0823 |
| **M1 logistic** | **55** | **0.432** | **0.837** | **0.0808** |
| M2 random forest | 28 / 40 | 0.385 / 0.391 | 0.815 / 0.815 | 0.0844 |
| M3 XGBoost | 28 (depth 4) | 0.407 | 0.820 | 0.0833 |
| M3 XGBoost | 40 (depth 3) | 0.411 | 0.821 | 0.0831 |
| M3 XGBoost | 55 (depth 3) | 0.428 | 0.824 | 0.0891 |
| M4 LSTM (small, 3 seeds) | 72 × 27 | 0.412 | 0.823 | 0.0830 |
| M5 cross-attention (3 seeds) | streams | 0.419 | 0.825 | 0.0842 |
| M5 no cross-attention (3 seeds) | streams | 0.416 | 0.823 | 0.0830 |

### 9.2 Final test evaluation (run **once**, after freezing every decision)

Test set: 240 patients, 77,322 windows, 7,880 positive (prevalence **0.1019**), 68 patients with a positive window.
Intervals: 95%, resampling whole patients 1,000 times (seed 2026). Neural models use their best-validation checkpoint.

| Model | Test AP | 95% interval | Test AUROC | Test Brier | Validation AP |
|---|---|---|---|---|---|
| M0 constant | 0.102 | – | 0.500 | 0.0927 | 0.114 |
| M1 logistic, 28 inputs | 0.364 | [0.271, 0.476] | 0.809 | 0.0781 | 0.408 |
| M1 logistic, 40 inputs | 0.364 | [0.275, 0.481] | 0.809 | 0.0781 | 0.416 |
| **M1 logistic, 55 inputs (frozen primary)** | **0.360** | [0.271, 0.478] | **0.816** | 0.0780 | 0.432 |
| M2 random forest, 28 | 0.361 | [0.269, 0.468] | 0.802 | 0.0785 | 0.385 |
| M2 random forest, 40 | 0.360 | [0.268, 0.470] | 0.805 | 0.0785 | 0.391 |
| M3 XGBoost, 28 | 0.365 | [0.272, 0.472] | 0.808 | 0.0782 | 0.407 |
| M3 XGBoost, 40 | **0.368** | [0.276, 0.478] | 0.810 | 0.0780 | 0.411 |
| M3 XGBoost, 55 | 0.359 | [0.274, 0.469] | 0.805 | 0.0829 | 0.428 |
| M4 LSTM (3 seeds) | 0.326 ± 0.013 | seeds: 0.331, 0.336, 0.311 | about 0.800 | about 0.0807 | 0.412 |
| M5 cross-attention (3 seeds) | 0.336 ± 0.017 | seeds: 0.327, 0.356, 0.326 | about 0.805 | about 0.0808 | 0.419 |
| M5 no cross-attention (3 seeds) | 0.352 ± 0.002 | seeds: 0.354, 0.349, 0.351 | about 0.809 | about 0.0792 | 0.416 |

**Paired differences in test AP** (same resampled patients):

| Comparison | Difference | 95% interval | Share of draws > 0 |
|---|---|---|---|
| Frozen primary (55) minus logistic 28 | −0.004 | [−0.017, +0.016] | 45% |
| Frozen primary minus cross-attention (3-seed mean) | +0.024 | [−0.005, +0.064] | 95% |
| Cross-attention minus no cross-attention (3-seed mean) | −0.016 | [−0.041, +0.010] | 13% |

<p align="center">
  <img src="reports/test/figures/test_ap_by_model.png" width="48%" alt="Test AP by model with intervals">
  <img src="reports/test/figures/test_pr_curves.png" width="48%" alt="Test precision-recall curves">
</p>

### 9.3 Reading these numbers honestly

- **Validation overstated everything slightly.** Test prevalence is lower (0.102 vs 0.114), which alone lowers AP. Dividing by prevalence: the 28-input logistic model kept a lift of about 3.6 times the no-skill level on both sets, while the models tuned most on validation lost some (the 55-input logistic 3.8 → 3.5, M5 cross-attention 3.7 → 3.3, LSTM 3.6 → 3.2). That fits selection optimism, but it is not proof.
- **The intervals are wide** (about ±0.1) because only 68 test patients have a positive window. Differences below about 0.02 AP cannot be told apart from noise.
- **Different checks on the same data tell the same story:** the simple models are statistically tied.
- **Calibration:** Brier scores of 0.078 to 0.083 beat the constant model's 0.093 on test. Scores are *risk scores* and should not be read as clinical probabilities.

---

## 10. Which model is best?

| Question | Answer |
|---|---|
| **Which model did we pick, and why?** | **M1 logistic regression on 55 inputs.** The rule written down before testing: highest validation AP, and if models are within 0.01 AP, prefer the simpler one. It was also the fastest and exactly explainable. |
| **Which scored highest on test?** | Nominally XGBoost with 40 inputs (AP 0.368), but it is **not meaningfully** better than logistic regression (0.360 to 0.364). All linear and tree models lie within 0.01 AP, with overlapping intervals. |
| **Best ranking (AUROC)?** | The frozen primary model: 0.816. |
| **Did deep learning win?** | **No.** LSTM and cross-attention were lower on test and much more expensive. The most stable neural model was the no-cross-attention network (sd 0.002 across seeds). |
| **Did the proposed cross-attention Transformer win?** | **No.** It matched, but did not beat, its own ablation without cross-attention. |
| **Why did simple models win?** | In this simulator the hidden states drift slowly and the measurements are close to linear in them plus noise. A linear model is nearly the right shape. With only ~700 event patients and near-duplicate windows, flexible models overfit patients. |
| **Does this mean real patients behave the same way?** | No. This is a property of this generator. |

---

## 11. Ablations, history length and explainability

### 11.1 Which signal groups matter (validation AP, 28-input set, one run each)

| Inputs | Logistic | XGBoost |
|---|---|---|
| All four groups | 0.408 | 0.398 |
| EEG only | 0.379 | 0.344 |
| Vitals only | 0.315 | 0.303 |
| ECG only | 0.285 | 0.271 |
| Context only | 0.276 | 0.269 |
| EEG + vitals | **0.411** | 0.382 |
| EEG + ECG | 0.399 | 0.367 |
| ECG + vitals | 0.325 | 0.308 |
| **No EEG** | **0.326** | **0.290** |
| No ECG | 0.405 | 0.405 |
| No vitals | 0.399 | 0.396 |
| No clinical context | 0.415 | 0.389 |

- **EEG dominates.** Removing it is the only change clearly above noise (−0.08 to −0.11 AP). In this generator EEG is built as a direct readout of the brain state that drives the outcome, so this is a property of the simulator, not a clinical finding.
- **ECG adds nothing once vitals are present.** Mean RR is just 60000 ÷ heart rate, so ECG partly duplicates heart rate.
- **Context adds nothing detectable**, even though sedation matters. Its information is already carried by the other signals.
- Differences under about 0.01 are noise (one run per configuration, 76 positive validation patients). No group was dropped because of this table.

### 11.2 Does history length matter? (logistic regression, validation)

| Input | AP | AUROC | Brier |
|---|---|---|---|
| Latest reading only | 0.4076 | 0.8267 | 0.0827 |
| Mean of last 1 h | 0.4132 | 0.8296 | 0.0822 |
| Mean of last 2 h | 0.4178 | 0.8317 | 0.0819 |
| Mean of last 4 h | 0.4287 | 0.8334 | 0.0813 |
| Mean of last 6 h | 0.4303 | 0.8327 | 0.0812 |
| Latest + 6 h mean | **0.4318** | **0.8369** | **0.0808** |

The steady gain comes from **averaging away noise** around slowly drifting hidden states. A "now vs recent average" trend term added only +0.002 [−0.012, +0.017]. This looked like a real if modest gain on validation (paired difference +0.024 [+0.004, +0.045]) but **was not confirmed on test**, so treat it as a hypothesis.

### 11.3 Explainability of the frozen model (validation data)

<p align="center">
  <img src="reports/explainability/group_importance.png" width="48%" alt="Group permutation importance">
  <img src="reports/explainability/coefficients_top20.png" width="48%" alt="Largest standardized coefficients">
</p>

| Group shuffled | Drop in validation AP (baseline 0.4318) |
|---|---|
| **EEG** | **0.294** |
| Vitals (with MAP change) | 0.065 |
| Clinical context | 0.011 |
| ECG | 0.007 |
| Six-hour means (as a block) | 0.184 |
| Latest values (as a block) | 0.157 |

- The most important single input is the **six-hour mean of EEG spectral entropy** (standardized coefficient −0.549): lower entropy means a higher score.
- Sedation and ventilation means have **negative** coefficients even though both raise risk on their own. Given the EEG, higher sedation explains away part of the EEG slowing, which lowers the score. Never read a single coefficient alone, because correlated features can take opposite signs.
- Group shuffling is used because a latest value and its six-hour mean are near-copies: shuffling one alone understates its value.
- This describes the **model**, not the patients. Nothing here is causal.

### 11.4 Sensitivity analyses on the test set

| Analysis | Result |
|---|---|
| Only endpoints at or after minute 720 (60,042 windows) | AP 0.356 (prevalence 0.098), so the "no events in the first 12 h" rule does not drive the results |
| Elapsed time alone, fitted on training | AP 0.121, AUROC 0.557, so time is a weak shortcut |
| Within sedation level 0 / 1 / 2 | AUROC 0.784 / 0.768 / 0.768, lower than the overall 0.816: part of the overall ranking comes from sedation and treatment acting as risk markers |
| Sedation level 3 | 1,176 windows, too few patients to interpret |

---

## 12. The alert system and event-level results

A raw score is not a warning. Repeated scores flickering around a threshold would overwhelm a user, so alerts are measured
as events.

**Frozen alert rule (chosen on validation, never re-selected on test):** fire when 3 consecutive scores are at or above
**0.40**, then stay quiet for 60 minutes.

**Definitions (fixed before testing):**
- *True alert:* the simulated onset comes 5 to 720 minutes later. Anything else is a *false alert*, including alerts more than 12 h early.
- *Eligible event:* a patient with at least one positive 12 h window (events after minute 2,880 cannot be missed because they are out of reach).
- *Lead time:* onset minus the first true alert.
- *False alerts per 24 h:* strict count over all monitored patient time. A *lenient* version counts alerts in patients who later do have an event as correct.
- The threshold was the one with the best window-level F1 among those with at most 1 false alert per 24 h (blueprint rule, a project choice).

| | Validation | **Test (single run)** |
|---|---|---|
| Eligible events | 76 | 68 |
| Events detected | 34 (44.7%) | **26 (38.2%)** |
| Median lead time | 8.5 h | **8.2 h** (quartiles 6.8 / 8.2 / 11.2) |
| False alerts per 24 h, strict | 0.74 | **0.69** |
| False alerts per 24 h, lenient | n/a | **0.38** |
| Monitored time | 6,386 h | 6,444 h |
| Alerts | 429 | 356: 170 true, 59 in never-event patients, 43 in late-event patients, 84 more than 12 h early |

**What this means:**
- It is a steep trade-off. On validation, threshold 0.20 detected 79% of events at 3.4 false alerts per 24 h, while 0.50 detected 33% at 0.36.
- **Lead times are capped at 12 h by definition**, and about 47% of detected validation events were already flagged *before* the 12-hour horizon opened. The model mostly recognises **persistently high-risk patients**, not a sudden change.
- Most "false" alerts are in patients who do have an event, only earlier than 12 h, which is why the lenient rate is lower.
- 38% of simulated test patients have an event, far above real ICU rates, so these rates are **not hospital figures**.

<p align="center">
  <img src="reports/test/figures/test_alert_tradeoff.png" width="40%" alt="Alert trade-off on test">
  <img src="reports/test/figures/test_calibration_primary.png" width="38%" alt="Calibration of the primary model on test">
</p>

The six replay patients under the frozen policy: **PT2401** 4 alerts, **PT2402** 7 alerts, **PT2403** 0 alerts (a missed event),
**PT2404 to PT2406** 0 alerts each (no simulated event, no false alert). They were hand-picked for the demo and say nothing
about overall performance.

---

## 13. Backend API and dashboard

### FastAPI backend (`backend/api.py`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, number of patients, disclaimer |
| `GET /model/info` | Model description, alert policy, validation and test metrics |
| `POST /patients` | Create a patient (409 if it exists) |
| `POST /readings` | Add one reading, returns warm-up status or score + contributions + alert flag |
| `GET /patients/{id}/status` | Warm-up counter, latest score, alerts, latest reading, explanation |
| `GET /patients/{id}/history` | Score history |
| `POST /patients/{id}/reset`, `POST /simulation/reset` | Reset one patient or everything |

Design rules: one scorer and one 72-row buffer per patient; duplicates and reversed timestamps rejected (409); missing or
non-finite values rejected (422); a time gap restarts the history; no score before 72 readings; the backend never loads
`audit.csv`.

### Streamlit dashboard (`frontend/dashboard.py`)

- Synthetic-data banner always visible, model information in the sidebar.
- Controls: **Start / Resume, Pause, Skip warm-up, Reset patient**, speed 1 to 20 readings per second, patient switching (each patient keeps their own position).
- Warm-up progress bar, with "not available yet" instead of a score.
- Score trend with the alert threshold, alert markers, the last 6 hours of six key signals, a **"Why this score?"** chart (contribution by signal group), tables of patient, treatment, lab and vital values.
- Checks that dashboard and backend still agree (for example after a backend restart).
- At the end of a replay, a **Reveal** option shows the simulated onset, the timely alerts and lead time, or "Missed event".

---

## 14. How to run it

### 14.1 Run the demo (Windows PowerShell, developed on Python 3.13.2)

```powershell
git clone https://github.com/ChlorineFlow/SAE.git
cd SAE
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Terminal 1, the backend:

```powershell
python -m uvicorn backend.api:app --port 8000
```

Terminal 2 (activate the same environment first), the dashboard:

```powershell
python -m streamlit run frontend\dashboard.py
```

Open http://localhost:8501, pick a patient, press **Start / Resume**. Use **PT2403** to see a missed event, **PT2404** for a
patient with no event. Interactive API documentation is at http://127.0.0.1:8000/docs.

The repository includes the six replay files and `audit.csv`. The large training CSVs are not included, so two tests
that need them are skipped on a fresh clone.

### 14.2 Reproduce the experiments

1. Obtain `SAE_synthetic_v2.zip` (not in this repository) and put `synthetic_sae_train.csv`, `synthetic_sae_validation.csv`, `synthetic_sae_test.csv` into `data/raw/`, the six replay CSVs into `data/live/`, and `audit.csv` into `data/metadata/`.
2. Install the research environment: `python -m pip install -r requirements-research.txt` (for PyTorch use `--index-url https://download.pytorch.org/whl/cpu`).
3. Run the numbered scripts in `scripts/` in order (see section 16).

> ⚠️ Do **not** run `scripts/generate.py` inside the project folder: it writes new CSVs and `audit.csv` into the current directory. It is included for reading only.

---

## 15. Reproducibility, safeguards and tests

### Leakage safeguards

| Risk | Safeguard |
|---|---|
| Patient leakage | Supplied patient-wise splits, verified no overlap; windows never cross patients or time gaps |
| Outcome leakage | Labels, patient ID, elapsed time, record length and `audit.csv` are never model inputs |
| Future information | All features use only rows up to the prediction time; a test confirms rows older than the feature span cannot change the output |
| Scaling leakage | Scalers fitted on training patients only, saved as JSON |
| Tuning leakage | All choices made on validation; the test set was used once |
| Synthetic shortcuts | Elapsed-time baseline, evaluation from minute 720, and the lab refresh clock were examined |
| Stored MAP change | Ignored, recomputed per prediction from visible history |

### The freeze

Before any test evaluation we wrote `docs/FREEZE.md` (primary model, the list of models to evaluate, metrics, alert policy,
sensitivity analyses, rules) and `reports/freeze_manifest.json` (SHA-256 hashes of all 18 evaluated model runs, the
preprocessor, the data files and `audit.csv`), and tagged the commit `freeze-v1`. The evaluation script refuses to run on a
changed file and refuses to run twice without an explicit `--rerun` flag.

**A bug caught before the test set was touched:** stage 1 of the evaluation script re-scores *validation* data and compares
with stored predictions. It found a tie-handling error in our fast bootstrap AP (affecting an XGBoost model whose scores
have many ties). It was fixed with no test data read, and the freeze was unaffected.

### Live scoring matches offline scoring

- Streaming vs stored offline validation scores: max difference **1.2e-7** over 3,074 windows (10 patients), alert times identical (26 alerts).
- All six replay patients: first score at minute 360, differences about 1e-10; PT2403 MAP change +2.1.
- Duplicates, out-of-order readings, non-finite values and time gaps handled correctly.

### Tests

19 automated tests cover: feature lists and counts, window counts and gap handling, no window across patients, MAP-change
formula with no zero-filling, PT2403 +2.1, train window counts, causality and live-equals-batch feature code, six-hour means,
model output shapes, and the API (validation, duplicates, patient separation, gaps, reset, PT2403 replay equal to the offline
reference, no outcome in responses, contributions adding up to the score). Run with `python -m pytest tests -q`.

---

## 16. Repository layout and scripts

```
SAE/
├── backend/            FastAPI service (api.py)
├── frontend/           Streamlit dashboard (dashboard.py)
├── ml/                 data.py, features.py, preprocess.py, inference.py, evaluate.py, tracking.py,
│   ├── models/         torch_data.py, train.py; constant, logistic, random_forest, xgb_model, lstm, cross_attention
│   └── artifacts/      preprocessor.json (fitted on training patients)
├── final_model/        the frozen deployable package (JSON only): coefficients, preprocessor, alert policy, metadata
├── scripts/            numbered analysis scripts (below) + generate.py, replay.py from the dataset
├── runs/               one evidence folder per training run (config, metrics, figures)
├── reports/            results tables, figures, freeze manifest, test results, explainability
├── tests/              19 automated tests
├── docs/               PROJECT_PROGRESS.md (decisions log), FREEZE.md
└── data/               raw CSVs are local only; replay CSVs and audit.csv are included
```

<details>
<summary><b>All numbered scripts</b></summary>

| Script | Purpose |
|---|---|
| `01_load_check` to `05_shortcut_check` | Dataset audit: structure, 5-minute spacing, window counts, value formulas, labels vs `audit.csv`, time-only shortcut |
| `06_eda_basic`, `07_eda_trajectories`, `09_eda_patients` | Exploratory analysis on training data |
| `08_last_row_reference`, `10_engineered_reference` | First reference models |
| `11_fit_preprocessor` | Fit train-only scaler |
| `12_train_m0_m1`, `13_train_m2_m3` | Constant, logistic, random forest, XGBoost |
| `14_bench_torch` | CPU speed benchmark |
| `15_train_lstm`, `16_train_cross_attention` | Neural models (with `--no-cross` and `--ctx-in-seq` switches) |
| `17_seed_summary` | Mean and spread across seeds |
| `18_ablation`, `19_window_length`, `20_bootstrap_window` | Modality ablation, history length, paired bootstrap |
| `21_train_mean72` | 55-input models |
| `22_alert_eval`, `23_alert_breakdown` | Alert policy and breakdown on validation |
| `24_freeze_manifest` | Hash and freeze the evaluated models |
| `25_test_evaluation` | Single test evaluation (stage 1 check, then stage 2) |
| `26_export_and_parity` | Build `final_model/` and verify streaming parity |
| `27_explain` | Explainability |

</details>

Decisions, results and caveats are logged in `docs/PROJECT_PROGRESS.md`. Every run's evidence is in `runs/` and
`reports/experiment_results.csv`.

---

## 17. Limitations and ethics

- **Synthetic data from a generator in which EEG is built as a readout of the variable that drives the outcome.** "EEG matters" therefore shows the generator works as built, not that it holds in patients.
- No raw waveforms, artefacts, missing data or clinician-confirmed diagnoses; labs and the sedation scale are simplified and complete; labs follow a fixed refresh clock.
- No events in the first 12 hours, by construction; records stop just before onset (record length would leak the outcome).
- Event prevalence in the simulation (about 34 to 42% of patients) is far above real ICU rates.
- **Small effective sample:** about 700 event patients in training and 68 in test, so intervals are wide and small differences mean nothing.
- The 55-input feature set and the six-hour averaging were chosen after looking at validation results; **test did not confirm them**.
- The alert threshold was selected on validation; lead times are capped at 12 h by the definition of a true alert.
- Neural models were tuned lightly (a few configurations) on a CPU laptop; a larger search might change their ranking. We did not tune them to beat the simple models.
- SHAP, Integrated Gradients and attention analysis were not performed; explanations cover only the logistic model.
- Scores are simulated risk scores, not calibrated clinical probabilities.
- **Never** upload real patient data to third-party services or public repositories without institutional approval. Any real-data study needs ethics approval, de-identification, a clinician-defined SAE onset, and independent evaluation on a separate time period or hospital.
- Nothing here gives diagnosis, medication or treatment advice.

---

## 18. Future work

1. Obtain approved, de-identified EEG + ECG + ICU data with clinician-reviewed SAE onset, and define sedation and competing causes carefully.
2. Handle irregular sampling and missing data, and repeat the comparison on independent patients.
3. Replace summary features with real signal processing (artefact removal, spectral features, beat detection).
4. Add SHAP and Integrated Gradients, test window lengths for the sequence models, and run a wider neural-network search.
5. Evaluate calibration, alert burden and decision usefulness together with clinicians; follow TRIPOD+AI reporting.

---

## 19. References

*These come from the project's own context and blueprint documents. Verify each one against its source before citing it in a report. The published studies motivate the questions; they do not validate the simulated outcomes, thresholds or architecture.*

1. The spectrum of sepsis-associated encephalopathy: a clinical perspective. *Critical Care*, 2023. PubMed 37798769.
2. Automatic continuous EEG signal analysis for diagnosis of delirium in patients with sepsis. *Clinical Neurophysiology*, 2021. PubMed 34284242.
3. Heart rate variability as a marker and predictor of inflammation, nosocomial infection, and sepsis: a systematic review. PubMed 37651781.
4. Tsai et al. Multimodal Transformer for Unaligned Multimodal Language Sequences. *ACL*, 2019.
5. Collins et al. TRIPOD+AI statement. *BMJ*, 2024.

---

<div align="center">

**Synthetic data · research prototype · results describe a simulation only**

</div>
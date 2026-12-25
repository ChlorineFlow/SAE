# Simulated SAE early-warning prototype

**Synthetic data only. Research prototype. Not a medical device. No diagnosis, medication or treatment advice.**

A replay demo that forecasts, every five minutes, whether a first *simulated* episode of sepsis-associated
encephalopathy (SAE) will occur in the next 12 hours, using the previous six hours of simulated EEG, ECG,
vital-sign and clinical data. All patients, signals and outcomes come from a mathematical generator
(SAE Synthetic Dataset V2). Results describe that simulation and say nothing about real patients.

## Results on the simulated data (single frozen evaluation, tag `test-eval-v1`)

Primary model: logistic regression on 55 inputs (latest values, endpoint MAP change, six-hour means).

| Held-out test set (240 simulated patients) | |
|---|---|
| Average precision (prevalence 0.102) | 0.360, 95% patient-level interval 0.271 to 0.478 |
| AUROC / Brier score | 0.816 / 0.0780 |
| Alerts (3 scores at or above 0.40, 1 h cooldown): events detected | 26 of 68 |
| Median lead time of detected events | 8.2 h |
| False alerts per 24 monitored patient-hours (strict / lenient) | 0.69 / 0.38 |

Findings: simple models are statistically tied, cross-attention gave no measurable benefit over the
same network without it, and the benefit of six-hour averaging seen on validation was not confirmed on test.
Details: `docs/FREEZE.md`, `reports/test_results.csv`, `reports/test/summary.json`.

## Run the demo (Windows, Python 3.12 or newer)

```powershell
git clone https://github.com/ChlorineFlow/SAE.git
cd SAE
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python -m uvicorn backend.api:app --port 8000
```

In a second terminal (activate the same environment), run:

```powershell
python -m streamlit run frontend\dashboard.py
```

Open http://localhost:8501, choose a patient and press Start / Resume.
PT2401 to PT2403 have a simulated event, PT2404 to PT2406 do not. The true outcome is revealed only after a
replay finishes.

## Repository layout

- `ml/`: windowing, features, preprocessing, models, training and the streaming scorer (`inference.py`)
- `backend/`: FastAPI service; `frontend/`: Streamlit dashboard
- `final_model/`: the frozen model package (JSON only)
- `runs/`, `reports/`: evidence for every experiment (configs, metrics, figures, results tables)
- `scripts/`: numbered analysis scripts used to audit the data, train and evaluate
- `docs/PROJECT_PROGRESS.md`, `docs/FREEZE.md`: decisions and the pre-test freeze

## Reproducing the experiments

The training data (`SAE_synthetic_v2.zip`) is not in this repository. Place its CSVs in `data/raw/`
(`synthetic_sae_train.csv`, `synthetic_sae_validation.csv`, `synthetic_sae_test.csv`), install
`requirements-research.txt` (PyTorch CPU build: add `--index-url https://download.pytorch.org/whl/cpu`),
and run the scripts in order. Training was done on a CPU laptop.

## Limitations

Synthetic data from a generator in which EEG is built as a readout of the variable that drives the outcome,
no raw waveforms, no clinician-confirmed diagnoses, no sensor artefacts or missing data, and no events in the
first 12 hours by construction. The threshold was chosen on validation data. Independent evaluation on
approved, de-identified clinical data would be required before any clinical claim.
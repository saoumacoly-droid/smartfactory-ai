# SmartFactory AI
**Predictive maintenance | Machine learning portfolio project**

Prepared for Daniel Coly's data science and industrial AI portfolio.

SmartFactory AI scores simulated industrial sensor snapshots for potential equipment failure within the following 24 hours. It demonstrates an end-to-end workflow from data generation and exploratory analysis to model selection, evaluation and an interactive Streamlit application.

> **Demonstration only.** All equipment, measurements and outcomes are synthetic. No LG or other employer data is included. The system is not validated for actual machinery, safety decisions, or autonomous shutdowns.

## Business objective

Unplanned downtime can disrupt production. A maintenance team could use a validated risk-ranking model to prioritize inspection requests, subject to staffing, reliability and safety requirements. This prototype demonstrates that workflow without making claims about actual downtime reduction or savings.

## Results

The model was selected by validation average precision, and its review threshold was optimized on validation F2 (recall-weighted). The final test split contains 18 machines unseen in training and validation.

| Validation model | Average precision | ROC AUC |
|---|---:|---:|
| Prevalence baseline | 0.121 | 0.500 |
| Logistic regression (selected) | 0.601 | 0.895 |
| Random forest | 0.567 | 0.889 |

| Held-out test metric | Result |
|---|---:|
| ROC AUC | 0.891 |
| Average precision | 0.581 |
| Recall | 80.3% |
| Precision | 34.8% |
| F1 | 0.486 |
| F2 | 0.637 |
| Review threshold | 0.11894 |
| Flagged snapshots | 586 / 2,160 (27.1%) |

Of 254 simulated failures, 204 were flagged and 50 were missed. Another 382 non-failure snapshots were flagged. This is a deliberate recall/alert-volume tradeoff; roughly two-thirds of flags are false positives. Test prevalence is 11.8%, so average precision is more informative here than accuracy alone.

![Held-out precision–recall curve](artifacts/precision_recall.png)
![Held-out confusion matrix](artifacts/confusion_matrix.png)

## Dashboard

- **Fleet overview:** review flags, risk score chart, sortable machine table, and CSV export.
- **Single machine:** enter sensor readings and calculate a risk score.
- **Batch scoring:** upload a compatible CSV (template included in the app); inputs are validated.
- **Model performance:** held-out metrics, validation comparison, PR curve, confusion matrix and feature importance.
- **Project notes:** methodology, limitations and real-world deployment requirements.

## Quick start

Use Python 3.12 (tested); Python 3.11+ is required by scikit-learn 1.8. Run all commands from the project root after extracting the ZIP.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (use instead of source):
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).
The synthetic data and fitted model are included, so training is not necessary to launch the demo. Only load the joblib model from a trusted source; serialized Python models can execute code.

### Reproduce all artifacts

```bash
python -m src.data
python -m src.train
python -m src.eda
python -m unittest discover -s tests -v
```

Optional notebook: install JupyterLab with `python -m pip install jupyterlab`,
run `jupyter lab` from this directory, then open `notebooks/01_smartfactory_analysis.ipynb`.

## Data and modeling

- 10,800 fictional daily snapshots (90 machines × 120 readings).
- Three simulated machine types; seven numeric sensor/maintenance features.
- Target: binary synthetic failure in the subsequent 24 hours; overall prevalence 11.9%.
- The generator samples a stochastic outcome from risk factors and latent noise. There are no actual machine events or longitudinal degradation trajectories.
- Machine-grouped split: 54 training machines, 18 validation, 18 test. IDs, dates, and target are excluded from features.
- Preprocessing (scaling, one-hot encoding) is fit only on training data using sklearn pipelines.
- Baseline: prevalence-only classifier. Candidates: logistic regression and random forest.
- Validation: compare average precision; select an F2 threshold separately for each candidate. Test: score only the locked champion. No hyperparameter search is performed.
- Feature importance: permutation importance on held-out data, using average precision; it is not causal.
- EDA plots summarize the full synthetic dataset **after** training/selection and are descriptive rather than used for choosing features or thresholds.

## File map

```text
smartfactory-ai/
  app.py                 Streamlit dashboard
  requirements.txt       Tested package versions
  src/
    data.py              Deterministic synthetic data generator
    train.py             Split, preprocess, train, select, evaluate
    eda.py               Summary and visualizations
    predict.py           Input validation and scoring
  data/
    synthetic_factory.csv
    demo_snapshots.csv
    DATA_DICTIONARY.md
  artifacts/
    model.joblib         Fitted pipeline and selected threshold
    metrics.json         Validation and held-out test results
    feature_importance.csv
    eda_summary.json
    sensor_summary.csv
    *.png                Evaluation and EDA charts
  notebooks/
    01_smartfactory_analysis.ipynb
  tests/
    test_project.py
    test_dashboard.py
  PORTFOLIO.md            Upwork and GitHub presentation text
  .streamlit/config.toml
```

## Publishing on GitHub / Streamlit Community Cloud

1. Create a new GitHub repository (e.g. smartfactory-ai). Upload the extracted project contents, including the data and artifacts, not just the archive.
2. Verify that the README renders and no private production data or credentials are included.
3. If you choose to deploy, create a Streamlit Community Cloud app pointing to your repository and main file `app.py`. Use Python 3.12 where available.
4. Test the deployed app and add its actual URL to the GitHub README and your Upwork portfolio. No deployment is included in this ZIP.

## Production readiness

Before field use, acquire authorized machine sensor streams and reliable failure labels, define prediction windows and maintenance resets, validate chronologically and on other equipment/sites, assess calibration, compare missed-failure and false-alert costs, evaluate drift and sensor faults, and use qualified human review. This model's scores are not field-calibrated probabilities; treat them as ranking scores only. The dashboard cannot determine if a machine is safe.

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, Joblib, Streamlit, Jupyter-compatible notebook, unittest.

# 30-Day Hospital Readmission Tracking Tool

A privacy-safe public portfolio project demonstrating REDCap database design, longitudinal clinical data collection, healthcare quality analytics, and a synthetic readmission-risk model.

## Live application features

- Readmission dashboard with interactive filters
- Readmission rates by diagnosis and discharge disposition
- Comparisons by follow-up scheduling and medication reconciliation
- Educational synthetic risk estimator
- REDCap instrument and data-dictionary browser
- Downloadable synthetic dataset and cleaned REDCap data dictionary
- Transparent privacy and model limitations

## REDCap design

The system includes four instruments:

1. Demographics
2. Index Hospitalization and Clinical Abstraction
3. Discharge Planning and Risk Factors
4. 30-Day Follow-Up Outcome Survey

The design demonstrates calculated fields, validation, conditional branching, coded choices, and longitudinal follow-up.

## Privacy

This public version contains **no real patient information**. All patient-level records are synthetic and were created solely for education and portfolio demonstration.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Deploy `app.py` from this repository using Streamlit Community Cloud. Python 3.11 is recommended.

## Important limitation

The risk model was trained on synthetic data. It is not a validated clinical prediction tool and must not be used for patient care.

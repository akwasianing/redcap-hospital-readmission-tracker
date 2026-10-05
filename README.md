# 30-Day Hospital Readmission Tracking Tool

A privacy-safe portfolio project demonstrating REDCap-style database design, longitudinal clinical data collection, healthcare quality analytics, and an educational readmission-risk model through an interactive Streamlit application.

> All patient-level records in this repository are synthetic. The risk estimator is not validated for clinical use and must not be used for patient care.

## Problem

Hospital readmission monitoring requires structured information across admission, discharge planning, and post-discharge follow-up. This project models that workflow in a public, privacy-safe environment and provides dashboards for exploring 30-day outcomes.

## What I Built

- A REDCap-compatible data dictionary with four linked instruments
- A synthetic longitudinal dataset containing 1,200 fictional patient records
- Interactive filters and readmission-rate comparisons by diagnosis, service line, discharge disposition, and follow-up variables
- An educational logistic-regression estimator with preprocessing for numeric and categorical fields
- Downloadable data and transparent model, privacy, and intended-use notes

## REDCap Design

The data-collection design contains four instruments:

1. Demographics
2. Index Hospitalization and Clinical Abstraction
3. Discharge Planning and Risk Factors
4. 30-Day Follow-Up Outcome Survey

The data dictionary demonstrates coded choices, validation, calculated fields, conditional branching, and longitudinal follow-up structure.

## Application Workflow

```text
Demographics
      |
      v
Index hospitalization and clinical abstraction
      |
      v
Discharge planning and risk-factor capture
      |
      v
30-day follow-up outcome
      |
      +--> Quality dashboard
      +--> Educational risk estimator
      +--> REDCap design browser
```

## Modeling Approach

The Streamlit application trains a scikit-learn pipeline on the included synthetic data:

- Numeric features are standardized.
- Categorical features are one-hot encoded with unknown-category handling.
- A class-balanced logistic regression estimates the synthetic 30-day readmission outcome.
- A stratified 75/25 train-test split is used for the in-app demonstration.
- Accuracy, ROC-AUC, a confusion matrix, and classification metrics are displayed with the model notes.

The model is an educational example. Because both predictors and outcomes are synthetic, its metrics do not establish real-world clinical performance.

## Repository Structure

```text
.
├── app.py
├── data/
│   ├── redcap_data_dictionary_cleaned.csv
│   └── synthetic_readmission_data.csv
├── documentation/
│   ├── REDCap_Project_Use_Case.pdf
│   ├── project_metadata.json
│   └── recruiter_summary.md
├── requirements.txt
└── README.md
```

## Run Locally

Python 3.11 is recommended.

```bash
git clone https://github.com/akwasianing/redcap-hospital-readmission-tracker.git
cd redcap-hospital-readmission-tracker
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Application Sections

- **Project Overview:** workflow, dataset summary, and demonstrated skills
- **Readmission Dashboard:** interactive quality metrics and comparisons
- **Risk Estimator:** fictional patient input and educational model output
- **REDCap System Design:** instrument and data-dictionary browser
- **Data & Model Notes:** evaluation, privacy, and limitations

## Privacy and Responsible Use

- No real patient information is included.
- The public dataset was created solely for education and portfolio demonstration.
- The estimator is not a medical device or a validated prediction model.
- Outputs must not be used for diagnosis, treatment, resource allocation, or other clinical decisions.

## Limitations

- Synthetic data cannot reproduce the full complexity or bias patterns of clinical data.
- The model is trained when the app starts and is intended only to demonstrate a workflow.
- The project does not connect to a live REDCap server or electronic health record.
- External clinical validation and governance would be required before any operational use.

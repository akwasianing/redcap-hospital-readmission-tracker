
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "data" / "synthetic_readmission_data.csv"
DD_PATH = APP_DIR / "data" / "redcap_data_dictionary_cleaned.csv"

st.set_page_config(
    page_title="30-Day Readmission Tracker",
    page_icon="🏥",
    layout="wide",
)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["admission_date", "discharge_date", "survey_date"])
    dd = pd.read_csv(DD_PATH)
    return df, dd

@st.cache_resource
def build_model(df):
    features = [
        "age", "sex", "insurance_type", "living_situation", "service_line",
        "primary_diagnosis", "diabetes", "chf", "copd", "ckd",
        "prior_admissions_6mo", "ed_visits_6mo", "length_of_stay",
        "discharge_disposition", "medication_reconciliation_completed",
        "followup_scheduled", "transportation_access",
        "missed_medications", "symptoms_worsened"
    ]
    X = df[features]
    y = (df["readmitted_30d"] == "Yes").astype(int)

    numeric = [
        "age", "diabetes", "chf", "copd", "ckd", "prior_admissions_6mo",
        "ed_visits_6mo", "length_of_stay"
    ]
    categorical = [c for c in features if c not in numeric]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, pred),
        "report": classification_report(y_test, pred, output_dict=True),
        "n_test": len(y_test),
    }
    return pipeline, metrics, features

df, data_dictionary = load_data()
model, model_metrics, model_features = build_model(df)

st.title("🏥 30-Day Hospital Readmission Tracking Tool")
st.caption(
    "A public portfolio demonstration of REDCap system design, longitudinal follow-up, "
    "healthcare quality analytics, and synthetic-data modeling."
)

st.warning(
    "This application uses entirely synthetic patient records. The risk estimator is an "
    "educational demonstration and must not be used for clinical decisions."
)

page = st.sidebar.radio(
    "Navigate",
    ["Project Overview", "Readmission Dashboard", "Risk Estimator", "REDCap System Design", "Data & Model Notes"]
)

if page == "Project Overview":
    st.header("What this project does")
    st.write(
        """
        This system demonstrates how a hospital could collect structured information at admission,
        discharge, and 30-day follow-up to monitor repeat hospitalizations. It combines a REDCap
        data-collection design with an interactive analytics dashboard.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Synthetic records", f"{len(df):,}")
    c2.metric("30-day readmission rate", f"{(df['readmitted_30d'].eq('Yes').mean() * 100):.1f}%")
    c3.metric("Average length of stay", f"{df['length_of_stay'].mean():.1f} days")
    c4.metric("Follow-up scheduled", f"{(df['followup_scheduled'].eq('Yes').mean() * 100):.1f}%")

    st.subheader("Workflow")
    st.code(
        "Patient demographics → Index hospitalization → Discharge planning → "
        "30-day follow-up → Quality-improvement dashboard",
        language=None
    )

    st.subheader("Portfolio skills demonstrated")
    st.write(
        """
        - REDCap instruments, calculated fields, validation rules, and branching logic  
        - Longitudinal clinical data collection and quality-control design  
        - Synthetic healthcare-data generation and privacy-safe public demonstration  
        - Interactive Python/Streamlit analytics  
        - Exploratory risk modeling and transparent limitations
        """
    )

elif page == "Readmission Dashboard":
    st.header("Readmission Dashboard")

    with st.sidebar:
        st.subheader("Filters")
        selected_service = st.multiselect("Service line", sorted(df["service_line"].unique()))
        selected_dx = st.multiselect("Primary diagnosis", sorted(df["primary_diagnosis"].unique()))
        selected_disposition = st.multiselect(
            "Discharge disposition", sorted(df["discharge_disposition"].unique())
        )
        selected_insurance = st.multiselect("Insurance type", sorted(df["insurance_type"].unique()))

    filtered = df.copy()
    if selected_service:
        filtered = filtered[filtered["service_line"].isin(selected_service)]
    if selected_dx:
        filtered = filtered[filtered["primary_diagnosis"].isin(selected_dx)]
    if selected_disposition:
        filtered = filtered[filtered["discharge_disposition"].isin(selected_disposition)]
    if selected_insurance:
        filtered = filtered[filtered["insurance_type"].isin(selected_insurance)]

    if filtered.empty:
        st.info("No records match the selected filters.")
        st.stop()

    readmit_rate = filtered["readmitted_30d"].eq("Yes").mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(filtered):,}")
    c2.metric("Readmission rate", f"{readmit_rate * 100:.1f}%")
    c3.metric("Average LOS", f"{filtered['length_of_stay'].mean():.1f} days")
    c4.metric("High-risk records", f"{filtered['redcap_risk_category'].eq('High').mean() * 100:.1f}%")

    st.subheader("Readmission rate by primary diagnosis")
    dx_rate = (
        filtered.assign(readmit=filtered["readmitted_30d"].eq("Yes").astype(int))
        .groupby("primary_diagnosis")["readmit"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    dx_rate["mean"] *= 100
    st.bar_chart(dx_rate["mean"])
    st.dataframe(
        dx_rate.rename(columns={"mean": "Readmission rate (%)", "count": "Records"}).round(1),
        use_container_width=True
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Follow-up appointment")
        fu = (
            filtered.assign(readmit=filtered["readmitted_30d"].eq("Yes").astype(int))
            .groupby("followup_scheduled")["readmit"].mean().mul(100)
        )
        st.bar_chart(fu)

    with right:
        st.subheader("Medication reconciliation")
        mr = (
            filtered.assign(readmit=filtered["readmitted_30d"].eq("Yes").astype(int))
            .groupby("medication_reconciliation_completed")["readmit"].mean().mul(100)
        )
        st.bar_chart(mr)

    st.subheader("Readmission rate by discharge disposition")
    disp = (
        filtered.assign(readmit=filtered["readmitted_30d"].eq("Yes").astype(int))
        .groupby("discharge_disposition")["readmit"].mean().mul(100).sort_values(ascending=False)
    )
    st.bar_chart(disp)

    st.subheader("Synthetic record sample")
    st.dataframe(
        filtered[
            [
                "record_id", "age", "primary_diagnosis", "length_of_stay",
                "discharge_disposition", "followup_scheduled",
                "redcap_risk_category", "readmitted_30d"
            ]
        ].head(100),
        use_container_width=True,
        hide_index=True
    )

elif page == "Risk Estimator":
    st.header("Educational Readmission-Risk Estimator")
    st.write(
        "Enter a fictional patient profile. The model was trained only on the synthetic dataset "
        "included with this portfolio app."
    )

    with st.form("risk_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 100, 65)
            sex = st.selectbox("Sex", sorted(df["sex"].unique()))
            insurance = st.selectbox("Insurance", sorted(df["insurance_type"].unique()))
            living = st.selectbox("Living situation", sorted(df["living_situation"].unique()))
            service = st.selectbox("Service line", sorted(df["service_line"].unique()))
        with c2:
            diagnosis = st.selectbox("Primary diagnosis", sorted(df["primary_diagnosis"].unique()))
            prior = st.number_input("Prior admissions in 6 months", 0, 10, 1)
            ed_visits = st.number_input("ED visits in 6 months", 0, 15, 1)
            los = st.number_input("Length of stay", 1, 30, 5)
            disposition = st.selectbox(
                "Discharge disposition", sorted(df["discharge_disposition"].unique())
            )
        with c3:
            diabetes = st.checkbox("Diabetes")
            chf = st.checkbox("Congestive heart failure")
            copd = st.checkbox("COPD")
            ckd = st.checkbox("Chronic kidney disease")
            med_recon = st.selectbox("Medication reconciliation completed?", ["Yes", "No"])
            followup = st.selectbox("Follow-up scheduled?", ["Yes", "No"])
            transport = st.selectbox("Transportation access?", ["Yes", "No"])
            missed = st.selectbox("Missed medications?", ["No", "Yes"])
            worsened = st.selectbox("Symptoms worsened?", ["No", "Yes"])

        submitted = st.form_submit_button("Estimate synthetic risk")

    if submitted:
        row = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "insurance_type": insurance,
            "living_situation": living,
            "service_line": service,
            "primary_diagnosis": diagnosis,
            "diabetes": int(diabetes),
            "chf": int(chf),
            "copd": int(copd),
            "ckd": int(ckd),
            "prior_admissions_6mo": prior,
            "ed_visits_6mo": ed_visits,
            "length_of_stay": los,
            "discharge_disposition": disposition,
            "medication_reconciliation_completed": med_recon,
            "followup_scheduled": followup,
            "transportation_access": transport,
            "missed_medications": missed,
            "symptoms_worsened": worsened,
        }])
        risk = float(model.predict_proba(row)[0, 1])

        if risk < 0.20:
            band = "Lower synthetic risk"
        elif risk < 0.40:
            band = "Moderate synthetic risk"
        else:
            band = "Higher synthetic risk"

        st.metric("Estimated probability", f"{risk * 100:.1f}%")
        st.progress(min(max(risk, 0.0), 1.0))
        st.info(band)

        factors = []
        if prior >= 2:
            factors.append("Multiple prior admissions")
        if los >= 7:
            factors.append("Longer hospital stay")
        if followup == "No":
            factors.append("No follow-up appointment scheduled")
        if med_recon == "No":
            factors.append("Medication reconciliation not completed")
        if transport == "No":
            factors.append("Transportation barrier")
        if missed == "Yes":
            factors.append("Missed medications")
        if worsened == "Yes":
            factors.append("Worsening symptoms")
        if chf:
            factors.append("Congestive heart failure")
        if copd:
            factors.append("COPD")
        if ckd:
            factors.append("Chronic kidney disease")

        st.subheader("Profile factors flagged by the interface")
        if factors:
            for item in factors:
                st.write(f"- {item}")
        else:
            st.write("No major interface rules were triggered.")

elif page == "REDCap System Design":
    st.header("REDCap System Design")
    st.write(
        "The portfolio project contains four instruments representing the patient journey "
        "from enrollment through the 30-day outcome survey."
    )

    summary = (
        data_dictionary.groupby("Form Name")
        .agg(
            Fields=("Variable / Field Name", "count"),
            Required=("Required Field?", lambda s: s.astype(str).str.lower().eq("y").sum()),
            Branching_rules=("Branching Logic (Show field only if...)", lambda s: s.notna().sum()),
        )
        .reset_index()
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Data dictionary")
    selected_form = st.selectbox("View instrument", ["All"] + sorted(data_dictionary["Form Name"].unique()))
    display_dd = data_dictionary if selected_form == "All" else data_dictionary[data_dictionary["Form Name"] == selected_form]

    cols = [
        "Variable / Field Name", "Form Name", "Field Type", "Field Label",
        "Choices, Calculations, OR Slider Labels",
        "Text Validation Type OR Show Slider Number",
        "Branching Logic (Show field only if...)",
        "Required Field?"
    ]
    st.dataframe(display_dd[cols], use_container_width=True, hide_index=True)

    st.download_button(
        "Download cleaned REDCap data dictionary",
        data=data_dictionary.to_csv(index=False).encode("utf-8"),
        file_name="redcap_data_dictionary_cleaned.csv",
        mime="text/csv",
    )

elif page == "Data & Model Notes":
    st.header("Data and Model Notes")

    st.subheader("Privacy")
    st.write(
        "All records were programmatically generated for demonstration. No real patient data, "
        "medical-record numbers, or identifiable dates are included."
    )

    st.subheader("Synthetic model performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Holdout records", model_metrics["n_test"])
    c2.metric("Accuracy", f"{model_metrics['accuracy']:.3f}")
    c3.metric("ROC AUC", f"{model_metrics['roc_auc']:.3f}")

    cm = model_metrics["confusion_matrix"]
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["Not readmitted", "Readmitted"])
    ax.set_yticks([0, 1], labels=["Not readmitted", "Readmitted"])
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, int(value), ha="center", va="center")
    st.pyplot(fig)

    st.subheader("Limitations")
    st.write(
        """
        - The outcome relationships were intentionally simulated and do not represent a validated clinical model.  
        - Model probabilities must not be interpreted as real-world patient risk.  
        - A production system would require institutional review, data-governance approval,
          external validation, fairness assessment, calibration, and clinical workflow testing.  
        - The dashboard is designed to demonstrate data-system and analytics skills to recruiters.
        """
    )

    st.download_button(
        "Download synthetic dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_readmission_data.csv",
        mime="text/csv",
    )

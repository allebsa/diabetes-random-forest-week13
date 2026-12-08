
import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="DiaBD Random Forest Classification",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_artifact():
    return joblib.load(
        BASE_DIR / "diabetes_random_forest.joblib"
    )

artifact = load_artifact()

model = artifact["model"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]
demo_cases = artifact["demo_cases"]

with open(BASE_DIR / "metrics.json") as file:
    metrics = json.load(file)

test_metrics = metrics["test_metrics"]

st.title("Diabetes Status Classification")
st.subheader("Random Forest Classifier")

st.caption(
    "IS388 Data Analysis Practicum | Week 13 | "
    "Evaluation and Deployment | Group 03"
)

st.warning(
    "Academic demonstration only. "
    "This model is not a medical diagnostic tool. "
    "The examples are fictional and must not be "
    "used to make healthcare decisions."
)

st.sidebar.header("Model Information")

st.sidebar.write("Method: Binary Classification")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Dataset: DiaBD")
st.sidebar.write("Features: 14 predictors")
st.sidebar.write(f"Threshold: {threshold:.2f}")

st.header("Model Evaluation")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{test_metrics['Accuracy']:.2%}"
)

col2.metric(
    "Precision",
    f"{test_metrics['Precision']:.2%}"
)

col3.metric(
    "Recall",
    f"{test_metrics['Recall']:.2%}"
)

col4.metric(
    "F1-score",
    f"{test_metrics['F1-score']:.2%}"
)

col5, col6, col7 = st.columns(3)

col5.metric(
    "ROC-AUC",
    f"{test_metrics['ROC-AUC']:.4f}"
)

col6.metric(
    "Average Precision",
    f"{test_metrics['Average Precision']:.4f}"
)

col7.metric(
    "Balanced Accuracy",
    f"{test_metrics['Balanced Accuracy']:.2%}"
)

st.divider()

st.header("Classification Demonstration")

st.write(
    "Select a fictional sample to observe how "
    "the trained Random Forest model processes "
    "the 14 input features."
)

selected_case = st.selectbox(
    "Choose a synthetic sample",
    list(demo_cases.keys())
)

sample_values = demo_cases[selected_case]

sample_df = pd.DataFrame(
    [sample_values],
    columns=feature_columns
)

input_table = pd.DataFrame({
    "Feature": feature_columns,
    "Value": [
        str(sample_values[column])
        for column in feature_columns
    ]
})

with st.expander("View input features", expanded=True):
    st.dataframe(
        input_table,
        hide_index=True
    )

if st.button("Run Classification", type="primary"):

    positive_index = list(model.classes_).index(1)

    positive_score = float(
        model.predict_proba(sample_df)[0, positive_index]
    )

    predicted_class = int(
        positive_score >= threshold
    )

    predicted_label = artifact[
        "target_mapping"
    ][predicted_class]

    st.subheader("Classification Result")

    st.metric(
        "Predicted class",
        predicted_label
    )

    st.metric(
        "Positive-class model score",
        f"{positive_score:.2%}"
    )

    st.progress(positive_score)

    st.write(
        f"Decision threshold: {threshold:.2f}"
    )

    st.info(
        "The model score is not a clinically validated "
        "estimate of an individual's diabetes risk."
    )

st.divider()

st.header("Model Limitations")

st.write("""
- The dataset has a substantial class imbalance.
- The model can produce false positive and false negative predictions.
- The model has not been externally validated for clinical use.
- The dataset originates from Bangladesh and may not represent other populations.
- The application is intended only for educational demonstration.
""")

st.caption(
    "Developed for Data Analysis Practicum — Week 13."
)

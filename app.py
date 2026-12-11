
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Scoring AI",
    page_icon="💳",
    layout="wide"
)

package = joblib.load("credit_scoring_model.pkl")

model = package["model"]
threshold = package["threshold"]
features = package["features"]

st.title("💳 Credit Scoring AI")
st.write("Machine Learning Based Credit Default Risk Assessment System")

st.info(
    "Enter applicant financial and repayment information "
    "to estimate credit default risk."
)

st.divider()

st.subheader("Applicant Financial Information")

categorical = {
    "SEX": [1, 2],
    "EDUCATION": [0, 1, 2, 3, 4, 5, 6],
    "MARRIAGE": [0, 1, 2, 3]
}

repayment = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

defaults = {
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1
}

values = {}

with st.form("credit_form"):
    col1, col2, col3 = st.columns(3)

    for i, feature in enumerate(features):
        with [col1, col2, col3][i % 3]:

            if feature in categorical:
                values[feature] = st.selectbox(
                    feature,
                    categorical[feature],
                    index=categorical[feature].index(defaults[feature])
                )

            elif feature in repayment:
                values[feature] = st.selectbox(
                    feature,
                    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                    index=2
                )

            elif feature == "AGE":
                values[feature] = st.number_input(
                    feature,
                    min_value=18,
                    max_value=100,
                    value=30
                )

            elif feature == "LIMIT_BAL":
                values[feature] = st.number_input(
                    feature,
                    min_value=0,
                    value=50000,
                    step=1000
                )

            elif feature.startswith("PAY_AMT"):
                values[feature] = st.number_input(
                    feature,
                    min_value=0,
                    value=0,
                    step=100
                )

            else:
                values[feature] = st.number_input(
                    feature,
                    value=0,
                    step=100
                )

    submitted = st.form_submit_button(
        "Predict Credit Risk",
        use_container_width=True
    )

if submitted:

    applicant = pd.DataFrame([values])[features]

    probability = model.predict_proba(applicant)[0][1]
    prediction = int(probability >= threshold)

    st.divider()
    st.subheader("Credit Risk Assessment")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Default Probability",
        f"{probability * 100:.2f}%"
    )

    col2.metric(
        "No Default Probability",
        f"{(1 - probability) * 100:.2f}%"
    )

    col3.metric(
        "Classification Threshold",
        f"{threshold:.4f}"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.error("Higher Default Risk")
        st.write(
            "The model estimates that this applicant has a higher "
            "probability of payment default."
        )
    else:
        st.success("Lower Default Risk")
        st.write(
            "The model estimates that this applicant has a lower "
            "probability of payment default."
        )

    st.subheader("Applicant Information")
    st.dataframe(applicant, use_container_width=True)

    st.subheader("Model Debug Information")

    st.write("Model Probability:", probability)
    st.write("Model Threshold:", threshold)
    st.write("Model Name:", package["model_name"])
    st.write("Number of Features:", len(features))
    st.write("Feature Order:", features)

    st.caption(
        "This prediction is a machine learning estimate, "
        "not a guaranteed outcome or an actual lending decision."
    )

st.divider()

st.subheader("About This Model")

st.write("Model:", package["model_name"])
st.write("Dataset: UCI Default of Credit Card Clients")
st.write("Input Features:", len(features))
st.write("Evaluation: Held-out test dataset")

st.caption(
    "Academic Research Project | Credit Scoring AI"
)

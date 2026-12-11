
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Scoring AI", page_icon="💳", layout="wide")

package = joblib.load("credit_scoring_model.pkl")
model = package["model"]
threshold = package["threshold"]
features = package["features"]

st.title("Credit Scoring AI")
st.write("Machine Learning Based Credit Risk Assessment")

st.divider()

st.subheader("Applicant Financial Information")

with st.form("credit_form"):
    values = {}

    col1, col2, col3 = st.columns(3)

    categorical = {
        "SEX": [1, 2],
        "EDUCATION": [0, 1, 2, 3, 4, 5, 6],
        "MARRIAGE": [0, 1, 2, 3]
    }

    repayment = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    for i, feature in enumerate(features):
        with [col1, col2, col3][i % 3]:
            if feature in categorical:
                values[feature] = st.selectbox(
                    feature,
                    categorical[feature],
                    index=categorical[feature].index(
                        2 if feature == "SEX" else
                        2 if feature == "EDUCATION" else 1
                    )
                )
            elif feature in repayment:
                values[feature] = st.selectbox(
                    feature, [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
                )
            elif feature == "AGE":
                values[feature] = st.number_input(
                    feature, min_value=18, max_value=100, value=30
                )
            elif feature == "LIMIT_BAL":
                values[feature] = st.number_input(
                    feature, min_value=0, value=50000
                )
            else:
                values[feature] = st.number_input(
                    feature, value=0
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
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric("Default Probability", f"{probability * 100:.2f}%")
    col2.metric("No Default Probability", f"{(1-probability)*100:.2f}%")

    if prediction == 1:
        st.error("Higher Default Risk")
    else:
        st.success("Lower Default Risk")

    st.write(f"Classification Threshold: {threshold:.4f}")

    st.subheader("Applicant Information")
    st.dataframe(applicant, use_container_width=True)

st.divider()
st.caption("Research prototype | Model: " + package["model_name"])

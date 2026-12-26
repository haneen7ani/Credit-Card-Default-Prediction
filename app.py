
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/xgboost_model.pkl")

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("Credit Card Default Prediction")
st.write("Enter the customer's information to predict the probability of credit card default.")

with st.form("prediction_form"):

    st.subheader("Customer Information")

    limit_bal = st.number_input("Credit Limit", min_value=0, value=50000)
    sex = st.selectbox("Sex", [1, 2])
    education = st.selectbox("Education", [0, 1, 2, 3, 4])
    marriage = st.selectbox("Marriage", [0, 1, 2, 3])
    age = st.number_input("Age", min_value=18, max_value=100, value=30)

    st.subheader("Payment Status")

    pay_values = {}
    for i in range(1, 7):
        pay_values[f"PAY_{i}"] = st.number_input(
            f"Payment Status {i}",
            value=0
        )

    st.subheader("Bill Amounts")

    bill_values = {}
    for i in range(1, 7):
        bill_values[f"BILL_AMT{i}"] = st.number_input(
            f"Bill Amount {i}",
            value=0
        )

    st.subheader("Previous Payments")

    payment_values = {}
    for i in range(1, 7):
        payment_values[f"PAY_AMT{i}"] = st.number_input(
            f"Payment Amount {i}",
            min_value=0,
            value=0
        )

    submit = st.form_submit_button("Predict")

if submit:

    input_data = pd.DataFrame([{
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        **pay_values,
        **bill_values,
        **payment_values
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("The customer is likely to default.")
    else:
        st.success("The customer is not likely to default.")

    st.write(f"Default Probability: {probability:.2%}")

# Loan Approval Prediction - Streamlit Application

import streamlit as st
import pandas as pd
import joblib

# Load the saved ML model
model = joblib.load('Loan_Approval_Prediction.pkl')

# Application title
st.title("Loan Approval Prediction")

st.write("Enter your details below to predict loan approval.")

# Get inputs from the user
income = st.number_input(
    "Monthly Income (₹)",
    min_value=0,
    value=30000
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=600
)

loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    value=500000
)

# Prediction button
if st.button("Predict Loan Approval"):

    # Create input DataFrame
    input_data = pd.DataFrame({
        'Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount]
    })

    # Make prediction
    prediction = model.predict(input_data)

    # Display result
    if prediction[0] == 1:
        st.success("Congratulations! Loan Approved.")
    else:
        st.error("Sorry! Loan Not Approved.")

# Footer
st.write("Loan Approval Prediction using Machine Learning")

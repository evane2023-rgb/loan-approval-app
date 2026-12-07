
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# Load the saved decision tree
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "my_model.pkl"

    with open(model_path, "rb") as file:
        return pickle.load(file)

model = load_model()

# Website title
st.title("Loan Approval Predictor")

st.write(
    "Enter an applicant's information to predict "
    "whether their loan application will be approved."
)

# Numerical inputs
loan_amount = st.number_input(
    "Requested Loan Amount ($)",
    min_value=0,
    value=40000
)

fico = st.number_input(
    "FICO Score",
    min_value=300,
    max_value=850,
    value=650
)

income = st.number_input(
    "Monthly Gross Income ($)",
    min_value=0,
    value=5000
)

housing = st.number_input(
    "Monthly Housing Payment ($)",
    min_value=0,
    value=1500
)

# Categorical inputs
reason = st.selectbox(
    "Reason for Loan",
    [
        "cover_an_unexpected_cost",
        "credit_card_refinancing",
        "debt_conslidation",
        "home_improvement",
        "major_purchase",
        "other"
    ]
)

employment_status = st.selectbox(
    "Employment Status",
    ["full_time", "part_time", "unemployed"]
)

employment_sector = st.selectbox(
    "Employment Sector",
    [
        "Unknown",
        "communication_services",
        "consumer_discretionary",
        "consumer_staples",
        "energy",
        "financials",
        "health_care",
        "industrials",
        "information_technology",
        "materials",
        "real_estate",
        "utilities"
    ]
)

bankruptcy = st.selectbox(
    "Previous Bankruptcy or Foreclosure",
    ["No", "Yes"]
)

lender = st.selectbox(
    "Lender",
    ["A", "B", "C"]
)

# Generate prediction when button is clicked
if st.button("Predict Loan Approval"):

    # Create a dataframe with the exact
    # columns used during model training
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model.feature_names_in_
    )

    # Populate numerical features
    input_data["Requested_Loan_Amount"] = loan_amount
    input_data["FICO_score"] = fico
    input_data["Monthly_Gross_Income"] = income
    input_data["Monthly_Housing_Payment"] = housing

    input_data["Ever_Bankrupt_or_Foreclose"] = (
        1 if bankruptcy == "Yes" else 0
    )

    # Populate one-hot encoded features
    selected_categories = [
        f"Reason_{reason}",
        f"Employment_Status_{employment_status}",
        f"Employment_Sector_{employment_sector}",
        f"Lender_{lender}"
    ]

    for category in selected_categories:
        if category in input_data.columns:
            input_data.loc[0, category] = 1

    # Make prediction
    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    # Display results
    if prediction == 1:
        st.success("Predicted Outcome: Approved")
    else:
        st.warning("Predicted Outcome: Denied")

    st.metric(
        "Model Approval Score",
        f"{probability:.1%}"
    )

    st.caption(
        "The model uses balanced class weights. "
        "This score is not a calibrated real-world "
        "approval probability."
    )

st.divider()

st.caption(
    "BUS 458 Final Project | Loan Data Analysis | "
    "Educational demonstration only."
)

import streamlit as st
import pandas as pd
import pickle

# 1. Load the trained model
model = pickle.load(open('credit_model.pkl', 'rb'))

# 2. App Title
st.title("🏦 Credit Scoring & Risk Assessment")
st.markdown("Adjust the values below to predict credit risk.")

# 3. Create Input Layout (Columns instead of Sidebar)
col1, col2 = st.columns(2)

with col1:
    duration = st.slider('Loan Duration (months)', 4, 72, 12)
    credit_amount = st.number_input('Credit Amount (DM)', 250, 20000, 5000)
    age = st.slider('Age (years)', 19, 75, 30)

with col2:
    installment_rate = st.slider('Installment Rate (% of income)', 1, 4, 2)
    existing_credits = st.slider('Number of Existing Credits', 1, 4, 1)
    # We will assume these are "text" inputs for now to keep UI simple
    housing_option = st.selectbox("Housing Status", ["Own", "Rent", "Free"])

# Convert housing text to model number (Simple mapping for demo)
housing_map = {"Own": 1, "Rent": 2, "Free": 3}
housing_val = housing_map[housing_option]

# 4. Prepare Data for Model
# We must match the exact columns the model expects.
# We fill missing columns with "average" safe values (zeros or twos)
data = {
    'CheckingStatus': 1, 'Duration': duration, 'CreditHistory': 2, 'Purpose': 3, 
    'CreditAmount': credit_amount, 'SavingsAccount': 1, 'EmploymentDuration': 2, 
    'InstallmentRate': installment_rate, 'PersonalStatus': 2, 'OtherDebtors': 0, 
    'ResidenceDuration': 2, 'Property': 1, 'Age': age, 'OtherInstallmentPlans': 2,
    'Housing': housing_val, 'ExistingCredits': existing_credits, 'Job': 2, 
    'PeopleLiable': 1, 'Telephone': 0, 'ForeignWorker': 0
}

# Convert to DataFrame
# We must ensure columns are in the EXACT order the model learned
expected_cols = [
    'CheckingStatus', 'Duration', 'CreditHistory', 'Purpose', 'CreditAmount',
    'SavingsAccount', 'EmploymentDuration', 'InstallmentRate', 'PersonalStatus',
    'OtherDebtors', 'ResidenceDuration', 'Property', 'Age', 'OtherInstallmentPlans',
    'Housing', 'ExistingCredits', 'Job', 'PeopleLiable', 'Telephone', 'ForeignWorker'
]

features = pd.DataFrame(data, index=[0])
features = features[expected_cols]

# 5. Display Selected Values
st.write("---")
st.subheader('Review Customer Details:')
# Show a clean table of just the important inputs
st.table(features[['Duration', 'CreditAmount', 'Age', 'InstallmentRate', 'ExistingCredits']])

# 6. Prediction Button
if st.button('Assess Credit Risk', type="primary"):
    prediction = model.predict(features)
    
    st.write("---")
    st.subheader('Risk Assessment Result:')
    
    if prediction[0] == 0:
        st.success("✅ Low Risk (Approved)")
        st.write("Based on the data, this customer is likely to repay the loan.")
    else:
        st.error("⚠️ High Risk (Reject)")
        st.write("Warning: This customer shares patterns with past defaulters.")
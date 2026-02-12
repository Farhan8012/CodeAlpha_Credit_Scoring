import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
df = pd.read_csv("credit_scoring.csv")

# 2. Rename Columns (Official UCI Mapping)
# This makes the data readable for us humans
df.columns = [
    'CheckingStatus', 'Duration', 'CreditHistory', 'Purpose', 'CreditAmount',
    'SavingsAccount', 'EmploymentDuration', 'InstallmentRate', 'PersonalStatus',
    'OtherDebtors', 'ResidenceDuration', 'Property', 'Age', 'OtherInstallmentPlans',
    'Housing', 'ExistingCredits', 'Job', 'PeopleLiable', 'Telephone', 'ForeignWorker',
    'Class'
]

print("Columns renamed successfully.")

# 3. Encode Categorical Text (Convert 'A11' -> 0, 'A12' -> 1)
# Machine learning models only understand numbers.
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("Text columns converted to numbers.")

# 4. Fix Target Variable
# Original: 1 = Good, 2 = Bad
# We want:  0 = Good, 1 = Bad (Standard Binary Classification)
df['Class'] = df['Class'].apply(lambda x: 1 if x == 2 else 0)

print(f"Target distribution: \n{df['Class'].value_counts()}")
# (Should show roughly 700 Good (0) and 300 Bad (1))

# 5. Save Clean Data
df.to_csv("credit_scoring_cleaned.csv", index=False)
print("Success! Cleaned data saved as 'credit_scoring_cleaned.csv'")
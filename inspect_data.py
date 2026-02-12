import pandas as pd

# 1. Load the dataset
df = pd.read_csv("credit_scoring.csv")

print("--- First 5 Rows ---")
print(df.head())

print("\n--- Column Info ---")
print(df.info())

# 2. Check for Missing Values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 3. Identify the Target
# In the UCI dataset, the target is usually the last column (often named 'class').
# 1 = Good, 2 = Bad (usually). We will check the unique values to be sure.
last_col = df.columns[-1]
print(f"\nTarget Column seems to be: '{last_col}'")
print(f"Unique values in '{last_col}':", df[last_col].unique())
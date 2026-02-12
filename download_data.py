from ucimlrepo import fetch_ucirepo
import pandas as pd

print("Fetching German Credit Data from UCI Repository...")

# 1. Fetch dataset directly using ID 144 (Statlog German Credit Data)
credit_data = fetch_ucirepo(id=144)

# 2. Get features and targets
X = credit_data.data.features
y = credit_data.data.targets

# 3. Combine them into one table
print("Combining data...")
df = pd.concat([X, y], axis=1)

# 4. Save to CSV
df.to_csv("credit_scoring.csv", index=False)
print("Success! Dataset saved as 'credit_scoring.csv'")
print(f"Dataset Shape: {df.shape}")
print("First few columns:", df.columns[:5].tolist())
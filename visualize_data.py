import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load Data
df = pd.read_csv("credit_scoring_cleaned.csv")

# 2. Target Balance Chart (Check if we have enough "Bad Credit" examples)
plt.figure(figsize=(6, 4))
sns.countplot(x='Class', data=df, palette="pastel")
plt.title("Credit Risk Distribution (0=Good, 1=Bad)")
plt.savefig("target_distribution.png")
print("1. Saved 'target_distribution.png'")

# 3. Correlation Heatmap (What drives the risk?)
plt.figure(figsize=(12, 10))
# We select only the most important numerical columns for clarity
cols = ['Duration', 'CreditAmount', 'Age', 'InstallmentRate', 'Class']
sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix (Key Features)")
plt.savefig("correlation_heatmap.png")
print("2. Saved 'correlation_heatmap.png'")
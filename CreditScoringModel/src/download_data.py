from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Downloading German Credit dataset...")

# Fetch dataset from UCI
credit_data = fetch_ucirepo(id=144)

# Extract features and target
X = credit_data.data.features.copy()
y = credit_data.data.targets.copy()

# Convert target labels into readable categories
target = y.iloc[:, 0].map({
    1: "Good",
    2: "Bad",
    "1": "Good",
    "2": "Bad"
})

if target.isna().any():
    raise ValueError("Unexpected target labels found!")

# Combine features and target
df = X.copy()
df["credit_risk"] = target

# Save CSV inside dataset folder
project_root = Path(__file__).resolve().parents[1]
output_path = project_root / "dataset" / "german_credit.csv"

df.to_csv(output_path, index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("\nCredit risk distribution:")
print(df["credit_risk"].value_counts())
print("\nSaved at:", output_path)
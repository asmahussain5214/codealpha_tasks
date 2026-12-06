from pathlib import Path
import pandas as pd

# Locate dataset
project_root = Path(__file__).resolve().parents[1]
file_path = project_root / "dataset" / "german_credit.csv"

# Load dataset
df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== COLUMN INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

print("\n========== CREDIT RISK DISTRIBUTION ==========")
print(df["credit_risk"].value_counts())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

from pathlib import Path

import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"


def inspect_dataset(name, dataframe):
    """Display basic information about a dataset."""

    print("\n" + "=" * 75)
    print(f"DATASET: {name.upper()}")
    print("=" * 75)

    print(f"\nShape: {dataframe.shape}")
    print(f"Rows: {dataframe.shape[0]}")
    print(f"Columns: {dataframe.shape[1]}")

    print("\nColumn names:")
    print(dataframe.columns.tolist())

    print("\nData types:")
    print(dataframe.dtypes.to_string())

    print("\nMissing values:")
    print(dataframe.isnull().sum().to_string())

    print(f"\nDuplicate rows: {dataframe.duplicated().sum()}")

    print("\nFirst 5 records:")
    print(dataframe.head().to_string())


def main():

    # 1. Heart Disease Dataset
    heart_columns = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "target"
    ]

    heart_path = DATASETS_DIR / "heart" / "heart.csv"

    heart_df = pd.read_csv(
        heart_path,
        header=None,
        names=heart_columns,
        na_values="?"
    )

    inspect_dataset("Heart Disease", heart_df)

    print("\nHeart target distribution:")
    print(heart_df["target"].value_counts(dropna=False).sort_index())

    # 2. Diabetes Dataset
    diabetes_columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome"
    ]

    diabetes_path = DATASETS_DIR / "diabetes" / "diabetes.csv"

    diabetes_df = pd.read_csv(
        diabetes_path,
        header=None,
        names=diabetes_columns
    )

    inspect_dataset("Diabetes", diabetes_df)

    print("\nDiabetes target distribution:")
    print(diabetes_df["Outcome"].value_counts(dropna=False).sort_index())

    # 3. Breast Cancer Dataset
    breast_columns = ["id", "diagnosis"] + [
        f"feature_{i}" for i in range(1, 31)
    ]

    breast_path = DATASETS_DIR / "breast_cancer" / "wdbc.data"

    breast_df = pd.read_csv(
        breast_path,
        header=None,
        names=breast_columns
    )

    inspect_dataset("Breast Cancer", breast_df)

    print("\nBreast cancer target distribution:")
    print(breast_df["diagnosis"].value_counts(dropna=False))

    print("\n" + "=" * 75)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()


from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
REPORT_DIR = BASE_DIR / "reports" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


# --------------------------------------------------
# DATASET LOADERS
# --------------------------------------------------

def load_heart_data():
    columns = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "target"
    ]

    df = pd.read_csv(
        DATASETS_DIR / "heart" / "heart.csv",
        header=None,
        names=columns,
        na_values="?"
    )

    df["target"] = (df["target"] > 0).astype(int)
    return df


def load_diabetes_data():
    columns = [
        "Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age", "Outcome"
    ]

    return pd.read_csv(
        DATASETS_DIR / "diabetes" / "diabetes.csv",
        header=None,
        names=columns
    )


def load_breast_cancer_data():
    columns = ["id", "diagnosis"] + [
        f"feature_{i}" for i in range(1, 31)
    ]

    df = pd.read_csv(
        DATASETS_DIR / "breast_cancer" / "wdbc.data",
        header=None,
        names=columns
    )

    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})
    return df.drop(columns=["id"])


# --------------------------------------------------
# EDA FUNCTIONS
# --------------------------------------------------

def save_target_distribution(df, target, dataset_name):
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=target,
        hue=target,
        legend=False
    )

    plt.title(f"{dataset_name} - Target Distribution")
    plt.xlabel("Target")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / f"{dataset_name}_target.png", dpi=300)
    plt.close()


def save_correlation_heatmap(df, dataset_name):
    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(15, 11))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0,
        annot=False
    )

    plt.title(f"{dataset_name} - Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{dataset_name}_correlation.png",
        dpi=300
    )
    plt.close()


def save_feature_distributions(df, target, dataset_name):
    features = df.drop(columns=[target]).select_dtypes(include="number")

    for column in features.columns:
        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=column,
            hue=target,
            kde=True,
            element="step",
            stat="density",
            common_norm=False
        )

        plt.title(f"{dataset_name} - {column} Distribution")
        plt.tight_layout()

        safe_name = column.replace("/", "_")

        plt.savefig(
            REPORT_DIR / f"{dataset_name}_{safe_name}.png",
            dpi=200
        )

        plt.close()


def save_statistical_summary(df, dataset_name):
    summary = df.describe(include="all").transpose()

    summary.to_csv(
        REPORT_DIR / f"{dataset_name}_summary.csv"
    )


def analyze_diabetes_zeros(df):
    measurement_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    zero_counts = (df[measurement_columns] == 0).sum()

    zero_counts.to_csv(
        REPORT_DIR / "diabetes_zero_analysis.csv",
        header=["zero_count"]
    )

    print("\nDiabetes zero-value analysis:")
    print(zero_counts)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():
    datasets = {
        "heart": (load_heart_data(), "target"),
        "diabetes": (load_diabetes_data(), "Outcome"),
        "breast_cancer": (load_breast_cancer_data(), "diagnosis")
    }

    print("\nSTARTING EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    for name, (df, target) in datasets.items():
        print(f"\nAnalyzing: {name.upper()}")

        print(f"Records: {len(df)}")
        print(f"Features: {len(df.columns) - 1}")
        print(f"Missing values: {df.isnull().sum().sum()}")

        save_target_distribution(df, target, name)
        save_correlation_heatmap(df, name)
        save_feature_distributions(df, target, name)
        save_statistical_summary(df, name)

        if name == "diabetes":
            analyze_diabetes_zeros(df)

        print(f"EDA completed for {name.upper()}")

    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY")
    print(f"Reports saved at: {REPORT_DIR}")


if __name__ == "__main__":
    main()

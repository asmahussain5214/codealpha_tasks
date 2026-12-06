
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# HEART DISEASE DATASET
# --------------------------------------------------

HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

HEART_NUMERIC = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

HEART_CATEGORICAL = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


def load_heart_data():
    file_path = DATASETS_DIR / "heart" / "heart.csv"

    df = pd.read_csv(
        file_path,
        header=None,
        names=HEART_COLUMNS,
        na_values="?"
    )

    # Original target: 0 = no disease, 1-4 = disease
    df["target"] = (df["target"] > 0).astype(int)

    X = df.drop(columns=["target"])
    y = df["target"]

    return X, y


# --------------------------------------------------
# DIABETES DATASET
# --------------------------------------------------

DIABETES_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI",
    "DiabetesPedigreeFunction", "Age", "Outcome"
]

DIABETES_ZERO_COLUMNS = [
    "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI"
]


def load_diabetes_data():
    file_path = DATASETS_DIR / "diabetes" / "diabetes.csv"

    df = pd.read_csv(
        file_path,
        header=None,
        names=DIABETES_COLUMNS
    )

    # These zero values represent missing measurements
    df[DIABETES_ZERO_COLUMNS] = (
        df[DIABETES_ZERO_COLUMNS].replace(0, np.nan)
    )

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"].astype(int)

    return X, y


# --------------------------------------------------
# BREAST CANCER DATASET
# --------------------------------------------------

BREAST_FEATURES = [
    "radius_mean", "texture_mean", "perimeter_mean",
    "area_mean", "smoothness_mean", "compactness_mean",
    "concavity_mean", "concave_points_mean",
    "symmetry_mean", "fractal_dimension_mean",

    "radius_se", "texture_se", "perimeter_se",
    "area_se", "smoothness_se", "compactness_se",
    "concavity_se", "concave_points_se",
    "symmetry_se", "fractal_dimension_se",

    "radius_worst", "texture_worst", "perimeter_worst",
    "area_worst", "smoothness_worst", "compactness_worst",
    "concavity_worst", "concave_points_worst",
    "symmetry_worst", "fractal_dimension_worst"
]


def load_breast_cancer_data():
    file_path = DATASETS_DIR / "breast_cancer" / "wdbc.data"

    columns = ["id", "diagnosis"] + BREAST_FEATURES

    df = pd.read_csv(
        file_path,
        header=None,
        names=columns
    )

    # B = 0 (Benign), M = 1 (Malignant)
    df["diagnosis"] = df["diagnosis"].map({
        "B": 0,
        "M": 1
    })

    # ID is an identifier, not a predictive feature
    X = df.drop(columns=["id", "diagnosis"])
    y = df["diagnosis"].astype(int)

    return X, y


# --------------------------------------------------
# PREPROCESSOR CREATION
# --------------------------------------------------

def create_preprocessor(dataset_name, X):
    if dataset_name == "heart":

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        return ColumnTransformer([
            ("numeric", numeric_pipeline, HEART_NUMERIC),
            ("categorical", categorical_pipeline, HEART_CATEGORICAL)
        ])

    # Diabetes and Breast Cancer contain numerical features only
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, list(X.columns))
    ])


# --------------------------------------------------
# TRAIN / TEST SPLIT AND TRANSFORMATION
# --------------------------------------------------

def prepare_dataset(dataset_name, X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    preprocessor = create_preprocessor(dataset_name, X)

    # Fit only on training data to prevent data leakage
    X_train_processed = preprocessor.fit_transform(X_train)

    # Test data receives only the learned transformations
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index
    )

    return {
        "preprocessor": preprocessor,
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(feature_names)
    }


# --------------------------------------------------
# PROCESS ALL DATASETS
# --------------------------------------------------

def main():

    datasets = {
        "heart": load_heart_data,
        "diabetes": load_diabetes_data,
        "breast_cancer": load_breast_cancer_data
    }

    print("\nDATA PREPROCESSING")
    print("=" * 55)

    for name, loader in datasets.items():

        print(f"\nProcessing: {name.upper()}")
        print("-" * 55)

        X, y = loader()

        result = prepare_dataset(name, X, y)

        print("Original records:", len(X))
        print("Original features:", X.shape[1])
        print("Training records:", len(result["X_train"]))
        print("Testing records:", len(result["X_test"]))
        print("Processed training features:",
              result["X_train"].shape[1])
        print("Processed testing features:",
              result["X_test"].shape[1])
        print("Training missing values:",
              result["X_train"].isna().sum().sum())
        print("Testing missing values:",
              result["X_test"].isna().sum().sum())

        print("\nTraining target distribution:")
        print(result["y_train"].value_counts().sort_index())

        print("\nTesting target distribution:")
        print(result["y_test"].value_counts().sort_index())

        print(f"\n{name.upper()} preprocessing completed.")

    print("\n" + "=" * 55)
    print("ALL DATASETS PREPROCESSED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()

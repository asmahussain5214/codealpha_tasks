from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from src.preprocessing import (
    HEART_COLUMNS,
    DIABETES_COLUMNS,
    DIABETES_ZERO_COLUMNS,
    BREAST_FEATURES
)


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SUPPORTED_DATASETS = {
    "heart": HEART_COLUMNS[:-1],
    "diabetes": DIABETES_COLUMNS[:-1],
    "breast_cancer": BREAST_FEATURES
}

SUPPORTED_MODELS = {
    "logistic_regression",
    "svm",
    "random_forest",
    "xgboost"
}


# --------------------------------------------------
# LOAD SAVED MODEL ARTIFACTS
# --------------------------------------------------

@lru_cache(maxsize=12)
def load_model_artifacts(dataset_name, model_name):

    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    dataset_dir = MODEL_DIR / dataset_name

    model_path = dataset_dir / f"{model_name}.joblib"

    preprocessor_path = (
        dataset_dir / f"{model_name}_preprocessor.joblib"
    )

    features_path = (
        dataset_dir / f"{model_name}_features.json"
    )

    for file_path in [
        model_path,
        preprocessor_path,
        features_path
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {file_path}"
            )

    model = joblib.load(model_path)

    preprocessor = joblib.load(preprocessor_path)

    with open(features_path, "r", encoding="utf-8") as file:
        feature_names = json.load(file)

    return model, preprocessor, feature_names


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate_input(dataset_name, input_data):

    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    if not isinstance(input_data, dict):
        raise TypeError(
            "Input must be provided as a dictionary."
        )

    expected_features = SUPPORTED_DATASETS[dataset_name]

    missing_features = [
        feature for feature in expected_features
        if feature not in input_data
    ]

    extra_features = [
        feature for feature in input_data
        if feature not in expected_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    try:
        input_df = pd.DataFrame(
            [input_data],
            columns=expected_features
        )

        input_df = input_df.apply(
            pd.to_numeric,
            errors="raise"
        )

    except (ValueError, TypeError) as error:
        raise ValueError(
            "All input features must contain numeric values."
        ) from error

    if np.isinf(input_df.to_numpy(dtype=float)).any():
        raise ValueError(
            "Input cannot contain infinite values."
        )

    return input_df


# --------------------------------------------------
# DATASET-SPECIFIC INPUT PREPROCESSING
# --------------------------------------------------

def prepare_input(dataset_name, input_df):

    input_df = input_df.copy()

    if dataset_name == "diabetes":

        # Match the missing-value treatment used during training
        input_df[DIABETES_ZERO_COLUMNS] = (
            input_df[DIABETES_ZERO_COLUMNS].replace(
                0, np.nan
            )
        )

    return input_df


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_disease(
    dataset_name,
    input_data,
    model_name="random_forest"
):

    # 1. Validate the supplied input
    input_df = validate_input(
        dataset_name,
        input_data
    )

    # 2. Apply dataset-specific cleaning
    input_df = prepare_input(
        dataset_name,
        input_df
    )

    # 3. Load saved artifacts
    model, preprocessor, feature_names = (
        load_model_artifacts(
            dataset_name,
            model_name
        )
    )

    # 4. Apply the saved preprocessing pipeline
    transformed_input = preprocessor.transform(
        input_df
    )

    # 5. Restore the feature names used during training
    transformed_df = pd.DataFrame(
        transformed_input,
        columns=feature_names
    )

    # 6. Generate prediction
    prediction = int(
        model.predict(transformed_df)[0]
    )

    # 7. Generate class probabilities
    probabilities = model.predict_proba(
        transformed_df
    )[0]

    class_probabilities = {
        str(class_name): round(float(probability), 4)
        for class_name, probability
        in zip(model.classes_, probabilities)
    }

    return {
        "dataset": dataset_name,
        "model": model_name,
        "predicted_class": prediction,
        "class_probabilities": class_probabilities
    }


# --------------------------------------------------
# AVAILABLE MODELS
# --------------------------------------------------

def get_available_models():

    return {
        dataset: sorted(SUPPORTED_MODELS)
        for dataset in SUPPORTED_DATASETS
    }


# --------------------------------------------------
# AVAILABLE INPUT FEATURES
# --------------------------------------------------

def get_required_features(dataset_name):

    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    return SUPPORTED_DATASETS[dataset_name]


if __name__ == "__main__":

    print("\nPREDICTION MODULE")
    print("=" * 55)

    for dataset, models in get_available_models().items():

        print(f"\nDataset: {dataset.upper()}")
        print("Required features:",
              len(get_required_features(dataset)))

        print("Available models:", ", ".join(models))

    print("\nPrediction module loaded successfully.")
    print("=" * 55)

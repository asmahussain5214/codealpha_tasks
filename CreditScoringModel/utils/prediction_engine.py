
from pathlib import Path

import joblib
import pandas as pd

from utils.feature_config import (
    FEATURE_COLUMNS,
    NUMERIC_FIELDS,
    CATEGORICAL_OPTIONS,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}

MODEL_NAMES = list(MODEL_FILES.keys())


def load_model(model_name):
    """Load a trained model pipeline."""

    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = MODEL_DIR / MODEL_FILES[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def validate_input(input_data):
    """Validate all 20 input features."""

    if not isinstance(input_data, dict):
        raise TypeError("Input must be a dictionary.")

    missing = set(FEATURE_COLUMNS) - set(input_data)
    extra = set(input_data) - set(FEATURE_COLUMNS)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if extra:
        raise ValueError(
            f"Unexpected features: {sorted(extra)}"
        )

    for field, config in NUMERIC_FIELDS.items():

        value = input_data[field]

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise ValueError(
                f"{config['label']} must be numeric."
            )

        if not config["min"] <= value <= config["max"]:
            raise ValueError(
                f"{config['label']} must be between "
                f"{config['min']} and {config['max']}."
            )

    for field, config in CATEGORICAL_OPTIONS.items():

        value = input_data[field]

        if value not in config["options"]:
            raise ValueError(
                f"Invalid selection for {config['label']}."
            )

    return True


def predict_credit_risk(input_data, model_name):
    """Generate an educational credit-risk prediction."""

    validate_input(input_data)

    model = load_model(model_name)

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_COLUMNS,
    )

    prediction = int(model.predict(input_df)[0])

    probabilities = model.predict_proba(input_df)[0]

    class_indices = list(model.classes_)

    good_index = class_indices.index(0)
    bad_index = class_indices.index(1)

    return {
        "model": model_name,
        "prediction": prediction,
        "result": "Bad" if prediction == 1 else "Good",
        "good_probability": float(
            probabilities[good_index]
        ),
        "bad_probability": float(
            probabilities[bad_index]
        ),
    }


def compare_credit_models(input_data):
    """
    Run all trained models on the same input.

    Returns a list containing one prediction result
    for each available model.
    """

    validate_input(input_data)

    results = []

    for model_name in MODEL_NAMES:

        result = predict_credit_risk(
            input_data=input_data,
            model_name=model_name,
        )

        results.append(result)

    return results

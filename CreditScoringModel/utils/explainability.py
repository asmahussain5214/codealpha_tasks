
import re

import pandas as pd

from utils.feature_config import (
    NUMERIC_FIELDS,
    CATEGORICAL_OPTIONS,
)
from utils.prediction_engine import load_model


# ==================================================
# FEATURE LABEL MAPPING
# ==================================================

def get_feature_label(feature_name):
    """Convert original dataset attributes into readable labels."""

    if feature_name in NUMERIC_FIELDS:
        return NUMERIC_FIELDS[feature_name]["label"]

    if feature_name in CATEGORICAL_OPTIONS:
        return CATEGORICAL_OPTIONS[feature_name]["label"]

    return feature_name


# ==================================================
# EXTRACT MODEL IMPORTANCE
# ==================================================

def extract_model_importance(model_name):
    """
    Extract model-based importance from a saved ML pipeline.

    Logistic Regression:
        Uses absolute coefficient magnitudes.

    Random Forest / Decision Tree:
        Uses built-in impurity-based feature importance.
    """

    model = load_model(model_name)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed_features = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):

        raw_importance = classifier.feature_importances_

        method = "Impurity-based feature importance"

    elif hasattr(classifier, "coef_"):

        coefficients = classifier.coef_

        # Supports binary and multiclass classifiers.
        raw_importance = abs(coefficients).mean(axis=0)

        method = "Absolute Logistic Regression coefficients"

    else:

        raise ValueError(
            f"Feature importance is unavailable for {model_name}."
        )

    if len(transformed_features) != len(raw_importance):

        raise ValueError(
            "The number of transformed features does not match "
            "the model importance values."
        )

    # ==================================================
    # GROUP ENCODED FEATURES INTO ORIGINAL ATTRIBUTES
    # ==================================================

    grouped_importance = {}

    for transformed_name, importance in zip(
        transformed_features,
        raw_importance,
    ):

        match = re.search(
            r"Attribute\d+",
            str(transformed_name),
        )

        if not match:
            continue

        original_feature = match.group(0)

        if original_feature not in grouped_importance:

            grouped_importance[original_feature] = {
                "importance": 0.0,
                "encoded_features": 0,
            }

        grouped_importance[original_feature]["importance"] += float(
            importance
        )

        grouped_importance[original_feature]["encoded_features"] += 1

    if not grouped_importance:

        raise ValueError(
            "Could not map transformed features to original attributes."
        )

    # ==================================================
    # CREATE RESULTS TABLE
    # ==================================================

    results = []

    total_importance = sum(
        item["importance"]
        for item in grouped_importance.values()
    )

    for feature, details in grouped_importance.items():

        importance = details["importance"]

        percentage = (
            (importance / total_importance) * 100
            if total_importance > 0
            else 0.0
        )

        results.append({
            "Attribute": feature,
            "Feature": get_feature_label(feature),
            "Importance": importance,
            "Importance (%)": percentage,
            "Encoded Features": details["encoded_features"],
        })

    dataframe = pd.DataFrame(results)

    dataframe = dataframe.sort_values(
        by="Importance (%)",
        ascending=False,
    ).reset_index(drop=True)

    return {
        "model": model_name,
        "method": method,
        "total_original_features": len(dataframe),
        "total_transformed_features": len(transformed_features),
        "importance": dataframe,
    }


# ==================================================
# COMPARE ALL THREE MODELS
# ==================================================

def compare_model_importance():

    model_names = [
        "Logistic Regression",
        "Random Forest",
        "Decision Tree",
    ]

    comparison = {}

    for model_name in model_names:

        result = extract_model_importance(model_name)

        comparison[model_name] = result["importance"][
            ["Attribute", "Feature", "Importance (%)"]
        ].rename(
            columns={
                "Importance (%)": f"{model_name} (%)"
            }
        )

    merged = comparison["Logistic Regression"]

    for model_name in model_names[1:]:

        merged = merged.merge(
            comparison[model_name],
            on=["Attribute", "Feature"],
            how="outer",
        )

    merged = merged.fillna(0)

    return merged.sort_values(
        by="Logistic Regression (%)",
        ascending=False,
    ).reset_index(drop=True)

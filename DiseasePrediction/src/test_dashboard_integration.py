
import pandas as pd

from src.predict import predict_disease, SUPPORTED_MODELS
from src.preprocessing import BREAST_FEATURES


DATASETS = {
    "heart": {
        "path": "datasets/heart/heart.csv",
    },
    "diabetes": {
        "path": "datasets/diabetes/diabetes.csv",
    },
    "breast_cancer": {
        "path": "datasets/breast_cancer/wdbc.data",
    },
}

DIABETES_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI",
    "DiabetesPedigreeFunction", "Age", "Outcome"
]

HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]


def load_sample(dataset_name):
    path = DATASETS[dataset_name]["path"]

    if dataset_name == "heart":
        data = pd.read_csv(
            path,
            header=None,
            names=HEART_COLUMNS,
            na_values="?"
        )
        return data.iloc[0].drop("target").to_dict()

    if dataset_name == "diabetes":
        data = pd.read_csv(
            path,
            header=None,
            names=DIABETES_COLUMNS
        )
        return data.iloc[0].drop("Outcome").to_dict()

    if dataset_name == "breast_cancer":
        data = pd.read_csv(path, header=None)
        row = data.iloc[0]

        return dict(
            zip(
                BREAST_FEATURES,
                row.iloc[2:].astype(float).tolist()
            )
        )


def main():
    print("\nDASHBOARD PREDICTION INTEGRATION TEST")
    print("=" * 55)

    passed = 0
    failed = 0

    for dataset_name in DATASETS:
        print(f"\nDataset: {dataset_name.upper()}")

        sample = load_sample(dataset_name)

        for model_name in SUPPORTED_MODELS:
            try:
                result = predict_disease(
                    dataset_name,
                    sample,
                    model_name
                )

                assert result["predicted_class"] in [0, 1]

                probabilities = result["class_probabilities"]

                assert len(probabilities) == 2
                assert abs(sum(probabilities.values()) - 1.0) < 0.0001

                print(f"  PASS: {model_name}")
                passed += 1

            except Exception as error:
                print(f"  FAIL: {model_name} - {error}")
                failed += 1

    print("\n" + "=" * 55)
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")
    print("=" * 55)

    if failed == 0:
        print("\nAll dashboard prediction integration tests passed!")
    else:
        print("\nSome integration tests failed. Review the errors above.")


if __name__ == "__main__":
    main()

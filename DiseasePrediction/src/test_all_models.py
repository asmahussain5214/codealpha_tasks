
from preprocessing import (
    load_heart_data,
    load_diabetes_data,
    load_breast_cancer_data
)

from predict import predict_disease, SUPPORTED_MODELS


def main():

    datasets = {
        "heart": load_heart_data,
        "diabetes": load_diabetes_data,
        "breast_cancer": load_breast_cancer_data
    }

    passed = 0
    failed = 0

    print("\nALL MODEL PREDICTION TESTS")
    print("=" * 65)

    for dataset_name, loader in datasets.items():

        X, _ = loader()
        sample = X.iloc[0].to_dict()

        for model_name in sorted(SUPPORTED_MODELS):

            try:
                result = predict_disease(
                    dataset_name,
                    sample,
                    model_name
                )

                assert result["predicted_class"] in [0, 1]
                assert abs(
                    sum(result["class_probabilities"].values()) - 1
                ) < 0.001

                print(
                    f"PASS | {dataset_name:15} | {model_name}"
                )
                passed += 1

            except Exception as error:
                print(
                    f"FAIL | {dataset_name:15} | "
                    f"{model_name} | {error}"
                )
                failed += 1

    print("\n" + "=" * 65)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print("=" * 65)


if __name__ == "__main__":
    main()

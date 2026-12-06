
from preprocessing import (
    load_heart_data,
    load_diabetes_data,
    load_breast_cancer_data
)

from predict import predict_disease


def test_prediction(dataset_name, loader):

    print("\n" + "=" * 55)
    print(f"TESTING: {dataset_name.upper()}")
    print("=" * 55)

    X, y = loader()

    # Use an existing dataset record for a software test
    sample = X.iloc[0].to_dict()

    result = predict_disease(
        dataset_name=dataset_name,
        input_data=sample,
        model_name="random_forest"
    )

    print("Prediction generated successfully.")
    print("Model:", result["model"])
    print("Predicted class:", result["predicted_class"])
    print("Class probabilities:",
          result["class_probabilities"])


def main():

    datasets = {
        "heart": load_heart_data,
        "diabetes": load_diabetes_data,
        "breast_cancer": load_breast_cancer_data
    }

    for name, loader in datasets.items():
        test_prediction(name, loader)

    print("\n" + "=" * 55)
    print("ALL PREDICTION SMOKE TESTS COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()

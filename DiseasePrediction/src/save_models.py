
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier

from preprocessing import (
    load_heart_data,
    load_diabetes_data,
    load_breast_cancer_data,
    prepare_dataset
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def get_models():

    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "svm": CalibratedClassifierCV(
            estimator=SVC(kernel="rbf"),
            method="sigmoid",
            cv=5
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }


# --------------------------------------------------
# SAVE MODEL AND PREPROCESSOR
# --------------------------------------------------

def save_artifacts(
    dataset_key,
    model_name,
    model,
    preprocessor,
    feature_names
):

    output_dir = MODEL_DIR / dataset_key
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{model_name}.joblib"
    preprocessor_path = output_dir / f"{model_name}_preprocessor.joblib"
    feature_path = output_dir / f"{model_name}_features.json"

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)

    with open(feature_path, "w", encoding="utf-8") as file:
        json.dump(feature_names, file, indent=4)

    print(f"Saved model: {model_path.name}")
    print(f"Saved preprocessor: {preprocessor_path.name}")


# --------------------------------------------------
# TRAIN AND SAVE ONE DATASET
# --------------------------------------------------

def train_dataset(dataset_key, loader):

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_key.upper()}")
    print("=" * 65)

    X, y = loader()

    prepared = prepare_dataset(
        dataset_key,
        X,
        y
    )

    X_train = prepared["X_train"]
    X_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]

    preprocessor = prepared["preprocessor"]
    feature_names = prepared["feature_names"]

    dataset_results = []

    for model_name, model in get_models().items():

        print(f"\nTraining and saving: {model_name}")

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Dataset": dataset_key,
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_test, probabilities
            ),
            "Training Time (seconds)": round(training_time, 4)
        }

        dataset_results.append(metrics)

        save_artifacts(
            dataset_key,
            model_name,
            model,
            preprocessor,
            feature_names
        )

        print(
            f"Accuracy: {metrics['Accuracy']:.4f} | "
            f"F1 Score: {metrics['F1 Score']:.4f} | "
            f"ROC-AUC: {metrics['ROC-AUC']:.4f}"
        )

    return dataset_results


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    datasets = {
        "heart": load_heart_data,
        "diabetes": load_diabetes_data,
        "breast_cancer": load_breast_cancer_data
    }

    all_results = []

    print("\nMODEL TRAINING AND PERSISTENCE")
    print("=" * 65)

    for dataset_key, loader in datasets.items():

        results = train_dataset(
            dataset_key,
            loader
        )

        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    metrics_path = REPORT_DIR / "persisted_model_metrics.csv"

    results_df.to_csv(
        metrics_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("ALL MODELS AND PREPROCESSORS SAVED SUCCESSFULLY")
    print("=" * 65)

    print("\nTotal models saved:", len(all_results))
    print("Metrics saved:", metrics_path)

    print("\nModel directories:")
    for dataset_key in datasets:
        print(MODEL_DIR / dataset_key)


if __name__ == "__main__":
    main()

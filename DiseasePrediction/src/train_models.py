
from pathlib import Path
import time

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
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
REPORT_DIR = BASE_DIR / "reports" / "training"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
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
# MODEL TRAINING AND EVALUATION
# --------------------------------------------------

def train_and_evaluate(dataset_name, X_train, X_test,
                       y_train, y_test):

    results = []

    models = get_models()

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")
        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Dataset": dataset_name,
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

        results.append(metrics)

        print(
            f"Accuracy:  {metrics['Accuracy']:.4f}\n"
            f"Precision: {metrics['Precision']:.4f}\n"
            f"Recall:    {metrics['Recall']:.4f}\n"
            f"F1 Score:  {metrics['F1 Score']:.4f}\n"
            f"ROC-AUC:   {metrics['ROC-AUC']:.4f}\n"
            f"Time:      {training_time:.4f} seconds"
        )

    return results


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    datasets = {
        "Heart Disease": load_heart_data,
        "Diabetes": load_diabetes_data,
        "Breast Cancer": load_breast_cancer_data
    }

    all_results = []

    print("\n" + "=" * 65)
    print("MULTI-DISEASE MACHINE LEARNING MODEL TRAINING")
    print("=" * 65)

    for dataset_name, loader in datasets.items():

        print(f"\n\nDATASET: {dataset_name.upper()}")
        print("-" * 65)

        X, y = loader()

        prepared = prepare_dataset(
            dataset_name.lower().replace(" ", "_")
            if dataset_name != "Heart Disease"
            else "heart",
            X,
            y
        )

        results = train_and_evaluate(
            dataset_name,
            prepared["X_train"],
            prepared["X_test"],
            prepared["y_train"],
            prepared["y_test"]
        )

        all_results.extend(results)

    # Save comparison results
    results_df = pd.DataFrame(all_results)

    output_path = REPORT_DIR / "model_comparison.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("\nMODEL COMPARISON:")
    print(
        results_df[
            ["Dataset", "Model", "Accuracy", "F1 Score", "ROC-AUC"]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

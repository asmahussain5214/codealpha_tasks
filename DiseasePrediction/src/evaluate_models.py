
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from xgboost import XGBClassifier

from preprocessing import (
    load_heart_data,
    load_diabetes_data,
    load_breast_cancer_data,
    prepare_dataset
)


# --------------------------------------------------
# PROJECT PATHS AND VISUAL SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports" / "evaluation"

CONFUSION_DIR = REPORT_DIR / "confusion_matrices"
ROC_DIR = REPORT_DIR / "roc_curves"
IMPORTANCE_DIR = REPORT_DIR / "feature_importance"

for folder in [CONFUSION_DIR, ROC_DIR, IMPORTANCE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "SVM": CalibratedClassifierCV(
            estimator=SVC(kernel="rbf"),
            method="sigmoid",
            cv=5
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
# CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(
    dataset_name,
    model_name,
    y_test,
    predictions
):

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Class 0", "Class 1"]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{dataset_name} - {model_name}\nConfusion Matrix",
        fontsize=13,
        fontweight="bold"
    )

    fig.tight_layout()

    filename = (
        f"{dataset_name.lower().replace(' ', '_')}_"
        f"{model_name.lower().replace(' ', '_')}.png"
    )

    fig.savefig(
        CONFUSION_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# ROC CURVES
# --------------------------------------------------

def save_roc_curves(dataset_name, roc_data):

    fig, ax = plt.subplots(figsize=(9, 7))

    for model_name, data in roc_data.items():

        fpr, tpr, auc_value = data

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {auc_value:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    ax.set_title(
        f"{dataset_name} - ROC Curve Comparison",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    filename = (
        f"{dataset_name.lower().replace(' ', '_')}_roc_comparison.png"
    )

    fig.savefig(
        ROC_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

def save_feature_importance(
    dataset_name,
    model_name,
    model,
    feature_names
):

    if not hasattr(model, "feature_importances_"):
        return

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        IMPORTANCE_DIR /
        f"{dataset_name.lower().replace(' ', '_')}_"
        f"{model_name.lower().replace(' ', '_')}.csv",
        index=False
    )

    top_features = importance.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.barplot(
        data=top_features,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title(
        f"{dataset_name} - {model_name}\nTop 15 Feature Importances",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    fig.savefig(
        IMPORTANCE_DIR /
        f"{dataset_name.lower().replace(' ', '_')}_"
        f"{model_name.lower().replace(' ', '_')}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# EVALUATE ONE DATASET
# --------------------------------------------------

def evaluate_dataset(dataset_name, loader, dataset_key):

    print(f"\nDATASET: {dataset_name.upper()}")
    print("=" * 60)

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

    feature_names = prepared["feature_names"]

    results = []
    roc_data = {}

    for model_name, model in get_models().items():

        print(f"\nEvaluating {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        auc_value = roc_auc_score(
            y_test,
            probabilities
        )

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
            "ROC-AUC": auc_value
        }

        results.append(metrics)

        # Confusion matrix
        save_confusion_matrix(
            dataset_name,
            model_name,
            y_test,
            predictions
        )

        # ROC curve data
        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        roc_data[model_name] = (
            fpr,
            tpr,
            auc_value
        )

        # Tree-based feature importance
        save_feature_importance(
            dataset_name,
            model_name,
            model,
            feature_names
        )

        print(
            f"Accuracy: {metrics['Accuracy']:.4f} | "
            f"F1: {metrics['F1 Score']:.4f} | "
            f"ROC-AUC: {metrics['ROC-AUC']:.4f}"
        )

    save_roc_curves(
        dataset_name,
        roc_data
    )

    return results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    datasets = [
        (
            "Heart Disease",
            load_heart_data,
            "heart"
        ),
        (
            "Diabetes",
            load_diabetes_data,
            "diabetes"
        ),
        (
            "Breast Cancer",
            load_breast_cancer_data,
            "breast_cancer"
        )
    ]

    all_results = []

    print("\nDETAILED MODEL EVALUATION")
    print("=" * 60)

    for dataset_name, loader, dataset_key in datasets:

        results = evaluate_dataset(
            dataset_name,
            loader,
            dataset_key
        )

        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    output_file = REPORT_DIR / "evaluation_summary.csv"

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("DETAILED EVALUATION COMPLETED")
    print("=" * 60)

    print("\nEvaluation Summary:")
    print(
        results_df[
            ["Dataset", "Model", "Accuracy", "Recall", "F1 Score", "ROC-AUC"]
        ].to_string(index=False)
    )

    print(f"\nReports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()

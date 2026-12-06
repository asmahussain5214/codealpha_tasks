# CREDORA — Credit Intelligence Platform

A machine learning-powered credit scoring and risk assessment application built with Python and Streamlit.

CREDORA allows users to assess credit risk using trained classification models, compare model predictions, explore feature importance, and maintain a history of prediction results.

## Overview

CREDORA is an educational machine learning project based on the German Credit dataset. It uses three classification algorithms to estimate whether an applicant belongs to the Good or Bad credit-risk category.

The platform combines machine learning predictions with an interactive dashboard, model comparison, explainability, and SQLite-based prediction history.

> **Disclaimer:** CREDORA is an educational prototype. Its predictions are not financial advice and must not be used to approve or reject real loan applications.

## Key Features

- **Interactive Dashboard** — Dataset statistics, credit-class distribution, and quick navigation.
- **Credit Prediction** — Submit applicant information using 20 input features.
- **Multiple ML Models** — Logistic Regression, Decision Tree, and Random Forest.
- **Model Comparison** — Run all three models on the same applicant inputs and compare their predictions.
- **Prediction Probabilities** — View estimated Good and Bad class probabilities.
- **Model Explainability** — Explore feature importance across trained models.
- **Prediction History** — Save and review individual predictions and grouped model comparisons.
- **CSV Export** — Download prediction results and filtered history.
- **Risk Analytics** — Explore the distribution of credit-risk categories.
- **Customer Records** — Browse the original dataset.
- **SQLite Database** — Persist prediction history locally.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly |
| Model Storage | Joblib |
| Database | SQLite |
| Dataset | German Credit Dataset |
| Development Environment | Visual Studio Code |

## Machine Learning Models

CREDORA uses three classification algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

Each model is trained using a preprocessing pipeline containing numerical and categorical transformations.

## Dataset

**Dataset:** German Credit Dataset

- Total observations: 1,000
- Input features: 20
- Target variable: `credit_risk`
- Good credit records: 700
- Bad credit records: 300

The dataset contains both numerical and categorical applicant attributes.

## Model Evaluation Results

The models were evaluated using an 80/20 stratified train-test split with `random_state=42`.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7500 | 0.5581 | 0.8000 | 0.6575 | 0.8058 |
| Decision Tree | 0.5700 | 0.3774 | 0.6667 | 0.4819 | 0.5990 |
| Random Forest | 0.7250 | 0.5316 | 0.7000 | 0.6043 | 0.8012 |

Logistic Regression achieved the highest ROC-AUC score in this evaluation.

These results represent one test split and do not guarantee performance on unseen real-world applications.

## Project Structure

```text
CreditScoringModel/
│
├── assets/
│   └── css/
│       └── style.css
│
├── components/
│   ├── layout.py
│   └── sidebar.py
│
├── database/
│   └── credora_history.db
│
├── dataset/
│   └── german_credit.csv
│
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   └── random_forest.joblib
│
├── notebooks/
│
├── pages/
│   ├── credit_prediction.py
│   ├── model_explainability.py
│   └── ...
│
├── src/
│   ├── download_data.py
│   ├── inspect_data.py
│   ├── train_model.py
│   └── visualize_results.py
│
├── utils/
│   ├── feature_config.py
│   ├── prediction_engine.py
│   ├── history_store.py
│   └── explainability.py
│
├── docs/
│   └── PROJECT_DOCUMENTATION.md
│
├── app.py
├── model_results.csv
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CreditScoringModel
```

Replace the placeholder with your actual repository URL.

### 2. Create a virtual environment

For Windows:

```powershell
py -3.13 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, normally:

```text
http://localhost:8501
```

## Application Workflow

1. Open the CREDORA dashboard.
2. Navigate to Credit Prediction.
3. Enter the applicant's information.
4. Select a single model or Compare All Models.
5. Submit the assessment.
6. Review the classification and probability outputs.
7. Open Prediction History to review saved results.
8. Export the results as CSV when needed.

## Prediction History

CREDORA uses a local SQLite database to store prediction records.

Individual predictions are stored separately. When all three models are compared, their records share a comparison ID so they can be displayed together in Prediction History.

The application also supports searching, classification filtering, CSV export, and clearing saved history.

## Explainability

CREDORA provides feature-importance analysis for the trained models.

- Logistic Regression: mean absolute model coefficients.
- Decision Tree: impurity-based feature importance.
- Random Forest: impurity-based feature importance.

Feature importance indicates how the fitted models use input features. It does not establish causation or prove that a model is fair.

## Limitations

- The project uses a relatively small dataset of 1,000 observations.
- Evaluation is based on a single train-test split.
- The dataset may not represent current lending conditions.
- Sensitive attributes and potential dataset bias require careful fairness evaluation.
- Model probabilities are estimates, not guaranteed outcomes.
- The application is not intended for real-world lending decisions.

## Future Enhancements

- Cross-validation and hyperparameter optimization.
- Fairness and bias evaluation.
- SHAP-based model explanations.
- More extensive model monitoring.
- Improved database and reporting capabilities.
- Deployment to a cloud hosting platform.

## Project Purpose

CREDORA demonstrates the practical application of machine learning, data preprocessing, model evaluation, explainability, interactive application development, and database integration in a credit-risk assessment use case.

**CREDORA | CREDIT INTELLIGENCE**
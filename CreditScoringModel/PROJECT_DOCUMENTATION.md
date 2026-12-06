# CREDORA — Technical Project Documentation

## 1. Introduction

CREDORA is a machine learning-based credit scoring and risk assessment application developed using Python and Streamlit.

The application accepts applicant information, processes the input through trained machine learning pipelines, and predicts a credit-risk category.

The system supports three classification models, model comparison, prediction probability analysis, feature importance visualization, and persistent prediction history.

### 1.1 Project Objectives

- Build a machine learning-based credit-risk classification system.
- Compare multiple classification algorithms.
- Process numerical and categorical applicant attributes.
- Display prediction probabilities.
- Provide model explainability.
- Store prediction records in a local database.
- Develop an interactive application for exploring model outputs.

## 2. System Architecture

CREDORA follows a modular application architecture.

### 2.1 Architecture Components

**Presentation Layer**

Streamlit provides the user interface, navigation, dashboards, input forms, charts, and result displays.

**Application Layer**

The application coordinates user input, model execution, result presentation, and navigation.

**Machine Learning Layer**

Scikit-learn pipelines perform preprocessing and classification using the saved models.

**Data Layer**

Pandas manages dataset operations, while SQLite stores prediction history.

**Explainability Layer**

The explainability module calculates and groups feature importance for model interpretation.

### 2.2 Application Workflow

```text
                USER
                  |
                  v
          STREAMLIT INTERFACE
                  |
                  v
           CREDIT ASSESSMENT
                  |
                  v
           INPUT VALIDATION
                  |
                  v
        PREPROCESSING PIPELINE
                  |
                  v
          MACHINE LEARNING
                  |
        +---------+---------+
        |         |         |
        v         v         v
    LOGISTIC   DECISION   RANDOM
   REGRESSION    TREE     FOREST
        |         |         |
        +---------+---------+
                  |
                  v
          PREDICTION OUTPUT
                  |
        +---------+----------+
        |                    |
        v                    v
   RESULT DISPLAY       SQLITE DATABASE
        |                    |
        v                    v
   MODEL ANALYSIS       PREDICTION HISTORY
```

## 3. Dataset Description

### 3.1 Dataset Information

CREDORA uses the German Credit Dataset.

| Property | Description |
|---|---|
| Dataset size | 1,000 observations |
| Input features | 20 |
| Target column | `credit_risk` |
| Numerical features | 7 |
| Categorical features | 13 |
| Good credit records | 700 |
| Bad credit records | 300 |

### 3.2 Target Variable

The target variable is `credit_risk`.

It contains two categories:

- Good
- Bad

For model training, the categories are encoded as:

- Good = 0
- Bad = 1

### 3.3 Data Inspection

The dataset was inspected for:

- Missing values.
- Duplicate records.
- Feature data types.
- Numerical and categorical attributes.
- Target-class distribution.

The inspected dataset contained no missing values or duplicate records.

## 4. Data Preprocessing

Numerical and categorical features require different preprocessing techniques.

### 4.1 Numerical Features

The numerical preprocessing pipeline uses:

1. Median imputation.
2. Standard scaling.

Median imputation provides a replacement strategy for missing numerical values.

Standard scaling transforms numerical features to a common scale.

### 4.2 Categorical Features

The categorical preprocessing pipeline uses:

1. Most-frequent-value imputation.
2. One-hot encoding.

One-hot encoding converts categorical values into numerical representations suitable for machine learning algorithms.

### 4.3 Combined Preprocessing

A combined preprocessing pipeline applies the appropriate transformations to numerical and categorical columns.

The preprocessing pipeline is integrated with each classifier so that the same transformations are applied consistently during training and prediction.

## 5. Machine Learning Models

CREDORA uses three supervised classification algorithms.

### 5.1 Logistic Regression

Logistic Regression is a classification algorithm that estimates the probability of belonging to a class.

It is used as a baseline classification model.

### 5.2 Decision Tree

A Decision Tree makes predictions through a sequence of feature-based decision rules.

It can represent non-linear relationships and is relatively easy to interpret.

### 5.3 Random Forest

Random Forest combines multiple decision trees to produce a classification result.

It uses an ensemble approach to improve predictive performance compared with relying on a single tree.

## 6. Model Training

The dataset is divided into training and testing subsets.

| Parameter | Configuration |
|---|---|
| Training proportion | 80% |
| Testing proportion | 20% |
| Splitting method | Stratified |
| Random state | 42 |

Stratified splitting maintains the approximate target-class proportions in both subsets.

Each model is trained using the preprocessing pipeline and saved as a Joblib model artifact.

### Saved Models

- `logistic_regression.joblib`
- `decision_tree.joblib`
- `random_forest.joblib`

## 7. Model Evaluation

The trained models are evaluated using five classification metrics.

### 7.1 Accuracy

Accuracy measures the proportion of correct predictions.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

### 7.2 Precision

Precision measures the proportion of predicted positive cases that are actually positive.

\[
Precision = \frac{TP}{TP+FP}
\]

### 7.3 Recall

Recall measures the proportion of actual positive cases correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

### 7.4 F1 Score

F1 Score is the harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

### 7.5 ROC-AUC

ROC-AUC measures how effectively a classifier distinguishes between the two classes across different classification thresholds.

### 7.6 Evaluation Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7500 | 0.5581 | 0.8000 | 0.6575 | 0.8058 |
| Decision Tree | 0.5700 | 0.3774 | 0.6667 | 0.4819 | 0.5990 |
| Random Forest | 0.7250 | 0.5316 | 0.7000 | 0.6043 | 0.8012 |

Logistic Regression achieved the highest ROC-AUC of 0.8058 in the recorded evaluation.

The reported precision, recall, and F1 values correspond to the positive class used in the evaluation configuration. In this project, the positive class is Bad (1).

These values represent one stratified test split. Further validation is required before drawing conclusions about general performance.

## 8. Prediction Engine

The prediction engine is responsible for loading saved models and processing applicant input.

### Main Responsibilities

- Load the selected trained model.
- Validate input fields.
- Apply the saved preprocessing pipeline.
- Generate the predicted class.
- Calculate Good and Bad class probabilities.
- Return structured prediction results.

### Prediction Output

The prediction engine returns:

- Model name.
- Predicted class.
- Classification label.
- Good-class probability.
- Bad-class probability.

### Model Comparison

Compare All Models executes the same applicant input through all three saved model pipelines.

The results are displayed together so that differences in classification and estimated probabilities can be examined.

## 9. Model Explainability

CREDORA provides feature-importance analysis to help users understand which input features contribute most to the fitted models.

### 9.1 Logistic Regression

Feature importance is calculated using the mean absolute values of model coefficients.

### 9.2 Decision Tree

Feature importance is obtained from the model's impurity-based feature importance values.

### 9.3 Random Forest

Feature importance is calculated using the ensemble model's impurity-based importance values.

### 9.4 Feature Grouping

One-hot encoded columns are grouped by their original input attributes to provide a more understandable feature-level summary.

The importance calculations differ between linear and tree-based models. Their values should not be interpreted as directly equivalent measurements.

Feature importance is not proof of causation or fairness.

## 10. Database Design

CREDORA uses SQLite for local prediction-history storage.

Database file:

`database/credora_history.db`

### 10.1 Prediction History Table

The `prediction_history` table stores the following fields:

| Column | Description |
|---|---|
| `id` | Unique prediction record identifier |
| `created_at` | Prediction creation timestamp |
| `model_name` | Model used for prediction |
| `classification` | Good or Bad output |
| `good_probability` | Estimated Good-class probability |
| `bad_probability` | Estimated Bad-class probability |
| `comparison_id` | Shared identifier for grouped model comparisons |

### 10.2 Individual Prediction Storage

A single-model assessment creates one prediction record.

### 10.3 Comparison Storage

A Compare All Models assessment creates three records, one for each model.

All three records share the same comparison ID. This allows the history page to display them as one grouped comparison.

### 10.4 History Management

The application supports:

- Viewing saved predictions.
- Grouping comparison records.
- Searching by model or identifier.
- Filtering by classification.
- Exporting filtered history as CSV.
- Clearing all saved prediction records.

Older records without a comparison ID are displayed as individual predictions.

## 11. User Interface Modules

### Dashboard

Displays dataset statistics, target-class distribution, dataset quality information, and quick navigation.

### Credit Prediction

Accepts applicant information and generates predictions using one or all three models.

### Customer Records

Displays the original German Credit dataset.

### Risk Analytics

Displays credit-class distribution and dataset patterns.

### Model Performance

Displays evaluation metrics and model-comparison charts.

### Model Explainability

Displays feature importance for the trained models.

### Prediction History

Displays individual prediction records and grouped model comparisons.

### Settings

Displays application information and configuration details.

## 12. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive application interface |
| Pandas | Data processing |
| Scikit-learn | Machine learning and preprocessing |
| Plotly | Interactive visualizations |
| Joblib | Saving and loading trained models |
| SQLite | Prediction-history storage |
| HTML/CSS | Interface styling |

## 13. Testing and Verification

The application was tested through the following functional workflows:

- Application startup.
- Dashboard and navigation.
- Single-model prediction.
- Compare All Models execution.
- Comparison CSV download.
- Prediction-history display.
- Grouped comparison history.
- History filtering and search.
- History CSV export.
- Database persistence after application restart.
- Existing application pages and visualizations.

Testing confirms the reported workflows were operational during project verification. It does not constitute independent model validation or a formal software security audit.

## 14. Limitations and Ethical Considerations

CREDORA is an educational prototype and has important limitations.

1. The dataset contains only 1,000 observations.
2. Evaluation uses a single train-test split.
3. Historical data may not represent current financial conditions.
4. Sensitive attributes are present in the dataset and require fairness assessment.
5. Feature importance does not establish causation.
6. Predicted probabilities are model estimates and are not guarantees.
7. Model performance does not establish suitability for real-world lending decisions.

A production credit-scoring system would require much broader validation, fairness testing, privacy safeguards, security controls, regulatory review, and ongoing monitoring.

## 15. Future Scope

Potential improvements include:

- Cross-validation.
- Hyperparameter optimization.
- SHAP-based explainability.
- Fairness and bias evaluation.
- Model monitoring.
- Improved user authentication and access control.
- More comprehensive reporting.
- Cloud deployment.
- Automated testing and continuous integration.

## 16. Conclusion

CREDORA demonstrates how machine learning can be integrated into an interactive credit-risk assessment application.

The project covers data inspection, preprocessing, model training, evaluation, prediction, model comparison, explainability, visualization, and database integration.

It provides a practical demonstration of an end-to-end machine learning application using Python and Streamlit.

**CREDORA | CREDIT INTELLIGENCE**
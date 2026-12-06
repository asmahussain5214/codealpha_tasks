
import streamlit as st

from src.predict import (
    predict_disease,
    get_required_features,
    SUPPORTED_MODELS
)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

DATASET_LABELS = {
    "Heart Disease": "heart",
    "Diabetes": "diabetes",
    "Breast Cancer": "breast_cancer"
}

MODEL_LABELS = {
    "Logistic Regression": "logistic_regression",
    "Support Vector Machine": "svm",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost"
}


# --------------------------------------------------
# HEART DISEASE FEATURE CONFIGURATION
# --------------------------------------------------

HEART_FIELDS = {
    "age": ("Age", 1, 100, 50, 1),

    "sex": (
        "Sex code (0 or 1, as encoded in source dataset)",
        [0, 1],
        1
    ),

    "cp": (
        "Chest Pain Type",
        [1, 2, 3, 4],
        1
    ),

    "trestbps": (
        "Resting Blood Pressure",
        50, 250, 120, 1
    ),

    "chol": (
        "Serum Cholesterol",
        50, 600, 200, 1
    ),

    "fbs": (
        "Fasting Blood Sugar > 120",
        [0, 1],
        0
    ),

    "restecg": (
        "Resting ECG",
        [0, 1, 2],
        0
    ),

    "thalach": (
        "Maximum Heart Rate",
        50, 250, 150, 1
    ),

    "exang": (
        "Exercise-Induced Angina",
        [0, 1],
        0
    ),

    "oldpeak": (
        "ST Depression",
        0.0, 10.0, 1.0, 0.1
    ),

    "slope": (
        "Slope",
        [1, 2, 3],
        1
    ),

    "ca": (
        "Major Vessels",
        [0, 1, 2, 3],
        0
    ),

    "thal": (
        "Thalassemia Category",
        [3, 6, 7],
        3
    )
}


# --------------------------------------------------
# DIABETES FEATURE CONFIGURATION
# --------------------------------------------------

DIABETES_FIELDS = {
    "Pregnancies": (
        "Pregnancies",
        0, 20, 2, 1
    ),

    "Glucose": (
        "Glucose",
        0, 250, 120, 1
    ),

    "BloodPressure": (
        "Blood Pressure",
        0, 180, 70, 1
    ),

    "SkinThickness": (
        "Skin Thickness",
        0, 100, 20, 1
    ),

    "Insulin": (
        "Insulin",
        0, 900, 80, 1
    ),

    "BMI": (
        "BMI",
        0.0, 70.0, 25.0, 0.1
    ),

    "DiabetesPedigreeFunction": (
        "Diabetes Pedigree Function",
        0.0, 3.0, 0.5, 0.01
    ),

    "Age": (
        "Age",
        1, 100, 30, 1
    )
}


# --------------------------------------------------
# INPUT FORM GENERATION
# --------------------------------------------------

def render_feature_inputs(dataset_name):

    features = get_required_features(dataset_name)

    input_data = {}

    st.markdown("### Enter Dataset Features")

    # ----------------------------------------------
    # HEART DISEASE INPUTS
    # ----------------------------------------------

    if dataset_name == "heart":

        st.caption(
            "Enter values using the original UCI Cleveland "
            "dataset encoding."
        )

        st.info(
            "These fields are for academic dataset experimentation. "
            "Use valid dataset records rather than personal health measurements."
        )

        columns = st.columns(2)

        categorical_features = [
            "sex",
            "cp",
            "fbs",
            "restecg",
            "exang",
            "slope",
            "ca",
            "thal"
        ]

        for index, feature in enumerate(features):

            field = HEART_FIELDS[feature]

            with columns[index % 2]:

                if feature in categorical_features:

                    label, options, default = field

                    input_data[feature] = st.selectbox(
                        label,
                        options,
                        index=options.index(default),
                        key=f"heart_{feature}"
                    )

                else:

                    label, minimum, maximum, default, step = field

                    input_data[feature] = st.number_input(
                        label,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=step,
                        key=f"heart_{feature}"
                    )

    # ----------------------------------------------
    # DIABETES INPUTS
    # ----------------------------------------------

    elif dataset_name == "diabetes":

        st.caption(
            "Enter numerical features using the "
            "Pima Indians Diabetes dataset format."
        )

        st.info(
            "This form is intended for academic dataset experimentation, "
            "not personal health assessment."
        )

        columns = st.columns(2)

        for index, feature in enumerate(features):

            label, minimum, maximum, default, step = (
                DIABETES_FIELDS[feature]
            )

            with columns[index % 2]:

                input_data[feature] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    key=f"diabetes_{feature}"
                )

    # ----------------------------------------------
    # BREAST CANCER INPUTS
    # ----------------------------------------------

    elif dataset_name == "breast_cancer":

        st.caption(
            "Enter all 30 numerical features from the "
            "Wisconsin Diagnostic Breast Cancer dataset."
        )

        st.info(
            "This dataset requires measurements extracted "
            "from a digitized breast mass image. This interface "
            "is intended for academic model experimentation, "
            "not personal medical assessment."
        )

        with st.expander(
            "View feature groups",
            expanded=False
        ):

            st.write("Mean measurements")

            st.write(
                ", ".join(features[0:10])
            )

            st.write("Standard error measurements")

            st.write(
                ", ".join(features[10:20])
            )

            st.write("Worst measurements")

            st.write(
                ", ".join(features[20:30])
            )

        columns = st.columns(3)

        for index, feature in enumerate(features):

            with columns[index % 3]:

                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    max_value=100000.0,
                    value=0.0,
                    step=0.01,
                    format="%.4f",
                    key=f"breast_{feature}"
                )

    return input_data


# --------------------------------------------------
# RESULT DISPLAY
# --------------------------------------------------

def render_prediction_result(result):

    st.divider()

    st.markdown("### Prediction Result")

    predicted_class = result["predicted_class"]

    if result["dataset"] == "heart":

        class_label = (
            "Dataset class 0"
            if predicted_class == 0
            else "Dataset class 1"
        )

    elif result["dataset"] == "diabetes":

        class_label = (
            "Dataset class 0"
            if predicted_class == 0
            else "Dataset class 1"
        )

    else:

        class_label = (
            "Benign (class 0)"
            if predicted_class == 0
            else "Malignant (class 1)"
        )

    st.markdown(
        f"#### {class_label}"
    )

    st.caption(
        f"Model used: "
        f"{result['model'].replace('_', ' ').title()}"
    )

    st.markdown("#### Class probabilities")

    for class_name, probability in (
        result["class_probabilities"].items()
    ):

        percentage = probability * 100

        st.write(
            f"Class {class_name}: {percentage:.2f}%"
        )

        st.progress(
            float(probability)
        )

    st.warning(
        "Experimental machine-learning output only. "
        "This result is not a medical diagnosis or "
        "a substitute for professional medical assessment."
    )


# --------------------------------------------------
# MAIN PREDICTION PAGE
# --------------------------------------------------

def render_prediction_page():

    st.title("Disease Prediction")

    st.caption(
        "Explore trained classification models using "
        "dataset-based feature inputs."
    )

    # Dataset selection

    dataset_label = st.selectbox(
        "Select Dataset",
        list(DATASET_LABELS.keys())
    )

    dataset_name = DATASET_LABELS[dataset_label]

    # Model selection

    model_label = st.selectbox(
        "Select Machine Learning Algorithm",
        list(MODEL_LABELS.keys())
    )

    model_name = MODEL_LABELS[model_label]

    st.divider()

    # Prediction form

    with st.form("prediction_form"):

        input_data = render_feature_inputs(
            dataset_name
        )

        submitted = st.form_submit_button(
            "Run Model Prediction",
            use_container_width=True
        )

    # Prediction execution

    if submitted:

        try:

            with st.spinner(
                "Processing input through the trained model..."
            ):

                result = predict_disease(
                    dataset_name=dataset_name,
                    input_data=input_data,
                    model_name=model_name
                )

            render_prediction_result(result)

        except Exception as error:

            st.error(
                f"Prediction could not be completed: {error}"
            )

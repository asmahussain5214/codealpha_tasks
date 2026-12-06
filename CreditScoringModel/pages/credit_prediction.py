
import html
import pandas as pd
import streamlit as st

from components.layout import page_header
from utils.feature_config import NUMERIC_FIELDS, CATEGORICAL_OPTIONS
from utils.prediction_engine import (
    predict_credit_risk,
    compare_credit_models,
)
from utils.history_store import (
    save_prediction,
    save_comparison,
)


# ==================================================
# CREDORA COLOUR SYSTEM
# ==================================================

COLORS = {
    "background": "#F4F6F8",
    "surface": "#FFFFFF",
    "text": "#263746",
    "muted": "#526575",
    "teal": "#167C80",
    "teal_dark": "#145C59",
    "amber": "#A96D32",
    "border": "#DCE4E8",
}


# ==================================================
# PAGE-SPECIFIC DESIGN SYSTEM
# ==================================================

st.markdown(
    """
    <style>
    .credora-panel {
        box-sizing: border-box;
        width: 100%;
        padding: 17px 20px;
        margin: 12px 0;
        border-radius: 10px;
        font-size: 14px;
        line-height: 1.7;
    }

    .credora-panel,
    .credora-panel * {
        opacity: 1 !important;
        visibility: visible !important;
    }

    .credora-panel strong {
        font-weight: 800;
    }

    .credora-panel p {
        margin: 5px 0 0;
    }

    .credora-intro {
        background: #EAF2F6 !important;
        color: #263746 !important;
        border: 1px solid #D5E3EA;
        border-left: 4px solid #167C80;
    }

    .credora-intro * {
        color: #263746 !important;
    }

    .credora-good {
        background: #E7F4F1 !important;
        color: #145C59 !important;
        border: 1px solid #B9DCD3;
        border-left: 5px solid #167C80;
    }

    .credora-good * {
        color: #145C59 !important;
    }

    .credora-bad {
        background: #FFF4E5 !important;
        color: #704516 !important;
        border: 1px solid #E8D0AA;
        border-left: 5px solid #B77935;
    }

    .credora-bad * {
        color: #704516 !important;
    }

    .credora-error {
        background: #FCEDEC !important;
        color: #842F2B !important;
        border: 1px solid #E9C4C1;
        border-left: 5px solid #B84B43;
    }

    .credora-error * {
        color: #842F2B !important;
    }

    .credora-save {
        background: #E7F4F1 !important;
        color: #145C59 !important;
        border: 1px solid #B9DCD3;
    }

    .credora-save * {
        color: #145C59 !important;
    }

    .credora-note {
        background: #EAF2F6 !important;
        color: #263746 !important;
        border: 1px solid #D5E3EA;
        border-left: 4px solid #167C80;
    }

    .credora-note * {
        color: #263746 !important;
    }

    .result-card {
        box-sizing: border-box;
        background: #FFFFFF !important;
        color: #263746 !important;
        border: 1px solid #DCE4E8;
        border-radius: 12px;
        padding: 22px;
        min-height: 122px;
    }

    .result-label {
        color: #526575 !important;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.7px;
    }

    .result-value {
        font-size: 30px;
        font-weight: 800;
        margin-top: 12px;
    }

    .result-good {
        color: #167C80 !important;
    }

    .result-bad {
        color: #A96D32 !important;
    }

    .distribution-label {
        display: flex;
        justify-content: space-between;
        gap: 10px;
        margin: 20px 0 8px;
        color: #263746 !important;
        font-size: 14px;
        font-weight: 700;
    }

    .distribution-track {
        width: 100%;
        height: 14px;
        background: #E6ECEF !important;
        border-radius: 20px;
        overflow: hidden;
    }

    .distribution-fill-good {
        height: 14px;
        background: #167C80 !important;
        border-radius: 20px;
    }

    .distribution-fill-bad {
        height: 14px;
        background: #B77935 !important;
        border-radius: 20px;
    }

    .comparison-card {
        box-sizing: border-box;
        background: #FFFFFF !important;
        color: #263746 !important;
        border: 1px solid #DCE4E8;
        border-radius: 12px;
        padding: 20px;
        min-height: 190px;
        margin-bottom: 12px;
    }

    .comparison-card * {
        opacity: 1 !important;
    }

    .comparison-model {
        color: #526575 !important;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 0.4px;
    }

    .comparison-result {
        font-size: 23px;
        font-weight: 800;
        margin: 12px 0;
    }

    .comparison-good {
        color: #167C80 !important;
    }

    .comparison-bad {
        color: #A96D32 !important;
    }

    .comparison-detail {
        color: #526575 !important;
        font-size: 14px;
        line-height: 1.8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# CUSTOM ALERT COMPONENT
# ==================================================

def show_panel(title, message, panel_type="note"):

    safe_title = html.escape(str(title))
    safe_message = html.escape(str(message))

    st.markdown(
        f"""
        <div class="credora-panel credora-{panel_type}">
            <strong>{safe_title}</strong>
            <p>{safe_message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# PAGE HEADER
# ==================================================

page_header(
    title="Credit Assessment",
    description=(
        "Explore machine learning classification "
        "using the German Credit dataset."
    ),
    eyebrow="CREDIT INTELLIGENCE / ASSESSMENT",
)

show_panel(
    "Educational ML Demonstration",
    (
        "This application demonstrates machine learning classification. "
        "Its outputs are not loan approvals or reliable assessments "
        "of an individual's creditworthiness."
    ),
    "intro",
)


# ==================================================
# INPUT HELPERS
# ==================================================

def render_numeric_fields(fields):

    values = {}

    for field in fields:

        config = NUMERIC_FIELDS[field]

        values[field] = st.number_input(
            config["label"],
            min_value=config["min"],
            max_value=config["max"],
            value=config["default"],
            step=1,
            help=f"Unit: {config['unit']}",
            key=f"input_{field}",
        )

    return values


def render_categorical_fields(fields):

    values = {}

    for field in fields:

        config = CATEGORICAL_OPTIONS[field]
        options = config["options"]

        selected = st.selectbox(
            config["label"],
            options=list(options.keys()),
            format_func=lambda code, options=options: (
                f"{options[code]} ({code})"
            ),
            key=f"input_{field}",
        )

        values[field] = selected

    return values


# ==================================================
# ASSESSMENT FORM
# ==================================================

with st.form("credora_assessment_form"):

    st.markdown("### Model Configuration")

    assessment_mode = st.radio(
        "Choose Assessment Mode",
        [
            "Single Model",
            "Compare All Models",
        ],
        horizontal=True,
    )

    model_name = None

    if assessment_mode == "Single Model":

        model_name = st.selectbox(
            "Select Prediction Model",
            [
                "Logistic Regression",
                "Random Forest",
                "Decision Tree",
            ],
        )

    else:

        st.info(
            "The same input will be evaluated by Logistic "
            "Regression, Decision Tree and Random Forest."
        )

    st.caption(
        "All models use their saved preprocessing pipelines."
    )

    st.divider()

    # APPLICANT PROFILE

    st.markdown("### 01 — Applicant Profile")
    st.caption("General profile and employment attributes.")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            personal_data = render_categorical_fields([
                "Attribute7",
                "Attribute9",
                "Attribute15",
                "Attribute17",
            ])

        with col2:

            personal_data.update(
                render_numeric_fields([
                    "Attribute13",
                    "Attribute11",
                    "Attribute18",
                ])
            )

    # FINANCIAL PROFILE

    st.markdown("### 02 — Financial Profile")
    st.caption("Account, savings, property and financial attributes.")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            financial_data = render_categorical_fields([
                "Attribute1",
                "Attribute6",
                "Attribute12",
                "Attribute10",
            ])

        with col2:

            financial_data.update(
                render_numeric_fields([
                    "Attribute5",
                    "Attribute8",
                ])
            )

    # CREDIT HISTORY

    st.markdown("### 03 — Credit History")
    st.caption("Credit history and other financial obligations.")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            credit_data = render_categorical_fields([
                "Attribute3",
                "Attribute4",
                "Attribute14",
                "Attribute19",
                "Attribute20",
            ])

        with col2:

            credit_data.update(
                render_numeric_fields([
                    "Attribute2",
                    "Attribute16",
                ])
            )

    # COMBINE FEATURES

    input_data = {}
    input_data.update(personal_data)
    input_data.update(financial_data)
    input_data.update(credit_data)

    st.divider()

    st.markdown("### Assessment Controls")

    st.caption(
        "Review your selections before running the model."
    )

    submitted = st.form_submit_button(
        "Run Credit Assessment",
        type="primary",
        use_container_width=True,
    )


# ==================================================
# RUN PREDICTION
# ==================================================

if submitted:

    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_comparison", None)
    st.session_state.pop("last_prediction_error", None)
    st.session_state.pop("database_save_error", None)
    st.session_state.pop("comparison_id", None)

    st.session_state["prediction_saved"] = False
    st.session_state["saved_prediction_ids"] = []

    try:

        with st.spinner("Running machine learning model..."):

            if assessment_mode == "Single Model":

                result = predict_credit_risk(
                    input_data=input_data,
                    model_name=model_name,
                )

                st.session_state["last_prediction"] = result

                # Save one individual prediction.
                prediction_id = save_prediction(result)

                st.session_state["saved_prediction_ids"] = [
                    prediction_id
                ]

            else:

                comparison_results = compare_credit_models(
                    input_data=input_data
                )

                st.session_state["last_comparison"] = (
                    comparison_results
                )

                # Save all three results under one shared ID.
                comparison_record = save_comparison(
                    comparison_results
                )

                st.session_state["comparison_id"] = (
                    comparison_record["comparison_id"]
                )

                st.session_state["saved_prediction_ids"] = (
                    comparison_record["saved_ids"]
                )

        st.session_state["prediction_saved"] = True

    except Exception as error:

        st.session_state["last_prediction_error"] = str(error)
        st.session_state["prediction_saved"] = False


# ==================================================
# ERROR DISPLAY
# ==================================================

prediction_error = st.session_state.get(
    "last_prediction_error"
)

if prediction_error:

    show_panel(
        "Prediction Failed",
        prediction_error,
        "error",
    )


# ==================================================
# DATABASE STATUS
# ==================================================

def render_database_status():

    if st.session_state.get("prediction_saved"):

        saved_ids = st.session_state.get(
            "saved_prediction_ids", []
        )

        comparison_id = st.session_state.get(
            "comparison_id"
        )

        if comparison_id:

            message = (
                "Successfully saved all three model results "
                "as one comparison group. "
                f"Comparison ID: {comparison_id}"
            )

        elif len(saved_ids) == 1:

            message = (
                "Successfully saved to the CREDORA database. "
                f"Record ID: {saved_ids[0]}"
            )

        else:

            message = (
                f"Successfully saved {len(saved_ids)} records. "
                f"Record IDs: {', '.join(map(str, saved_ids))}"
            )

        show_panel(
            "Prediction Saved",
            message,
            "save",
        )

    elif st.session_state.get("database_save_error"):

        show_panel(
            "Database Save Failed",
            st.session_state["database_save_error"],
            "error",
        )


# ==================================================
# SINGLE MODEL RESULTS
# ==================================================

result = st.session_state.get("last_prediction")

if result:

    st.divider()

    st.markdown("## Prediction Results")

    st.caption(
        f"Model used: {result['model']}"
    )

    good_probability = (
        result["good_probability"] * 100
    )

    bad_probability = (
        result["bad_probability"] * 100
    )

    if result["result"] == "Good":

        show_panel(
            "MODEL CLASSIFICATION: GOOD",
            "The selected model assigned this input to the Good class.",
            "good",
        )

    else:

        show_panel(
            "MODEL CLASSIFICATION: BAD",
            "The selected model assigned this input to the Bad class.",
            "bad",
        )

    render_database_status()

    # PROBABILITY CARDS

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    GOOD-CLASS PROBABILITY
                </div>
                <div class="result-value result-good">
                    {good_probability:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    BAD-CLASS PROBABILITY
                </div>
                <div class="result-value result-bad">
                    {bad_probability:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # OUTPUT DISTRIBUTION

    st.markdown("### Model Output Distribution")

    st.markdown(
        f"""
        <div class="distribution-label">
            <span>Good class</span>
            <span>{good_probability:.2f}%</span>
        </div>

        <div class="distribution-track">
            <div class="distribution-fill-good"
                 style="width:{good_probability:.2f}%;">
            </div>
        </div>

        <div class="distribution-label">
            <span>Bad class</span>
            <span>{bad_probability:.2f}%</span>
        </div>

        <div class="distribution-track">
            <div class="distribution-fill-bad"
                 style="width:{bad_probability:.2f}%;">
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # EXPLANATION

    st.markdown("### Understanding This Result")

    show_panel(
        "How to interpret these percentages",
        (
            "These percentages represent the selected model's output "
            "distribution for the submitted input. They are not "
            "calibrated estimates of actual default probability "
            "and must not be used for real-world lending decisions."
        ),
        "note",
    )


# ==================================================
# ALL-MODEL COMPARISON RESULTS
# ==================================================

comparison_results = st.session_state.get(
    "last_comparison"
)

if comparison_results:

    st.divider()

    st.markdown("## Model Comparison Results")

    st.caption(
        "All three trained models evaluated the same input."
    )

    render_database_status()

    # COUNT CLASSIFICATIONS

    good_count = sum(
        item["result"] == "Good"
        for item in comparison_results
    )

    bad_count = sum(
        item["result"] == "Bad"
        for item in comparison_results
    )

    unique_results = {
        item["result"]
        for item in comparison_results
    }

    # AGREEMENT SUMMARY

    if len(unique_results) == 1:

        consensus = comparison_results[0]["result"]

        show_panel(
            f"MODEL AGREEMENT: ALL THREE MODELS PREDICTED {consensus.upper()}",
            (
                "All three models assigned the input to the same "
                "classification. Agreement does not establish that "
                "the classification is correct."
            ),
            "good" if consensus == "Good" else "bad",
        )

    else:

        show_panel(
            "MODEL DISAGREEMENT",
            (
                "The models produced different classifications for "
                "the same input. This highlights differences in how "
                "the trained algorithms classify the data."
            ),
            "note",
        )

    # SUMMARY METRICS

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Models Evaluated",
            len(comparison_results),
        )

    with metric2:
        st.metric(
            "Good Classifications",
            good_count,
        )

    with metric3:
        st.metric(
            "Bad Classifications",
            bad_count,
        )

    # INDIVIDUAL MODEL CARDS

    st.markdown("### Individual Model Outputs")

    columns = st.columns(3)

    for index, model_result in enumerate(comparison_results):

        good_probability = (
            model_result["good_probability"] * 100
        )

        bad_probability = (
            model_result["bad_probability"] * 100
        )

        result_class = (
            "comparison-good"
            if model_result["result"] == "Good"
            else "comparison-bad"
        )

        with columns[index]:

            st.markdown(
                f"""
                <div class="comparison-card">
                    <div class="comparison-model">
                        {html.escape(model_result["model"].upper())}
                    </div>

                    <div class="comparison-result {result_class}">
                        {html.escape(model_result["result"].upper())}
                    </div>

                    <div class="comparison-detail">
                        Good class: {good_probability:.2f}%<br>
                        Bad class: {bad_probability:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # COMPARISON TABLE

    st.markdown("### Side-by-Side Comparison")

    comparison_df = pd.DataFrame([
        {
            "Model": item["model"],
            "Classification": item["result"],
            "Good Probability (%)": round(
                item["good_probability"] * 100, 2
            ),
            "Bad Probability (%)": round(
                item["bad_probability"] * 100, 2
            ),
        }
        for item in comparison_results
    ])

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    # CSV DOWNLOAD

    csv_data = comparison_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Comparison Report (CSV)",
        data=csv_data,
        file_name="credora_model_comparison.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # INTERPRETATION

    st.markdown("### Understanding Model Agreement")

    show_panel(
        "Important Interpretation",
        (
            "Model agreement only indicates that the algorithms "
            "produced the same class for this input. It does not "
            "prove that the prediction is correct or reliable. "
            "Probability values are model outputs, not calibrated "
            "estimates of actual default probability. This project "
            "is an educational demonstration, not a real lending tool."
        ),
        "note",
    )


# ==================================================
# EMPTY STATE
# ==================================================

if not result and not comparison_results and not prediction_error:

    st.caption(
        "Complete the form and click Run Credit Assessment "
        "to display the model output."
    )

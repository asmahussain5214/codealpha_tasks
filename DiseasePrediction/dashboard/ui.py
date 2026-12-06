
import streamlit as st

from dashboard.components import (
    apply_custom_styles,
    render_header,
    render_disclaimer
)

from dashboard.prediction_page import render_prediction_page


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

def configure_page():

    st.set_page_config(
        page_title="Multi-Disease Prediction System",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    apply_custom_styles()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

def render_sidebar():

    with st.sidebar:

        st.markdown("## 🧬 Disease AI")

        st.caption("Machine Learning Research Platform")

        st.divider()

        page = st.radio(
            "NAVIGATION",
            [
                "Dashboard",
                "Disease Prediction",
                "Model Information"
            ],
            key="navigation"
        )

        st.divider()

        st.caption("ACADEMIC ML PROJECT")
        st.caption("Python • Scikit-learn • XGBoost")
        st.caption("Powered by Streamlit")

    return page


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

def render_dashboard():

    render_header()

    st.markdown("### Project Overview")

    st.write(
        "An interactive machine-learning platform exploring "
        "three binary classification datasets using four "
        "different machine-learning algorithms."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Datasets", "03")

    with col2:
        st.metric("ML Algorithms", "04")

    with col3:
        st.metric("Trained Models", "12")

    st.divider()

    st.markdown("### Available Prediction Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### ❤️ Heart Disease")
        st.caption("13 input features")

    with col2:
        st.markdown("#### 🩸 Diabetes")
        st.caption("8 input features")

    with col3:
        st.markdown("#### 🔬 Breast Cancer")
        st.caption("30 input features")

    st.divider()

    st.markdown("### Machine Learning Algorithms")

    st.write(
        "Logistic Regression · Support Vector Machine · "
        "Random Forest · XGBoost"
    )

    st.markdown("### Project Workflow")

    st.write(
        "Dataset Collection → EDA → Preprocessing → "
        "Model Training → Evaluation → Prediction"
    )

    render_disclaimer()


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

def render_model_information():

    render_header()

    st.markdown("### Model Information")

    models = {
        "Logistic Regression":
            "A linear classification algorithm that estimates "
            "class probabilities.",

        "Support Vector Machine":
            "A supervised learning algorithm that identifies "
            "decision boundaries between classes.",

        "Random Forest":
            "An ensemble algorithm that combines multiple "
            "decision trees.",

        "XGBoost":
            "A gradient boosting algorithm that builds trees "
            "sequentially to improve predictions."
    }

    for model, description in models.items():

        with st.expander(model):
            st.write(description)

    render_disclaimer()


# --------------------------------------------------
# APPLICATION ROUTER
# --------------------------------------------------

def main():

    configure_page()

    selected_page = render_sidebar()

    if selected_page == "Dashboard":

        render_dashboard()

    elif selected_page == "Disease Prediction":

        render_prediction_page()

    elif selected_page == "Model Information":

        render_model_information()


if __name__ == "__main__":
    main()

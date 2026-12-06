
import streamlit as st


def apply_custom_styles():

    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

        .stApp {
            background: #151B1B;
            color: #E8EEEE;
            font-family: 'DM Sans', sans-serif;
        }

        [data-testid="stSidebar"] {
            background: #202929;
            border-right: 1px solid #344343;
        }

        .main-header {
            font-size: 2.3rem;
            font-weight: 700;
            color: #E8EEEE;
            margin-bottom: 0.3rem;
        }

        .sub-header {
            color: #9BAEAA;
            font-size: 1rem;
            margin-bottom: 2rem;
        }

        .section-title {
            color: #B8D0C8;
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 1.5rem;
        }

        .info-card {
            background: #202929;
            border: 1px solid #344343;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 12px;
        }

        .info-label {
            color: #9BAEAA;
            font-size: 0.85rem;
        }

        .info-value {
            color: #E8EEEE;
            font-size: 1.35rem;
            font-weight: 700;
            margin-top: 5px;
        }

        div.stButton > button {
            background: #587C77;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.65rem 1.2rem;
            font-weight: 600;
            width: 100%;
        }

        div.stButton > button:hover {
            background: #70958E;
            color: white;
        }

        .disclaimer {
            background: #2B3029;
            border-left: 4px solid #C3A77E;
            padding: 14px;
            border-radius: 6px;
            color: #E5DCCB;
            font-size: 0.88rem;
            margin-top: 20px;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)


def render_header():

    st.markdown(
        '<div class="main-header">Multi-Disease Prediction System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Machine Learning | Model Evaluation | Predictive Analytics'
        '</div>',
        unsafe_allow_html=True
    )


def render_disclaimer():

    st.markdown("""
    <div class="disclaimer">
        <strong>Educational Research Disclaimer</strong><br>
        This application is an academic machine-learning project.
        Its outputs are experimental model predictions and must not
        be used for medical diagnosis, treatment decisions, or
        replacing professional medical advice.
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(label, value):

    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-label">{label}</div>
            <div class="info-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

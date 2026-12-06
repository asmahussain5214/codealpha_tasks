
from pathlib import Path
from textwrap import dedent
from html import escape

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent

COLORS = {
    "background": "#F4F6F8",
    "sidebar": "#102A3A",
    "card": "#FFFFFF",
    "text": "#263746",
    "muted": "#526575",
    "teal": "#167C80",
    "dark_teal": "#145C59",
    "amber": "#B77935",
    "border": "#DCE4E8",
}


def load_css():
    """
    Load the main stylesheet and apply shared CREDORA styling.
    """

    css_path = PROJECT_ROOT / "assets" / "css" / "style.css"

    if not css_path.exists():
        st.error("Design stylesheet not found.")
        return

    css = css_path.read_text(encoding="utf-8")

    shared_css = """
    /* =========================================
       CREDORA GLOBAL DESIGN SYSTEM
    ========================================= */

    :root {
        --credora-background: #F4F6F8;
        --credora-sidebar: #102A3A;
        --credora-card: #FFFFFF;
        --credora-text: #263746;
        --credora-muted: #526575;
        --credora-teal: #167C80;
        --credora-dark-teal: #145C59;
        --credora-amber: #B77935;
        --credora-border: #DCE4E8;
    }

    /* Main application background */

    .stApp {
        background-color: #F4F6F8;
        color: #263746;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #F4F6F8;
    }

    [data-testid="stMain"] {
        background-color: #F4F6F8;
    }

    /* Main content typography */

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #263746 !important;
        font-weight: 700 !important;
    }

    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label {
        color: #263746;
    }

    /* Page heading */

    .page-eyebrow {
        color: #167C80 !important;
        font-size: 11px !important;
        font-weight: 800 !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase !important;
        margin-bottom: 10px !important;
    }

    .page-header-title {
        color: #263746 !important;
        font-size: 32px !important;
        font-weight: 750 !important;
        line-height: 1.25 !important;
        margin: 0 0 9px 0 !important;
    }

    .page-description {
        color: #526575 !important;
        font-size: 14px !important;
        line-height: 1.7 !important;
        margin: 0 !important;
        max-width: 850px;
    }

    /* Section headings */

    .section-heading {
        color: #263746 !important;
        font-size: 19px !important;
        font-weight: 750 !important;
        line-height: 1.4 !important;
        margin-top: 20px !important;
        margin-bottom: 10px !important;
    }

    .section-description {
        color: #526575 !important;
        font-size: 13px !important;
        line-height: 1.6 !important;
        margin-top: 0 !important;
        margin-bottom: 12px !important;
    }

    /* Captions */

    [data-testid="stCaptionContainer"] p {
        color: #526575 !important;
        font-size: 12px !important;
        line-height: 1.6 !important;
    }

    /* Dividers */

    [data-testid="stMain"] hr {
        border-color: #DCE4E8 !important;
    }

    /* Input labels */

    [data-testid="stWidgetLabel"] p {
        color: #263746 !important;
        font-weight: 600 !important;
    }

    /* Text inputs and select boxes */

    [data-baseweb="input"],
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] {
        background-color: #FFFFFF !important;
        border-color: #DCE4E8 !important;
        color: #263746 !important;
    }

    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        color: #263746 !important;
    }

    /* Dataframes */

    [data-testid="stDataFrame"] {
        border: 1px solid #DCE4E8;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Shared button styling */

    div.stButton > button {
        background-color: #167C80 !important;
        color: #FFFFFF !important;
        border: 1px solid #145C59 !important;
        border-radius: 8px !important;
        font-weight: 650 !important;
        min-height: 42px;
    }

    div.stButton > button *,
    div.stButton > button p,
    div.stButton > button span {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    div.stButton > button:hover {
        background-color: #145C59 !important;
        border-color: #145C59 !important;
        color: #FFFFFF !important;
    }

    div.stButton > button:focus:not(:active) {
        color: #FFFFFF !important;
        border-color: #145C59 !important;
        box-shadow: 0 0 0 2px rgba(22, 124, 128, 0.22) !important;
    }

    div.stButton > button:disabled {
        background-color: #DCE4E8 !important;
        color: #526575 !important;
        border-color: #DCE4E8 !important;
        opacity: 1 !important;
    }

    div.stButton > button:disabled * {
        color: #526575 !important;
    }

    /* Responsive page heading */

    @media (max-width: 768px) {
        .page-header-title {
            font-size: 26px !important;
        }

        .section-heading {
            font-size: 17px !important;
        }
    }
    """

    st.markdown(
        f"<style>{css}\n{shared_css}</style>",
        unsafe_allow_html=True,
    )


def page_header(
    title,
    description,
    eyebrow="CREDIT INTELLIGENCE",
):
    """
    Render a consistent page header.
    """

    safe_title = escape(str(title))
    safe_description = escape(str(description))
    safe_eyebrow = escape(str(eyebrow))

    header_html = dedent(
        f"""
        <div style="margin-bottom: 32px;">
            <div class="page-eyebrow">
                {safe_eyebrow}
            </div>

            <h1 class="page-header-title">
                {safe_title}
            </h1>

            <p class="page-description">
                {safe_description}
            </p>
        </div>
        """
    )

    st.markdown(
        header_html,
        unsafe_allow_html=True,
    )


def section_heading(title, description=None):
    """
    Render a consistent section heading with an optional description.
    """

    safe_title = escape(str(title))

    st.markdown(
        f'<div class="section-heading">{safe_title}</div>',
        unsafe_allow_html=True,
    )

    if description:
        safe_description = escape(str(description))

        st.markdown(
            f'<p class="section-description">'
            f'{safe_description}</p>',
            unsafe_allow_html=True,
        )


import streamlit as st


# ==================================================
# NAVIGATION CONFIGURATION
# ==================================================

PAGES = {
    "OVERVIEW": [
        ("Dashboard", "⌂"),
    ],

    "CREDIT INTELLIGENCE": [
        ("Credit Prediction", "◈"),
        ("Customer Records", "▤"),
        ("Risk Analytics", "◉"),
        ("Prediction History", "↗"),
    ],

    "MODEL MANAGEMENT": [
        ("Model Performance", "▥"),
        ("Model Explainability", "⌕"),
        ("Settings", "⚙"),
    ],
}


# ==================================================
# SIDEBAR RENDERING
# ==================================================

def render_sidebar():

    with st.sidebar:

        # BRAND

        st.markdown(
            """
            <div class="brand">
                <div class="brand-name">
                    CREDORA<span>.</span>
                </div>
                <div class="brand-caption">
                    CREDIT INTELLIGENCE
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="side-divider"></div>',
            unsafe_allow_html=True,
        )

        current = st.session_state.get(
            "current_page",
            "Dashboard",
        )

        # NAVIGATION SECTIONS

        for section, items in PAGES.items():

            st.markdown(
                f'<div class="nav-section">{section}</div>',
                unsafe_allow_html=True,
            )

            for page_name, icon in items:

                is_active = current == page_name

                if st.button(
                    f"{icon}   {page_name}",
                    key=f"nav_{page_name}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):

                    if current != page_name:

                        st.session_state.current_page = page_name

                        st.rerun()

        # SIDEBAR FOOTER

        st.markdown(
            '<div class="side-divider"></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-footer">
                <div>MODEL ENVIRONMENT</div>

                <div class="engine-status">
                    <span>●</span> Local ML Engine
                </div>

                <div class="version">
                    CREDORA · VERSION 1.0
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.get(
        "current_page",
        "Dashboard",
    )

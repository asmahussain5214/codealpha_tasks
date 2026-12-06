
import importlib
import html
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from components.layout import load_css, page_header
from components.sidebar import render_sidebar
from utils.history_store import get_predictions, clear_predictions


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CREDORA | Credit Intelligence",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "german_credit.csv"
RESULTS_PATH = PROJECT_ROOT / "model_results.csv"

TEAL = "#167C80"
AMBER = "#B77935"
NAVY = "#102A3A"
TEXT = "#263746"
MUTED = "#526575"
BORDER = "#DCE4E8"
BACKGROUND = "#F4F6F8"


# ==================================================
# GLOBAL DESIGN SYSTEM
# ==================================================

st.markdown(
    """
    <style>
    .history-card {
        background: #FFFFFF !important;
        border: 1px solid #DCE4E8 !important;
        border-radius: 12px !important;
        padding: 20px 22px !important;
        margin-bottom: 14px !important;
        color: #263746 !important;
    }

    .history-card * {
        color: #263746 !important;
    }

    .history-card .history-muted {
        color: #526575 !important;
    }

    .history-card .history-good {
        color: #167C80 !important;
        font-weight: 800;
    }

    .history-card .history-bad {
        color: #A96D32 !important;
        font-weight: 800;
    }

    .history-card .history-id {
        color: #167C80 !important;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .history-empty {
        background: #EAF2F6 !important;
        border: 1px solid #D5E3EA !important;
        border-left: 4px solid #167C80 !important;
        border-radius: 10px !important;
        padding: 22px !important;
        color: #263746 !important;
        line-height: 1.7;
    }

    .history-empty strong {
        color: #102A3A !important;
    }

    .performance-note {
        background: #EAF2F6 !important;
        border: 1px solid #D5E3EA !important;
        border-left: 4px solid #167C80 !important;
        border-radius: 10px !important;
        padding: 17px 20px !important;
        color: #263746 !important;
        font-size: 14px;
        line-height: 1.7;
    }

    .performance-note strong {
        color: #102A3A !important;
    }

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
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


@st.cache_data
def load_model_results():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Model results not found: {RESULTS_PATH}"
        )

    results = pd.read_csv(RESULTS_PATH)

    required_columns = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
    ]

    missing = set(required_columns) - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing columns in model_results.csv: {sorted(missing)}"
        )

    return results


# ==================================================
# DASHBOARD
# ==================================================

def render_dashboard():

    page_header(
        title="Welcome to CREDORA",
        description=(
            "A data-driven credit analytics platform "
            "powered by machine learning."
        ),
        eyebrow="CREDIT INTELLIGENCE",
    )

    try:
        df = load_dataset()
        results = load_model_results()

    except Exception as error:
        st.error(f"Unable to load dashboard data: {error}")
        return

    total_records = len(df)

    feature_count = len(
        [column for column in df.columns if column != "credit_risk"]
    )

    good_count = int(
        (df["credit_risk"] == "Good").sum()
    )

    bad_count = int(
        (df["credit_risk"] == "Bad").sum()
    )

    good_percentage = good_count / total_records * 100
    bad_percentage = bad_count / total_records * 100

    missing_values = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated().sum())

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Input Features", feature_count)
    col3.metric("Good Credit", f"{good_percentage:.1f}%", f"{good_count:,} records")
    col4.metric("Bad Credit", f"{bad_percentage:.1f}%", f"{bad_count:,} records")

    st.divider()

    st.subheader("Quick Access")
    st.caption("Open a CREDORA workspace directly from your homepage.")

    quick_links = [
        (
            "Credit Prediction",
            "Run a prediction using one of the trained classification models.",
            "Open Credit Prediction",
        ),
        (
            "Risk Analytics",
            "Explore credit-class distribution and dataset patterns.",
            "Open Risk Analytics",
        ),
        (
            "Model Explainability",
            "Inspect feature importance and compare model rankings.",
            "Open Model Explainability",
        ),
        (
            "Model Performance",
            "Review evaluation metrics across the trained models.",
            "Open Model Performance",
        ),
        (
            "Prediction History",
            "Review and export previously saved predictions.",
            "Open Prediction History",
        ),
        (
            "Customer Records",
            "Browse the German Credit dataset records.",
            "Open Customer Records",
        ),
    ]

    for row_start in range(0, len(quick_links), 3):
        card_columns = st.columns(3, gap="medium")

        for column, link in zip(
            card_columns,
            quick_links[row_start:row_start + 3],
        ):
            page_name, description, button_label = link

            with column:
                with st.container(border=True):
                    st.markdown(
                        f"<div style='color:{TEXT};font-size:16px;"
                        f"font-weight:750;margin-bottom:7px;'>"
                        f"{html.escape(page_name)}</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div style='color:{MUTED};font-size:13px;"
                        f"line-height:1.55;min-height:60px;'>"
                        f"{html.escape(description)}</div>",
                        unsafe_allow_html=True,
                    )

                    if st.button(
                        button_label,
                        key=f"dashboard_nav_{page_name.lower().replace(' ', '_')}",
                        use_container_width=True,
                    ):
                        st.session_state.current_page = page_name
                        st.rerun()

    st.divider()

    st.subheader("Credit Portfolio Distribution")

    left, right = st.columns([1.1, 1])

    with left:

        distribution = (
            df["credit_risk"]
            .value_counts()
            .rename_axis("Credit Class")
            .reset_index(name="Records")
        )

        fig = px.pie(
            distribution,
            names="Credit Class",
            values="Records",
            hole=0.68,
            color="Credit Class",
            color_discrete_map={
                "Good": TEAL,
                "Bad": AMBER,
            },
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
        )

        fig.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("#### Dataset Quality")

        quality1, quality2 = st.columns(2)

        quality1.metric("Missing Values", missing_values)
        quality2.metric("Duplicate Rows", duplicate_records)

        st.markdown("#### Dataset Information")

        st.write(f"**Total observations:** {total_records:,}")
        st.write(f"**Independent variables:** {feature_count}")
        st.write("**Target variable:** credit_risk")
        st.write("**Source:** German Credit Dataset")
        st.write(
            "**Data completeness:** "
            f"{'100%' if missing_values == 0 else 'Contains missing values'}"
        )

    st.divider()

    st.subheader("Machine Learning Overview")

    best_model = results.loc[results["ROC-AUC"].idxmax()]

    col1, col2, col3 = st.columns(3)

    col1.metric("Trained Models", len(results))
    col2.metric("Highest ROC-AUC", f"{best_model['ROC-AUC']:.3f}")
    col3.metric("Leading Model", best_model["Model"])

    st.caption(
        "Open Model Performance in the sidebar for a detailed comparison."
    )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

def render_model_performance():

    page_header(
        title="Model Performance",
        description=(
            "Evaluate and compare the performance of trained "
            "machine learning classification models."
        ),
        eyebrow="MODEL MANAGEMENT / EVALUATION",
    )

    try:
        results = load_model_results()

    except Exception as error:
        st.error(f"Unable to load model results: {error}")
        return

    best_model = results.loc[results["ROC-AUC"].idxmax()]

    st.markdown("### Performance Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Evaluated", len(results))
    col2.metric("Highest ROC-AUC", f"{best_model['ROC-AUC']:.4f}")
    col3.metric("Highest ROC-AUC Model", best_model["Model"])

    st.divider()

    st.markdown("### Understanding Evaluation Metrics")

    metric_info = {
        "Accuracy": "Overall proportion of correct predictions.",
        "Precision": "Proportion of predicted positive cases that were positive.",
        "Recall": "Proportion of actual positive cases correctly identified.",
        "F1 Score": "Harmonic mean of precision and recall.",
        "ROC-AUC": "Measures how well the model distinguishes between classes across thresholds.",
    }

    with st.expander("What do these metrics mean?"):

        for metric, description in metric_info.items():
            st.markdown(f"**{metric}** — {description}")

    st.divider()

    st.markdown("### Model Comparison")

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
    ]

    model_long = results.melt(
        id_vars="Model",
        value_vars=metric_columns,
        var_name="Evaluation Metric",
        value_name="Score",
    )

    fig = px.bar(
        model_long,
        x="Model",
        y="Score",
        color="Evaluation Metric",
        barmode="group",
        color_discrete_sequence=[
            "#167C80",
            "#B77935",
            "#607D8B",
            "#91AAA0",
            "#A58B76",
        ],
    )

    fig.update_layout(
        height=470,
        yaxis=dict(
            title="Evaluation Score",
            range=[0, 1],
            tickformat=".0%",
        ),
        xaxis_title="Machine Learning Model",
        legend_title="Metric",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Detailed Evaluation Results")

    display_results = results.copy()

    for column in metric_columns:
        display_results[column] = display_results[column].map(
            lambda value: f"{value:.4f}"
        )

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Evaluation Summary")

    st.markdown(
        f"""
        <div class="performance-note">
            <strong>Highest ROC-AUC in this evaluation: {best_model['Model']}</strong>
            <br><br>
            This model recorded a ROC-AUC score of
            <strong>{best_model['ROC-AUC']:.4f}</strong>
            on the existing evaluation split.
            <br><br>
            This is a comparison of recorded test results,
            not proof that this model will perform best on
            unseen real-world data.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Results are from the existing 80/20 stratified train-test "
        "split with random_state=42. They are not independent "
        "external validation results."
    )


# ==================================================
# PREDICTION HISTORY HELPERS
# ==================================================

def format_history_timestamp(value):

    try:
        return datetime.fromisoformat(
            str(value)
        ).astimezone().strftime("%d %b %Y, %I:%M:%S %p")

    except (ValueError, TypeError):
        return str(value)


def build_history_groups(records):
    """
    Group records sharing a comparison_id.
    Records without a comparison_id remain individual entries.
    """

    groups = []
    group_lookup = {}

    for index, record in enumerate(records):

        comparison_id = record.get("comparison_id")

        if comparison_id:
            group_key = ("comparison", str(comparison_id))
            group_type = "comparison"
        else:
            group_key = (
                "individual",
                str(record.get("id", index)),
            )
            group_type = "individual"

        if group_key not in group_lookup:

            group = {
                "type": group_type,
                "comparison_id": comparison_id,
                "records": [],
            }

            group_lookup[group_key] = group
            groups.append(group)

        group_lookup[group_key]["records"].append(record)

    return groups


def render_single_history_card(record):

    record_id = html.escape(str(record.get("id", "N/A")))
    model_name = html.escape(str(record.get("model_name", "Unknown")))
    classification = str(record.get("classification", "Unknown"))

    good_probability = float(record.get("good_probability", 0)) * 100
    bad_probability = float(record.get("bad_probability", 0)) * 100

    if classification == "Good":
        classification_class = "history-good"
    else:
        classification_class = "history-bad"

    safe_classification = html.escape(classification)

    timestamp = html.escape(
        format_history_timestamp(record.get("created_at", "N/A"))
    )

    st.markdown(
        f"""
        <div class="history-card">

            <div class="history-id">
                INDIVIDUAL PREDICTION · RECORD #{record_id}
            </div>

            <div style="
                display:flex;
                justify-content:space-between;
                flex-wrap:wrap;
                gap:10px;
                margin-top:12px;
            ">

                <div>
                    <div class="history-muted" style="font-size:12px;">
                        MODEL
                    </div>
                    <div style="
                        font-size:17px;
                        font-weight:750;
                        margin-top:4px;
                    ">
                        {model_name}
                    </div>
                </div>

                <div>
                    <div class="history-muted" style="font-size:12px;">
                        CLASSIFICATION
                    </div>
                    <div class="{classification_class}"
                         style="font-size:17px;margin-top:4px;">
                        {safe_classification}
                    </div>
                </div>

            </div>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:30px;
                margin-top:20px;
            ">

                <div>
                    <div class="history-muted" style="font-size:12px;">
                        GOOD-CLASS OUTPUT
                    </div>
                    <div class="history-good"
                         style="font-size:19px;margin-top:4px;">
                        {good_probability:.2f}%
                    </div>
                </div>

                <div>
                    <div class="history-muted" style="font-size:12px;">
                        BAD-CLASS OUTPUT
                    </div>
                    <div class="history-bad"
                         style="font-size:19px;margin-top:4px;">
                        {bad_probability:.2f}%
                    </div>
                </div>

            </div>

            <div class="history-muted"
                 style="font-size:12px;margin-top:18px;">
                SAVED: {timestamp}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison_history_card(group, visible_records):

    comparison_id = html.escape(
        str(group.get("comparison_id", "N/A"))
    )

    display_rows = []

    for record in visible_records:

        display_rows.append({
            "Record ID": record.get("id", "N/A"),
            "Model": record.get("model_name", "Unknown"),
            "Classification": record.get("classification", "Unknown"),
            "Good Probability": (
                f"{float(record.get('good_probability', 0)) * 100:.2f}%"
            ),
            "Bad Probability": (
                f"{float(record.get('bad_probability', 0)) * 100:.2f}%"
            ),
        })

    timestamps = [
        format_history_timestamp(record.get("created_at", "N/A"))
        for record in visible_records
    ]

    saved_timestamp = timestamps[0] if timestamps else "N/A"

    st.markdown(
        f"""
        <div class="history-card">
            <div class="history-id">
                MODEL COMPARISON
            </div>

            <div style="
                font-size:17px;
                font-weight:750;
                margin-top:10px;
                color:#263746;
            ">
                Comparison ID: {comparison_id}
            </div>

            <div class="history-muted"
                 style="font-size:12px;margin-top:8px;">
                {len(visible_records)} model result(s) · SAVED: {
                    html.escape(saved_timestamp)
                }
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_df = pd.DataFrame(display_rows)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )


# ==================================================
# PREDICTION HISTORY
# ==================================================

def render_prediction_history():

    page_header(
        title="Prediction History",
        description=(
            "Review saved machine learning predictions "
            "and grouped model comparisons from the CREDORA database."
        ),
        eyebrow="CREDIT INTELLIGENCE / ACTIVITY",
    )

    try:
        records = get_predictions()

    except Exception as error:
        st.error(f"Unable to load prediction history: {error}")
        return

    total_records = len(records)

    good_records = sum(
        record.get("classification") == "Good"
        for record in records
    )

    bad_records = sum(
        record.get("classification") == "Bad"
        for record in records
    )

    all_groups = build_history_groups(records)

    comparison_count = sum(
        group["type"] == "comparison"
        for group in all_groups
    )

    individual_count = sum(
        group["type"] == "individual"
        for group in all_groups
    )

    # SUMMARY METRICS

    st.markdown("### History Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Predictions", total_records)
    col2.metric("Model Comparisons", comparison_count)
    col3.metric("Good Classifications", good_records)
    col4.metric("Bad Classifications", bad_records)

    st.caption(
        f"{individual_count} individual prediction record(s) "
        f"and {comparison_count} grouped comparison(s)."
    )

    st.divider()

    # EMPTY STATE

    if not records:

        st.markdown(
            """
            <div class="history-empty">
                <strong>No prediction records yet</strong>
                <br><br>
                Your saved predictions will appear here.
                Open Credit Prediction, complete an assessment,
                and run a model to create your first record.
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    # SEARCH AND FILTER

    st.markdown("### Search Records")

    search_col, filter_col = st.columns([2, 1])

    with search_col:

        search_query = st.text_input(
            "Search by model, record ID or comparison ID",
            placeholder="e.g. Logistic Regression or comparison ID",
        ).strip().lower()

    with filter_col:

        classification_filter = st.selectbox(
            "Classification",
            ["All", "Good", "Bad"],
        )

    filtered_groups = []

    for group in all_groups:

        group_records = group["records"]

        # Search across the complete group.
        searchable_parts = []

        if group.get("comparison_id"):
            searchable_parts.append(
                str(group["comparison_id"])
            )

        for record in group_records:
            searchable_parts.extend([
                str(record.get("id", "")),
                str(record.get("model_name", "")),
                str(record.get("classification", "")),
            ])

        searchable_text = " ".join(searchable_parts).lower()

        if search_query and search_query not in searchable_text:
            continue

        # Apply classification filter to individual rows.
        visible_records = [
            record
            for record in group_records
            if (
                classification_filter == "All"
                or record.get("classification") == classification_filter
            )
        ]

        if not visible_records:
            continue

        filtered_groups.append({
            **group,
            "visible_records": visible_records,
        })

    filtered_record_count = sum(
        len(group["visible_records"])
        for group in filtered_groups
    )

    st.caption(
        f"Showing {filtered_record_count} of {total_records} saved "
        f"prediction records across {len(filtered_groups)} history groups."
    )

    # EXPORT

    export_data = []

    for group in filtered_groups:

        for record in group["visible_records"]:

            export_data.append({
                "Record ID": record.get("id"),
                "Record Type": (
                    "Model Comparison"
                    if group["type"] == "comparison"
                    else "Individual Prediction"
                ),
                "Comparison ID": group.get("comparison_id") or "",
                "Timestamp (UTC)": record.get("created_at"),
                "Model": record.get("model_name"),
                "Classification": record.get("classification"),
                "Good Probability (%)": round(
                    float(record.get("good_probability", 0)) * 100, 2
                ),
                "Bad Probability (%)": round(
                    float(record.get("bad_probability", 0)) * 100, 2
                ),
            })

    export_df = pd.DataFrame(export_data)

    st.download_button(
        label="Download Filtered History (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="credora_prediction_history.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )

    st.divider()

    # GROUPED HISTORY DISPLAY

    st.markdown("### Saved Prediction Records")

    if not filtered_groups:

        st.markdown(
            """
            <div class="history-empty">
                <strong>No matching records</strong>
                <br>
                Try changing your search text or classification filter.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for group_index, group in enumerate(filtered_groups):

        visible_records = group["visible_records"]

        if group["type"] == "comparison":

            render_comparison_history_card(
                group,
                visible_records,
            )

        else:

            render_single_history_card(
                visible_records[0]
            )

    # CLEAR HISTORY

    st.divider()

    with st.expander("Database Management"):

        st.markdown(
            "**Clear all prediction records**\n\n"
            "This permanently deletes every saved prediction "
            "from the local SQLite database."
        )

        confirm_clear = st.checkbox(
            "I understand that this action cannot be undone.",
            key="confirm_clear_history",
        )

        if st.button(
            "Delete All Prediction History",
            disabled=not confirm_clear,
        ):

            try:
                clear_predictions()

                st.session_state["confirm_clear_history"] = False

                st.success("Prediction history cleared.")

                st.rerun()

            except Exception as error:
                st.error(f"Could not clear history: {error}")


# ==================================================
# APPLICATION INITIALIZATION
# ==================================================

load_css()

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"

current_page = render_sidebar()

# Keep a visible route back to the homepage on every inner page.
if current_page != "Dashboard":
    back_col, _ = st.columns([1, 5])
    with back_col:
        if st.button(
            "← Back to Dashboard",
            key="global_back_to_dashboard",
            use_container_width=True,
        ):
            st.session_state.current_page = "Dashboard"
            st.rerun()


# ==================================================
# PAGE ROUTING
# ==================================================

if current_page == "Dashboard":

    render_dashboard()


elif current_page == "Credit Prediction":

    module_name = "pages.credit_prediction"

    if module_name in sys.modules:
        importlib.reload(sys.modules[module_name])
    else:
        importlib.import_module(module_name)


elif current_page == "Customer Records":

    page_header(
        "Customer Records",
        "Explore the original German Credit dataset.",
        "DATA EXPLORATION",
    )

    try:
        df = load_dataset()

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

    except Exception as error:
        st.error(str(error))


elif current_page == "Risk Analytics":

    page_header(
        "Risk Analytics",
        "Explore patterns in the credit dataset.",
        "DATA INSIGHTS",
    )

    try:
        df = load_dataset()

        distribution = (
            df["credit_risk"]
            .value_counts()
            .rename_axis("Credit Class")
            .reset_index(name="Records")
        )

        fig = px.bar(
            distribution,
            x="Credit Class",
            y="Records",
            color="Credit Class",
            color_discrete_map={
                "Good": TEAL,
                "Bad": AMBER,
            },
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, use_container_width=True)

    except Exception as error:
        st.error(str(error))


elif current_page == "Prediction History":

    render_prediction_history()


elif current_page == "Model Performance":

    render_model_performance()


elif current_page == "Model Explainability":

    module_name = "pages.model_explainability"

    if module_name in sys.modules:
        importlib.reload(sys.modules[module_name])
    else:
        importlib.import_module(module_name)


elif current_page == "Settings":

    page_header(
        "Settings",
        "Application information and configuration.",
        "PREFERENCES",
    )

    st.write("Application: CREDORA")
    st.write("Version: 1.0")
    st.write("Environment: Local")
    st.write("Framework: Streamlit")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption("CREDORA  |  CREDIT INTELLIGENCE")

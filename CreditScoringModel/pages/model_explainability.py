
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.explainability import (
    extract_model_importance,
    get_feature_label,
)


MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Decision Tree",
]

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
    "info_bg": "#EAF2F6",
    "info_border": "#D5E3EA",
}


def show_panel(title, message, panel_type="info"):
    styles = {
        "info": ("#EAF2F6", "#263746", "#D5E3EA"),
        "warning": ("#FFF4E5", "#704516", "#EBD5B5"),
        "success": ("#E7F4F1", "#145C59", "#C7E4DC"),
        "error": ("#FCEDEC", "#842F2B", "#EBCBC8"),
    }

    background, foreground, border = styles[panel_type]

    st.markdown(
        f"""
        <div style="
            background:{background};
            color:{foreground};
            border:1px solid {border};
            border-radius:10px;
            padding:15px 18px;
            margin:12px 0;
        ">
            <div style="font-weight:700;margin-bottom:5px;">
                {html.escape(title)}
            </div>
            <div style="font-size:14px;line-height:1.6;">
                {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prepare_importance(result):
    dataframe = result["importance"].copy()

    normalized = {
        str(column).lower().replace("_", " ").strip(): column
        for column in dataframe.columns
    }

    feature_column = next(
        (
            normalized[name]
            for name in ["feature", "attribute", "feature name"]
            if name in normalized
        ),
        None,
    )

    importance_column = next(
        (
            normalized[name]
            for name in [
                "importance",
                "importance (%)",
                "importance percent",
                "importance percentage",
            ]
            if name in normalized
        ),
        None,
    )

    if feature_column is None or importance_column is None:
        raise ValueError(
            "The importance dataframe does not contain the expected "
            "feature and importance columns."
        )

    dataframe = dataframe.rename(
        columns={
            feature_column: "Feature",
            importance_column: "Importance",
        }
    )

    dataframe["Importance"] = pd.to_numeric(
        dataframe["Importance"],
        errors="coerce",
    )

    dataframe = dataframe.dropna(subset=["Importance"])

    dataframe["Feature Label"] = dataframe["Feature"].apply(
        get_feature_label
    )

    dataframe["Importance (%)"] = dataframe["Importance"] * 100

    # Some versions of the explainability utility may already
    # return percentages rather than fractions.
    if not dataframe.empty and dataframe["Importance"].max() > 1:
        dataframe["Importance (%)"] = dataframe["Importance"]

    return dataframe.sort_values(
        "Importance (%)",
        ascending=False,
    ).reset_index(drop=True)


def create_importance_chart(dataframe, model_name, top_n):
    chart_data = dataframe.head(top_n).sort_values(
        "Importance (%)",
        ascending=True,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=chart_data["Importance (%)"],
            y=chart_data["Feature Label"],
            orientation="h",
            marker=dict(
                color=COLORS["teal"],
                line=dict(color=COLORS["dark_teal"], width=0.5),
            ),
            text=[
                f"{value:.2f}%"
                for value in chart_data["Importance (%)"]
            ],
            textposition="outside",
            textfont=dict(
                color=COLORS["text"],
                size=12,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Importance: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    maximum = max(
        float(chart_data["Importance (%)"].max()),
        1,
    )

    figure.update_layout(
        title=dict(
            text=f"Top feature importance — {model_name}",
            font=dict(size=17, color=COLORS["text"]),
        ),
        height=max(400, len(chart_data) * 42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=COLORS["card"],
        font=dict(
            family="Arial",
            color=COLORS["text"],
            size=12,
        ),
        margin=dict(l=10, r=55, t=65, b=35),
        xaxis=dict(
            title="Importance (%)",
            range=[0, maximum * 1.25],
            showgrid=True,
            gridcolor="#E6ECEF",
            zeroline=False,
            tickfont=dict(color=COLORS["muted"]),
            title_font=dict(color=COLORS["text"]),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(color=COLORS["text"], size=12),
        ),
        showlegend=False,
    )

    return figure


def build_rank_comparison():
    model_dataframes = {}

    for model_name in MODEL_NAMES:
        result = extract_model_importance(model_name)
        dataframe = prepare_importance(result)

        dataframe = dataframe.copy()
        dataframe["Rank"] = range(1, len(dataframe) + 1)

        model_dataframes[model_name] = dataframe[
            ["Feature", "Feature Label", "Rank"]
        ]

    comparison = model_dataframes[MODEL_NAMES[0]][
        ["Feature", "Feature Label"]
    ].copy()

    for model_name in MODEL_NAMES:
        model_data = model_dataframes[model_name][
            ["Feature", "Rank"]
        ]

        comparison = comparison.merge(
            model_data,
            on="Feature",
            how="left",
        )

        comparison = comparison.rename(
            columns={"Rank": f"{model_name} Rank"}
        )

    return comparison


def render_page():
    st.markdown(
        """
        <style>
        .explainability-header {
            color: #263746;
            font-size: 29px;
            font-weight: 750;
            margin-bottom: 5px;
        }

        .explainability-subtitle {
            color: #526575;
            font-size: 14px;
            line-height: 1.6;
            margin-bottom: 22px;
        }

        .explainability-card {
            background: #FFFFFF;
            border: 1px solid #DCE4E8;
            border-radius: 12px;
            padding: 18px;
            min-height: 112px;
        }

        .explainability-card-label {
            color: #526575;
            font-size: 12px;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .explainability-card-value {
            color: #145C59;
            font-size: 25px;
            font-weight: 750;
            margin-top: 10px;
        }

        .explainability-card-detail {
            color: #526575;
            font-size: 12px;
            margin-top: 4px;
        }

        .section-heading {
            color: #263746;
            font-size: 19px;
            font-weight: 700;
            margin-top: 20px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="explainability-header">
            Model Explainability
        </div>
        <div class="explainability-subtitle">
            Explore the features that contribute to model behavior
            and understand how the three trained algorithms rank them.
        </div>
        """,
        unsafe_allow_html=True,
    )

    show_panel(
        "Understanding feature importance",
        "Feature importance describes how a trained model uses "
        "dataset features. It does not prove that a feature causes "
        "a particular outcome or explain an individual prediction.",
    )

    st.markdown(
        '<div class="section-heading">Individual model analysis</div>',
        unsafe_allow_html=True,
    )

    selected_model = st.selectbox(
        "Select a trained model",
        MODEL_NAMES,
        index=0,
        key="explainability_model",
    )

    try:
        result = extract_model_importance(selected_model)
        dataframe = prepare_importance(result)

        if dataframe.empty:
            show_panel(
                "No importance data",
                "No feature importance values were returned.",
                "warning",
            )
            return

        top_feature = dataframe.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(
                f"""
                <div class="explainability-card">
                    <div class="explainability-card-label">
                        Features analyzed
                    </div>
                    <div class="explainability-card-value">
                        {len(dataframe)}
                    </div>
                    <div class="explainability-card-detail">
                        Original dataset features
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(
                f"""
                <div class="explainability-card">
                    <div class="explainability-card-label">
                        Top feature
                    </div>
                    <div class="explainability-card-value"
                         style="font-size:19px;">
                        {html.escape(str(top_feature["Feature Label"]))}
                    </div>
                    <div class="explainability-card-detail">
                        Highest calculated importance
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col3:
            st.markdown(
                f"""
                <div class="explainability-card">
                    <div class="explainability-card-label">
                        Top importance
                    </div>
                    <div class="explainability-card-value">
                        {top_feature["Importance (%)"]:.2f}%
                    </div>
                    <div class="explainability-card-detail">
                        Normalized within this model
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="section-heading">Feature importance chart</div>',
            unsafe_allow_html=True,
        )

        top_n = st.slider(
            "Number of features to display",
            min_value=5,
            max_value=min(20, len(dataframe)),
            value=min(10, len(dataframe)),
            step=1,
            key="explainability_top_n",
        )

        figure = create_importance_chart(
            dataframe,
            selected_model,
            top_n,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
            config={"displayModeBar": False},
        )

        st.markdown(
            '<div class="section-heading">Complete feature ranking</div>',
            unsafe_allow_html=True,
        )

        display_data = dataframe[
            ["Feature Label", "Importance (%)"]
        ].copy()

        display_data.insert(
            0,
            "Rank",
            range(1, len(display_data) + 1),
        )

        display_data["Importance (%)"] = (
            display_data["Importance (%)"].map(
                lambda value: f"{value:.2f}%"
            )
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True,
        )

        show_panel(
            "Calculation method",
            result["method"],
        )

    except Exception as error:
        show_panel(
            "Unable to load model explainability",
            str(error),
            "error",
        )
        return

    st.divider()

    st.markdown(
        '<div class="section-heading">Compare all three models</div>',
        unsafe_allow_html=True,
    )

    show_panel(
        "How to interpret this comparison",
        "The models use different importance calculations. "
        "This comparison uses feature ranks rather than comparing "
        "raw importance percentages. Rank 1 means the feature has "
        "the highest importance within that model.",
    )

    try:
        comparison = build_rank_comparison()

        comparison = comparison.sort_values(
            by="Logistic Regression Rank",
            ascending=True,
        )

        st.dataframe(
            comparison.rename(
                columns={
                    "Feature Label": "Feature",
                    "Logistic Regression Rank": "Logistic Regression",
                    "Random Forest Rank": "Random Forest",
                    "Decision Tree Rank": "Decision Tree",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    except Exception as error:
        show_panel(
            "Comparison unavailable",
            str(error),
            "error",
        )

    st.divider()

    st.markdown(
        '<div class="section-heading">Dataset and fairness limitations</div>',
        unsafe_allow_html=True,
    )

    show_panel(
        "Educational prototype only",
        "The German Credit dataset contains historical personal "
        "characteristics, including personal status and sex, and "
        "foreign-worker status. These characteristics can raise "
        "fairness concerns. Feature importance does not establish "
        "fairness, causation, or suitability for real lending decisions.",
        "warning",
    )


render_page()

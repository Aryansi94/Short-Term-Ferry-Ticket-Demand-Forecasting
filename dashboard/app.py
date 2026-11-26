
import streamlit as st
import pandas as pd
import plotly.express as px
import html

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Ferry Demand Forecasting",
    page_icon="⛴️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "project_outputs"

DATA_PATH = OUTPUT_DIR / "chronological_ferry_data.csv"

FORECAST_PATH = (
    OUTPUT_DIR
    / "forecasting_system"
    / "latest_ferry_demand_forecast.csv"
)

COMPARISON_PATH = (
    OUTPUT_DIR
    / "final_model_comparison"
    / "all_models_comparison.csv"
)

BEST_MODEL_PATH = (
    OUTPUT_DIR
    / "final_model_comparison"
    / "best_model_by_target.csv"
)

CHART_DIR = (
    OUTPUT_DIR
    / "forecast_visualizations"
)


# ============================================================
# 3. PROFESSIONAL LIGHT BLUE THEME
# ============================================================

st.markdown(
    """
    <style>

    /* ------------------------------------------------
       MAIN APPLICATION BACKGROUND
    ------------------------------------------------ */

    .stApp {
        background-color: #EFF6FF !important;
        color: #1E293B !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #EFF6FF !important;
    }

    [data-testid="stHeader"] {
        background-color: #EFF6FF !important;
    }

    /* ------------------------------------------------
       GENERAL TEXT
    ------------------------------------------------ */

    .stApp p,
    .stApp li,
    .stApp label,
    .stApp span {
        color: #1E293B;
    }

    h1, h2, h3, h4 {
        color: #12345A !important;
        font-weight: 700 !important;
    }

    /* ------------------------------------------------
       SIDEBAR
    ------------------------------------------------ */

    section[data-testid="stSidebar"] {
        background-color: #12345A !important;
        border-right: 1px solid #1E40AF;
    }

    section[data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #E0ECFF !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #64748B !important;
    }

    /* Sidebar radio buttons */
    section[data-testid="stSidebar"] label {
        color: #FFFFFF !important;
    }

    /* ------------------------------------------------
       KPI CARDS
    ------------------------------------------------ */

    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #BFDBFE;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 20px 15px;
        min-height: 112px;
        width: 100%;
        box-shadow: 0 3px 10px rgba(30, 64, 175, 0.08);
        margin-bottom: 10px;
        box-sizing: border-box;
    }

    .kpi-label {
        color: #475569 !important;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 10px;
    }

    .kpi-value {
        color: #12345A !important;
        font-size: clamp(19px, 1.65vw, 27px);
        font-weight: 800;
        line-height: 1.25;
        overflow-wrap: anywhere;
        font-variant-numeric: tabular-nums;
    }

    /* ------------------------------------------------
       INFORMATION BARS
    ------------------------------------------------ */

    .info-box {
        background-color: #BFDBFE !important;
        border: 1px solid #60A5FA;
        border-left: 5px solid #2563EB;
        border-radius: 10px;
        padding: 15px 18px;
        margin: 12px 0 18px 0;
        color: #12345A !important;
        font-size: 15px;
        font-weight: 600;
        line-height: 1.6;
    }

    .warning-box {
        background-color: #FEF3C7 !important;
        border: 1px solid #FBBF24;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 15px 18px;
        margin: 12px 0 18px 0;
        color: #78350F !important;
        font-size: 14px;
        font-weight: 600;
        line-height: 1.6;
    }

    /* ------------------------------------------------
       WHITE CONTENT PANELS
    ------------------------------------------------ */

    .content-card {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 15px;
    }

    /* ------------------------------------------------
       DATAFRAMES AND TABLES
    ------------------------------------------------ */

    div[data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
        border: 1px solid #BFDBFE;
        border-radius: 9px;
    }

    /* ------------------------------------------------
       INPUTS AND SELECT BOXES
    ------------------------------------------------ */

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: #94A3B8 !important;
    }

    div[data-baseweb="select"] * {
        color: #12345A !important;
    }

    div[data-testid="stTextInput"] input {
        background-color: #FFFFFF !important;
        color: #12345A !important;
    }

    /* ------------------------------------------------
       BUTTONS
    ------------------------------------------------ */

    .stButton button {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    .stButton button:hover {
        background-color: #1E40AF !important;
        color: #FFFFFF !important;
    }

    /* ------------------------------------------------
       PLOTLY CHART CONTAINERS
    ------------------------------------------------ */

    div[data-testid="stPlotlyChart"] {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 10px;
        padding: 8px;
    }

    /* ------------------------------------------------
       DIVIDERS AND FOOTER
    ------------------------------------------------ */

    hr {
        border-color: #CBD5E1 !important;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def show_info(message):

    safe_message = html.escape(str(message))

    st.markdown(
        f'<div class="info-box">{safe_message}</div>',
        unsafe_allow_html=True
    )


def show_warning(message):

    safe_message = html.escape(str(message))

    st.markdown(
        f'<div class="warning-box">{safe_message}</div>',
        unsafe_allow_html=True
    )


def show_metric_card(label, value):

    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#1E293B",
            size=13
        ),
        title_font=dict(
            color="#12345A",
            size=19
        ),
        xaxis=dict(
            title_font=dict(color="#334155"),
            tickfont=dict(color="#334155"),
            gridcolor="#E2E8F0"
        ),
        yaxis=dict(
            title_font=dict(color="#334155"),
            tickfont=dict(color="#334155"),
            gridcolor="#E2E8F0"
        ),
        margin=dict(
            l=35,
            r=25,
            t=65,
            b=45
        )
    )

    return fig


# ============================================================
# 5. CHECK REQUIRED FILES
# ============================================================

required_files = [
    DATA_PATH,
    FORECAST_PATH,
    COMPARISON_PATH,
    BEST_MODEL_PATH
]

missing_files = [
    path for path in required_files
    if not path.exists()
]

if missing_files:

    st.error(
        "Some required project output files are missing."
    )

    for path in missing_files:
        st.write(str(path))

    st.stop()


# ============================================================
# 6. LOAD PROJECT DATA
# ============================================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["Timestamp"]
    )

    return data.sort_values("Timestamp")


@st.cache_data
def load_forecasts():

    data = pd.read_csv(
        FORECAST_PATH,
        parse_dates=[
            "Forecast_Origin",
            "Target_Timestamp"
        ]
    )

    return data


@st.cache_data
def load_comparison():

    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_best_models():

    return pd.read_csv(BEST_MODEL_PATH)


df = load_data()

forecasts = load_forecasts()

comparison = load_comparison()

best_models = load_best_models()


# ============================================================
# 7. VALIDATE DATA
# ============================================================

required_data_columns = [
    "Timestamp",
    "Sales Count",
    "Redemption Count"
]

if not all(
    column in df.columns
    for column in required_data_columns
):

    st.error(
        "The historical dataset is missing required columns."
    )

    st.stop()


if forecasts.empty:

    st.error(
        "The forecast file contains no forecast records."
    )

    st.stop()


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("⛴️ Ferry Analytics")

st.sidebar.markdown(
    """
    **Short-Term Ferry Ticket Demand Forecasting**

    A machine learning and analytical decision-support system.
    """
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Project Overview",
        "Demand Analysis",
        "Demand Forecasts",
        "Model Performance",
        "Forecast Visualizations"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Project Information**

    Internship Project

    Unified Mentor
    """
)

st.sidebar.markdown(
    """
    ---
    **Technology Stack**

    - Python
    - Pandas
    - Scikit-learn
    - Random Forest
    - Gradient Boosting
    - Streamlit
    - Plotly
    """
)


# ============================================================
# 9. PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":

    st.title(
        "⛴️ Short-Term Ferry Ticket Demand Forecasting"
    )

    st.markdown(
        """
        An analytical and machine learning system for
        forecasting ferry ticket sales and redemptions.
        """
    )

    show_info(
        "Historical dataset ends on "
        + str(df["Timestamp"].max())
        + ". Forecasts shown here are historical demonstrations, "
        "not live operational predictions."
    )

    # Calculate project statistics

    total_records = len(df)

    total_sales = df["Sales Count"].sum()

    total_redemptions = (
        df["Redemption Count"].sum()
    )

    date_range = (
        df["Timestamp"].max()
        - df["Timestamp"].min()
    ).days

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric_card(
            "Total Records",
            f"{total_records:,}"
        )

    with c2:
        show_metric_card(
            "Total Ticket Sales",
            f"{total_sales:,.0f}"
        )

    with c3:
        show_metric_card(
            "Total Redemptions",
            f"{total_redemptions:,.0f}"
        )

    with c4:
        show_metric_card(
            "Dataset Duration",
            f"{date_range:,} days"
        )

    # Project objectives

    st.subheader("Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            - Analyse historical ferry demand.
            - Identify temporal demand patterns.
            - Forecast ticket sales.
            - Forecast ticket redemptions.
            """
        )

    with col2:

        st.markdown(
            """
            - Compare machine learning models.
            - Support operational planning.
            - Improve resource allocation.
            - Provide short-term decision support.
            """
        )

    st.divider()

    # Dataset information

    st.subheader("Dataset Information")

    info1, info2 = st.columns(2)

    with info1:

        st.markdown(
            f"""
            **Dataset Start**

            {df["Timestamp"].min()}
            """
        )

    with info2:

        st.markdown(
            f"""
            **Dataset End**

            {df["Timestamp"].max()}
            """
        )

    st.markdown("**Dataset Columns**")

    st.write(
        ", ".join(df.columns)
    )

    st.markdown("**Dataset Preview**")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 10. DEMAND ANALYSIS
# ============================================================

elif page == "Demand Analysis":

    st.title("Historical Demand Analysis")

    st.write(
        "Explore historical ticket sales and redemption patterns."
    )

    show_info(
        "Demand totals are calculated from recorded observations. "
        "Missing 15-minute intervals are not assumed to represent zero demand."
    )

    col1, col2 = st.columns(2)

    with col1:

        metric = st.selectbox(
            "Select Demand Metric",
            [
                "Sales Count",
                "Redemption Count"
            ]
        )

    with col2:

        frequency = st.selectbox(
            "Select Aggregation",
            [
                "Daily",
                "Monthly"
            ]
        )

    temp = df.copy()

    temp = temp.set_index("Timestamp")

    if frequency == "Daily":

        aggregated = (
            temp[metric]
            .resample("D")
            .sum(min_count=1)
            .reset_index()
        )

    else:

        aggregated = (
            temp[metric]
            .resample("MS")
            .sum(min_count=1)
            .reset_index()
        )

    fig = px.line(
        aggregated,
        x="Timestamp",
        y=metric,
        title=f"{frequency} {metric}",
        labels={
            "Timestamp": "Date",
            metric: "Ticket Count"
        }
    )

    fig.update_traces(
        line=dict(
            color="#2563EB",
            width=2
        )
    )

    fig = style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )

    # Descriptive statistics

    st.subheader("Demand Summary Statistics")

    summary = (
        df[
            [
                "Sales Count",
                "Redemption Count"
            ]
        ]
        .describe()
        .round(2)
    )

    st.dataframe(
        summary,
        use_container_width=True
    )

    # Correlation

    st.subheader("Sales and Redemption Relationship")

    correlation = df[
        [
            "Sales Count",
            "Redemption Count"
        ]
    ].corr().iloc[0, 1]

    show_metric_card(
        "Sales-Redemption Correlation",
        f"{correlation:.4f}"
    )


# ============================================================
# 11. DEMAND FORECASTS
# ============================================================

elif page == "Demand Forecasts":

    st.title("Short-Term Demand Forecasts")

    forecast_origin = (
        forecasts["Forecast_Origin"].iloc[0]
    )

    show_info(
        f"Forecast Origin: {forecast_origin}"
    )

    show_warning(
        "These are historical demonstration forecasts "
        "generated from the available dataset. "
        "They are not live operational predictions."
    )

    # Separate forecasts

    sales_forecasts = forecasts[
        forecasts["Target"].str.contains(
            "Sales",
            case=False
        )
    ]

    redemption_forecasts = forecasts[
        forecasts["Target"].str.contains(
            "Redemptions",
            case=False
        )
    ]

    horizons = [
        "15min",
        "30min",
        "1hour",
        "2hours"
    ]

    # Sales forecasts

    st.subheader("Predicted Ticket Sales")

    sales_columns = st.columns(4)

    for col, horizon in zip(
        sales_columns,
        horizons
    ):

        matching = sales_forecasts[
            sales_forecasts["Forecast_Horizon"] == horizon
        ]

        with col:

            if not matching.empty:

                value = int(
                    matching["Predicted_Count"].iloc[0]
                )

                show_metric_card(
                    horizon,
                    f"{value:,} tickets"
                )

    # Redemption forecasts

    st.subheader("Predicted Ticket Redemptions")

    redemption_columns = st.columns(4)

    for col, horizon in zip(
        redemption_columns,
        horizons
    ):

        matching = redemption_forecasts[
            redemption_forecasts["Forecast_Horizon"] == horizon
        ]

        with col:

            if not matching.empty:

                value = int(
                    matching["Predicted_Count"].iloc[0]
                )

                show_metric_card(
                    horizon,
                    f"{value:,} tickets"
                )

    # Full forecast table

    st.subheader("Complete Forecast Results")

    display_columns = [
        "Forecast_Horizon",
        "Target",
        "Target_Timestamp",
        "Predicted_Count",
        "Model"
    ]

    st.dataframe(
        forecasts[display_columns],
        use_container_width=True,
        hide_index=True
    )

    # Forecast chart

    st.subheader("Forecast Comparison")

    chart_data = forecasts.copy()

    chart_data["Forecast Type"] = (
        chart_data["Target"]
        .apply(
            lambda x:
            "Ticket Sales"
            if "Sales" in x
            else "Ticket Redemptions"
        )
    )

    fig = px.bar(
        chart_data,
        x="Forecast_Horizon",
        y="Predicted_Count",
        color="Forecast Type",
        barmode="group",
        text="Predicted_Count",
        title="Predicted Sales and Redemptions",
        color_discrete_map={
            "Ticket Sales": "#2563EB",
            "Ticket Redemptions": "#0F766E"
        }
    )

    fig.update_traces(
        textposition="outside"
    )

    fig = style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )


# ============================================================
# 12. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.write(
        "Compare baseline and advanced forecasting models."
    )

    show_info(
        "MAE, RMSE, WAPE and SMAPE are used to evaluate "
        "forecasting performance."
    )

    target_options = sorted(
        comparison["Target"].dropna().unique()
    )

    selected_target = st.selectbox(
        "Select Forecast Target",
        target_options
    )

    filtered = comparison[
        comparison["Target"] == selected_target
    ].copy()

    st.subheader("Model Comparison")

    st.dataframe(
        filtered.round(3),
        use_container_width=True,
        hide_index=True
    )

    # MAE comparison

    if "MAE" in filtered.columns:

        fig = px.bar(
            filtered,
            x="Model",
            y="MAE",
            color="Model",
            text="MAE",
            title=f"MAE Comparison: {selected_target}",
            color_discrete_sequence=[
                "#2563EB",
                "#0F766E",
                "#F59E0B",
                "#64748B"
            ]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig = style_chart(fig)

        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None
        )

    # Selected best model

    st.subheader("Selected Best Model")

    if "Target" in best_models.columns:

        best = best_models[
            best_models["Target"] == selected_target
        ]

        if not best.empty:

            st.dataframe(
                best.round(3),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No best-model record found for this target."
            )


# ============================================================
# 13. FORECAST VISUALIZATIONS
# ============================================================

elif page == "Forecast Visualizations":

    st.title("Forecast Visualizations")

    st.write(
        "Actual versus predicted demand and model comparison charts."
    )

    chart_options = {

        "Sales - 15 Minutes":
            "Target_Sales_15min_actual_vs_predicted.png",

        "Sales - 30 Minutes":
            "Target_Sales_30min_actual_vs_predicted.png",

        "Sales - 1 Hour":
            "Target_Sales_1hour_actual_vs_predicted.png",

        "Sales - 2 Hours":
            "Target_Sales_2hours_actual_vs_predicted.png",

        "Redemptions - 15 Minutes":
            "Target_Redemptions_15min_actual_vs_predicted.png",

        "Redemptions - 30 Minutes":
            "Target_Redemptions_30min_actual_vs_predicted.png",

        "Redemptions - 1 Hour":
            "Target_Redemptions_1hour_actual_vs_predicted.png",

        "Redemptions - 2 Hours":
            "Target_Redemptions_2hours_actual_vs_predicted.png",

        "Model MAE Comparison":
            "model_mae_comparison.png"
    }

    selected_chart = st.selectbox(
        "Choose Visualization",
        list(chart_options.keys())
    )

    image_path = (
        CHART_DIR
        / chart_options[selected_chart]
    )

    if image_path.exists():

        st.image(
            str(image_path),
            caption=selected_chart,
            use_container_width=True
        )

    else:

        st.error(
            f"Chart not found: {image_path}"
        )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        background-color: #DBEAFE;
        border-radius: 8px;
        padding: 14px;
        text-align: center;
        color: #12345A;
        font-weight: 600;
        font-size: 13px;
    ">
        Short-Term Ferry Ticket Demand Forecasting
        | Internship Project | Unified Mentor
    </div>
    """,
    unsafe_allow_html=True
)

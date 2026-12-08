import streamlit as st
import pandas as pd
import os
import re

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Profit Optimization",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Predictive Profit Optimization")
st.subheader("SkyCity Auckland Restaurants & Bars")

st.markdown(
    "Machine Learning Based Restaurant Profit Prediction and Optimization"
)

st.markdown("---")


# --------------------------------------------------
# COLUMN NAME MATCHING
# --------------------------------------------------

def normalize_column(name):
    """
    Converts column names into a common format.
    Example:
    Total_Revenue -> totalrevenue
    Total Revenue -> totalrevenue
    Total-Revenue -> totalrevenue
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, possible_names):
    """
    Finds a column even if spaces, underscores,
    hyphens, or capitalization differ.
    """
    normalized_columns = {
        normalize_column(col): col
        for col in df.columns
    }

    for name in possible_names:
        normalized_name = normalize_column(name)

        if normalized_name in normalized_columns:
            return normalized_columns[normalized_name]

    return None


def get_numeric_column(df, possible_names):
    """
    Returns a numeric column or None if unavailable.
    """
    column = find_column(df, possible_names)

    if column is not None:
        return pd.to_numeric(df[column], errors="coerce").fillna(0)

    return None


def safe_sum(df, possible_names):
    values = get_numeric_column(df, possible_names)

    if values is not None:
        return values.sum()

    return 0


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("SkyCity Auckland Restaurants & Bars.csv")


try:
    df = load_data()

except Exception as e:
    st.error("Dataset loading error.")
    st.write(e)
    st.stop()


# --------------------------------------------------
# COLUMN DEFINITIONS
# --------------------------------------------------

revenue_names = [
    "Total_Revenue",
    "Total Revenue",
    "TotalRevenue"
]

profit_names = [
    "Total_Net_Profit",
    "Total Net Profit",
    "TotalNetProfit"
]

orders_names = [
    "Monthly Orders",
    "MonthlyOrders",
    "Monthly_Orders"
]

restaurant_id_names = [
    "Restaurant ID",
    "Restaurant_ID",
    "RestaurantID"
]

segment_names = [
    "Segment"
]

cuisine_names = [
    "Cuisine Type",
    "CuisineType",
    "Cuisine_Type"
]

region_names = [
    "Sub-Region",
    "Sub Region",
    "Sub_Region",
    "Region"
]

# Resolve key columns
revenue_col = find_column(df, revenue_names)
profit_col = find_column(df, profit_names)
orders_col = find_column(df, orders_names)
restaurant_col = find_column(df, restaurant_id_names)
segment_col = find_column(df, segment_names)
cuisine_col = find_column(df, cuisine_names)
region_col = find_column(df, region_names)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Project Overview",
        "Business Performance",
        "Machine Learning Results",
        "Profit Optimization"
    ]
)


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

if page == "Project Overview":

    st.header("📌 Project Overview")

    st.markdown("""
    ### Business Problem

    Restaurant businesses operate through multiple sales channels,
    including in-store orders, Uber Eats, DoorDash, and self-delivery.

    Differences in operating expenses, commissions, delivery costs,
    order volume, and restaurant segments can affect profitability.

    This project uses data analysis and machine learning to understand
    restaurant performance, predict net profit, and identify possible
    opportunities for profit optimization.
    """)

    st.markdown("""
    ### Project Objectives

    - Analyze restaurant revenue and net profit.
    - Compare profitability across different sales channels.
    - Identify high-performing restaurant segments and regions.
    - Build machine learning models to predict restaurant net profit.
    - Identify important business factors affecting profitability.
    - Evaluate hypothetical profit optimization scenarios.
    """)

    st.subheader("📊 Business Performance Overview")

    total_restaurants = len(df)

    total_revenue = safe_sum(
        df,
        revenue_names
    )

    total_profit = safe_sum(
        df,
        profit_names
    )

    total_orders = safe_sum(
        df,
        orders_names
    )

    if total_revenue != 0:
        profit_margin = (total_profit / total_revenue) * 100
    else:
        profit_margin = 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Restaurant Branches",
        f"{total_restaurants:,}"
    )

    col2.metric(
        "Total Revenue",
        f"${total_revenue:,.2f}"
    )

    col3.metric(
        "Total Net Profit",
        f"${total_profit:,.2f}"
    )

    col4.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    col5, col6 = st.columns(2)

    col5.metric(
        "Total Monthly Orders",
        f"{total_orders:,.0f}"
    )

    if total_orders > 0:
        avg_orders = total_orders / total_restaurants
    else:
        avg_orders = 0

    col6.metric(
        "Average Monthly Orders per Restaurant",
        f"{avg_orders:,.2f}"
    )

    st.markdown("---")

    st.subheader("📁 Dataset Overview")

    st.write(
        f"The dataset contains **{len(df):,} restaurant branches** "
        f"and **{len(df.columns)} columns**."
    )

    st.write(
        f"Missing values in dataset: **{df.isnull().sum().sum():,}**"
    )

    st.write(
        f"Duplicate records: **{df.duplicated().sum():,}**"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("💡 Key Business Insights")

    st.write("""
    - QSR contributes the highest revenue.
    - Cafe contributes the highest net profit.
    - Ghost Kitchen has the highest profit margin.
    - West Auckland leads in revenue and profitability.
    """)

    st.subheader("🤖 Machine Learning Approach")

    st.write("""
    The project uses data preprocessing, feature engineering,
    categorical encoding, and machine learning regression models
    to predict total restaurant net profit.

    XGBoost was selected as the best-performing model based on
    the evaluated model performance metrics.
    """)

    st.success(
        "The project combines business analytics, machine learning, "
        "and scenario-based profit optimization."
    )


# --------------------------------------------------
# BUSINESS PERFORMANCE
# --------------------------------------------------

elif page == "Business Performance":

    st.header("📈 Business Performance Analysis")

    st.markdown(
        "Analyze revenue, profit, and restaurant performance "
        "across different business channels."
    )

    st.subheader("Revenue by Sales Channel")

    revenue_channels = {
        "In-Store": [
            "In-Store Revenue",
            "InStoreRevenue",
            "In_Store_Revenue"
        ],
        "Uber Eats": [
            "Uber Eats Revenue",
            "UberEatsRevenue",
            "Uber_Eats_Revenue"
        ],
        "DoorDash": [
            "DoorDash Revenue",
            "DoorDashRevenue",
            "DoorDash_Revenue"
        ],
        "Self-Delivery": [
            "Self-Delivery Revenue",
            "SelfDeliveryRevenue",
            "Self_Delivery_Revenue"
        ]
    }

    revenue_data = {}

    for channel, names in revenue_channels.items():

        value = safe_sum(df, names)

        if find_column(df, names) is not None:
            revenue_data[channel] = value

    if revenue_data:

        revenue_chart = pd.Series(
            revenue_data,
            name="Revenue"
        )

        st.bar_chart(revenue_chart)

        st.dataframe(
            revenue_chart.to_frame(),
            use_container_width=True
        )

    else:
        st.warning("Revenue channel columns were not found.")

    st.markdown("---")

    st.subheader("Profit by Sales Channel")

    profit_channels = {
        "In-Store": [
            "In-Store Net Profit",
            "InStoreNetProfit",
            "In_Store_Net_Profit"
        ],
        "Uber Eats": [
            "Uber Eats Net Profit",
            "UberEatsNetProfit",
            "Uber_Eats_Net_Profit"
        ],
        "DoorDash": [
            "DoorDash Net Profit",
            "DoorDashNetProfit",
            "DoorDash_Net_Profit"
        ],
        "Self-Delivery": [
            "Self-Delivery Net Profit",
            "SelfDeliveryNetProfit",
            "Self_Delivery_Net_Profit"
        ]
    }

    profit_data = {}

    for channel, names in profit_channels.items():

        value = safe_sum(df, names)

        if find_column(df, names) is not None:
            profit_data[channel] = value

    if profit_data:

        profit_chart = pd.Series(
            profit_data,
            name="Net Profit"
        )

        st.bar_chart(profit_chart)

        st.dataframe(
            profit_chart.to_frame(),
            use_container_width=True
        )

    else:
        st.warning("Profit channel columns were not found.")

    st.markdown("---")

    # SEGMENT ANALYSIS

    if segment_col and revenue_col and profit_col:

        st.subheader("Restaurant Segment Analysis")

        segment_data = df.groupby(segment_col).agg(
            Revenue=(revenue_col, "sum"),
            Net_Profit=(profit_col, "sum")
        )

        segment_data = segment_data.sort_values(
            "Revenue",
            ascending=False
        )

        st.dataframe(
            segment_data,
            use_container_width=True
        )

        st.bar_chart(segment_data["Revenue"])

        st.subheader("Net Profit by Segment")

        st.bar_chart(segment_data["Net_Profit"])

    else:
        st.warning(
            "Segment analysis requires Segment, Total Revenue, "
            "and Total Net Profit columns."
        )

    st.markdown("---")

    # CUISINE ANALYSIS

    if cuisine_col and revenue_col and profit_col:

        st.subheader("Cuisine Type Analysis")

        cuisine_data = df.groupby(cuisine_col).agg(
            Revenue=(revenue_col, "sum"),
            Net_Profit=(profit_col, "sum")
        )

        cuisine_data = cuisine_data.sort_values(
            "Net_Profit",
            ascending=False
        )

        st.dataframe(
            cuisine_data,
            use_container_width=True
        )

        st.bar_chart(cuisine_data["Net_Profit"])

    else:
        st.warning("Cuisine Type analysis columns were not found.")

    st.markdown("---")

    # REGIONAL ANALYSIS

    if region_col and revenue_col and profit_col:

        st.subheader("Regional Performance Analysis")

        region_data = df.groupby(region_col).agg(
            Revenue=(revenue_col, "sum"),
            Net_Profit=(profit_col, "sum")
        )

        region_data = region_data.sort_values(
            "Revenue",
            ascending=False
        )

        st.dataframe(
            region_data,
            use_container_width=True
        )

        st.subheader("Revenue by Region")

        st.bar_chart(region_data["Revenue"])

        st.subheader("Net Profit by Region")

        st.bar_chart(region_data["Net_Profit"])

    else:
        st.warning("Regional analysis columns were not found.")


# --------------------------------------------------
# MACHINE LEARNING RESULTS
# --------------------------------------------------

elif page == "Machine Learning Results":

    st.header("🤖 Machine Learning Model Performance")

    st.markdown("""
    Machine learning regression models were developed to predict
    restaurant net profit using business, operational, and
    financial features.
    """)

    st.subheader("Best Performing Model: XGBoost Regressor")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "R² Score",
        "0.9802"
    )

    c2.metric(
        "RMSE",
        "$797.03"
    )

    c3.metric(
        "MAE",
        "$602.10"
    )

    st.write("""
    ### Model Interpretation

    - R² Score measures how well the model explains profit variation.
    - RMSE measures the typical prediction error while penalizing
      larger errors more heavily.
    - MAE measures the average absolute prediction error.

    XGBoost achieved an R² score of 0.9802, an RMSE of $797.03,
    and an MAE of $602.10 in the model evaluation.
    """)

    st.markdown("---")

    # MODEL COMPARISON

    comparison_file = "model_comparison_results.csv"

    if os.path.exists(comparison_file):

        comparison = pd.read_csv(comparison_file)

        st.subheader("Model Comparison")

        st.dataframe(
            comparison,
            use_container_width=True
        )

        numeric_cols = comparison.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:

            st.subheader("Model Evaluation Metrics")

            st.bar_chart(
                comparison.set_index(
                    comparison.columns[0]
                )[numeric_cols]
            )

    else:
        st.warning("Model comparison file is unavailable.")

    st.markdown("---")

    # FEATURE IMPORTANCE

    importance_file = "xgboost_feature_importance.csv"

    if os.path.exists(importance_file):

        importance = pd.read_csv(importance_file)

        st.subheader("XGBoost Feature Importance")

        st.write("""
        Feature importance helps identify which input variables
        contributed most to the model's predictions.
        """)

        st.dataframe(
            importance.head(15),
            use_container_width=True
        )

        numeric_cols = importance.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:

            feature_col = importance.columns[0]

            chart_data = importance.set_index(
                feature_col
            )[numeric_cols[0]]

            st.bar_chart(
                chart_data.head(15)
            )

    else:
        st.warning("Feature importance file is unavailable.")


# --------------------------------------------------
# PROFIT OPTIMIZATION
# --------------------------------------------------

elif page == "Profit Optimization":

    st.header("💰 Profit Optimization & Scenario Analysis")

    st.markdown("""
    This section evaluates hypothetical business scenarios
    to explore how operational cost changes may influence
    predicted restaurant profitability.
    """)

    st.subheader("Optimization Scenario Results")

    scenario_file = "optimization_scenario_results.csv"

    if os.path.exists(scenario_file):

        scenarios = pd.read_csv(scenario_file)

        st.dataframe(
            scenarios,
            use_container_width=True
        )

        numeric_cols = scenarios.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:

            st.subheader("Scenario Comparison")

            st.bar_chart(
                scenarios.set_index(
                    scenarios.columns[0]
                )[numeric_cols]
            )

    else:
        st.warning("Optimization scenario results file is unavailable.")

    st.markdown("---")

    st.subheader("Profit Sensitivity Analysis")

    sensitivity_file = "profit_sensitivity_analysis.csv"

    if os.path.exists(sensitivity_file):

        sensitivity = pd.read_csv(sensitivity_file)

        st.dataframe(
            sensitivity,
            use_container_width=True
        )

        numeric_cols = sensitivity.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:

            st.bar_chart(
                sensitivity.set_index(
                    sensitivity.columns[0]
                )[numeric_cols]
            )

    else:
        st.warning("Profit sensitivity analysis file is unavailable.")

    st.markdown("---")

    st.subheader("Key Optimization Recommendation")

    st.write("""
    The scenario analysis indicated that a hypothetical 5% reduction
    in OPEX could increase average predicted profit from $4,789.41
    to $5,597.95.

    This represents a model-estimated improvement of approximately
    $808.55 or 16.88%.
    """)

    st.info("""
    These results are model-based scenario estimates.
    They do not guarantee actual real-world savings or profit increases.
    """)


# --------------------------------------------------
# SIDEBAR FOOTER
# --------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "Predictive Profit Optimization"
)

st.sidebar.caption(
    "SkyCity Auckland Restaurants & Bars"
)

st.sidebar.caption(
    "Machine Learning | Business Analytics | Profit Optimization"
)

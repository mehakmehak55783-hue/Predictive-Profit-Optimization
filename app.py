import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Predictive Profit Optimization",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Predictive Profit Optimization")
st.subheader("SkyCity Auckland Restaurants & Bars")
st.markdown("Machine Learning Based Restaurant Profit Prediction and Optimization")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("SkyCity Auckland Restaurants & Bars.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# Sidebar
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

# PROJECT OVERVIEW
if page == "Project Overview":

    st.header("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_revenue = df["Total_Revenue"].sum()
    total_profit = df["Total_Net_Profit"].sum()
    total_orders = df["MonthlyOrders"].sum()
    profit_margin = (total_profit / total_revenue) * 100

    col1.metric("Total Restaurants", f"{len(df):,}")
    col2.metric("Total Revenue", f"${total_revenue:,.2f}")
    col3.metric("Total Net Profit", f"${total_profit:,.2f}")
    col4.metric("Profit Margin", f"{profit_margin:.2f}%")

    st.subheader("Dataset Overview")
    st.write(f"Total Monthly Orders: {total_orders:,}")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Key Business Insights")
    st.write("• QSR contributes the highest revenue.")
    st.write("• Cafe contributes the highest net profit.")
    st.write("• Ghost Kitchen has the highest profit margin.")
    st.write("• West Auckland leads in revenue and profitability.")

# BUSINESS PERFORMANCE
elif page == "Business Performance":

    st.header("Business Performance Analysis")

    st.subheader("Revenue by Sales Channel")

    revenue_columns = {
        "InStore": "InStoreRevenue",
        "UberEats": "UberEatsRevenue",
        "DoorDash": "DoorDashRevenue",
        "SelfDelivery": "SelfDeliveryRevenue"
    }

    revenue_data = {
        channel: df[column].sum()
        for channel, column in revenue_columns.items()
        if column in df.columns
    }

    st.bar_chart(pd.Series(revenue_data, name="Revenue"))

    st.subheader("Profit by Sales Channel")

    profit_columns = {
        "InStore": "InStoreNetProfit",
        "UberEats": "UberEatsNetProfit",
        "DoorDash": "DoorDashNetProfit",
        "SelfDelivery": "SelfDeliveryNetProfit"
    }

    profit_data = {
        channel: df[column].sum()
        for channel, column in profit_columns.items()
        if column in df.columns
    }

    st.bar_chart(pd.Series(profit_data, name="Net Profit"))

    if "Segment" in df.columns:
        st.subheader("Restaurant Segment Analysis")
        segment = df.groupby("Segment").agg(
            Revenue=("Total_Revenue", "sum"),
            Net_Profit=("Total_Net_Profit", "sum")
        )
        st.dataframe(segment, use_container_width=True)
        st.bar_chart(segment["Revenue"])

    if "CuisineType" in df.columns:
        st.subheader("Cuisine Type Analysis")
        cuisine = df.groupby("CuisineType").agg(
            Revenue=("Total_Revenue", "sum"),
            Net_Profit=("Total_Net_Profit", "sum")
        ).sort_values("Net_Profit", ascending=False)
        st.dataframe(cuisine, use_container_width=True)

    region_col = next(
        (c for c in df.columns if c.lower() in ["sub-region", "sub_region"]),
        None
    )

    if region_col:
        st.subheader("Regional Performance")
        region = df.groupby(region_col).agg(
            Revenue=("Total_Revenue", "sum"),
            Net_Profit=("Total_Net_Profit", "sum")
        ).sort_values("Revenue", ascending=False)
        st.dataframe(region, use_container_width=True)
        st.bar_chart(region["Revenue"])

# MACHINE LEARNING RESULTS
elif page == "Machine Learning Results":

    st.header("Machine Learning Model Performance")

    st.write("Selected Best Model: XGBoost Regressor")

    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", "0.9802")
    c2.metric("RMSE", "$797.03")
    c3.metric("MAE", "$602.10")

    file = "model_comparison_results.csv"

    if os.path.exists(file):
        comparison = pd.read_csv(file)
        st.subheader("Model Comparison")
        st.dataframe(comparison, use_container_width=True)

        numeric_cols = comparison.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            st.subheader("Model Metrics")
            st.bar_chart(comparison.set_index(comparison.columns[0])[numeric_cols])

    file = "xgboost_feature_importance.csv"

    if os.path.exists(file):
        importance = pd.read_csv(file)
        st.subheader("Top Feature Importance")
        st.dataframe(importance.head(15), use_container_width=True)

        numeric_cols = importance.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            st.bar_chart(
                importance.set_index(importance.columns[0])[numeric_cols[0]]
            )

# PROFIT OPTIMIZATION
elif page == "Profit Optimization":

    st.header("Profit Optimization & Scenario Analysis")

    file = "optimization_scenario_results.csv"

    if os.path.exists(file):
        scenarios = pd.read_csv(file)
        st.subheader("Optimization Scenarios")
        st.dataframe(scenarios, use_container_width=True)

    file = "profit_sensitivity_analysis.csv"

    if os.path.exists(file):
        sensitivity = pd.read_csv(file)
        st.subheader("Profit Sensitivity Analysis")
        st.dataframe(sensitivity, use_container_width=True)

        numeric_cols = sensitivity.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            st.bar_chart(sensitivity.set_index(sensitivity.columns[0])[numeric_cols])

    st.subheader("Key Optimization Recommendation")
    st.write(
        "The scenario analysis indicates that reducing OPEX "
        "by 5% may improve predicted average profit."
    )
    st.info(
        "These are model-based scenario estimates, not guaranteed "
        "real-world savings."
    )

st.sidebar.markdown("---")
st.sidebar.caption("Predictive Profit Optimization | SkyCity Auckland")

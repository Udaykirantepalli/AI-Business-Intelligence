import streamlit as st
import pandas as pd

# Import Modules
from src.data_loader import load_data
from src.kpi import calculate_kpis

from src.charts import (
    monthly_revenue_chart,
    state_revenue_chart,
    payment_chart,
    review_chart,
    order_status_chart
)

from src.filters import sidebar_filters
from src.utils import format_currency, format_number

# -----------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------

st.set_page_config(
    page_title="AI Business Intelligence Platform",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------------------------
# LOAD DATA
# -----------------------------------------------------

(
    customers,
    orders,
    order_items,
    payments,
    reviews,
    products,
    sellers,
    geolocation
) = load_data()

# -----------------------------------------------------
# MERGE DATA
# -----------------------------------------------------

master = customers.merge(
    orders,
    on="customer_id",
    how="inner"
)

master = master.merge(
    payments,
    on="order_id",
    how="left"
)

# -----------------------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------------------

selected_state, date_range = sidebar_filters(
    customers,
    orders
)

# -----------------------------------------------------
# DATE FILTER
# -----------------------------------------------------

if len(date_range) == 2:

    start_date = pd.to_datetime(date_range[0])

    end_date = pd.to_datetime(date_range[1])

    master = master[
        (
            master["order_purchase_timestamp"] >= start_date
        )
        &
        (
            master["order_purchase_timestamp"] <= end_date
        )
    ]

# -----------------------------------------------------
# STATE FILTER
# -----------------------------------------------------

if selected_state != "All":

    master = master[
        master["customer_state"] == selected_state
    ]

# -----------------------------------------------------
# FILTERED TABLES
# -----------------------------------------------------

filtered_orders = master[
    ["order_id"]
].drop_duplicates()

filtered_customers = master[
    ["customer_unique_id"]
].drop_duplicates()

filtered_payments = master[
    ["order_id", "payment_value"]
].drop_duplicates()

# -----------------------------------------------------
# KPIs
# -----------------------------------------------------

kpis = calculate_kpis(
    filtered_customers,
    filtered_orders,
    filtered_payments
)

# -----------------------------------------------------
# DASHBOARD TITLE
# -----------------------------------------------------

st.title("📊 AI Business Intelligence Platform")

st.markdown("## Business KPI Dashboard")

# -----------------------------------------------------
# KPI CARDS
# -----------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "💰 Revenue",
    format_currency(kpis["Revenue"])
)

col2.metric(
    "📦 Orders",
    format_number(kpis["Orders"])
)

col3.metric(
    "👥 Customers",
    format_number(kpis["Customers"])
)

col4.metric(
    "💳 Avg Order",
    format_currency(kpis["Average Order"])
)

st.divider()

# -----------------------------------------------------
# CHARTS
# -----------------------------------------------------

st.plotly_chart(
    monthly_revenue_chart(master),
    width="stretch"
)

st.plotly_chart(
    state_revenue_chart(master),
    width="stretch"
)

st.plotly_chart(
    order_status_chart(master),
    width="stretch"
)

st.plotly_chart(
    payment_chart(filtered_payments),
    width="stretch"
)

st.plotly_chart(
    review_chart(reviews),
    width="stretch"
)

# -----------------------------------------------------
# FOOTER
# -----------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.success("✅ Dashboard Loaded Successfully")

st.sidebar.info(
"""
🚀 AI Business Intelligence Platform

Built using:

• Python

• Pandas

• Plotly

• Streamlit
"""
)
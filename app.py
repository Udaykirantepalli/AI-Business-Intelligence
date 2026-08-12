import streamlit as st
import pandas as pd

# ============================================================
# IMPORT MODULES
# ============================================================

from src.data_loader import load_data
from src.kpi import calculate_kpis
from src.business_metrics import calculate_business_metrics

from src.filters import sidebar_filters

from src.utils import (
    format_currency,
    format_number
)

from src.charts import (
    monthly_revenue_chart,
    state_revenue_chart,
    payment_chart,
    review_chart,
    order_status_chart
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Business Intelligence Platform",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# LOAD DATA
# ============================================================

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


# ============================================================
# PREPARE DATE COLUMN
# ============================================================

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"]
)


# ============================================================
# CREATE MASTER DATASET
# ============================================================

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


# ============================================================
# SIDEBAR FILTERS
# ============================================================

(
    selected_state,
    selected_payment,
    selected_status,
    selected_review,
    date_range
) = sidebar_filters(
    customers,
    orders,
    payments,
    reviews
)


# ============================================================
# DATE FILTER
# ============================================================

if len(date_range) == 2:

    start_date = pd.to_datetime(date_range[0])

    end_date = pd.to_datetime(date_range[1])

    # Include the complete selected end date
    end_date = end_date + pd.Timedelta(days=1)

    master = master[
        (master["order_purchase_timestamp"] >= start_date)
        &
        (master["order_purchase_timestamp"] < end_date)
    ]


# ============================================================
# STATE FILTER
# ============================================================

if selected_state != "All":

    master = master[
        master["customer_state"] == selected_state
    ]


# ============================================================
# PAYMENT METHOD FILTER
# ============================================================

if selected_payment != "All":

    master = master[
        master["payment_type"] == selected_payment
    ]


# ============================================================
# ORDER STATUS FILTER
# ============================================================

if selected_status != "All":

    master = master[
        master["order_status"] == selected_status
    ]


# ============================================================
# REVIEW SCORE FILTER
# ============================================================

if selected_review != "All":

    review_orders = reviews[
        reviews["review_score"] == selected_review
    ]["order_id"].unique()

    master = master[
        master["order_id"].isin(review_orders)
    ]


# ============================================================
# CREATE FILTERED ORDERS
# ============================================================

filtered_orders = master[
    [
        "order_id",
        "order_status",
        "order_purchase_timestamp"
    ]
].drop_duplicates()


# ============================================================
# CREATE FILTERED CUSTOMERS
# ============================================================

filtered_customers = master[
    [
        "customer_unique_id"
    ]
].drop_duplicates()


# ============================================================
# CREATE FILTERED PAYMENTS
# ============================================================

filtered_payments = master[
    [
        "order_id",
        "payment_type",
        "payment_value"
    ]
].drop_duplicates()


# ============================================================
# CREATE FILTERED REVIEWS
# ============================================================

filtered_review_ids = master[
    ["order_id"]
].drop_duplicates()

filtered_reviews = reviews.merge(
    filtered_review_ids,
    on="order_id",
    how="inner"
)


# ============================================================
# CALCULATE MAIN KPIs
# ============================================================

kpis = calculate_kpis(
    filtered_customers,
    filtered_orders,
    filtered_payments
)


# ============================================================
# CALCULATE BUSINESS METRICS
# ============================================================

business_metrics = calculate_business_metrics(
    master,
    filtered_reviews
)


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title(
    "📊 AI Business Intelligence Platform"
)

st.markdown(
    "### Interactive E-Commerce Business Analytics Dashboard"
)


# ============================================================
# ACTIVE FILTER INFORMATION
# ============================================================

active_filters = []

if selected_state != "All":

    active_filters.append(
        f"State: **{selected_state}**"
    )

if selected_payment != "All":

    active_filters.append(
        f"Payment: **{selected_payment}**"
    )

if selected_status != "All":

    active_filters.append(
        f"Status: **{selected_status}**"
    )

if selected_review != "All":

    active_filters.append(
        f"Review: **{selected_review}**"
    )

if len(date_range) == 2:

    active_filters.append(
        f"Date: **{date_range[0]} → {date_range[1]}**"
    )


if active_filters:

    st.info(
        " | ".join(active_filters)
    )


# ============================================================
# MAIN KPI CARDS
# ============================================================

col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "💰 Revenue",
    format_currency(
        kpis["Revenue"]
    )
)


col2.metric(
    "📦 Orders",
    format_number(
        kpis["Orders"]
    )
)


col3.metric(
    "👥 Customers",
    format_number(
        kpis["Customers"]
    )
)


col4.metric(
    "💳 Average Order",
    format_currency(
        kpis["Average Order"]
    )
)


st.divider()


# ============================================================
# EXECUTIVE BUSINESS METRICS
# ============================================================

st.subheader(
    "📊 Executive Business Metrics"
)


m1, m2, m3, m4 = st.columns(4)


m1.metric(
    "📈 Revenue Growth",
    f"{business_metrics['Revenue Growth']:.2f}%"
)


m2.metric(
    "📦 Order Growth",
    f"{business_metrics['Order Growth']:.2f}%"
)


m3.metric(
    "🔁 Repeat Customer Rate",
    f"{business_metrics['Repeat Customer Rate']:.2f}%"
)


m4.metric(
    "🚚 Avg Delivery",
    f"{business_metrics['Average Delivery Days']:.1f} days"
)


m5, m6, m7, m8 = st.columns(4)


m5.metric(
    "⏰ Late Delivery",
    f"{business_metrics['Late Delivery Rate']:.2f}%"
)


m6.metric(
    "⭐ Avg Review",
    f"{business_metrics['Average Review Score']:.2f}/5"
)


m7.metric(
    "⭐ 5-Star Reviews",
    f"{business_metrics['Five Star Percentage']:.2f}%"
)


m8.metric(
    "🔁 Repeat Customers",
    format_number(
        business_metrics["Repeat Customers"]
    )
)


st.divider()


# ============================================================
# MONTHLY REVENUE TREND
# ============================================================

st.subheader(
    "📈 Monthly Revenue Trend"
)

st.plotly_chart(
    monthly_revenue_chart(master),
    width="stretch"
)


# ============================================================
# REVENUE BY STATE
# ============================================================

st.subheader(
    "🏆 Revenue by State"
)

st.plotly_chart(
    state_revenue_chart(master),
    width="stretch"
)


# ============================================================
# ORDER STATUS
# ============================================================

st.subheader(
    "📦 Order Status Distribution"
)

st.plotly_chart(
    order_status_chart(filtered_orders),
    width="stretch"
)


# ============================================================
# PAYMENT METHODS
# ============================================================

st.subheader(
    "💳 Payment Method Distribution"
)

st.plotly_chart(
    payment_chart(filtered_payments),
    width="stretch"
)


# ============================================================
# REVIEW SCORES
# ============================================================

st.subheader(
    "⭐ Review Score Distribution"
)

st.plotly_chart(
    review_chart(filtered_reviews),
    width="stretch"
)


# ============================================================
# SIDEBAR FOOTER
# ============================================================

st.sidebar.markdown("---")

st.sidebar.success(
    "✅ Dashboard Loaded Successfully"
)

st.sidebar.info(
    """
🚀 AI Business Intelligence Platform

Built using:

• Python
• Pandas
• Plotly
• Streamlit

Dataset:

Olist Brazilian E-Commerce
"""
)
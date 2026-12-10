import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_data
from src.lightgbm_forecast import (
    prepare_monthly_revenue, prepare_revenue_series, evaluate_and_forecast,
    supported_horizons, supported_period_horizons,
)
from src.shap_explainer import explain_lightgbm, business_explanation

from src.business_metrics import (
    calculate_business_metrics
)

from src.product_seller_analysis import (
    analyze_product_performance,
    analyze_seller_performance,
    calculate_product_seller_metrics
)

from src.customer_value_analysis import (
    calculate_customer_value,
    calculate_customer_value_summary
)

from src.geographic_analysis import (
    analyze_geographic_performance,
    calculate_geographic_metrics
)
from src.dashboard_theme import apply_dashboard_theme
from src.ai_business_context import build_business_context
from src.ai_business_assistant import answer_question
from src.business_report import build_report_text, create_pdf_report


from src.customer_retention_analysis import (
    calculate_customer_retention,
    calculate_retention_metrics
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
# HELPER
# ============================================================

def safe_float(value, default=0.0):

    try:

        if value is None:
            return default

        if isinstance(value, str):

            value = (
                value
                .replace("$", "")
                .replace("%", "")
                .replace(",", "")
                .strip()
            )

        return float(value)

    except (ValueError, TypeError):

        return default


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
# PREPARE DATES
# ============================================================

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce"
)

orders["order_delivered_customer_date"] = pd.to_datetime(
    orders["order_delivered_customer_date"],
    errors="coerce"
)

orders["order_estimated_delivery_date"] = pd.to_datetime(
    orders["order_estimated_delivery_date"],
    errors="coerce"
)


# ============================================================
# MASTER DATASET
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
# SIDEBAR
# ============================================================

st.sidebar.title("🎛 Dashboard Filters")


# ============================================================
# STATE FILTER
# ============================================================

states = sorted(
    customers["customer_state"]
    .dropna()
    .unique()
    .tolist()
)

selected_state = st.sidebar.selectbox(
    "🌎 Select State",
    ["All"] + states
)


# ============================================================
# PAYMENT METHOD
# ============================================================

payment_methods = sorted(
    payments["payment_type"]
    .dropna()
    .unique()
    .tolist()
)

selected_payment = st.sidebar.selectbox(
    "💳 Payment Method",
    ["All"] + payment_methods
)


# ============================================================
# ORDER STATUS
# ============================================================

order_statuses = sorted(
    orders["order_status"]
    .dropna()
    .unique()
    .tolist()
)

selected_status = st.sidebar.selectbox(
    "📦 Order Status",
    ["All"] + order_statuses
)


# ============================================================
# REVIEW SCORE
# ============================================================

review_scores = sorted(
    reviews["review_score"]
    .dropna()
    .unique()
    .tolist()
)

selected_review = st.sidebar.selectbox(
    "⭐ Review Score",
    ["All"] + review_scores
)


# ============================================================
# DATE RANGE
# ============================================================

min_date = (
    orders["order_purchase_timestamp"]
    .min()
    .date()
)

max_date = (
    orders["order_purchase_timestamp"]
    .max()
    .date()
)

date_range = st.sidebar.date_input(
    "📅 Purchase Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)


# ============================================================
# FILTER ORDERS
# ============================================================

filtered_orders = orders.copy()


# ------------------------------------------------------------
# DATE
# ------------------------------------------------------------

if len(date_range) == 2:

    start_date = pd.to_datetime(
        date_range[0]
    )

    end_date = (
        pd.to_datetime(date_range[1])
        + pd.Timedelta(days=1)
        - pd.Timedelta(seconds=1)
    )

    filtered_orders = filtered_orders[
        (
            filtered_orders[
                "order_purchase_timestamp"
            ] >= start_date
        )
        &
        (
            filtered_orders[
                "order_purchase_timestamp"
            ] <= end_date
        )
    ]


# ------------------------------------------------------------
# STATE
# ------------------------------------------------------------

if selected_state != "All":

    state_customer_ids = customers[
        customers["customer_state"]
        == selected_state
    ]["customer_id"]

    filtered_orders = filtered_orders[
        filtered_orders["customer_id"].isin(
            state_customer_ids
        )
    ]


# ------------------------------------------------------------
# ORDER STATUS
# ------------------------------------------------------------

if selected_status != "All":

    filtered_orders = filtered_orders[
        filtered_orders["order_status"]
        == selected_status
    ]


# ============================================================
# FILTER ORDER IDS
# ============================================================

filtered_order_ids = filtered_orders[
    "order_id"
].unique()


# ============================================================
# FILTER PAYMENTS
# ============================================================

filtered_payments = payments[
    payments["order_id"].isin(
        filtered_order_ids
    )
].copy()


if selected_payment != "All":

    filtered_payments = filtered_payments[
        filtered_payments["payment_type"]
        == selected_payment
    ]

    filtered_order_ids = filtered_payments[
        "order_id"
    ].unique()

    filtered_orders = filtered_orders[
        filtered_orders["order_id"].isin(
            filtered_order_ids
        )
    ]


# ============================================================
# FILTER REVIEWS
# ============================================================

filtered_reviews = reviews[
    reviews["order_id"].isin(
        filtered_order_ids
    )
].copy()


if selected_review != "All":

    filtered_reviews = filtered_reviews[
        filtered_reviews["review_score"]
        == selected_review
    ]

    filtered_order_ids = filtered_reviews[
        "order_id"
    ].unique()

    filtered_orders = filtered_orders[
        filtered_orders["order_id"].isin(
            filtered_order_ids
        )
    ]


# ============================================================
# FILTERED MASTER
# ============================================================

filtered_master = master[
    master["order_id"].isin(
        filtered_order_ids
    )
].copy()


# ============================================================
# MAIN KPIs
# ============================================================

if len(filtered_master) > 0:

    revenue_data = (
        filtered_master[
            [
                "order_id",
                "payment_value"
            ]
        ]
        .drop_duplicates(
            subset=["order_id"]
        )
    )

    revenue = safe_float(
        revenue_data[
            "payment_value"
        ].sum()
    )

    order_count = (
        filtered_orders[
            "order_id"
        ].nunique()
    )

    customer_count = (
        filtered_orders[
            "customer_id"
        ].nunique()
    )

    average_order = (
        revenue / order_count
        if order_count > 0
        else 0
    )

else:

    revenue = 0
    order_count = 0
    customer_count = 0
    average_order = 0


# ============================================================
# BUSINESS METRICS
# ============================================================

try:

    metrics = calculate_business_metrics(
        filtered_master,
        filtered_reviews
    )

except Exception:

    metrics = {}


revenue_growth = safe_float(
    metrics.get("Revenue Growth", 0)
)

order_growth = safe_float(
    metrics.get("Order Growth", 0)
)

repeat_customer_rate = safe_float(
    metrics.get("Repeat Customer Rate", 0)
)

repeat_customers = safe_float(
    metrics.get("Repeat Customers", 0)
)

average_delivery = safe_float(
    metrics.get("Average Delivery Days", 0)
)

late_delivery_rate = safe_float(
    metrics.get("Late Delivery Rate", 0)
)

average_review = safe_float(
    metrics.get("Average Review Score", 0)
)

five_star_percentage = safe_float(
    metrics.get("Five Star Percentage", 0)
)


# ============================================================
# TITLE
# ============================================================

st.title(
    "📊 AI Business Intelligence Platform"
)

st.caption(
    "Transform your business data into intelligent decisions."
)


if len(date_range) == 2:

    st.info(
        f"📅 Selected Date Range: "
        f"{date_range[0]} → {date_range[1]}"
    )


# ============================================================


# ============================================================
# PROFESSIONAL DASHBOARD STYLING
# ============================================================
apply_dashboard_theme(st)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Interactive E-Commerce Analytics • Customer Intelligence • '
    'Product & Seller Performance • Geographic Intelligence • Forecasting'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("### 🧭 Dashboard Navigation")
st.sidebar.caption("Upload data, plan operations, or explore the existing analytics.")



def download_csv_button(df, filename, label="⬇️ Download CSV"):
    if df is not None and len(df) > 0:
        st.download_button(
            label=label,
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            width="stretch"
        )



# ============================================================
# MAIN DASHBOARD NAVIGATION
# ============================================================

page_options = ["Executive Overview", "Upload Business Data", "Business Planning",
    "AI Business Assistant", "Customer Intelligence", "Product & Seller",
    "Geographic Intelligence", "Forecasting", "Actions & Summary"]
selected_page = st.radio("Main navigation", page_options, horizontal=True,
    key="main_page", label_visibility="collapsed")

if selected_page == "Executive Overview":
    st.markdown("## 🏠 Executive Overview")
    st.markdown("### Start here")
    nav1, nav2, nav3 = st.columns(3)
    nav1.button("📤 Upload Business Data", key="home_upload", type="primary",
        width="stretch", on_click=lambda: st.session_state.update(main_page="Upload Business Data"))
    nav2.button("📊 Business Planning", key="home_planning", type="primary",
        width="stretch", on_click=lambda: st.session_state.update(main_page="Business Planning"))
    nav3.button("🤖 AI Business Assistant", key="home_assistant", type="primary",
        width="stretch", on_click=lambda: st.session_state.update(main_page="AI Business Assistant"))
    st.divider()
    st.caption("High-level business performance and operational health.")
    # KPI CARDS
    # ============================================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💰 Total Revenue", f"${revenue:,.2f}")
    col2.metric("💹 Total Profit", "Unavailable", help="Profit requires a mapped cost field; the Olist sample does not include cost.")
    col3.metric("📦 Total Orders", f"{order_count:,}")
    col4.metric("🛍️ Total Products", f"{products['product_id'].nunique():,}")


    st.divider()


    # ============================================================

    # EXECUTIVE METRICS
    # ============================================================

    st.header("📊 Executive Business Metrics")


    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "📈 Revenue Growth",
        f"{revenue_growth:.2f}%"
    )

    m2.metric(
        "📦 Order Growth",
        f"{order_growth:.2f}%"
    )

    m3.metric(
        "🔄 Repeat Customer Rate",
        f"{repeat_customer_rate:.2f}%"
    )

    m4.metric(
        "🚚 Avg Delivery",
        f"{average_delivery:.1f} days"
    )


    m5, m6, m7, m8 = st.columns(4)

    m5.metric(
        "🚨 Late Delivery",
        f"{late_delivery_rate:.2f}%"
    )

    m6.metric(
        "⭐ Avg Review",
        f"{average_review:.2f}/5"
    )

    m7.metric(
        "⭐ 5-Star Reviews",
        f"{five_star_percentage:.2f}%"
    )

    m8.metric(
        "👥 Repeat Customers",
        f"{int(repeat_customers):,}"
    )


    st.divider()


    # ============================================================

    # BUSINESS ANALYTICS
    # ============================================================

    st.header("📈 Business Analytics")


    # ============================================================
    # MONTHLY REVENUE
    # ============================================================

    if len(filtered_master) > 0:

        chart_data = (
            filtered_master[
                [
                    "order_id",
                    "order_purchase_timestamp",
                    "payment_value"
                ]
            ]
            .drop_duplicates(
                subset=["order_id"]
            )
            .dropna()
            .copy()
        )

        chart_data["Month"] = (
            chart_data[
                "order_purchase_timestamp"
            ]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        monthly_revenue = (
            chart_data
            .groupby("Month")[
                "payment_value"
            ]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly_revenue,
            x="Month",
            y="payment_value",
            markers=True,
            title="📈 Monthly Revenue Trend"
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Revenue ($)",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================
    # REVENUE BY STATE
    # ============================================================

    state_data = (
        filtered_master
        .groupby("customer_state")[
            "payment_value"
        ]
        .sum()
        .reset_index()
        .sort_values(
            "payment_value",
            ascending=False
        )
    )


    if len(state_data) > 0:

        fig = px.bar(
            state_data.head(15),
            x="customer_state",
            y="payment_value",
            title="🏆 Revenue by State"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================
    # ORDER STATUS
    # ============================================================

    status_data = (
        filtered_orders[
            "order_status"
        ]
        .value_counts()
        .reset_index()
    )

    status_data.columns = [
        "Order Status",
        "Orders"
    ]


    if len(status_data) > 0:

        fig = px.pie(
            status_data,
            names="Order Status",
            values="Orders",
            title="📦 Order Status"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================
    # PAYMENT METHODS
    # ============================================================

    payment_data = (
        filtered_payments[
            "payment_type"
        ]
        .value_counts()
        .reset_index()
    )

    payment_data.columns = [
        "Payment Method",
        "Count"
    ]


    if len(payment_data) > 0:

        fig = px.pie(
            payment_data,
            names="Payment Method",
            values="Count",
            title="💳 Payment Methods"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================
    # REVIEWS
    # ============================================================

    review_data = (
        filtered_reviews[
            "review_score"
        ]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    review_data.columns = [
        "Review Score",
        "Count"
    ]


    if len(review_data) > 0:

        fig = px.bar(
            review_data,
            x="Review Score",
            y="Count",
            title="⭐ Review Scores"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================

    # AI BUSINESS INSIGHTS
    # ============================================================

    st.divider()

    st.header("🤖 AI Business Insights")


    if revenue_growth > 5:

        st.success(
            f"📈 Revenue is growing strongly at "
            f"{revenue_growth:.2f}%."
        )

    elif revenue_growth < -5:

        st.warning(
            f"⚠️ Revenue is declining by "
            f"{abs(revenue_growth):.2f}%."
        )

    else:

        st.info(
            f"📊 Revenue is relatively stable "
            f"at {revenue_growth:.2f}% growth."
        )


    if repeat_customer_rate < 10:

        st.warning(
            f"🔴 Repeat customer rate is only "
            f"{repeat_customer_rate:.2f}%. "
            f"Customer retention is a major opportunity."
        )

    else:

        st.success(
            f"🟢 Repeat customer rate is "
            f"{repeat_customer_rate:.2f}%."
        )


    if late_delivery_rate > 10:

        st.warning(
            f"🚚 Late delivery rate is "
            f"{late_delivery_rate:.2f}%. "
            f"Logistics performance should be reviewed."
        )

    else:

        st.success(
            f"🚚 Late delivery rate is "
            f"{late_delivery_rate:.2f}%."
        )


    if average_review >= 4:

        st.success(
            f"⭐ Customer satisfaction is strong "
            f"with an average rating of "
            f"{average_review:.2f}/5."
        )

    else:

        st.warning(
            f"⭐ Average review score is "
            f"{average_review:.2f}/5."
        )


    # ============================================================

elif selected_page == "Customer Intelligence":
    st.markdown("## 👥 Customer Intelligence")
    st.caption("Understand customer segments, value, lifetime value and retention.")
    # CUSTOMER SEGMENTATION
    # ============================================================

    st.divider()

    st.header("👥 Customer Segmentation")


    rfm_base = filtered_master.copy()

    rfm_base[
        "order_purchase_timestamp"
    ] = pd.to_datetime(
        rfm_base[
            "order_purchase_timestamp"
        ],
        errors="coerce"
    )


    rfm_base = rfm_base[
        [
            "customer_unique_id",
            "order_id",
            "order_purchase_timestamp",
            "payment_value"
        ]
    ].dropna(
        subset=[
            "customer_unique_id",
            "order_purchase_timestamp"
        ]
    )


    rfm_orders = (
        rfm_base
        .drop_duplicates(
            subset=["order_id"]
        )
        .copy()
    )


    if len(rfm_orders) > 0:

        snapshot_date = (
            rfm_orders[
                "order_purchase_timestamp"
            ].max()
            + pd.Timedelta(days=1)
        )

        rfm = (
            rfm_orders
            .groupby(
                "customer_unique_id"
            )
            .agg(
                Recency=(
                    "order_purchase_timestamp",
                    lambda x:
                    (
                        snapshot_date
                        - x.max()
                    ).days
                ),
                Frequency=(
                    "order_id",
                    "nunique"
                ),
                Monetary=(
                    "payment_value",
                    "sum"
                )
            )
            .reset_index()
        )


        def rfm_score(
            series,
            reverse=False
        ):

            try:

                result = pd.qcut(
                    series.rank(
                        method="first"
                    ),
                    5,
                    labels=False
                ) + 1

                if reverse:

                    result = 6 - result

                return result.astype(int)

            except Exception:

                return pd.Series(
                    3,
                    index=series.index
                )


        rfm["R_Score"] = rfm_score(
            rfm["Recency"],
            True
        )

        rfm["F_Score"] = rfm_score(
            rfm["Frequency"]
        )

        rfm["M_Score"] = rfm_score(
            rfm["Monetary"]
        )


        def assign_segment(row):

            if (
                row["R_Score"] >= 4
                and row["F_Score"] >= 4
                and row["M_Score"] >= 4
            ):

                return "Champions"

            elif (
                row["R_Score"] >= 3
                and row["F_Score"] >= 4
            ):

                return "Loyal Customers"

            elif (
                row["R_Score"] >= 3
                and row["F_Score"] >= 2
            ):

                return "Potential Loyalists"

            elif (
                row["R_Score"] <= 2
                and row["F_Score"] >= 2
            ):

                return "At Risk"

            else:

                return "Others"


        rfm["Segment"] = rfm.apply(
            assign_segment,
            axis=1
        )


        segment_summary = (
            rfm["Segment"]
            .value_counts()
            .reset_index()
        )

        segment_summary.columns = [
            "Segment",
            "Customers"
        ]


        s1, s2, s3 = st.columns(3)

        s1.metric(
            "👥 Total Customers",
            f"{len(rfm):,}"
        )

        s2.metric(
            "🏆 Champions",
            f"{len(rfm[rfm['Segment'] == 'Champions']):,}"
        )

        s3.metric(
            "⚠️ At Risk",
            f"{len(rfm[rfm['Segment'] == 'At Risk']):,}"
        )


        fig = px.bar(
            segment_summary,
            x="Segment",
            y="Customers",
            text="Customers",
            title="👥 Customer Segments"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


        fig = px.pie(
            segment_summary,
            names="Segment",
            values="Customers",
            title="📊 Customer Segment Distribution"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # ============================================================

    # CUSTOMER VALUE ANALYTICS
    # ============================================================

    st.divider()

    st.header("💎 Customer Value Analytics")


    try:

        customer_value = calculate_customer_value(
            customers,
            filtered_orders,
            filtered_payments
        )


        customer_value_summary = (
            calculate_customer_value_summary(
                customer_value
            )
        )


        cv1, cv2, cv3, cv4 = st.columns(4)


        cv1.metric(
            "👥 Total Customers",
            f"{int(customer_value_summary['Total Customers']):,}"
        )

        cv2.metric(
            "🔄 Repeat Customers",
            f"{int(customer_value_summary['Repeat Customers']):,}"
        )

        cv3.metric(
            "🛒 One-Time Customers",
            f"{int(customer_value_summary['One-Time Customers']):,}"
        )

        cv4.metric(
            "💎 High Value Customers",
            f"{int(customer_value_summary['High Value Customers']):,}"
        )


        cv5, cv6, cv7, cv8 = st.columns(4)


        cv5.metric(
            "💰 Customer Revenue",
            f"${customer_value_summary['Total Customer Revenue']:,.2f}"
        )

        cv6.metric(
            "💵 Avg Customer Revenue",
            f"${customer_value_summary['Average Customer Revenue']:,.2f}"
        )

        cv7.metric(
            "💎 Avg Estimated CLV",
            f"${customer_value_summary['Average Estimated CLV']:,.2f}"
        )

        cv8.metric(
            "🔄 Repeat Revenue",
            f"{customer_value_summary['Repeat Revenue Contribution']:.2f}%"
        )


        # --------------------------------------------------------
        # REPEAT VS ONE-TIME
        # --------------------------------------------------------

        customer_type_data = (
            customer_value[
                "Customer_Type"
            ]
            .value_counts()
            .reset_index()
        )

        customer_type_data.columns = [
            "Customer Type",
            "Customers"
        ]


        fig = px.pie(
            customer_type_data,
            names="Customer Type",
            values="Customers",
            title="🔄 Repeat vs One-Time Customers"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


        # --------------------------------------------------------
        # VALUE SEGMENTS
        # --------------------------------------------------------

        value_segments = (
            customer_value[
                "Value_Segment"
            ]
            .astype(str)
            .value_counts()
            .reset_index()
        )

        value_segments.columns = [
            "Value Segment",
            "Customers"
        ]


        fig = px.bar(
            value_segments,
            x="Value Segment",
            y="Customers",
            text="Customers",
            title="💎 Customer Value Segments"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


        # --------------------------------------------------------
        # TOP CUSTOMERS
        # --------------------------------------------------------

        st.subheader(
            "🏆 Top 20 Customers by Revenue"
        )


        top_customers = (
            customer_value
            .head(20)
            .copy()
        )


        st.dataframe(
            top_customers[
                [
                    "customer_unique_id",
                    "Total_Revenue",
                    "Total_Orders",
                    "Average_Order_Value",
                    "Estimated_CLV",
                    "Customer_Type",
                    "Value_Segment"
                ]
            ],
            width="stretch",
            hide_index=True
        )


    except Exception as e:

        st.warning(
            "Customer Value Analytics could not be displayed."
        )

        st.caption(
            f"Technical detail: {e}"
        )


    # ============================================================

    # CUSTOMER RETENTION & COHORT ANALYTICS
    # ============================================================

    st.divider()

    st.header("📅 Customer Retention & Cohort Analytics")

    st.write(
        "Analyze customer cohorts, returning customers, monthly activity "
        "and retention performance."
    )

    try:

        (
            retention_customer_orders,
            cohort_data,
            retention_matrix,
            monthly_customer_summary,
            new_returning
        ) = calculate_customer_retention(
            customers,
            filtered_orders
        )

        retention_metrics = calculate_retention_metrics(
            retention_customer_orders,
            cohort_data,
            retention_matrix,
            monthly_customer_summary
        )

        rt1, rt2, rt3, rt4 = st.columns(4)

        rt1.metric(
            "👥 Customers",
            f"{int(safe_float(retention_metrics.get('Total Customers', 0))):,}"
        )

        rt2.metric(
            "🔄 Returning Customers",
            f"{int(safe_float(retention_metrics.get('Returning Customers', 0))):,}"
        )

        rt3.metric(
            "📈 Returning Rate",
            f"{safe_float(retention_metrics.get('Returning Customer Rate', 0)):.2f}%"
        )

        rt4.metric(
            "📅 Cohorts",
            f"{int(safe_float(retention_metrics.get('Total Cohorts', 0))):,}"
        )

        rt5, rt6, rt7, rt8 = st.columns(4)

        rt5.metric(
            "📊 Avg Retention",
            f"{safe_float(retention_metrics.get('Average Retention Rate', 0)):.2f}%"
        )

        rt6.metric(
            "👥 Latest Active",
            f"{int(safe_float(retention_metrics.get('Latest Active Customers', 0))):,}"
        )

        rt7.metric(
            "🆕 Latest New",
            f"{int(safe_float(retention_metrics.get('Latest New Customers', 0))):,}"
        )

        rt8.metric(
            "🔄 Latest Returning",
            f"{int(safe_float(retention_metrics.get('Latest Returning Customers', 0))):,}"
        )

        st.subheader("🆕 New vs Returning Customers")

        if len(monthly_customer_summary) > 0:

            monthly_plot = monthly_customer_summary.copy()
            monthly_plot["Month"] = monthly_plot["Month"].astype(str)

            trend_data = monthly_plot[
                ["Month", "New_Customers", "Returning_Customers"]
            ].melt(
                id_vars="Month",
                value_vars=["New_Customers", "Returning_Customers"],
                var_name="Customer Type",
                value_name="Customers"
            )

            trend_data["Customer Type"] = trend_data["Customer Type"].replace({
                "New_Customers": "New Customers",
                "Returning_Customers": "Returning Customers"
            })

            fig = px.line(
                trend_data,
                x="Month",
                y="Customers",
                color="Customer Type",
                markers=True,
                title="📈 New vs Returning Customer Trend"
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Customers",
                hovermode="x unified"
            )

            st.plotly_chart(fig, width="stretch")

        st.subheader("👥 Monthly Active Customers")

        if len(monthly_customer_summary) > 0:

            active_data = monthly_customer_summary.copy()
            active_data["Month"] = active_data["Month"].astype(str)

            fig = px.bar(
                active_data,
                x="Month",
                y="Active_Customers",
                text="Active_Customers",
                title="👥 Monthly Active Customers"
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Active Customers"
            )

            st.plotly_chart(fig, width="stretch")

        st.subheader("🔄 Returning Customer Rate")

        if len(monthly_customer_summary) > 0:

            rate_data = monthly_customer_summary.copy()
            rate_data["Month"] = rate_data["Month"].astype(str)

            fig = px.line(
                rate_data,
                x="Month",
                y="Returning_Customer_Rate",
                markers=True,
                title="📈 Monthly Returning Customer Rate"
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Returning Customer Rate (%)",
                hovermode="x unified"
            )

            st.plotly_chart(fig, width="stretch")

        st.subheader("🔥 Cohort Retention Heatmap")

        if not retention_matrix.empty:

            heatmap_data = retention_matrix.copy()
            heatmap_data.index = heatmap_data.index.astype(str)
            heatmap_data.columns = [
                f"Month {int(col)}"
                for col in heatmap_data.columns
            ]

            fig = px.imshow(
                heatmap_data,
                text_auto=".1f",
                aspect="auto",
                labels={
                    "x": "Months Since First Purchase",
                    "y": "Cohort Month",
                    "color": "Retention %"
                },
                title="🔥 Customer Cohort Retention (%)"
            )

            fig.update_layout(height=650)

            st.plotly_chart(fig, width="stretch")

        st.subheader("📋 Cohort Retention Data")

        if len(cohort_data) > 0:

            cohort_display = cohort_data.copy()
            cohort_display["Cohort_Month"] = cohort_display["Cohort_Month"].astype(str)
            cohort_display["Retention_Rate"] = (
                cohort_display["Retention_Rate"].round(2)
            )

            st.dataframe(
                cohort_display,
                width="stretch",
                hide_index=True
            )

        st.subheader("📊 Monthly Customer Activity")

        if len(monthly_customer_summary) > 0:

            monthly_display = monthly_customer_summary.copy()
            monthly_display["Month"] = monthly_display["Month"].astype(str)
            monthly_display["Returning_Customer_Rate"] = (
                monthly_display["Returning_Customer_Rate"].round(2)
            )

            st.dataframe(
                monthly_display,
                width="stretch",
                hide_index=True
            )

        st.subheader("💡 Retention Insights")

        returning_rate = safe_float(
            retention_metrics.get("Returning Customer Rate", 0)
        )

        average_retention = safe_float(
            retention_metrics.get("Average Retention Rate", 0)
        )

        if returning_rate < 5:
            st.warning(
                f"🔴 Returning customer rate is only {returning_rate:.2f}%. "
                "Focus on loyalty programs, personalized offers and "
                "post-purchase engagement."
            )
        elif returning_rate < 15:
            st.info(
                f"🟡 Returning customer rate is {returning_rate:.2f}%. "
                "There is room to strengthen customer retention."
            )
        else:
            st.success(
                f"🟢 Returning customer rate is {returning_rate:.2f}%. "
                "Customer repeat behavior is relatively strong."
            )

        if average_retention < 5:
            st.warning(
                f"📉 Average observed cohort retention is "
                f"{average_retention:.2f}%. Retention campaigns should be prioritized."
            )
        elif average_retention < 15:
            st.info(
                f"📊 Average observed cohort retention is "
                f"{average_retention:.2f}%."
            )
        else:
            st.success(
                f"📈 Average observed cohort retention is "
                f"{average_retention:.2f}%."
            )

    except Exception as e:

        st.warning(
            "Customer Retention & Cohort Analytics could not be displayed."
        )

        st.caption(f"Technical detail: {e}")



    # ============================================================

elif selected_page == "Product & Seller":
    st.markdown("## 📦 Product & Seller Intelligence")
    st.caption("Identify high-performing categories, products and sellers.")
    # PRODUCT & SELLER PERFORMANCE
    # ============================================================

    st.divider()

    st.header("📦 Product & Seller Performance")


    try:

        (
            product_data,
            category_performance,
            product_performance
        ) = analyze_product_performance(
            filtered_orders,
            order_items[
                order_items["order_id"].isin(
                    filtered_order_ids
                )
            ],
            filtered_payments,
            products
        )


        seller_performance = (
            analyze_seller_performance(
                filtered_orders,
                order_items[
                    order_items["order_id"].isin(
                        filtered_order_ids
                    )
                ]
            )
        )


        product_metrics = (
            calculate_product_seller_metrics(
                category_performance,
                product_performance,
                seller_performance
            )
        )


        p1, p2, p3, p4 = st.columns(4)


        p1.metric(
            "📦 Total Products",
            f"{product_metrics['Total Products']:,}"
        )

        p2.metric(
            "🗂 Categories",
            f"{product_metrics['Total Categories']:,}"
        )

        p3.metric(
            "🏪 Total Sellers",
            f"{product_metrics['Total Sellers']:,}"
        )

        p4.metric(
            "🏆 Top Category",
            str(product_metrics["Top Category"])
        )


        # --------------------------------------------------------
        # CATEGORY
        # --------------------------------------------------------

        st.subheader(
            "🏆 Top Product Categories"
        )


        top_categories = (
            category_performance
            .head(10)
            .copy()
        )


        if len(top_categories) > 0:

            fig = px.bar(
                top_categories,
                x="Revenue",
                y="product_category_name",
                orientation="h",
                text="Revenue",
                title="🏆 Top 10 Categories by Revenue"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder":
                    "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        # --------------------------------------------------------
        # PRODUCTS
        # --------------------------------------------------------

        st.subheader(
            "📦 Top Products"
        )


        top_products = (
            product_performance
            .head(10)
            .copy()
        )


        if len(top_products) > 0:

            top_products["Product"] = (
                top_products["product_id"]
                .str[:12]
                + "..."
            )

            fig = px.bar(
                top_products,
                x="Revenue",
                y="Product",
                orientation="h",
                text="Revenue",
                title="📦 Top 10 Products by Revenue"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder":
                    "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        # --------------------------------------------------------
        # SELLERS
        # --------------------------------------------------------

        st.subheader(
            "🏪 Top Sellers"
        )


        top_sellers = (
            seller_performance
            .head(10)
            .copy()
        )


        if len(top_sellers) > 0:

            top_sellers["Seller"] = (
                top_sellers["seller_id"]
                .str[:12]
                + "..."
            )

            fig = px.bar(
                top_sellers,
                x="Revenue",
                y="Seller",
                orientation="h",
                text="Revenue",
                title="🏪 Top 10 Sellers by Revenue"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder":
                    "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


    except Exception as e:

        st.warning(
            "Product & Seller Analysis could not be displayed."
        )

        st.caption(
            f"Technical detail: {e}"
        )


    # ============================================================

elif selected_page == "Geographic Intelligence":
    st.markdown("## 🌎 Geographic Intelligence")
    st.caption("Compare state-level revenue, customer concentration and delivery performance.")
    # GEOGRAPHIC & SELLER INTELLIGENCE
    # ============================================================

    st.divider()

    st.header(
        "🌎 Geographic & Seller Intelligence"
    )

    st.write(
        "State-level revenue, customers, orders, seller and delivery performance."
    )


    try:

        (
            state_performance,
            seller_state_performance,
            delivery_state_performance
        ) = analyze_geographic_performance(
            customers,
            filtered_orders,
            filtered_payments,
            order_items[
                order_items["order_id"].isin(
                    filtered_order_ids
                )
            ],
            sellers
        )


        geographic_metrics = (
            calculate_geographic_metrics(
                state_performance,
                seller_state_performance
            )
        )


        # ========================================================
        # GEOGRAPHIC KPI CARDS
        # ========================================================

        g1, g2, g3, g4 = st.columns(4)


        g1.metric(
            "🌎 States",
            f"{int(geographic_metrics['Total States']):,}"
        )


        g2.metric(
            "🥇 Top State",
            str(
                geographic_metrics[
                    "Top State"
                ]
            )
        )


        g3.metric(
            "💰 Top State Revenue",
            f"${safe_float(geographic_metrics['Top State Revenue']):,.2f}"
        )


        g4.metric(
            "🏪 Top Seller Revenue",
            f"${safe_float(geographic_metrics['Top Seller Revenue']):,.2f}"
        )


        # ========================================================
        # STATE REVENUE
        # ========================================================

        st.subheader(
            "💰 Revenue by State"
        )


        top_state_revenue = (
            state_performance
            .head(15)
            .copy()
        )


        if len(top_state_revenue) > 0:

            fig = px.bar(
                top_state_revenue,
                x="customer_state",
                y="Revenue",
                text="Revenue",
                title="🏆 Top States by Revenue"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ========================================================
        # STATE CUSTOMER DISTRIBUTION
        # ========================================================

        st.subheader(
            "👥 Customers by State"
        )


        top_state_customers = (
            state_performance
            .sort_values(
                "Customers",
                ascending=False
            )
            .head(15)
            .copy()
        )


        if len(top_state_customers) > 0:

            fig = px.bar(
                top_state_customers,
                x="customer_state",
                y="Customers",
                text="Customers",
                title="👥 Top States by Customers"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ========================================================
        # REVENUE SHARE
        # ========================================================

        st.subheader(
            "📊 State Revenue Contribution"
        )


        revenue_share_data = (
            state_performance
            .sort_values(
                "Revenue",
                ascending=False
            )
            .head(10)
        )


        fig = px.pie(
            revenue_share_data,
            names="customer_state",
            values="Revenue",
            title="📊 Revenue Share — Top 10 States"
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )


        # ========================================================
        # AVERAGE ORDER VALUE
        # ========================================================

        st.subheader(
            "💳 Average Order Value by State"
        )


        aov_data = (
            state_performance
            .sort_values(
                "Average_Order_Value",
                ascending=False
            )
            .head(15)
            .copy()
        )


        fig = px.bar(
            aov_data,
            x="customer_state",
            y="Average_Order_Value",
            text="Average_Order_Value",
            title="💳 Highest Average Order Value by State"
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )


        # ========================================================
        # DELIVERY PERFORMANCE
        # ========================================================

        st.subheader(
            "🚚 Delivery Performance by State"
        )


        delivery_chart_data = (
            delivery_state_performance
            .sort_values(
                "Late_Delivery_Rate",
                ascending=False
            )
            .head(15)
            .copy()
        )


        if len(delivery_chart_data) > 0:

            fig = px.bar(
                delivery_chart_data,
                x="customer_state",
                y="Late_Delivery_Rate",
                text="Late_Delivery_Rate",
                title="⚠️ States with Highest Late Delivery Rate"
            )

            fig.update_layout(
                yaxis_title="Late Delivery Rate (%)"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ========================================================
        # DELIVERY TABLE
        # ========================================================

        st.subheader(
            "📋 Delivery Performance Table"
        )


        delivery_display = (
            delivery_state_performance
            .sort_values(
                "Late_Delivery_Rate",
                ascending=False
            )
            .copy()
        )


        if len(delivery_display) > 0:

            delivery_display[
                "Average_Delivery_Days"
            ] = delivery_display[
                "Average_Delivery_Days"
            ].round(2)

            delivery_display[
                "Late_Delivery_Rate"
            ] = delivery_display[
                "Late_Delivery_Rate"
            ].round(2)


            st.dataframe(
                delivery_display,
                width="stretch",
                hide_index=True
            )


        # ========================================================
        # SELLER PERFORMANCE BY STATE
        # ========================================================

        st.subheader(
            "🏪 Seller Performance by State"
        )


        top_state_sellers = (
            seller_state_performance
            .head(15)
            .copy()
        )


        if len(top_state_sellers) > 0:

            top_state_sellers["Seller"] = (
                top_state_sellers[
                    "seller_id"
                ]
                .str[:12]
                + "..."
            )


            fig = px.bar(
                top_state_sellers,
                x="Revenue",
                y="Seller",
                color="customer_state",
                orientation="h",
                title="🏪 Top Seller-State Revenue"
            )


            st.plotly_chart(
                fig,
                width="stretch"
            )


        # ========================================================
        # STATE PERFORMANCE TABLE
        # ========================================================

        st.subheader(
            "📋 State Performance Table"
        )


        state_display = state_performance.copy()


        state_display["Revenue"] = (
            state_display["Revenue"]
            .round(2)
        )

        state_display["Average_Order_Value"] = (
            state_display[
                "Average_Order_Value"
            ]
            .round(2)
        )

        state_display["Revenue_Share"] = (
            state_display[
                "Revenue_Share"
            ]
            .round(2)
        )


        if "Average_Delivery_Days" in state_display.columns:

            state_display[
                "Average_Delivery_Days"
            ] = state_display[
                "Average_Delivery_Days"
            ].round(2)


        if "Late_Delivery_Rate" in state_display.columns:

            state_display[
                "Late_Delivery_Rate"
            ] = state_display[
                "Late_Delivery_Rate"
            ].round(2)


        st.dataframe(
            state_display,
            width="stretch",
            hide_index=True
        )


        # ========================================================
        # GEOGRAPHIC INSIGHTS
        # ========================================================

        st.subheader(
            "💡 Geographic Business Insights"
        )


        if len(state_performance) > 0:

            top_state = state_performance.iloc[0]

            st.success(
                f"🥇 **Top Revenue State:** "
                f"{top_state['customer_state']} generated "
                f"${top_state['Revenue']:,.2f}, representing "
                f"{top_state['Revenue_Share']:.2f}% of total revenue."
            )


            top_customer_state = (
                state_performance
                .sort_values(
                    "Customers",
                    ascending=False
                )
                .iloc[0]
            )


            st.info(
                f"👥 **Largest Customer Base:** "
                f"{top_customer_state['customer_state']} "
                f"has "
                f"{int(top_customer_state['Customers']):,} customers."
            )


        if len(delivery_state_performance) > 0:

            worst_delivery = (
                delivery_state_performance
                .sort_values(
                    "Late_Delivery_Rate",
                    ascending=False
                )
                .iloc[0]
            )


            st.warning(
                f"⚠️ **Delivery Attention Required:** "
                f"{worst_delivery['customer_state']} has the highest "
                f"late delivery rate at "
                f"{worst_delivery['Late_Delivery_Rate']:.2f}%."
            )


    except Exception as e:

        st.warning(
            "Geographic Intelligence could not be displayed."
        )

        st.caption(
            f"Technical detail: {e}"
        )



    # ============================================================

elif selected_page == "Forecasting":
    st.markdown("## 🔮 Revenue Forecasting")
    st.caption("Compare out-of-sample forecasts and see how uncertain the available evidence is.")
    st.divider()
    grain_label = st.selectbox("Forecast time unit", ["Monthly", "Weekly", "Daily"], key="forecast_grain")
    grain = {"Monthly": "M", "Weekly": "W", "Daily": "D"}[grain_label]
    # Aggregate payment installments once per order; left-join so cancelled orders
    # without a payment row are still counted and explicitly excluded by the pipeline.
    order_cols = ["order_id", "order_purchase_timestamp"]
    if "order_status" in filtered_orders:
        order_cols.append("order_status")
    fo = filtered_orders[order_cols].copy()
    fo["order_purchase_timestamp"] = pd.to_datetime(fo["order_purchase_timestamp"], errors="coerce")
    fp = filtered_payments.groupby("order_id", as_index=False)["payment_value"].sum()
    transactions = fo.merge(fp, on="order_id", how="left")
    series, quality = prepare_revenue_series(
        transactions, "order_purchase_timestamp", "payment_value", grain,
        "order_status" if "order_status" in transactions else None, return_quality=True,
    )
    valid_tail = series["Revenue"].notna().to_numpy()
    last_valid = max((i for i, observed in enumerate(valid_tail) if observed), default=-1)
    through_last_valid = valid_tail[:last_valid + 1]
    last_gap = max((i for i, observed in enumerate(through_last_valid) if not observed), default=-1)
    contiguous_history = int(through_last_valid[last_gap + 1:].sum())
    horizons = supported_period_horizons(contiguous_history, grain)
    choices = horizons or ([3, 6, 12] if grain == "M" else ([7, 14, 30] if grain == "D" else [4, 8, 13]))
    default_horizon = 3 if grain == "M" else (7 if grain == "D" else 4)
    horizon = st.selectbox(
        f"Forecast horizon ({grain_label.lower()} periods)", choices,
        index=choices.index(default_horizon) if default_horizon in choices else 0,
        disabled=not horizons,
    )
    result = evaluate_and_forecast(series, horizon, frequency=grain, quality=quality)
    with st.expander("Data quality and aggregation checks", expanded=True):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Input transactions", f"{quality['input_rows']:,}")
        q2.metric("Cancelled excluded", f"{quality['cancelled_rows_excluded']:,}")
        q3.metric("Missing / invalid dates", f"{quality['missing_or_invalid_dates']:,}")
        q4.metric("Missing / invalid revenue", f"{quality['missing_or_invalid_revenue']:,}")
        st.caption(
            f"{quality['negative_revenue_rows_retained']:,} negative revenue rows retained; "
            f"{quality['exact_duplicate_rows_reported_not_removed']:,} exact duplicate rows reported, not removed; "
            f"{len(quality.get('unobserved_periods', [])):,} periods have no source rows and remain unknown. "
            "Cancelled/canceled orders are excluded; other statuses remain if payment data exists."
        )
        if quality["partial_start_period_possible"] or quality["partial_end_period_possible"]:
            st.warning("The first or latest aggregation period may be partial and is excluded from model fitting. Check source coverage before using the estimate.")
        if quality.get("cancelled_only_periods"):
            st.warning("Cancelled-only period(s) were detected. They are kept separate from observed zero-sales periods; canceled revenue is excluded.")
        if quality.get("unobserved_periods"):
            st.warning("Some periods contain no source rows. Their revenue is unknown, not assumed to be zero; forecasting uses only the latest contiguous observed history.")
        if quality.get("incomplete_periods_excluded"):
            st.caption("Incomplete periods excluded: " + ", ".join(quality["incomplete_periods_excluded"]))
        if quality.get("invalid_revenue_periods"):
            st.warning("Period(s) with missing or invalid revenue were left unknown: " + ", ".join(quality["invalid_revenue_periods"]))
        if quality.get("low_coverage_boundary_periods"):
            st.warning("Boundary period(s) have unusually few transaction rows versus recent history and may reflect an incomplete export: " + ", ".join(quality["low_coverage_boundary_periods"]) + ". Observed totals remain visible for review but are excluded from model fitting.")
        if quality["unusual_spikes"]:
            st.warning("Unusual revenue spikes were flagged for review and retained in the series.")
            st.dataframe(pd.DataFrame(quality["unusual_spikes"]), width="stretch", hide_index=True)
        else:
            st.caption("No periods crossed the robust spike-screening threshold, or there are too few periods to screen.")
    if contiguous_history < 2:
        st.warning("At least two valid aggregated periods are needed to show a forecast.")
    if not horizons:
        st.warning(f"{contiguous_history} contiguous usable {grain_label.lower()} periods are available. More history is needed for the selected forecast horizons and walk-forward comparison.")
    if result["warning"]:
        st.warning(result["warning"])
    if not series.empty and not result["selected_future"].empty:
        st.subheader("Historical actuals and selected forecast")
        fig = go.Figure()
        actual_column = "Observed Revenue" if "Observed Revenue" in series else "Revenue"
        fig.add_trace(go.Scatter(x=series.Month, y=series[actual_column], mode="lines+markers", name="Actual revenue"))
        future = result["selected_future"]
        if result["intervals_available"]:
            fig.add_trace(go.Scatter(x=future.Month, y=future["Upper 80% interval"],
                line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=future.Month, y=future["Lower 80% interval"],
                fill="tonexty", fillcolor="rgba(124,58,237,.18)", line=dict(width=0),
                name="80% validation interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=future.Month, y=future.Revenue, mode="lines+markers",
            name=f"Forecast — {result['best_model']}", line=dict(dash="dash", color="#A78BFA")))
        fig.add_vline(x=result["monthly"].Month.iloc[-1], line_dash="dot", line_color="#94A3B8")
        fig.update_layout(title=f"Actual revenue and {grain_label.lower()} forecast",
            xaxis_title="Period", yaxis_title="Revenue", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        st.caption("Solid line = observed actuals. Dashed line = selected model's future estimate.")
        st.subheader("Selected model")
        st.write(f"**{result['best_model']}** selected by walk-forward {result['selection_metric']} across {len(result['origins'])} expanding-window origin(s).")
        if result["reliable"]:
            st.info("Validation performance beat the Naive reference, had non-negative R², and included at least three forecast origins. Treat results as planning guidance and monitor new actuals.")
        else:
            st.warning("Validation does not establish a reliable forecast for this series. Use the selected output as an unvalidated or uncertain reference, not as a guarantee.")
        chosen = result["metrics"][result["metrics"]["Model"] == result["best_model"]] if not result["metrics"].empty else pd.DataFrame()
        if not chosen.empty:
            row = chosen.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", f"{row['MAE']:,.2f}")
            m2.metric("RMSE", f"{row['RMSE']:,.2f}")
            m3.metric("R²", f"{row['R²']:.3f}" if pd.notna(row["R²"]) else "Unavailable")
            m4.metric("WAPE", f"{row['WAPE (%)']:.2f}%" if pd.notna(row["WAPE (%)"]) else "Undefined (zero actuals)")
        st.subheader("Walk-forward model comparison")
        st.dataframe(result["metrics"].round(3), width="stretch", hide_index=True)
        if result["intervals_available"]:
            st.caption("80% intervals use empirical 10th–90th percentile walk-forward residuals, with at least eight errors per horizon step.")
        else:
            st.caption("Uncertainty intervals are hidden because there are not enough comparable walk-forward residuals to support them.")
        future_view = future.copy()
        future_view["Month"] = future_view["Month"].dt.strftime("%Y-%m-%d")
        st.subheader("Future revenue predictions")
        st.dataframe(future_view.round(2), width="stretch", hide_index=True)
        if not result["holdout"].empty:
            st.subheader("Latest walk-forward origin: actual vs predicted")
            holdout = result["holdout"]
            hfig = go.Figure()
            hfig.add_trace(go.Scatter(x=holdout.Month, y=holdout.Actual,
                                      mode="lines+markers", name="Actual"))
            if result["best_model"] in holdout:
                hfig.add_trace(go.Scatter(x=holdout.Month, y=holdout[result["best_model"]],
                    mode="lines+markers", name=f"Predicted — {result['best_model']}"))
            hfig.update_layout(title="Most recent walk-forward forecast", xaxis_title="Period",
                               yaxis_title="Revenue", hovermode="x unified")
            st.plotly_chart(hfig, width="stretch")
        if result["best_model"] == "LightGBM" and result["model"] is not None:
            e=explain_lightgbm(result["model"],result["X_train"]);st.subheader("SHAP Explainability")
            if e["available"]:
                fig=px.bar(e["importance"].head(12).sort_values("Mean absolute SHAP"),x="Mean absolute SHAP",y="Feature",orientation="h",title="Global SHAP Importance");st.plotly_chart(fig,width="stretch")
                try:
                    import matplotlib.pyplot as plt
                    shap=e["shap"];fig=plt.figure();shap.summary_plot(e["values"],result["X_train"],show=False,plot_type="dot");st.pyplot(fig,clear_figure=True);plt.close(fig)
                    i=e["row_index"];item=shap.Explanation(values=e["values"][i],base_values=e["expected_value"],data=result["X_train"].iloc[i].to_numpy(),feature_names=list(result["X_train"].columns))
                    fig=plt.figure();shap.plots.waterfall(item,show=False,max_display=10);st.pyplot(fig,clear_figure=True);plt.close(fig)
                except Exception as err:st.caption(f"SHAP plots could not render: {err}")
                st.write(business_explanation(e))
            else:st.info(e["message"])
    if series.empty:
        st.warning("No usable transactions remain after date, revenue, and cancellation checks.")

    # ============================================================


elif selected_page == "Upload Business Data":
    st.markdown("## 📤 Upload Your Business Data")
    st.caption("Upload a sales CSV, map its columns, then review inventory, staffing, and budget estimates.")
    template = pd.DataFrame(columns=[
        "date", "order_id", "product", "quantity", "revenue",
        "stock_on_hand", "row_cost"
    ])
    st.download_button(
        "Download CSV template", template.to_csv(index=False),
        file_name="business_sales_template.csv", mime="text/csv"
    )
    upload = st.file_uploader("Upload sales or order data (CSV)", type=["csv"])
    if upload is None:
        st.info(
            "Required fields: a date and revenue amount. Product, quantity, "
            "stock, cost, and order ID columns enable the related planning outputs."
        )
    else:
        try:
            raw_upload = pd.read_csv(upload)
            if raw_upload.empty or len(raw_upload.columns) < 2:
                st.error("The CSV needs column headers and at least one data row.")
            else:
                st.write("Preview", raw_upload.head(8))
                cols = raw_upload.columns.tolist()
                def guess(names, fallback=None):
                    lowered = {str(c).strip().lower().replace(" ", "_"): c for c in cols}
                    return next((lowered[n] for n in names if n in lowered), fallback)
                blank = "— Not mapped —"
                def column_picker(label, aliases, key, required=False):
                    options = cols if required else [blank] + cols
                    default = guess(aliases)
                    index = options.index(default) if default in options else 0
                    return st.selectbox(label, options, index=index, key=key)
                m1, m2 = st.columns(2)
                date_col = m1.selectbox("Date column (required)", cols,
                    index=cols.index(guess(["date","order_date","purchase_date","timestamp"], cols[0])), key="upload_date")
                revenue_col = m2.selectbox("Revenue column (required)", cols,
                    index=cols.index(guess(["revenue","sales","sales_amount","total","payment_value"], cols[0])), key="upload_revenue")
                m3, m4, m5 = st.columns(3)
                product_col = m3.selectbox("Product / SKU (optional)", [blank]+cols,
                    index=([blank]+cols).index(guess(["product","sku","product_id","item"])) if guess(["product","sku","product_id","item"]) in cols else 0,key="upload_product")
                units_col = m4.selectbox("Quantity sold (optional)", [blank]+cols,
                    index=([blank]+cols).index(guess(["quantity","qty","units","units_sold"])) if guess(["quantity","qty","units","units_sold"]) in cols else 0,key="upload_units")
                stock_col = m5.selectbox("Current stock (optional)", [blank]+cols,
                    index=([blank]+cols).index(guess(["stock_on_hand","current_stock","inventory","stock"])) if guess(["stock_on_hand","current_stock","inventory","stock"]) in cols else 0,key="upload_stock")
                m6, m7 = st.columns(2)
                cost_col = m6.selectbox("Row cost / expense amount (optional)", [blank]+cols,
                    index=([blank]+cols).index(guess(["row_cost","cost","expense","cost_amount"])) if guess(["row_cost","cost","expense","cost_amount"]) in cols else 0,key="upload_cost")
                order_col = m7.selectbox("Order ID (optional)", [blank]+cols,
                    index=([blank]+cols).index(guess(["order_id","order","invoice","transaction_id"])) if guess(["order_id","order","invoice","transaction_id"]) in cols else 0,key="upload_order")
                status_col = st.selectbox("Order status (optional; canceled rows will be excluded)", [blank]+cols,
                    index=([blank]+cols).index(guess(["order_status","status"])) if guess(["order_status","status"]) in cols else 0,key="upload_status")
                product_col = None if product_col == blank else product_col
                units_col = None if units_col == blank else units_col
                stock_col = None if stock_col == blank else stock_col
                cost_col = None if cost_col == blank else cost_col
                order_col = None if order_col == blank else order_col
                status_col = None if status_col == blank else status_col
                from src.uploaded_business_data import (
                    normalize_uploaded_sales, monthly_revenue, inventory_plan,
                    staffing_plan, budget_plan
                )
                try:
                    uploaded, upload_info = normalize_uploaded_sales(
                        raw_upload, date_col, revenue_col, product_col,
                        units_col, stock_col, cost_col, order_col, status_col
                    )
                    uploaded.attrs["has_order_id"] = upload_info["has_order_id"]
                    st.session_state["uploaded_sales_data"] = uploaded
                    st.session_state["uploaded_sales_info"] = upload_info
                    st.success(
                        f"Using {upload_info['valid_rows']:,} valid rows "
                        f"from {upload_info['input_rows']:,}. "
                        f"Skipped {upload_info['dropped_rows']:,} invalid rows; "
                        f"excluded {upload_info['cancelled_rows_excluded']:,} canceled rows."
                    )
                    monthly_upload, upload_quality = monthly_revenue(uploaded, return_quality=True)
                    upload_quality["cancelled_rows_excluded"] = upload_info["cancelled_rows_excluded"]
                    with st.expander("Uploaded data quality checks"):
                        st.caption(
                            f"Invalid dates: {upload_quality['missing_or_invalid_dates']:,}; "
                            f"invalid/missing revenue: {upload_quality['missing_or_invalid_revenue']:,}; "
                            f"negative revenue rows retained: {upload_quality['negative_revenue_rows_retained']:,}; "
                            f"periods with no rows left unknown: {len(upload_quality.get('unobserved_periods', [])):,}."
                        )
                        if upload_quality.get("partial_start_period_possible") or upload_quality.get("partial_end_period_possible"):
                            st.warning("An upload boundary period may be incomplete and is excluded from model fitting.")
                        if upload_quality.get("cancelled_only_periods"):
                            st.warning("Cancelled-only periods were detected and remain separate from true zero-sales periods.")
                        if upload_quality.get("unobserved_periods"):
                            st.warning("Months with no source rows are unknown; they are not treated as zero revenue.")
                        if upload_quality.get("invalid_revenue_periods"):
                            st.warning("Months containing invalid or missing revenue were excluded from model fitting: " + ", ".join(upload_quality["invalid_revenue_periods"]))
                        if upload_quality.get("low_coverage_boundary_periods"):
                            st.warning("Boundary month(s) have unusually few rows and may reflect an incomplete export: " + ", ".join(upload_quality["low_coverage_boundary_periods"]) + ". Observed totals remain visible for review but are excluded from model fitting.")
                        if upload_quality["unusual_spikes"]:
                            st.warning("Unusual revenue spikes were flagged and retained.")
                            st.dataframe(pd.DataFrame(upload_quality["unusual_spikes"]), width="stretch", hide_index=True)
                    st.subheader("Revenue planning")
                    valid_upload = monthly_upload["Revenue"].notna().to_numpy()
                    upload_last_valid = max((i for i, observed in enumerate(valid_upload) if observed), default=-1)
                    through_upload_last_valid = valid_upload[:upload_last_valid + 1]
                    upload_last_gap = max((i for i, observed in enumerate(through_upload_last_valid) if not observed), default=-1)
                    usable_upload_history = int(through_upload_last_valid[upload_last_gap + 1:].sum())
                    horizon_choices = supported_horizons(usable_upload_history)
                    if not horizon_choices:
                        horizon_choices = [3]
                        st.info(
                            "This file does not yet have enough history for several walk-forward origins. "
                            "A 3-month reference forecast will be shown with a reliability warning."
                        )
                    horizon = st.selectbox("Planning horizon", horizon_choices,
                        format_func=lambda n: f"{n} months", key="upload_horizon")
                    forecast_result = evaluate_and_forecast(monthly_upload, horizon, quality=upload_quality)
                    st.session_state["uploaded_monthly"] = monthly_upload
                    st.session_state["uploaded_forecast"] = forecast_result
                    if forecast_result["warning"]:
                        st.warning(forecast_result["warning"])
                    chart = go.Figure()
                    upload_actual_column = "Observed Revenue" if "Observed Revenue" in monthly_upload else "Revenue"
                    chart.add_trace(go.Scatter(x=monthly_upload.Month,y=monthly_upload[upload_actual_column],
                        mode="lines+markers",name="Uploaded actual revenue"))
                    future = forecast_result["selected_future"]
                    chart.add_trace(go.Scatter(x=future.Month,y=future.Revenue,mode="lines+markers",
                        name=f"Selected estimate — {forecast_result['best_model']}",line=dict(dash="dash")))
                    chart.update_layout(title="Uploaded actual revenue and selected forecast",
                        xaxis_title="Month",yaxis_title="Revenue (CSV units)",hovermode="x unified")
                    st.plotly_chart(chart,width="stretch")
                    st.dataframe(forecast_result["metrics"].round(3),
                        width="stretch",hide_index=True)
                    st.caption(
                        f"Selected by walk-forward {forecast_result['selection_metric']}: {forecast_result['best_model']}. "
                        f"Validation status: {forecast_result['reliability']}. These are estimates, not guarantees."
                    )

                    st.subheader("Inventory")
                    if upload_info["has_product"] and upload_info["has_units"]:
                        c1,c2,c3=st.columns(3)
                        lead=c1.number_input("Supplier lead time (days)",min_value=0,value=14,key="upload_lead")
                        review=c2.number_input("Days until next review",min_value=0,value=7,key="upload_review")
                        safety=c3.number_input("Extra safety stock (days)",min_value=0,value=14,key="upload_safety")
                        inventory = inventory_plan(uploaded,lead,review,safety)
                        if not upload_info["has_stock"]:
                            st.info("Stock was not mapped. Target stock is shown; map current stock to calculate reorder quantities.")
                        st.dataframe(inventory.round(1),width="stretch",hide_index=True)
                    else:
                        st.info("Map both a product/SKU and quantity column to calculate product-level stock targets.")

                    st.subheader("Staffing")
                    capacity=st.number_input(
                        "Monthly workload one worker can handle (orders or units)",
                        min_value=1,value=100,step=10,key="upload_capacity"
                    )
                    staff=staffing_plan(uploaded,capacity)
                    s1,s2=st.columns(2)
                    s1.metric("Recent average monthly workload",
                        f"{staff['monthly_workload']:,.1f} {staff['workload_label']}")
                    s2.metric("Estimated workers at entered capacity",
                        f"{staff['workers']:,}")
                    st.caption(
                        f"Based on the most recent {staff['months_used']} month(s). "
                        "Set worker capacity to match your operation; this is a workload estimate."
                    )

                    st.subheader("Budget")
                    allocation_pct=st.number_input(
                        "Planned operating budget as % of forecast revenue",
                        min_value=0.0,max_value=100.0,value=0.0,step=5.0,key="upload_budget_pct"
                    )
                    has_available_budget=st.checkbox("I have a known available operating budget",key="has_available_budget")
                    available_budget=(st.number_input("Available operating budget (CSV currency units)",min_value=0.0,value=0.0,step=1000.0,key="upload_available_budget") if has_available_budget else None)
                    budget=budget_plan(future,allocation_pct,uploaded,available_budget)
                    b1,b2,b3=st.columns(3)
                    b1.metric("Forecast revenue across horizon",
                        f"{budget['forecast_revenue']:,.2f}")
                    b2.metric("Budget at entered allocation",
                        f"{budget['planned_budget']:,.2f}")
                    if budget["cost_estimate"] is not None:
                        b3.metric("Estimated costs / gross amount",
                            f"{budget['cost_estimate']:,.2f} / {budget['gross_estimate']:,.2f}")
                    elif allocation_pct == 0:
                        st.info("Enter a budget percentage or map a row cost column to estimate a budget or gross amount.")
                    else:
                        st.caption("The budget uses your entered percentage. Map row costs to estimate gross amount.")
                    if budget.get("budget_remaining") is not None:
                        st.metric("Estimated remaining available budget", f"{budget['budget_remaining']:,.2f}",
                            delta=f"{budget['budget_utilization_percent']:.1f}% estimated utilization")
                    context = build_business_context(uploaded, monthly_upload,
                        forecast_result, inventory if upload_info["has_product"] and upload_info["has_units"] else None,
                        staff, budget, allocation_pct)
                    st.session_state["uploaded_business_context"] = context
                except ValueError as exc:
                    st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

elif selected_page == "Business Planning":
    st.markdown("## 📊 Business Planning")
    st.caption("Revenue, inventory, staffing, and budget estimates from your uploaded sales data.")
    context = st.session_state.get("uploaded_business_context")
    if not context:
        st.info("Start with **Upload Business Data** and map at least a date and revenue column. Planning outputs will appear here afterward.")
    else:
        st.subheader("Business overview")
        p1,p2,p3,p4 = st.columns(4)
        p1.metric("Total revenue", f"{context.get('total_revenue', 0):,.2f}")
        p2.metric("Orders", f"{context.get('order_count'):,}" if context.get("order_count") is not None else "Not mapped")
        p3.metric("Products", f"{context.get('product_count'):,}" if context.get("product_count") is not None else "Not mapped")
        p4.metric("Estimated gross profit", f"{context.get('estimated_gross_profit'):,.2f}" if context.get("estimated_gross_profit") is not None else "Cost unavailable")
        monthly = st.session_state.get("uploaded_monthly")
        if monthly is not None and not monthly.empty:
            st.subheader("Revenue planning")
            chart = go.Figure()
            upload_actual_column = "Observed Revenue" if "Observed Revenue" in monthly else "Revenue"
            chart.add_trace(go.Scatter(x=monthly.Month, y=monthly[upload_actual_column], mode="lines+markers", name="Actual revenue"))
            forecast = st.session_state.get("uploaded_forecast") or {}
            selected_future = forecast.get("selected_future", pd.DataFrame())
            if not selected_future.empty:
                chart.add_trace(go.Scatter(x=selected_future.Month,y=selected_future.Revenue,mode="lines+markers",name=f"Selected forecast — {forecast.get('best_model')}",line=dict(dash="dash")))
            chart.update_layout(title="Monthly actual revenue and forecast",xaxis_title="Month",yaxis_title="Revenue (CSV units)",hovermode="x unified")
            st.plotly_chart(chart, width="stretch")
            if forecast.get("warning"):
                st.warning(forecast["warning"])
            st.caption(f"Selected model: {forecast.get('best_model')}; reliability: {forecast.get('reliability')}.")
            if isinstance(forecast.get("metrics"), pd.DataFrame) and not forecast["metrics"].empty:
                st.dataframe(forecast["metrics"].round(3),width="stretch",hide_index=True)
        inventory = context.get("inventory")
        st.subheader("Inventory planning")
        if inventory:
            st.write(f"Products with a suggested reorder: **{inventory['products_requiring_reorder']}**.")
            st.dataframe(pd.DataFrame(inventory["top_reorder_items"]), width="stretch", hide_index=True)
        else:
            st.info("Map product, quantity, and current stock columns for product-level reorder estimates.")
        st.subheader("Staffing planning")
        staff = context.get("staffing")
        if staff:
            c1,c2 = st.columns(2)
            c1.metric("Average monthly workload", f"{staff['monthly_workload']:,.1f} {staff['workload_label']}")
            c2.metric("Estimated workers at entered capacity", f"{staff['workers']:,}")
            st.caption(f"Capacity assumption: {staff['capacity_per_worker']} {staff['workload_label']} per worker per month; based on {staff['months_used']} recent month(s).")
        st.subheader("Budget planning")
        budget = context.get("budget")
        if budget:
            c1,c2 = st.columns(2)
            c1.metric("Forecast revenue", f"{budget['forecast_revenue']:,.2f}")
            c2.metric("Planned budget", f"{budget['planned_budget']:,.2f}" if budget.get("allocation_percent") is not None else "Allocation not set")
            if budget.get("available_budget") is not None:
                c1,c2 = st.columns(2)
                c1.metric("Available budget", f"{budget['available_budget']:,.2f}")
                c2.metric("Estimated budget remaining", f"{budget['budget_remaining']:,.2f}" if budget.get("budget_remaining") is not None else "Cost unavailable")
            if not budget.get("cost_estimate_available"):
                st.info("Costs were not mapped; expense and profit estimates are unavailable.")
        st.divider()
        st.subheader("Generate Business Performance Report")
        if st.button("Generate Business Performance Report", key="generate_business_report", type="primary"):
            st.session_state["business_report_text"] = build_report_text(context)
            st.session_state["business_report_pdf"] = create_pdf_report(context)
        if st.session_state.get("business_report_text"):
            st.download_button("Download report as Markdown", st.session_state["business_report_text"], file_name="business_performance_report.md", mime="text/markdown")
            st.download_button("Download report as PDF", st.session_state["business_report_pdf"], file_name="business_performance_report.pdf", mime="application/pdf")

elif selected_page == "AI Business Assistant":
    st.markdown("## 🤖 AI Business Assistant")
    st.caption("Ask questions about the metrics and planning outputs calculated from your uploaded data.")
    context = st.session_state.get("uploaded_business_context")
    if not context:
        st.info("Upload and map your business data first. The assistant will then use validated aggregate results.")
    else:
        try:
            configured = bool(st.secrets.get("OPENAI_API_KEY") or __import__("os").getenv("OPENAI_API_KEY"))
        except Exception:
            configured = bool(__import__("os").getenv("OPENAI_API_KEY"))
        if configured:
            st.caption("OpenAI assistant is configured. Only aggregate metrics and your question are sent; uploaded row-level records are not.")
        else:
            st.info("OpenAI API key is not configured; the rule-based assistant is active using your actual uploaded metrics.")
        suggestions = ["How is my business performing?", "Explain my revenue forecast", "Which products need restocking?", "How many employees do I need?", "How much profit did I generate?", "What should I improve?"]
        cols = st.columns(3)
        for i, suggestion in enumerate(suggestions):
            if cols[i % 3].button(suggestion, key=f"suggest_{i}", width="stretch"):
                st.session_state["assistant_question"] = suggestion
        for msg in st.session_state.get("assistant_history", []):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        question = st.chat_input("Ask about revenue, forecasts, inventory, staffing, or budget")
        question = question or st.session_state.pop("assistant_question", None)
        if question:
            history = st.session_state.setdefault("assistant_history", [])
            history.append({"role": "user", "content": question})
            answer, mode = answer_question(question, context, history[:-1])
            history.append({"role": "assistant", "content": answer})
            st.rerun()


elif selected_page == "Actions & Summary":
    st.markdown("## 🤖 Actions & Business Summary")
    st.caption("Turn the analytics into practical business decisions.")
    # BUSINESS RECOMMENDATIONS
    # ============================================================

    st.divider()

    st.header(
        "💡 Recommended Business Actions"
    )


    recommendations = []


    if revenue_growth < 0:

        recommendations.append(
            "📉 Investigate declining revenue by state, product category and customer segment."
        )


    if repeat_customer_rate < 10:

        recommendations.append(
            "🎯 Launch loyalty campaigns to increase repeat purchases."
        )


    if late_delivery_rate > 10:

        recommendations.append(
            "🚚 Improve logistics and seller fulfillment to reduce late deliveries."
        )


    if average_review < 4:

        recommendations.append(
            "⭐ Investigate low-rated orders and improve customer experience."
        )


    if len(delivery_state_performance) > 0:

        worst_rate = (
            delivery_state_performance[
                "Late_Delivery_Rate"
            ].max()
        )

        if worst_rate > 20:

            recommendations.append(
                "⚠️ Focus logistics improvement efforts on states with late-delivery rates above 20%."
            )


    if len(state_performance) > 0:

        top_state_share = (
            state_performance.iloc[0][
                "Revenue_Share"
            ]
        )

        if top_state_share > 30:

            recommendations.append(
                "🌎 Revenue is highly concentrated in the leading state. Expand marketing into other high-potential regions."
            )


    if len(recommendations) == 0:

        recommendations.append(
            "✅ Current business indicators are healthy. Continue monitoring revenue, customers, products and operations."
        )


    for recommendation in recommendations:

        st.success(
            recommendation
        )


    # ============================================================

    # FINAL SUMMARY
    # ============================================================

    st.divider()

    st.header(
        "📌 Business Intelligence Summary"
    )


    summary1, summary2 = st.columns(2)


    with summary1:

        st.markdown(
            f"""
    ### 📊 Business Performance

    - 💰 Revenue: **${revenue:,.2f}**
    - 📦 Orders: **{order_count:,}**
    - 👥 Customers: **{customer_count:,}**
    - 💳 Average Order: **${average_order:,.2f}**
    - 📈 Revenue Growth: **{revenue_growth:.2f}%**
    - 📦 Order Growth: **{order_growth:.2f}%**
    """
        )


    with summary2:

        st.markdown(
            f"""
    ### 🤖 Customer & Operations

    - 🔄 Repeat Customer Rate: **{repeat_customer_rate:.2f}%**
    - ⭐ Average Review: **{average_review:.2f}/5**
    - 🚚 Average Delivery: **{average_delivery:.1f} days**
    - 🚨 Late Delivery: **{late_delivery_rate:.2f}%**
    - ⭐ 5-Star Reviews: **{five_star_percentage:.2f}%**
    - 👥 Repeat Customers: **{int(repeat_customers):,}**
    """
        )


    # ============================================================


# ============================================================
# DASHBOARD FOOTER
# ============================================================

st.sidebar.divider()
st.sidebar.success("✅ Dashboard Loaded Successfully")
st.sidebar.caption("🤖 AI Business Intelligence Platform")
st.sidebar.caption("📊 Customer • Product • Seller • Geographic Analytics")
st.sidebar.caption("🔮 Forecasting • Retention • Customer Value")

import streamlit as st


def sidebar_filters(customers, orders, payments, reviews):

    st.sidebar.title("🎛 Dashboard Filters")

    # ----------------------------------------
    # State Filter
    # ----------------------------------------

    states = sorted(
        customers["customer_state"].dropna().unique()
    )

    selected_state = st.sidebar.selectbox(
        "🌎 Select State",
        ["All"] + states
    )

    # ----------------------------------------
    # Payment Method Filter
    # ----------------------------------------

    payment_types = sorted(
        payments["payment_type"].dropna().unique()
    )

    selected_payment = st.sidebar.selectbox(
        "💳 Payment Method",
        ["All"] + payment_types
    )

    # ----------------------------------------
    # Order Status Filter
    # ----------------------------------------

    order_statuses = sorted(
        orders["order_status"].dropna().unique()
    )

    selected_status = st.sidebar.selectbox(
        "📦 Order Status",
        ["All"] + order_statuses
    )

    # ----------------------------------------
    # Review Score Filter
    # ----------------------------------------

    review_scores = sorted(
        reviews["review_score"].dropna().unique()
    )

    selected_review = st.sidebar.selectbox(
        "⭐ Review Score",
        ["All"] + review_scores
    )

    # ----------------------------------------
    # Date Range Filter
    # ----------------------------------------

    min_date = orders[
        "order_purchase_timestamp"
    ].min().date()

    max_date = orders[
        "order_purchase_timestamp"
    ].max().date()

    date_range = st.sidebar.date_input(
        "📅 Purchase Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    return (
        selected_state,
        selected_payment,
        selected_status,
        selected_review,
        date_range
    )
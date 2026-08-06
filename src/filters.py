import streamlit as st

def sidebar_filters(customers, orders):

    st.sidebar.title("🎛 Dashboard Filters")

    # State Filter
    states = sorted(customers["customer_state"].unique())

    selected_state = st.sidebar.selectbox(
        "Select State",
        ["All"] + states
    )

    # Date Filter
    min_date = orders["order_purchase_timestamp"].min().date()
    max_date = orders["order_purchase_timestamp"].max().date()

    date_range = st.sidebar.date_input(
        "Select Purchase Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    return selected_state, date_range
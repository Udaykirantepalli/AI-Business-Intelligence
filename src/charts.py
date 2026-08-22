import plotly.express as px
import pandas as pd


def monthly_revenue_chart(master):

    master["order_purchase_timestamp"] = pd.to_datetime(
        master["order_purchase_timestamp"]
    )

    master["Month"] = (
        master["order_purchase_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        master.groupby("Month")["payment_value"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="Month",
        y="payment_value",
        title="📈 Monthly Revenue Trend",
        markers=True
    )

    return fig


def state_revenue_chart(master):

    state_sales = (
        master.groupby("customer_state")["payment_value"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig = px.bar(
        state_sales,
        x="customer_state",
        y="payment_value",
        title="🏆 Revenue by State",
        color="payment_value"
    )

    return fig


def payment_chart(payments):

    payment = (
        payments["payment_type"]
        .value_counts()
        .reset_index()
    )

    payment.columns = ["Payment Type", "Count"]

    fig = px.bar(
        payment,
        x="Payment Type",
        y="Count",
        title="💳 Payment Method Distribution",
        color="Payment Type"
    )

    return fig


def review_chart(reviews):

    review = (
        reviews["review_score"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    review.columns = ["Review Score", "Count"]

    fig = px.bar(
        review,
        x="Review Score",
        y="Count",
        title="⭐ Review Score Distribution",
        color="Review Score"
    )

    return fig


def order_status_chart(orders):

    status = (
        orders["order_status"]
        .value_counts()
        .reset_index()
    )

    status.columns = ["Order Status", "Count"]

    fig = px.pie(
        status,
        names="Order Status",
        values="Count",
        title="📦 Order Status Distribution"
    )

    return fig
def revenue_forecast_chart(forecast_data):
    import plotly.express as px

    fig = px.line(
        forecast_data,
        x="Month",
        y="Revenue",
        color="Type",
        markers=True,
        title="📈 Revenue Forecast"
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Revenue",
        hovermode="x unified"
    )

    return fig
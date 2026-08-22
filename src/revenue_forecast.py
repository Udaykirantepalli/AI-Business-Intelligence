import pandas as pd
import numpy as np


def prepare_monthly_revenue(master):
    """
    Prepare monthly revenue data from the master dataset.
    """

    df = master.copy()

    # Convert purchase timestamp to datetime
    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(subset=["order_purchase_timestamp"])

    # Create monthly period
    df["Month"] = (
        df["order_purchase_timestamp"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    # Avoid duplicate payment rows for the same order
    revenue_data = (
        df[["order_id", "Month", "payment_value"]]
        .drop_duplicates(subset=["order_id"])
    )

    # Calculate monthly revenue
    monthly_revenue = (
        revenue_data
        .groupby("Month")["payment_value"]
        .sum()
        .reset_index()
    )

    monthly_revenue.columns = ["Month", "Revenue"]

    monthly_revenue = monthly_revenue.sort_values("Month")

    return monthly_revenue


def forecast_revenue(monthly_revenue, periods=6):
    """
    Forecast future monthly revenue using linear regression.
    """

    df = monthly_revenue.copy()

    if len(df) < 3:
        return pd.DataFrame(columns=["Month", "Revenue", "Type"])

    # Convert dates to numerical values
    df["Time"] = np.arange(len(df))

    # Linear regression
    slope, intercept = np.polyfit(
        df["Time"],
        df["Revenue"],
        1
    )

    # Future time values
    future_time = np.arange(
        len(df),
        len(df) + periods
    )

    # Forecast revenue
    future_revenue = (
        slope * future_time + intercept
    )

    # Prevent negative revenue
    future_revenue = np.maximum(
        future_revenue,
        0
    )

    # Generate future dates
    last_date = df["Month"].max()

    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=periods,
        freq="MS"
    )

    forecast = pd.DataFrame({
        "Month": future_dates,
        "Revenue": future_revenue,
        "Type": "Forecast"
    })

    # Historical data
    historical = df[["Month", "Revenue"]].copy()

    historical["Type"] = "Historical"

    # Combine
    result = pd.concat(
        [
            historical,
            forecast
        ],
        ignore_index=True
    )

    return result


def create_revenue_forecast(master, periods=6):
    """
    Complete revenue forecasting pipeline.
    """

    monthly_revenue = prepare_monthly_revenue(master)

    forecast = forecast_revenue(
        monthly_revenue,
        periods
    )

    return forecast
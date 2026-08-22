import pandas as pd


def calculate_rfm(customers, orders, payments):
    """
    Calculate RFM metrics for customers.

    R = Recency
    F = Frequency
    M = Monetary
    """

    # Merge customer and order information
    data = customers.merge(
        orders,
        on="customer_id",
        how="inner"
    )

    # Add payment information
    data = data.merge(
        payments[["order_id", "payment_value"]],
        on="order_id",
        how="inner"
    )

    # Convert order date
    data["order_purchase_timestamp"] = pd.to_datetime(
        data["order_purchase_timestamp"],
        errors="coerce"
    )

    # Remove invalid records
    data = data.dropna(
        subset=[
            "customer_unique_id",
            "order_purchase_timestamp",
            "payment_value"
        ]
    )

    # Reference date = latest purchase + 1 day
    reference_date = (
        data["order_purchase_timestamp"].max()
        + pd.Timedelta(days=1)
    )

    # Calculate RFM
    rfm = data.groupby("customer_unique_id").agg(
        Recency=(
            "order_purchase_timestamp",
            lambda x: (reference_date - x.max()).days
        ),
        Frequency=(
            "order_id",
            "nunique"
        ),
        Monetary=(
            "payment_value",
            "sum"
        )
    ).reset_index()

    # RFM scores
    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    # Combined RFM score
    rfm["RFM_Score"] = (
        rfm["R_Score"]
        + rfm["F_Score"]
        + rfm["M_Score"]
    )

    # Customer segmentation
    def segment_customer(row):

        if (
            row["R_Score"] >= 4
            and row["F_Score"] >= 4
            and row["M_Score"] >= 4
        ):
            return "Champions"

        elif (
            row["R_Score"] >= 3
            and row["F_Score"] >= 3
        ):
            return "Loyal Customers"

        elif (
            row["R_Score"] >= 4
            and row["F_Score"] <= 2
        ):
            return "Potential Loyalists"

        elif row["R_Score"] <= 2:
            return "At Risk"

        else:
            return "Others"

    rfm["Segment"] = rfm.apply(
        segment_customer,
        axis=1
    )

    return rfm
import pandas as pd


def calculate_business_metrics(master, reviews):

    metrics = {}

    # ============================================================
    # PREPARE DATA
    # ============================================================

    master = master.copy()

    master["order_purchase_timestamp"] = pd.to_datetime(
        master["order_purchase_timestamp"],
        errors="coerce"
    )

    master["order_delivered_customer_date"] = pd.to_datetime(
        master["order_delivered_customer_date"],
        errors="coerce"
    )

    master["order_estimated_delivery_date"] = pd.to_datetime(
        master["order_estimated_delivery_date"],
        errors="coerce"
    )

    # ============================================================
    # REVENUE DATA
    # ============================================================

    revenue_data = master[
        [
            "order_id",
            "order_purchase_timestamp",
            "payment_value"
        ]
    ].dropna(
        subset=[
            "order_purchase_timestamp",
            "payment_value"
        ]
    )

    # One row per order
    revenue_data = revenue_data.drop_duplicates(
        subset=["order_id"]
    )

    revenue_data["month"] = (
        revenue_data["order_purchase_timestamp"]
        .dt.to_period("M")
    )

    # ============================================================
    # MONTHLY REVENUE
    # ============================================================

    monthly_revenue = (
        revenue_data
        .groupby("month")["payment_value"]
        .sum()
        .sort_index()
    )

    # ============================================================
    # REVENUE GROWTH
    #
    # Ignore the final month because Olist contains
    # incomplete data in the last month.
    # ============================================================

    if len(monthly_revenue) >= 4:

        # Latest complete month
        current_revenue = monthly_revenue.iloc[-3]

        # Previous complete month
        previous_revenue = monthly_revenue.iloc[-4]

        if previous_revenue > 0:

            revenue_growth = (
                (current_revenue - previous_revenue)
                / previous_revenue
            ) * 100

        else:

            revenue_growth = 0.0

    else:

        revenue_growth = 0.0

    metrics["Revenue Growth"] = revenue_growth

    # ============================================================
    # MONTHLY ORDERS
    # ============================================================

    monthly_orders = (
        revenue_data
        .groupby("month")["order_id"]
        .nunique()
        .sort_index()
    )

    # ============================================================
    # ORDER GROWTH
    # ============================================================

    if len(monthly_orders) >= 4:

        current_orders = monthly_orders.iloc[-3]

        previous_orders = monthly_orders.iloc[-4]

        if previous_orders > 0:

            order_growth = (
                (current_orders - previous_orders)
                / previous_orders
            ) * 100

        else:

            order_growth = 0.0

    else:

        order_growth = 0.0

    metrics["Order Growth"] = order_growth

    # ============================================================
    # CUSTOMER ANALYSIS
    # ============================================================

    if "customer_unique_id" in master.columns:

        customer_orders = (
            master
            .groupby("customer_unique_id")["order_id"]
            .nunique()
        )

        total_customers = len(customer_orders)

        repeat_customers = (
            customer_orders[
                customer_orders > 1
            ].count()
        )

    else:

        total_customers = 0
        repeat_customers = 0

    # ============================================================
    # REPEAT CUSTOMER RATE
    # ============================================================

    if total_customers > 0:

        repeat_customer_rate = (
            repeat_customers
            / total_customers
        ) * 100

    else:

        repeat_customer_rate = 0.0

    metrics["Repeat Customers"] = int(
        repeat_customers
    )

    metrics["Repeat Customer Rate"] = (
        repeat_customer_rate
    )

    # ============================================================
    # AVERAGE DELIVERY TIME
    # ============================================================

    delivery_data = master[
        [
            "order_purchase_timestamp",
            "order_delivered_customer_date"
        ]
    ].dropna().copy()

    if len(delivery_data) > 0:

        delivery_data["delivery_days"] = (
            delivery_data[
                "order_delivered_customer_date"
            ]
            -
            delivery_data[
                "order_purchase_timestamp"
            ]
        ).dt.total_seconds() / 86400

        # Remove invalid negative delivery times
        delivery_data = delivery_data[
            delivery_data["delivery_days"] >= 0
        ]

        if len(delivery_data) > 0:

            average_delivery_days = (
                delivery_data["delivery_days"].mean()
            )

        else:

            average_delivery_days = 0.0

    else:

        average_delivery_days = 0.0

    metrics["Average Delivery Days"] = (
        average_delivery_days
    )

    # ============================================================
    # LATE DELIVERY RATE
    # ============================================================

    delivery_dates = master[
        [
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    ].dropna().copy()

    if len(delivery_dates) > 0:

        late_orders = (
            delivery_dates[
                "order_delivered_customer_date"
            ]
            >
            delivery_dates[
                "order_estimated_delivery_date"
            ]
        ).sum()

        late_delivery_rate = (
            late_orders
            / len(delivery_dates)
        ) * 100

    else:

        late_delivery_rate = 0.0

    metrics["Late Delivery Rate"] = (
        late_delivery_rate
    )

    # ============================================================
    # REVIEW ANALYSIS
    # ============================================================

    if (
        reviews is not None
        and len(reviews) > 0
        and "review_score" in reviews.columns
    ):

        average_review_score = (
            reviews["review_score"]
            .dropna()
            .mean()
        )

        five_star_percentage = (
            (
                reviews["review_score"] == 5
            ).mean()
        ) * 100

    else:

        average_review_score = 0.0

        five_star_percentage = 0.0

    metrics["Average Review Score"] = (
        average_review_score
    )

    metrics["Five Star Percentage"] = (
        five_star_percentage
    )

    # ============================================================
    # RETURN ALL BUSINESS METRICS
    # ============================================================

    return metrics
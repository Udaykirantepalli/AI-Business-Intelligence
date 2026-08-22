import pandas as pd


def calculate_business_metrics(
    master,
    filtered_orders=None,
    filtered_customers=None,
    reviews=None
):
    """
    Calculate executive-level business metrics.

    This function accepts the current app.py structure:

        calculate_business_metrics(
            filtered_master,
            filtered_orders,
            filtered_customers,
            filtered_reviews
        )
    """

    metrics = {}

    # ============================================================
    # PREPARE DATA
    # ============================================================

    master = master.copy()

    if master.empty:
        return {
            "Revenue Growth": "—",
            "Order Growth": "—",
            "Repeat Customer Rate": "0.00%",
            "Repeat Customers": 0,
            "Avg Delivery": "0.0 days",
            "Late Delivery": "0.00%",
            "Avg Review": "0.00/5",
            "5-Star Reviews": "0.00%"
        }

    # ------------------------------------------------------------
    # Convert date columns
    # ------------------------------------------------------------

    if "order_purchase_timestamp" in master.columns:
        master["order_purchase_timestamp"] = pd.to_datetime(
            master["order_purchase_timestamp"],
            errors="coerce"
        )

    if "order_delivered_customer_date" in master.columns:
        master["order_delivered_customer_date"] = pd.to_datetime(
            master["order_delivered_customer_date"],
            errors="coerce"
        )

    if "order_estimated_delivery_date" in master.columns:
        master["order_estimated_delivery_date"] = pd.to_datetime(
            master["order_estimated_delivery_date"],
            errors="coerce"
        )

    # ============================================================
    # REVENUE
    # ============================================================

    if (
        "order_id" in master.columns
        and "payment_value" in master.columns
        and "order_purchase_timestamp" in master.columns
    ):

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
        ).copy()

        # One payment/revenue record per order
        revenue_data = revenue_data.drop_duplicates(
            subset=["order_id"]
        )

        revenue_data["month"] = (
            revenue_data[
                "order_purchase_timestamp"
            ]
            .dt.to_period("M")
        )

        monthly_revenue = (
            revenue_data
            .groupby("month")["payment_value"]
            .sum()
            .sort_index()
        )

    else:

        revenue_data = pd.DataFrame()

        monthly_revenue = pd.Series(
            dtype="float64"
        )

    # ============================================================
    # REVENUE GROWTH
    # ============================================================

    if len(monthly_revenue) >= 2:

        current_revenue = monthly_revenue.iloc[-1]

        previous_revenue = monthly_revenue.iloc[-2]

        if previous_revenue != 0:

            revenue_growth = (
                (
                    current_revenue
                    - previous_revenue
                )
                / previous_revenue
            ) * 100

        else:

            revenue_growth = 0.0

    else:

        revenue_growth = 0.0

    metrics["Revenue Growth"] = (
        f"{revenue_growth:.2f}%"
    )

    # ============================================================
    # ORDER GROWTH
    # ============================================================

    if (
        not revenue_data.empty
        and "order_id" in revenue_data.columns
    ):

        monthly_orders = (
            revenue_data
            .groupby("month")["order_id"]
            .nunique()
            .sort_index()
        )

    else:

        monthly_orders = pd.Series(
            dtype="int64"
        )

    if len(monthly_orders) >= 2:

        current_orders = monthly_orders.iloc[-1]

        previous_orders = monthly_orders.iloc[-2]

        if previous_orders != 0:

            order_growth = (
                (
                    current_orders
                    - previous_orders
                )
                / previous_orders
            ) * 100

        else:

            order_growth = 0.0

    else:

        order_growth = 0.0

    metrics["Order Growth"] = (
        f"{order_growth:.2f}%"
    )

    # ============================================================
    # CUSTOMER ANALYSIS
    # ============================================================

    if (
        "customer_unique_id" in master.columns
        and "order_id" in master.columns
    ):

        customer_orders = (
            master
            .groupby(
                "customer_unique_id"
            )["order_id"]
            .nunique()
        )

        total_customers = len(
            customer_orders
        )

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
        f"{repeat_customer_rate:.2f}%"
    )

    # ============================================================
    # AVERAGE DELIVERY TIME
    # ============================================================

    if (
        "order_purchase_timestamp" in master.columns
        and "order_delivered_customer_date" in master.columns
    ):

        delivery_data = master[
            [
                "order_purchase_timestamp",
                "order_delivered_customer_date"
            ]
        ].dropna().copy()

        if not delivery_data.empty:

            delivery_data["delivery_days"] = (
                (
                    delivery_data[
                        "order_delivered_customer_date"
                    ]
                    -
                    delivery_data[
                        "order_purchase_timestamp"
                    ]
                )
                .dt.total_seconds()
                / 86400
            )

            delivery_data = delivery_data[
                delivery_data[
                    "delivery_days"
                ] >= 0
            ]

            if not delivery_data.empty:

                average_delivery_days = (
                    delivery_data[
                        "delivery_days"
                    ].mean()
                )

            else:

                average_delivery_days = 0.0

        else:

            average_delivery_days = 0.0

    else:

        average_delivery_days = 0.0

    metrics["Average Delivery Days"] = (
        average_delivery_days
    )

    metrics["Avg Delivery"] = (
        f"{average_delivery_days:.1f} days"
    )

    # ============================================================
    # LATE DELIVERY RATE
    # ============================================================

    if (
        "order_delivered_customer_date" in master.columns
        and "order_estimated_delivery_date" in master.columns
    ):

        delivery_dates = master[
            [
                "order_delivered_customer_date",
                "order_estimated_delivery_date"
            ]
        ].dropna().copy()

        if not delivery_dates.empty:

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

    else:

        late_delivery_rate = 0.0

    metrics["Late Delivery Rate"] = (
        late_delivery_rate
    )

    metrics["Late Delivery"] = (
        f"{late_delivery_rate:.2f}%"
    )

    # ============================================================
    # REVIEW ANALYSIS
    # ============================================================

    # If app.py passed reviews as the fourth argument,
    # use that dataset.
    #
    # This also protects against older calling styles.

    if reviews is None:

        if (
            filtered_orders is not None
            and isinstance(
                filtered_orders,
                pd.DataFrame
            )
            and "review_score"
            in filtered_orders.columns
        ):

            reviews = filtered_orders

        elif (
            filtered_customers is not None
            and isinstance(
                filtered_customers,
                pd.DataFrame
            )
            and "review_score"
            in filtered_customers.columns
        ):

            reviews = filtered_customers

    if (
        reviews is not None
        and isinstance(
            reviews,
            pd.DataFrame
        )
        and not reviews.empty
        and "review_score" in reviews.columns
    ):

        review_scores = pd.to_numeric(
            reviews["review_score"],
            errors="coerce"
        ).dropna()

        if not review_scores.empty:

            average_review_score = (
                review_scores.mean()
            )

            five_star_percentage = (
                (
                    review_scores == 5
                ).mean()
            ) * 100

        else:

            average_review_score = 0.0

            five_star_percentage = 0.0

    else:

        average_review_score = 0.0

        five_star_percentage = 0.0

    # ============================================================
    # REVIEW METRICS
    # ============================================================

    metrics["Average Review Score"] = (
        average_review_score
    )

    metrics["Five Star Percentage"] = (
        five_star_percentage
    )

    metrics["Avg Review"] = (
        f"{average_review_score:.2f}/5"
    )

    metrics["5-Star Reviews"] = (
        f"{five_star_percentage:.2f}%"
    )

    # ============================================================
    # RETURN METRICS
    # ============================================================

    return metrics
import pandas as pd


# ============================================================
# CUSTOMER VALUE ANALYSIS
# ============================================================

def calculate_customer_value(
    customers,
    orders,
    payments
):

    # --------------------------------------------------------
    # Copy data
    # --------------------------------------------------------

    customers = customers.copy()
    orders = orders.copy()
    payments = payments.copy()

    # --------------------------------------------------------
    # Prepare order dates
    # --------------------------------------------------------

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Calculate total payment per order
    # --------------------------------------------------------

    order_revenue = (
        payments
        .groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    # --------------------------------------------------------
    # Merge orders with revenue
    # --------------------------------------------------------

    customer_orders = orders[
        [
            "order_id",
            "customer_id",
            "order_purchase_timestamp"
        ]
    ].merge(
        order_revenue,
        on="order_id",
        how="left"
    )

    customer_orders["payment_value"] = (
        pd.to_numeric(
            customer_orders["payment_value"],
            errors="coerce"
        )
        .fillna(0)
    )

    # --------------------------------------------------------
    # Add customer unique ID
    # --------------------------------------------------------

    customer_orders = customer_orders.merge(
        customers[
            [
                "customer_id",
                "customer_unique_id"
            ]
        ],
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # CUSTOMER-LEVEL METRICS
    # --------------------------------------------------------

    customer_value = (
        customer_orders
        .groupby(
            "customer_unique_id",
            as_index=False
        )
        .agg(
            Total_Revenue=(
                "payment_value",
                "sum"
            ),
            Total_Orders=(
                "order_id",
                "nunique"
            ),
            First_Purchase=(
                "order_purchase_timestamp",
                "min"
            ),
            Last_Purchase=(
                "order_purchase_timestamp",
                "max"
            )
        )
    )

    # --------------------------------------------------------
    # CUSTOMER LIFETIME
    # --------------------------------------------------------

    customer_value["Lifetime_Days"] = (
        customer_value["Last_Purchase"]
        -
        customer_value["First_Purchase"]
    ).dt.days

    customer_value["Lifetime_Days"] = (
        customer_value["Lifetime_Days"]
        .clip(lower=0)
    )

    # --------------------------------------------------------
    # AVERAGE ORDER VALUE
    # --------------------------------------------------------

    customer_value["Average_Order_Value"] = (
        customer_value["Total_Revenue"]
        /
        customer_value["Total_Orders"]
        .replace(0, 1)
    )

    # --------------------------------------------------------
    # PURCHASE FREQUENCY
    # --------------------------------------------------------

    customer_value["Purchase_Frequency"] = (
        customer_value["Total_Orders"]
        /
        (
            customer_value["Lifetime_Days"]
            .replace(0, 1)
            / 30
        )
    )

    # --------------------------------------------------------
    # SIMPLE CLV ESTIMATE
    #
    # CLV = Average Order Value
    #       × Purchase Frequency
    #       × Estimated Customer Lifetime
    #
    # We use 12 months as a simple planning horizon.
    # --------------------------------------------------------

    customer_value["Estimated_CLV"] = (
        customer_value["Average_Order_Value"]
        *
        customer_value["Purchase_Frequency"]
        *
        12
    )

    # --------------------------------------------------------
    # CUSTOMER TYPE
    # --------------------------------------------------------

    customer_value["Customer_Type"] = (
        customer_value["Total_Orders"]
        .apply(
            lambda x:
            "Repeat Customer"
            if x > 1
            else "One-Time Customer"
        )
    )

    # --------------------------------------------------------
    # VALUE SEGMENT
    # --------------------------------------------------------

    if len(customer_value) >= 3:

        try:

            customer_value["Value_Segment"] = pd.qcut(
                customer_value["Total_Revenue"],
                q=3,
                labels=[
                    "Low Value",
                    "Medium Value",
                    "High Value"
                ],
                duplicates="drop"
            )

        except Exception:

            customer_value["Value_Segment"] = (
                "Medium Value"
            )

    else:

        customer_value["Value_Segment"] = (
            "Medium Value"
        )

    # --------------------------------------------------------
    # SORT BY REVENUE
    # --------------------------------------------------------

    customer_value = (
        customer_value
        .sort_values(
            "Total_Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return customer_value


# ============================================================
# CUSTOMER VALUE SUMMARY
# ============================================================

def calculate_customer_value_summary(
    customer_value
):

    summary = {}

    # --------------------------------------------------------
    # CUSTOMER COUNTS
    # --------------------------------------------------------

    summary["Total Customers"] = (
        len(customer_value)
    )

    summary["Repeat Customers"] = (
        (
            customer_value["Customer_Type"]
            == "Repeat Customer"
        )
        .sum()
    )

    summary["One-Time Customers"] = (
        (
            customer_value["Customer_Type"]
            == "One-Time Customer"
        )
        .sum()
    )

    # --------------------------------------------------------
    # REVENUE
    # --------------------------------------------------------

    summary["Total Customer Revenue"] = (
        customer_value["Total_Revenue"]
        .sum()
    )

    summary["Average Customer Revenue"] = (
        customer_value["Total_Revenue"]
        .mean()
    )

    # --------------------------------------------------------
    # CLV
    # --------------------------------------------------------

    summary["Average Estimated CLV"] = (
        customer_value["Estimated_CLV"]
        .mean()
    )

    summary["Maximum Estimated CLV"] = (
        customer_value["Estimated_CLV"]
        .max()
    )

    # --------------------------------------------------------
    # HIGH VALUE CUSTOMERS
    # --------------------------------------------------------

    summary["High Value Customers"] = (
        (
            customer_value["Value_Segment"]
            == "High Value"
        )
        .sum()
    )

    # --------------------------------------------------------
    # REPEAT CUSTOMER RATE
    # --------------------------------------------------------

    if summary["Total Customers"] > 0:

        summary["Repeat Customer Rate"] = (
            summary["Repeat Customers"]
            /
            summary["Total Customers"]
            * 100
        )

    else:

        summary["Repeat Customer Rate"] = 0.0

    # --------------------------------------------------------
    # REVENUE FROM REPEAT CUSTOMERS
    # --------------------------------------------------------

    repeat_revenue = (
        customer_value[
            customer_value["Customer_Type"]
            == "Repeat Customer"
        ]["Total_Revenue"]
        .sum()
    )

    summary["Repeat Customer Revenue"] = (
        repeat_revenue
    )

    if summary["Total Customer Revenue"] > 0:

        summary["Repeat Revenue Contribution"] = (
            repeat_revenue
            /
            summary["Total Customer Revenue"]
            * 100
        )

    else:

        summary["Repeat Revenue Contribution"] = 0.0

    return summary
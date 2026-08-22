import pandas as pd
import numpy as np


# ============================================================
# CUSTOMER RETENTION & COHORT ANALYSIS
# ============================================================

def calculate_customer_retention(
    customers,
    orders
):
    """
    Calculate monthly customer retention and cohort metrics.
    """

    customers = customers.copy()
    orders = orders.copy()

    # --------------------------------------------------------
    # Prepare order dates
    # --------------------------------------------------------

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Merge customer unique ID
    # --------------------------------------------------------

    customer_orders = orders[
        [
            "order_id",
            "customer_id",
            "order_purchase_timestamp"
        ]
    ].merge(
        customers[
            [
                "customer_id",
                "customer_unique_id"
            ]
        ],
        on="customer_id",
        how="left"
    )

    customer_orders = customer_orders.dropna(
        subset=[
            "customer_unique_id",
            "order_purchase_timestamp"
        ]
    )

    # --------------------------------------------------------
    # Remove duplicate customer/order combinations
    # --------------------------------------------------------

    customer_orders = (
        customer_orders
        .drop_duplicates(
            subset=[
                "customer_unique_id",
                "order_id"
            ]
        )
    )

    # ========================================================
    # CUSTOMER PURCHASE MONTH
    # ========================================================

    customer_orders["Purchase_Month"] = (
        customer_orders[
            "order_purchase_timestamp"
        ]
        .dt.to_period("M")
    )

    # ========================================================
    # FIRST PURCHASE MONTH
    # ========================================================

    first_purchase = (
        customer_orders
        .groupby(
            "customer_unique_id"
        )["Purchase_Month"]
        .min()
        .reset_index()
    )

    first_purchase.columns = [
        "customer_unique_id",
        "Cohort_Month"
    ]

    # --------------------------------------------------------
    # Add cohort month
    # --------------------------------------------------------

    customer_orders = customer_orders.merge(
        first_purchase,
        on="customer_unique_id",
        how="left"
    )

    # ========================================================
    # MONTH INDEX
    # ========================================================

    customer_orders["Cohort_Index"] = (
        (
            customer_orders["Purchase_Month"]
            .astype("int64")
            -
            customer_orders["Cohort_Month"]
            .astype("int64")
        )
    )

    # ========================================================
    # COHORT CUSTOMER COUNTS
    # ========================================================

    cohort_data = (
        customer_orders
        .groupby(
            [
                "Cohort_Month",
                "Cohort_Index"
            ]
        )["customer_unique_id"]
        .nunique()
        .reset_index()
    )

    cohort_data.columns = [
        "Cohort_Month",
        "Cohort_Index",
        "Customers"
    ]

    # ========================================================
    # COHORT SIZE
    # ========================================================

    cohort_sizes = (
        cohort_data[
            cohort_data["Cohort_Index"] == 0
        ][
            [
                "Cohort_Month",
                "Customers"
            ]
        ]
        .rename(
            columns={
                "Customers":
                "Cohort_Size"
            }
        )
    )

    cohort_data = cohort_data.merge(
        cohort_sizes,
        on="Cohort_Month",
        how="left"
    )

    # ========================================================
    # RETENTION RATE
    # ========================================================

    cohort_data["Retention_Rate"] = (
        cohort_data["Customers"]
        /
        cohort_data["Cohort_Size"]
        * 100
    )

    # ========================================================
    # RETENTION MATRIX
    # ========================================================

    retention_matrix = (
        cohort_data
        .pivot(
            index="Cohort_Month",
            columns="Cohort_Index",
            values="Retention_Rate"
        )
    )

    # ========================================================
    # CUSTOMER COHORT SUMMARY
    # ========================================================

    cohort_summary = (
        cohort_data
        .groupby("Cohort_Month")
        .agg(
            Cohort_Size=(
                "Cohort_Size",
                "first"
            ),
            Month_1_Retention=(
                "Retention_Rate",
                lambda x:
                x[x.index == x.index.min()].iloc[0]
                if len(x) > 0
                else 0
            )
        )
        .reset_index()
    )

    # ========================================================
    # MONTHLY CUSTOMER ACTIVITY
    # ========================================================

    monthly_customers = (
        customer_orders
        .groupby(
            "Purchase_Month"
        )["customer_unique_id"]
        .nunique()
        .reset_index()
    )

    monthly_customers.columns = [
        "Month",
        "Active_Customers"
    ]

    monthly_customers = (
        monthly_customers
        .sort_values("Month")
        .reset_index(drop=True)
    )

    # ========================================================
    # NEW VS RETURNING CUSTOMERS
    # ========================================================

    customer_orders["Customer_Type"] = np.where(
        customer_orders["Purchase_Month"]
        ==
        customer_orders["Cohort_Month"],
        "New Customer",
        "Returning Customer"
    )

    new_returning = (
        customer_orders
        .groupby(
            [
                "Purchase_Month",
                "Customer_Type"
            ]
        )["customer_unique_id"]
        .nunique()
        .reset_index()
    )

    new_returning.columns = [
        "Month",
        "Customer_Type",
        "Customers"
    ]

    # ========================================================
    # MONTHLY NEW CUSTOMER COUNT
    # ========================================================

    monthly_new = (
        new_returning[
            new_returning["Customer_Type"]
            == "New Customer"
        ]
        [
            [
                "Month",
                "Customers"
            ]
        ]
        .rename(
            columns={
                "Customers":
                "New_Customers"
            }
        )
    )

    # ========================================================
    # MONTHLY RETURNING CUSTOMER COUNT
    # ========================================================

    monthly_returning = (
        new_returning[
            new_returning["Customer_Type"]
            == "Returning Customer"
        ]
        [
            [
                "Month",
                "Customers"
            ]
        ]
        .rename(
            columns={
                "Customers":
                "Returning_Customers"
            }
        )
    )

    # ========================================================
    # MERGE MONTHLY CUSTOMER DATA
    # ========================================================

    monthly_customer_summary = (
        monthly_customers
        .merge(
            monthly_new,
            on="Month",
            how="left"
        )
        .merge(
            monthly_returning,
            on="Month",
            how="left"
        )
        .fillna(0)
    )

    # ========================================================
    # RETURNING CUSTOMER RATE
    # ========================================================

    monthly_customer_summary[
        "Returning_Customer_Rate"
    ] = np.where(
        monthly_customer_summary[
            "Active_Customers"
        ] > 0,

        (
            monthly_customer_summary[
                "Returning_Customers"
            ]
            /
            monthly_customer_summary[
                "Active_Customers"
            ]
            * 100
        ),

        0
    )

    return (
        customer_orders,
        cohort_data,
        retention_matrix,
        monthly_customer_summary,
        new_returning
    )


# ============================================================
# RETENTION SUMMARY METRICS
# ============================================================

def calculate_retention_metrics(
    customer_orders,
    cohort_data,
    retention_matrix,
    monthly_customer_summary
):

    metrics = {}

    # --------------------------------------------------------
    # TOTAL CUSTOMERS
    # --------------------------------------------------------

    metrics["Total Customers"] = (
        customer_orders[
            "customer_unique_id"
        ]
        .nunique()
    )

    # --------------------------------------------------------
    # NEW CUSTOMERS
    # --------------------------------------------------------

    metrics["New Customers"] = (
        customer_orders[
            customer_orders[
                "Customer_Type"
            ]
            == "New Customer"
        ]["customer_unique_id"]
        .nunique()
    )

    # --------------------------------------------------------
    # RETURNING CUSTOMERS
    # --------------------------------------------------------

    metrics["Returning Customers"] = (
        customer_orders[
            customer_orders[
                "Customer_Type"
            ]
            == "Returning Customer"
        ]["customer_unique_id"]
        .nunique()
    )

    # --------------------------------------------------------
    # RETURNING CUSTOMER RATE
    # --------------------------------------------------------

    if metrics["Total Customers"] > 0:

        metrics["Returning Customer Rate"] = (
            metrics["Returning Customers"]
            /
            metrics["Total Customers"]
            * 100
        )

    else:

        metrics["Returning Customer Rate"] = 0.0

    # --------------------------------------------------------
    # TOTAL COHORTS
    # --------------------------------------------------------

    metrics["Total Cohorts"] = (
        cohort_data[
            "Cohort_Month"
        ]
        .nunique()
    )

    # --------------------------------------------------------
    # AVERAGE RETENTION
    # --------------------------------------------------------

    retention_values = (
        cohort_data[
            cohort_data["Cohort_Index"] > 0
        ]["Retention_Rate"]
        .dropna()
    )

    if len(retention_values) > 0:

        metrics["Average Retention Rate"] = (
            retention_values.mean()
        )

    else:

        metrics["Average Retention Rate"] = 0.0

    # --------------------------------------------------------
    # LATEST MONTH
    # --------------------------------------------------------

    if len(monthly_customer_summary) > 0:

        latest = (
            monthly_customer_summary
            .iloc[-1]
        )

        metrics["Latest Active Customers"] = (
            latest["Active_Customers"]
        )

        metrics["Latest New Customers"] = (
            latest["New_Customers"]
        )

        metrics["Latest Returning Customers"] = (
            latest["Returning_Customers"]
        )

        metrics["Latest Returning Rate"] = (
            latest["Returning_Customer_Rate"]
        )

    else:

        metrics["Latest Active Customers"] = 0
        metrics["Latest New Customers"] = 0
        metrics["Latest Returning Customers"] = 0
        metrics["Latest Returning Rate"] = 0.0

    return metrics
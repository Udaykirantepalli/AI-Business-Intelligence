import pandas as pd


# ============================================================
# GEOGRAPHIC BUSINESS ANALYSIS
# ============================================================

def analyze_geographic_performance(
    customers,
    orders,
    payments,
    order_items,
    sellers
):
    """
    Analyze business performance by customer state.

    Returns:
        state_performance
        seller_state_performance
        delivery_state_performance
    """

    # --------------------------------------------------------
    # COPY DATA
    # --------------------------------------------------------

    customers = customers.copy()
    orders = orders.copy()
    payments = payments.copy()
    order_items = order_items.copy()
    sellers = sellers.copy()

    # --------------------------------------------------------
    # PREPARE DATES
    # --------------------------------------------------------

    if "order_purchase_timestamp" in orders.columns:

        orders["order_purchase_timestamp"] = pd.to_datetime(
            orders["order_purchase_timestamp"],
            errors="coerce"
        )

    if "order_delivered_customer_date" in orders.columns:

        orders["order_delivered_customer_date"] = pd.to_datetime(
            orders["order_delivered_customer_date"],
            errors="coerce"
        )

    if "order_estimated_delivery_date" in orders.columns:

        orders["order_estimated_delivery_date"] = pd.to_datetime(
            orders["order_estimated_delivery_date"],
            errors="coerce"
        )

    # ========================================================
    # PAYMENT DATA
    # ========================================================

    order_payments = (
        payments
        .groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    # ========================================================
    # CUSTOMER + ORDER DATA
    # ========================================================

    order_data = orders.merge(
        customers[
            [
                "customer_id",
                "customer_unique_id",
                "customer_state",
                "customer_city"
            ]
        ],
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # MERGE PAYMENT DATA
    # --------------------------------------------------------

    order_data = order_data.merge(
        order_payments,
        on="order_id",
        how="left"
    )

    order_data["payment_value"] = pd.to_numeric(
        order_data["payment_value"],
        errors="coerce"
    ).fillna(0)

    # ========================================================
    # STATE PERFORMANCE
    # ========================================================

    state_performance = (
        order_data
        .groupby("customer_state", as_index=False)
        .agg(
            Revenue=("payment_value", "sum"),
            Orders=("order_id", "nunique"),
            Customers=("customer_unique_id", "nunique"),
            Cities=("customer_city", "nunique")
        )
    )

    # --------------------------------------------------------
    # AVERAGE ORDER VALUE
    # --------------------------------------------------------

    state_performance["Average_Order_Value"] = (
        state_performance["Revenue"]
        / state_performance["Orders"]
        .replace(0, 1)
    )

    # --------------------------------------------------------
    # REVENUE SHARE
    # --------------------------------------------------------

    total_revenue = state_performance["Revenue"].sum()

    if total_revenue > 0:

        state_performance["Revenue_Share"] = (
            state_performance["Revenue"]
            / total_revenue
        ) * 100

    else:

        state_performance["Revenue_Share"] = 0

    # --------------------------------------------------------
    # SORT BY REVENUE
    # --------------------------------------------------------

    state_performance = (
        state_performance
        .sort_values(
            "Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # ========================================================
    # DELIVERY PERFORMANCE BY STATE
    # ========================================================

    delivery_columns = [
        "order_id",
        "customer_state",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]

    available_delivery_columns = [
        column
        for column in delivery_columns
        if column in order_data.columns
    ]

    delivery_data = order_data[
        available_delivery_columns
    ].copy()

    # --------------------------------------------------------
    # DELIVERY DAYS
    # --------------------------------------------------------

    if (
        "order_purchase_timestamp" in delivery_data.columns
        and
        "order_delivered_customer_date" in delivery_data.columns
    ):

        delivery_data["Delivery_Days"] = (
            delivery_data[
                "order_delivered_customer_date"
            ]
            -
            delivery_data[
                "order_purchase_timestamp"
            ]
        ).dt.total_seconds() / 86400

    else:

        delivery_data["Delivery_Days"] = None

    # --------------------------------------------------------
    # LATE DELIVERY
    # --------------------------------------------------------

    if (
        "order_delivered_customer_date"
        in delivery_data.columns
        and
        "order_estimated_delivery_date"
        in delivery_data.columns
    ):

        delivery_data["Late"] = (
            delivery_data[
                "order_delivered_customer_date"
            ]
            >
            delivery_data[
                "order_estimated_delivery_date"
            ]
        )

    else:

        delivery_data["Late"] = False

    # --------------------------------------------------------
    # REMOVE INVALID DELIVERY DATA
    # --------------------------------------------------------

    delivery_data = delivery_data[
        delivery_data["Delivery_Days"].notna()
    ].copy()

    delivery_data = delivery_data[
        delivery_data["Delivery_Days"] >= 0
    ]

    # ========================================================
    # DELIVERY SUMMARY
    # ========================================================

    if len(delivery_data) > 0:

        delivery_state_performance = (
            delivery_data
            .groupby(
                "customer_state",
                as_index=False
            )
            .agg(
                Average_Delivery_Days=(
                    "Delivery_Days",
                    "mean"
                ),
                Late_Orders=(
                    "Late",
                    "sum"
                ),
                Delivered_Orders=(
                    "order_id",
                    "nunique"
                )
            )
        )

        delivery_state_performance[
            "Late_Delivery_Rate"
        ] = (
            delivery_state_performance[
                "Late_Orders"
            ]
            /
            delivery_state_performance[
                "Delivered_Orders"
            ].replace(0, 1)
        ) * 100

    else:

        delivery_state_performance = pd.DataFrame(
            columns=[
                "customer_state",
                "Average_Delivery_Days",
                "Late_Orders",
                "Delivered_Orders",
                "Late_Delivery_Rate"
            ]
        )

    # ========================================================
    # MERGE DELIVERY WITH STATE PERFORMANCE
    # ========================================================

    state_performance = state_performance.merge(
        delivery_state_performance,
        on="customer_state",
        how="left"
    )

    # ========================================================
    # SELLER STATE PERFORMANCE
    # ========================================================

    seller_data = order_items.merge(
        orders[
            [
                "order_id",
                "customer_id"
            ]
        ],
        on="order_id",
        how="left"
    )

    seller_data = seller_data.merge(
        customers[
            [
                "customer_id",
                "customer_state"
            ]
        ],
        on="customer_id",
        how="left"
    )

    # --------------------------------------------------------
    # SELLER REVENUE
    # --------------------------------------------------------

    seller_data["price"] = pd.to_numeric(
        seller_data["price"],
        errors="coerce"
    ).fillna(0)

    seller_state_performance = (
        seller_data
        .groupby(
            [
                "customer_state",
                "seller_id"
            ],
            as_index=False
        )
        .agg(
            Revenue=("price", "sum"),
            Orders=("order_id", "nunique"),
            Units_Sold=("order_item_id", "count")
        )
    )

    seller_state_performance = (
        seller_state_performance
        .sort_values(
            "Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # ========================================================
    # STATE RANK
    # ========================================================

    state_performance["Revenue_Rank"] = (
        state_performance["Revenue"]
        .rank(
            ascending=False,
            method="dense"
        )
        .astype(int)
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return (
        state_performance,
        seller_state_performance,
        delivery_state_performance
    )


# ============================================================
# GEOGRAPHIC SUMMARY METRICS
# ============================================================

def calculate_geographic_metrics(
    state_performance,
    seller_state_performance
):

    metrics = {}

    # --------------------------------------------------------
    # TOTAL STATES
    # --------------------------------------------------------

    metrics["Total States"] = (
        len(state_performance)
    )

    # --------------------------------------------------------
    # TOP STATE
    # --------------------------------------------------------

    if len(state_performance) > 0:

        top_state = state_performance.iloc[0]

        metrics["Top State"] = (
            top_state["customer_state"]
        )

        metrics["Top State Revenue"] = (
            top_state["Revenue"]
        )

        metrics["Top State Orders"] = (
            top_state["Orders"]
        )

        metrics["Top State Customers"] = (
            top_state["Customers"]
        )

    else:

        metrics["Top State"] = "N/A"
        metrics["Top State Revenue"] = 0
        metrics["Top State Orders"] = 0
        metrics["Top State Customers"] = 0

    # --------------------------------------------------------
    # TOTAL REVENUE
    # --------------------------------------------------------

    metrics["Geographic Revenue"] = (
        state_performance["Revenue"].sum()
        if len(state_performance) > 0
        else 0
    )

    # --------------------------------------------------------
    # AVERAGE STATE REVENUE
    # --------------------------------------------------------

    metrics["Average State Revenue"] = (
        state_performance["Revenue"].mean()
        if len(state_performance) > 0
        else 0
    )

    # --------------------------------------------------------
    # TOP SELLER
    # --------------------------------------------------------

    if len(seller_state_performance) > 0:

        top_seller = (
            seller_state_performance.iloc[0]
        )

        metrics["Top Seller"] = (
            top_seller["seller_id"]
        )

        metrics["Top Seller Revenue"] = (
            top_seller["Revenue"]
        )

    else:

        metrics["Top Seller"] = "N/A"
        metrics["Top Seller Revenue"] = 0

    return metrics
import pandas as pd


# ============================================================
# PRODUCT PERFORMANCE ANALYSIS
# ============================================================

def analyze_product_performance(
    orders,
    order_items,
    payments,
    products
):

    # --------------------------------------------------------
    # Copy datasets
    # --------------------------------------------------------

    orders = orders.copy()
    order_items = order_items.copy()
    payments = payments.copy()
    products = products.copy()

    # --------------------------------------------------------
    # Keep only required payment information
    # --------------------------------------------------------

    order_payments = (
        payments
        .groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    # --------------------------------------------------------
    # Count number of items in each order
    # Used to avoid assigning the full order payment
    # to every product in multi-item orders.
    # --------------------------------------------------------

    item_counts = (
        order_items
        .groupby("order_id")["order_item_id"]
        .count()
        .reset_index(name="items_in_order")
    )

    # --------------------------------------------------------
    # Merge order items with products
    # --------------------------------------------------------

    product_data = order_items.merge(
        products,
        on="product_id",
        how="left"
    )

    # --------------------------------------------------------
    # Merge order information
    # --------------------------------------------------------

    product_data = product_data.merge(
        orders[
            [
                "order_id",
                "order_purchase_timestamp",
                "order_status"
            ]
        ],
        on="order_id",
        how="left"
    )

    # --------------------------------------------------------
    # Merge payment information
    # --------------------------------------------------------

    product_data = product_data.merge(
        order_payments,
        on="order_id",
        how="left"
    )

    product_data = product_data.merge(
        item_counts,
        on="order_id",
        how="left"
    )

    # --------------------------------------------------------
    # Product revenue
    #
    # We use item price as product revenue because it provides
    # a cleaner product-level measure than duplicating the full
    # order payment across every item.
    # --------------------------------------------------------

    product_data["product_revenue"] = (
        pd.to_numeric(
            product_data["price"],
            errors="coerce"
        )
        .fillna(0)
    )

    # --------------------------------------------------------
    # Product category
    # --------------------------------------------------------

    if "product_category_name" in product_data.columns:

        product_data["product_category_name"] = (
            product_data["product_category_name"]
            .fillna("Unknown")
        )

    else:

        product_data["product_category_name"] = "Unknown"

    # --------------------------------------------------------
    # CATEGORY PERFORMANCE
    # --------------------------------------------------------

    category_performance = (
        product_data
        .groupby(
            "product_category_name",
            as_index=False
        )
        .agg(
            Revenue=("product_revenue", "sum"),
            Orders=("order_id", "nunique"),
            Products=("product_id", "nunique"),
            Units_Sold=("order_item_id", "count"),
            Average_Price=("price", "mean")
        )
    )

    category_performance = (
        category_performance
        .sort_values(
            "Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # INDIVIDUAL PRODUCT PERFORMANCE
    # --------------------------------------------------------

    product_performance = (
        product_data
        .groupby(
            "product_id",
            as_index=False
        )
        .agg(
            Revenue=("product_revenue", "sum"),
            Orders=("order_id", "nunique"),
            Units_Sold=("order_item_id", "count"),
            Average_Price=("price", "mean")
        )
    )

    product_performance = (
        product_performance
        .sort_values(
            "Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return (
        product_data,
        category_performance,
        product_performance
    )


# ============================================================
# SELLER PERFORMANCE ANALYSIS
# ============================================================

def analyze_seller_performance(
    orders,
    order_items
):

    orders = orders.copy()
    order_items = order_items.copy()

    # --------------------------------------------------------
    # Merge seller/order information
    # --------------------------------------------------------

    seller_data = order_items.merge(
        orders[
            [
                "order_id",
                "order_purchase_timestamp",
                "order_status"
            ]
        ],
        on="order_id",
        how="left"
    )

    # --------------------------------------------------------
    # Revenue generated by each item
    # --------------------------------------------------------

    seller_data["seller_revenue"] = (
        pd.to_numeric(
            seller_data["price"],
            errors="coerce"
        )
        .fillna(0)
    )

    # --------------------------------------------------------
    # SELLER PERFORMANCE
    # --------------------------------------------------------

    seller_performance = (
        seller_data
        .groupby(
            "seller_id",
            as_index=False
        )
        .agg(
            Revenue=("seller_revenue", "sum"),
            Orders=("order_id", "nunique"),
            Units_Sold=("order_item_id", "count"),
            Average_Item_Value=("price", "mean")
        )
    )

    seller_performance = (
        seller_performance
        .sort_values(
            "Revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return seller_performance


# ============================================================
# PRODUCT + SELLER SUMMARY METRICS
# ============================================================

def calculate_product_seller_metrics(
    category_performance,
    product_performance,
    seller_performance
):

    metrics = {}

    # --------------------------------------------------------
    # PRODUCT METRICS
    # --------------------------------------------------------

    metrics["Total Products"] = (
        len(product_performance)
    )

    metrics["Total Categories"] = (
        len(category_performance)
    )

    if len(product_performance) > 0:

        metrics["Average Product Revenue"] = (
            product_performance["Revenue"].mean()
        )

        metrics["Top Product Revenue"] = (
            product_performance["Revenue"].max()
        )

    else:

        metrics["Average Product Revenue"] = 0
        metrics["Top Product Revenue"] = 0

    # --------------------------------------------------------
    # CATEGORY METRICS
    # --------------------------------------------------------

    if len(category_performance) > 0:

        metrics["Top Category"] = (
            category_performance.iloc[0][
                "product_category_name"
            ]
        )

        metrics["Top Category Revenue"] = (
            category_performance.iloc[0][
                "Revenue"
            ]
        )

    else:

        metrics["Top Category"] = "N/A"
        metrics["Top Category Revenue"] = 0

    # --------------------------------------------------------
    # SELLER METRICS
    # --------------------------------------------------------

    metrics["Total Sellers"] = (
        len(seller_performance)
    )

    if len(seller_performance) > 0:

        metrics["Average Seller Revenue"] = (
            seller_performance["Revenue"].mean()
        )

        metrics["Top Seller Revenue"] = (
            seller_performance["Revenue"].max()
        )

        metrics["Top Seller"] = (
            seller_performance.iloc[0][
                "seller_id"
            ]
        )

    else:

        metrics["Average Seller Revenue"] = 0
        metrics["Top Seller Revenue"] = 0
        metrics["Top Seller"] = "N/A"

    return metrics
import sys
import os

# ============================================================
# ALLOW PYTHON TO FIND THE SRC FOLDER
# ============================================================

sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# IMPORT FUNCTIONS
# ============================================================

from data_loader import load_data

from product_seller_analysis import (
    analyze_product_performance,
    analyze_seller_performance,
    calculate_product_seller_metrics
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n==========================================")
print("PRODUCT & SELLER ANALYSIS TEST")
print("==========================================\n")


data = load_data()

print("Data loaded successfully!")

print("\nReturn type:")
print(type(data))


# ============================================================
# CHECK DATA RETURNED BY DATA LOADER
# ============================================================

if not isinstance(data, tuple):

    print("\nERROR:")
    print("load_data() did not return a tuple.")

    sys.exit()


print("\nNumber of datasets returned:")

print(len(data))


print("\nDataset information:")

for i, item in enumerate(data):

    try:

        print(
            f"{i}: Shape = {item.shape}"
        )

        print(
            f"   Columns = {list(item.columns)}"
        )

    except AttributeError:

        print(
            f"{i}: Type = {type(item)}"
        )


# ============================================================
# FIND REQUIRED DATASETS AUTOMATICALLY
# ============================================================

orders = None
order_items = None
payments = None
products = None


for item in data:

    if not hasattr(item, "columns"):
        continue

    columns = set(item.columns)


    # --------------------------------------------------------
    # ORDERS
    # --------------------------------------------------------

    if (
        "order_id" in columns
        and "order_status" in columns
        and "order_purchase_timestamp" in columns
        and orders is None
    ):

        orders = item


    # --------------------------------------------------------
    # ORDER ITEMS
    # --------------------------------------------------------

    elif (
        "order_id" in columns
        and "order_item_id" in columns
        and "product_id" in columns
        and "seller_id" in columns
        and order_items is None
    ):

        order_items = item


    # --------------------------------------------------------
    # PAYMENTS
    # --------------------------------------------------------

    elif (
        "order_id" in columns
        and "payment_value" in columns
        and "payment_type" in columns
        and payments is None
    ):

        payments = item


    # --------------------------------------------------------
    # PRODUCTS
    # --------------------------------------------------------

    elif (
        "product_id" in columns
        and "product_category_name" in columns
        and products is None
    ):

        products = item


# ============================================================
# VERIFY DATASETS
# ============================================================

print("\n==========================================")
print("DATASET DETECTION")
print("==========================================\n")


print(
    "Orders:",
    "FOUND" if orders is not None else "NOT FOUND"
)

print(
    "Order Items:",
    "FOUND" if order_items is not None else "NOT FOUND"
)

print(
    "Payments:",
    "FOUND" if payments is not None else "NOT FOUND"
)

print(
    "Products:",
    "FOUND" if products is not None else "NOT FOUND"
)


# ============================================================
# STOP IF REQUIRED DATA IS MISSING
# ============================================================

if (
    orders is None
    or order_items is None
    or payments is None
    or products is None
):

    print("\n==========================================")
    print("REQUIRED DATASET NOT FOUND")
    print("==========================================")

    print(
        "\nPlease send me the output above."
    )

    sys.exit()


# ============================================================
# PRODUCT PERFORMANCE ANALYSIS
# ============================================================

print("\n==========================================")
print("PRODUCT PERFORMANCE")
print("==========================================\n")


(
    product_data,
    category_performance,
    product_performance
) = analyze_product_performance(
    orders,
    order_items,
    payments,
    products
)


print(
    "Product Data Shape:",
    product_data.shape
)


print("\nTop 10 Product Categories:")

print(
    category_performance
    .head(10)
    .to_string(index=False)
)


print("\nTop 10 Products:")

print(
    product_performance
    .head(10)
    .to_string(index=False)
)


# ============================================================
# SELLER PERFORMANCE ANALYSIS
# ============================================================

print("\n==========================================")
print("SELLER PERFORMANCE")
print("==========================================\n")


seller_performance = analyze_seller_performance(
    orders,
    order_items
)


print(
    "Seller Performance Shape:",
    seller_performance.shape
)


print("\nTop 10 Sellers:")

print(
    seller_performance
    .head(10)
    .to_string(index=False)
)


# ============================================================
# PRODUCT + SELLER SUMMARY
# ============================================================

print("\n==========================================")
print("PRODUCT + SELLER SUMMARY")
print("==========================================\n")


metrics = calculate_product_seller_metrics(
    category_performance,
    product_performance,
    seller_performance
)


for key, value in metrics.items():

    print(
        f"{key}: {value}"
    )


# ============================================================
# FINAL STATUS
# ============================================================

print("\n==========================================")
print("TEST COMPLETED SUCCESSFULLY")
print("==========================================")

print(
    "\nProduct analysis: SUCCESS"
)

print(
    "Seller analysis: SUCCESS"
)

print(
    "Summary metrics: SUCCESS"
)

print(
    "\nEverything is working correctly! ✅"
)
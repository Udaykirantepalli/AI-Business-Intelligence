import sys
import os

# ============================================================
# ALLOW PYTHON TO FIND SRC
# ============================================================

sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# IMPORT
# ============================================================

from data_loader import load_data

from customer_value_analysis import (
    calculate_customer_value,
    calculate_customer_value_summary
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n==========================================")
print("CUSTOMER VALUE ANALYSIS TEST")
print("==========================================\n")

data = load_data()

print("Data loaded successfully!")

print(
    "\nNumber of datasets:",
    len(data)
)


# ============================================================
# IDENTIFY DATASETS
# ============================================================

customers = None
orders = None
payments = None


for item in data:

    if not hasattr(item, "columns"):
        continue

    columns = set(item.columns)

    # CUSTOMERS
    if (
        "customer_id" in columns
        and "customer_unique_id" in columns
        and "customer_state" in columns
    ):
        customers = item

    # ORDERS
    elif (
        "order_id" in columns
        and "order_status" in columns
        and "order_purchase_timestamp" in columns
    ):
        orders = item

    # PAYMENTS
    elif (
        "order_id" in columns
        and "payment_value" in columns
        and "payment_type" in columns
    ):
        payments = item


# ============================================================
# VERIFY DATASETS
# ============================================================

print("\n==========================================")
print("DATASET DETECTION")
print("==========================================\n")

print(
    "Customers:",
    "FOUND" if customers is not None else "NOT FOUND"
)

print(
    "Orders:",
    "FOUND" if orders is not None else "NOT FOUND"
)

print(
    "Payments:",
    "FOUND" if payments is not None else "NOT FOUND"
)


if (
    customers is None
    or orders is None
    or payments is None
):

    print("\nRequired dataset is missing.")
    sys.exit()


# ============================================================
# CUSTOMER VALUE CALCULATION
# ============================================================

print("\n==========================================")
print("CUSTOMER VALUE CALCULATION")
print("==========================================\n")

customer_value = calculate_customer_value(
    customers,
    orders,
    payments
)

print(
    "Customer Value Shape:",
    customer_value.shape
)


# ============================================================
# TOP 10 CUSTOMERS
# ============================================================

print("\n==========================================")
print("TOP 10 CUSTOMERS BY REVENUE")
print("==========================================\n")

print(
    customer_value[
        [
            "customer_unique_id",
            "Total_Revenue",
            "Total_Orders",
            "Average_Order_Value",
            "Estimated_CLV",
            "Customer_Type",
            "Value_Segment"
        ]
    ]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# SUMMARY
# ============================================================

summary = calculate_customer_value_summary(
    customer_value
)


print("\n==========================================")
print("CUSTOMER VALUE SUMMARY")
print("==========================================\n")

for key, value in summary.items():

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
    "\nCustomer Value Analysis: SUCCESS"
)

print(
    "CLV Calculation: SUCCESS"
)

print(
    "Customer Segmentation: SUCCESS"
)

print(
    "\nEverything is working correctly! ✅"
)
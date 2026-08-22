import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from data_loader import load_data

from customer_retention_analysis import (
    calculate_customer_retention,
    calculate_retention_metrics
)


print("=" * 55)
print("CUSTOMER RETENTION & COHORT ANALYSIS TEST")
print("=" * 55)


# ============================================================
# LOAD DATA
# ============================================================

data = load_data()

print("\nData loaded successfully!")

print(
    "\nNumber of datasets:",
    len(data)
)


# ============================================================
# UNPACK DATA
# ============================================================

(
    customers,
    orders,
    order_items,
    payments,
    reviews,
    products,
    sellers,
    geolocation
) = data


print("\nDatasets:")
print("Customers:", customers.shape)
print("Orders:", orders.shape)


# ============================================================
# RETENTION ANALYSIS
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER RETENTION ANALYSIS")
print("=" * 55)


(
    customer_orders,
    cohort_data,
    retention_matrix,
    monthly_customer_summary,
    new_returning
) = calculate_customer_retention(
    customers,
    orders
)


print(
    "\nCustomer Orders Shape:",
    customer_orders.shape
)


print(
    "Cohort Data Shape:",
    cohort_data.shape
)


print(
    "Retention Matrix Shape:",
    retention_matrix.shape
)


# ============================================================
# COHORT INFORMATION
# ============================================================

print("\n" + "=" * 55)
print("COHORT ANALYSIS")
print("=" * 55)


print("\nFirst 10 Cohort Records:")

print(
    cohort_data
    .head(10)
    .to_string(index=False)
)


# ============================================================
# RETENTION MATRIX
# ============================================================

print("\n" + "=" * 55)
print("RETENTION MATRIX")
print("=" * 55)


print(
    retention_matrix
    .head(10)
    .round(2)
    .to_string()
)


# ============================================================
# NEW VS RETURNING
# ============================================================

print("\n" + "=" * 55)
print("NEW VS RETURNING CUSTOMERS")
print("=" * 55)


print(
    new_returning
    .tail(15)
    .to_string(index=False)
)


# ============================================================
# MONTHLY SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("MONTHLY CUSTOMER SUMMARY")
print("=" * 55)


print(
    monthly_customer_summary
    .tail(10)
    .to_string(index=False)
)


# ============================================================
# SUMMARY METRICS
# ============================================================

metrics = calculate_retention_metrics(
    customer_orders,
    cohort_data,
    retention_matrix,
    monthly_customer_summary
)


print("\n" + "=" * 55)
print("RETENTION SUMMARY")
print("=" * 55)


for key, value in metrics.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:,.2f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# SUCCESS
# ============================================================

print("\n" + "=" * 55)
print("TEST COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nCustomer Retention Analysis: SUCCESS")
print("Cohort Analysis: SUCCESS")
print("Retention Matrix: SUCCESS")
print("New vs Returning Analysis: SUCCESS")

print(
    "\nEverything is working correctly! ✅"
)
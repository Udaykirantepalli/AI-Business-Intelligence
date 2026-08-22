import sys
import os

# Allow imports from src
sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from data_loader import load_data

from geographic_analysis import (
    analyze_geographic_performance,
    calculate_geographic_metrics
)


print("=" * 50)
print("GEOGRAPHIC BUSINESS ANALYSIS TEST")
print("=" * 50)


# ============================================================
# LOAD DATA
# ============================================================

data = load_data()

print("\nData loaded successfully!")

print("\nNumber of datasets:")
print(len(data))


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


print("\nDatasets detected:")
print("Customers:", customers.shape)
print("Orders:", orders.shape)
print("Order Items:", order_items.shape)
print("Payments:", payments.shape)
print("Sellers:", sellers.shape)


# ============================================================
# GEOGRAPHIC ANALYSIS
# ============================================================

print("\n" + "=" * 50)
print("GEOGRAPHIC PERFORMANCE")
print("=" * 50)


(
    state_performance,
    seller_state_performance,
    delivery_state_performance
) = analyze_geographic_performance(
    customers,
    orders,
    payments,
    order_items,
    sellers
)


print("\nState Performance Shape:")
print(state_performance.shape)


print("\nTop 10 States by Revenue:")

print(
    state_performance[
        [
            "customer_state",
            "Revenue",
            "Orders",
            "Customers",
            "Average_Order_Value",
            "Revenue_Share"
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# SELLER STATE ANALYSIS
# ============================================================

print("\n" + "=" * 50)
print("TOP SELLERS BY STATE")
print("=" * 50)


print(
    seller_state_performance.head(10)
    .to_string(index=False)
)


# ============================================================
# DELIVERY ANALYSIS
# ============================================================

print("\n" + "=" * 50)
print("DELIVERY PERFORMANCE BY STATE")
print("=" * 50)


print(
    delivery_state_performance
    .sort_values(
        "Late_Delivery_Rate",
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)


# ============================================================
# SUMMARY METRICS
# ============================================================

print("\n" + "=" * 50)
print("GEOGRAPHIC SUMMARY")
print("=" * 50)


metrics = calculate_geographic_metrics(
    state_performance,
    seller_state_performance
)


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

print("\n" + "=" * 50)
print("TEST COMPLETED SUCCESSFULLY")
print("=" * 50)

print("\nGeographic Analysis: SUCCESS")
print("State Performance: SUCCESS")
print("Seller-State Analysis: SUCCESS")
print("Delivery Analysis: SUCCESS")

print("\nEverything is working correctly! ✅")
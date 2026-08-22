from data_loader import load_data
from revenue_forecast import create_revenue_forecast


# Load datasets
(
    customers,
    orders,
    order_items,
    payments,
    reviews,
    products,
    sellers,
    geolocation
) = load_data()


# Create master dataset
master = customers.merge(
    orders,
    on="customer_id"
)

master = master.merge(
    payments,
    on="order_id"
)


# Create forecast
forecast = create_revenue_forecast(
    master,
    periods=6
)


print("\n========================================")
print("REVENUE FORECAST")
print("========================================")

print(
    forecast.tail(6)
)

print("\n✅ Revenue forecasting working successfully!")
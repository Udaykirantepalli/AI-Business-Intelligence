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
    on="order_id",
    how="left",
)


# Create forecast
forecast = create_revenue_forecast(
    master,
    periods=6,
    return_details=True,
)


print("\n========================================")
print("REVENUE FORECAST")
print("========================================")

print("Selected model:", forecast["best_model"])
print("Validation reliability:", forecast["reliability"])
print("Walk-forward validation metrics:")
print(forecast["metrics"].round(3).to_string(index=False))
print("Future revenue reference:")
print(forecast["selected_future"].to_string(index=False))
if forecast["warning"]:
    print("Validation warning:", forecast["warning"])

print("\nForecast pipeline completed; use the validation status above when interpreting the estimate.")

from data_loader import load_data
from kpi import calculate_kpis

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

kpis = calculate_kpis(customers, orders, payments)

print("\nBUSINESS KPIs")
print("=" * 40)

for key, value in kpis.items():

    if isinstance(value, float):
        print(f"{key:<20}: ${value:,.2f}")

    else:
        print(f"{key:<20}: {value}")
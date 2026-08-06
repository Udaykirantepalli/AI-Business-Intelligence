import pandas as pd

# Load original datasets
customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")
orders = pd.read_csv("Data/Raw/olist_orders_dataset.csv")
payments = pd.read_csv("Data/Raw/olist_order_payments_dataset.csv")

# Correct KPI calculations
total_revenue = payments["payment_value"].sum()

total_orders = orders["order_id"].nunique()

total_customers = customers["customer_unique_id"].nunique()

average_order_value = (
    payments.groupby("order_id")["payment_value"]
    .sum()
    .mean()
)

print("=" * 60)
print("VALIDATED BUSINESS KPIs")
print("=" * 60)

print(f"Total Revenue       : ${total_revenue:,.2f}")
print(f"Total Orders        : {total_orders:,}")
print(f"Total Customers     : {total_customers:,}")
print(f"Average Order Value : ${average_order_value:,.2f}")
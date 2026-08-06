import pandas as pd

# Load datasets
customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")
orders = pd.read_csv("Data/Raw/olist_orders_dataset.csv")

# Merge customers with orders
customer_orders = customers.merge(
    orders,
    on="customer_id",
    how="inner"
)

print("=" * 60)
print("CUSTOMERS + ORDERS")
print("=" * 60)

print("Rows :", customer_orders.shape[0])
print("Columns :", customer_orders.shape[1])

print("\nColumns:")
print(customer_orders.columns.tolist())

print("\nFirst 5 Rows:")
print(customer_orders.head())
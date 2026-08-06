import pandas as pd

# Load datasets
customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")
orders = pd.read_csv("Data/Raw/olist_orders_dataset.csv")
items = pd.read_csv("Data/Raw/olist_order_items_dataset.csv")
products = pd.read_csv("Data/Raw/olist_products_dataset.csv")
payments = pd.read_csv("Data/Raw/olist_order_payments_dataset.csv")
sellers = pd.read_csv("Data/Raw/olist_sellers_dataset.csv")

# Create master dataset
master = customers.merge(orders, on="customer_id")
master = master.merge(items, on="order_id", how="left")
master = master.merge(products, on="product_id", how="left")
master = master.merge(sellers, on="seller_id", how="left")
master = master.merge(payments, on="order_id", how="left")

# KPIs
total_revenue = master["payment_value"].sum()

total_orders = master["order_id"].nunique()

total_customers = master["customer_unique_id"].nunique()

average_order_value = (
    master.groupby("order_id")["payment_value"]
    .first()
    .mean()
)

print("=" * 60)
print("BUSINESS KPIs")
print("=" * 60)

print(f"Total Revenue        : ${total_revenue:,.2f}")
print(f"Total Orders         : {total_orders:,}")
print(f"Total Customers      : {total_customers:,}")
print(f"Average Order Value  : ${average_order_value:,.2f}")
import pandas as pd

# Load datasets
customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")
orders = pd.read_csv("Data/Raw/olist_orders_dataset.csv")
items = pd.read_csv("Data/Raw/olist_order_items_dataset.csv")
products = pd.read_csv("Data/Raw/olist_products_dataset.csv")
payments = pd.read_csv("Data/Raw/olist_order_payments_dataset.csv")
sellers = pd.read_csv("Data/Raw/olist_sellers_dataset.csv")

# Step 1
master = customers.merge(
    orders,
    on="customer_id",
    how="inner"
)

# Step 2
master = master.merge(
    items,
    on="order_id",
    how="left"
)

# Step 3
master = master.merge(
    products,
    on="product_id",
    how="left"
)

# Step 4
master = master.merge(
    sellers,
    on="seller_id",
    how="left"
)

# Step 5
master = master.merge(
    payments,
    on="order_id",
    how="left"
)

print("=" * 60)
print("MASTER DATASET")
print("=" * 60)

print("Rows :", master.shape[0])
print("Columns :", master.shape[1])

print("\nFirst 5 Rows:")
print(master.head())
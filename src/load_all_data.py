import pandas as pd

# Load all datasets
customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")
orders = pd.read_csv("Data/Raw/olist_orders_dataset.csv")
order_items = pd.read_csv("Data/Raw/olist_order_items_dataset.csv")
payments = pd.read_csv("Data/Raw/olist_order_payments_dataset.csv")
products = pd.read_csv("Data/Raw/olist_products_dataset.csv")
reviews = pd.read_csv("Data/Raw/olist_order_reviews_dataset.csv")
sellers = pd.read_csv("Data/Raw/olist_sellers_dataset.csv")
geolocation = pd.read_csv("Data/Raw/olist_geolocation_dataset.csv")

datasets = {
    "Customers": customers,
    "Orders": orders,
    "Order Items": order_items,
    "Payments": payments,
    "Products": products,
    "Reviews": reviews,
    "Sellers": sellers,
    "Geolocation": geolocation,
    
}

print("=" * 60)
print("OLIST DATASET SUMMARY")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

print("\n✅ All datasets loaded successfully!")
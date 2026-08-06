import pandas as pd

def load_data():

    customers = pd.read_csv("Data/Raw/olist_customers_dataset.csv")

    orders = pd.read_csv(
        "Data/Raw/olist_orders_dataset.csv",
        parse_dates=["order_purchase_timestamp"]
    )

    order_items = pd.read_csv("Data/Raw/olist_order_items_dataset.csv")

    payments = pd.read_csv("Data/Raw/olist_order_payments_dataset.csv")

    reviews = pd.read_csv("Data/Raw/olist_order_reviews_dataset.csv")

    products = pd.read_csv("Data/Raw/olist_products_dataset.csv")

    sellers = pd.read_csv("Data/Raw/olist_sellers_dataset.csv")

    geolocation = pd.read_csv("Data/Raw/olist_geolocation_dataset.csv")

    return (
        customers,
        orders,
        order_items,
        payments,
        reviews,
        products,
        sellers,
        geolocation
    )
from data_loader import load_data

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

print("Customers :", customers.shape)
print("Orders :", orders.shape)
print("Order Items :", order_items.shape)
print("Payments :", payments.shape)
print("Reviews :", reviews.shape)
print("Products :", products.shape)
print("Sellers :", sellers.shape)
print("Geolocation :", geolocation.shape)

print("\n✅ All datasets loaded successfully!")
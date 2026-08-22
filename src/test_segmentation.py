from data_loader import load_data
from customer_segmentation import calculate_rfm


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


# Calculate RFM
rfm = calculate_rfm(
    customers,
    orders,
    payments
)


print("\n===================================")
print("CUSTOMER SEGMENTATION TEST")
print("===================================")

print("\nRFM Shape:")
print(rfm.shape)

print("\nFirst 10 Customers:")
print(rfm.head(10))

print("\nCustomer Segments:")
print(
    rfm["Segment"].value_counts()
)

print("\nTotal Customers:")
print(
    rfm["customer_unique_id"].nunique()
)

print("\nAverage Monetary Value:")
print(
    rfm["Monetary"].mean()
)

print("\n===================================")
print("✅ RFM SEGMENTATION WORKING")
print("===================================")
import pandas as pd

# Load dataset
df = pd.read_csv("Data/raw/olist_customers_dataset.csv")

print("=" * 50)
print("CUSTOMER ANALYSIS")
print("=" * 50)

# Number of unique customers
print("\nUnique Customers:")
print(df["customer_unique_id"].nunique())

# Number of cities
print("\nUnique Cities:")
print(df["customer_city"].nunique())

# Number of states
print("\nUnique States:")
print(df["customer_state"].nunique())

# Top 10 states
print("\nTop 10 States:")
print(df["customer_state"].value_counts().head(10))

# Top 10 cities
print("\nTop 10 Cities:")
print(df["customer_city"].value_counts().head(10))
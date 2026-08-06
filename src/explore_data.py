import pandas as pd

# Load dataset
df = pd.read_csv("Data/raw/olist_customers_dataset.csv")

print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

# Shape
print(f"\nRows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# Column Names
print("\nColumns:")
for col in df.columns:
    print("-", col)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Data Types
print("\nData Types:")
print(df.dtypes)

# Memory Usage
print("\nMemory Usage:")
print(df.memory_usage(deep=True))

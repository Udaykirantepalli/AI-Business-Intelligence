import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Data/raw/olist_customers_dataset.csv")

# Top 10 states
top_states = df["customer_state"].value_counts().head(10)

plt.figure(figsize=(10,6))
top_states.plot(kind="bar")

plt.title("Top 10 Customer States")
plt.xlabel("State")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig("Screenshots/top_states.png")

plt.show()
import pandas as pd


def calculate_kpis(customers, orders, payments):

    total_revenue = payments["payment_value"].sum()

    total_orders = orders["order_id"].nunique()

    total_customers = customers["customer_unique_id"].nunique()

    avg_order_value = (
        payments.groupby("order_id")["payment_value"]
        .sum()
        .mean()
    )

    return {
        "Revenue": total_revenue,
        "Orders": total_orders,
        "Customers": total_customers,
        "Average Order": avg_order_value
    }
"""Backward-compatible facade over the validated forecasting pipeline."""
import pandas as pd

try:
    from src.lightgbm_forecast import prepare_monthly_revenue as _prepare_monthly
    from src.lightgbm_forecast import evaluate_and_forecast
except ModuleNotFoundError:  # Direct execution from the legacy src/ scripts.
    from lightgbm_forecast import prepare_monthly_revenue as _prepare_monthly
    from lightgbm_forecast import evaluate_and_forecast


def prepare_monthly_revenue(master):
    """Aggregate transaction rows by order, then by month; exclude canceled orders."""
    if master is None or master.empty:
        return pd.DataFrame(columns=["Month", "Revenue"])
    if "order_id" in master and "payment_value" in master:
        cols = ["order_id", "payment_value"]
        date_col = next((c for c in ("order_purchase_timestamp", "purchase_date", "date") if c in master), None)
        status_col = next((c for c in ("order_status", "status") if c in master), None)
        if date_col:
            cols.append(date_col)
        if status_col:
            cols.append(status_col)
        tx = master[cols].copy()
        if tx["order_id"].duplicated().any():
            aggregation = {"payment_value": "sum"}
            if date_col:
                aggregation[date_col] = "first"
            if status_col:
                aggregation[status_col] = "first"
            tx = tx.groupby("order_id", as_index=False).agg(aggregation)
        if date_col:
            return _prepare_monthly(tx, date_col, "payment_value", status_col=status_col)
    date_col = next((c for c in ("order_purchase_timestamp", "purchase_date", "date") if c in master), None)
    revenue_col = next((c for c in ("payment_value", "revenue", "sales") if c in master), None)
    if not date_col or not revenue_col:
        raise ValueError("Input data must include a purchase date and revenue/payment value column.")
    status_col = next((c for c in ("order_status", "status") if c in master), None)
    return _prepare_monthly(master, date_col, revenue_col, status_col=status_col)


def forecast_revenue(monthly_revenue, periods=6, return_details=False):
    """Return historical plus selected forecast rows, or the full validation result."""
    result = evaluate_and_forecast(monthly_revenue, periods=periods, frequency="M")
    if return_details:
        return result
    historical = result["monthly"].copy()
    historical["Type"] = "Historical"
    future = result["selected_future"].copy()
    future["Type"] = "Forecast"
    future["Model"] = result["best_model"]
    output = pd.concat([historical, future], ignore_index=True, sort=False)
    output.attrs["validation_metrics"] = result["metrics"]
    output.attrs["selected_model"] = result["best_model"]
    output.attrs["reliability"] = result["reliability"]
    output.attrs["warning"] = result["warning"]
    return output


def create_revenue_forecast(master, periods=6, return_details=False):
    """Complete legacy entry point backed by walk-forward model comparison."""
    monthly = prepare_monthly_revenue(master)
    return forecast_revenue(monthly, periods, return_details=return_details)

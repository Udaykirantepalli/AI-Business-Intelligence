"""Clean uploaded sales CSVs and derive inventory, staffing, and budget planning views."""
import numpy as np
import pandas as pd


def _parse_numeric(values):
    """Parse numbers and common English currency/grouped-number formats safely."""
    text = values.astype("string").str.strip()
    negative = text.str.match(r"^\(.*\)$", na=False)
    text = text.str.replace(r"^\((.*)\)$", r"\1", regex=True)
    # Reject ambiguous decimal-comma values such as 1,25 instead of silently
    # turning them into 125. Grouped thousands (1,234) remain supported.
    comma_only = text.str.contains(",", na=False) & ~text.str.contains(r"[.]", na=False)
    valid_grouping = text.str.match(r"^-?\d{1,3}(,\d{3})+$", na=False)
    text = text.mask(comma_only & ~valid_grouping)
    text = text.str.replace(r"[$€£₹,\s]", "", regex=True)
    parsed = pd.to_numeric(text, errors="coerce")
    return parsed.where(~negative, -parsed)


def normalize_uploaded_sales(raw, date_col, revenue_col, product_col=None,
                             units_col=None, stock_col=None, cost_col=None,
                             order_col=None, status_col=None):
    """Map user-selected CSV columns to a small, consistent sales schema."""
    if raw is None or raw.empty:
        raise ValueError("The uploaded CSV has no rows.")
    if date_col not in raw or revenue_col not in raw:
        raise ValueError("Choose valid date and revenue columns.")
    d = pd.DataFrame(index=raw.index)
    d["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    d["revenue"] = _parse_numeric(raw[revenue_col])
    d["product"] = raw[product_col].astype("string").fillna("Unspecified product").str.strip() if product_col else "All products"
    d["units"] = _parse_numeric(raw[units_col]) if units_col else 1.0
    d["units"] = d["units"].fillna(0).clip(lower=0)
    d["stock"] = _parse_numeric(raw[stock_col]) if stock_col else np.nan
    d["cost"] = _parse_numeric(raw[cost_col]) if cost_col else np.nan
    d["order_id"] = raw[order_col].astype("string") if order_col else pd.Series(
        [f"row-{i}" for i in range(len(raw))], index=raw.index, dtype="string"
    )
    if status_col:
        if status_col not in raw:
            raise ValueError("Choose a valid order status column.")
        d["status"] = raw[status_col].astype("string")
    before = len(d)
    cancelled_rows = 0
    if status_col and status_col in raw:
        raw_cancelled = raw[status_col].astype("string").str.strip().str.lower().isin(["cancelled", "canceled"])
        cancelled_rows = int(raw_cancelled.sum())
    else:
        raw_cancelled = pd.Series(False, index=raw.index)
    source_mask = d["date"].notna()
    source_dates = d.loc[source_mask, "date"]
    source_min_date = source_dates.min() if len(source_dates) else None
    source_max_date = source_dates.max() if len(source_dates) else None
    cancelled_dates = d.loc[raw_cancelled & d["date"].notna(), "date"].tolist()
    invalid_date_rows = int(d["date"].isna().sum())
    invalid_revenue_rows = int((~raw_cancelled & (d["revenue"].isna() | ~np.isfinite(d["revenue"].fillna(0)))).sum())
    invalid_revenue_dates = d.loc[~raw_cancelled & d["date"].notna() &
                                  (d["revenue"].isna() | ~np.isfinite(d["revenue"].fillna(0))), "date"].tolist()
    d = d.dropna(subset=["date", "revenue"])
    d = d[np.isfinite(d["revenue"])].copy()
    if "status" in d:
        cancelled = d["status"].str.strip().str.lower().isin(["cancelled", "canceled"])
        d = d.loc[~cancelled].copy()
    if d.empty:
        raise ValueError("No rows remain with a valid date and finite numeric revenue.")
    d["product"] = d["product"].replace("", "Unspecified product")
    d["Month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    info = {
        "input_rows": before,
        "valid_rows": len(d),
        "dropped_rows": before - len(d) - cancelled_rows,
        "cancelled_rows_excluded": cancelled_rows,
        "has_product": product_col is not None,
        "has_units": units_col is not None,
        "has_stock": stock_col is not None,
        "has_cost": cost_col is not None,
        "has_order_id": order_col is not None,
        "has_status": status_col is not None,
    }
    cleaned = d.reset_index(drop=True)
    cleaned.attrs["has_order_id"] = info["has_order_id"]
    cleaned.attrs["input_rows"] = before
    cleaned.attrs["exact_duplicate_rows_reported_not_removed"] = int(raw.duplicated().sum())
    cleaned.attrs["source_min_date"] = source_min_date
    cleaned.attrs["source_max_date"] = source_max_date
    cleaned.attrs["cancelled_rows_excluded"] = cancelled_rows
    cleaned.attrs["cancelled_dates"] = cancelled_dates
    cleaned.attrs["invalid_date_rows"] = invalid_date_rows
    cleaned.attrs["invalid_revenue_rows"] = invalid_revenue_rows
    cleaned.attrs["invalid_revenue_dates"] = invalid_revenue_dates
    return cleaned, info


def monthly_revenue(data, frequency="M", return_quality=False):
    from src.lightgbm_forecast import prepare_revenue_series
    return prepare_revenue_series(data, "date", "revenue", frequency,
                                  "status" if "status" in data.columns else None,
                                  return_quality=return_quality)


def inventory_plan(data, lead_days=14, review_days=7, safety_days=14):
    """Calculate reorder amounts from recent daily demand and latest known stock."""
    if not data["product"].notna().any():
        return pd.DataFrame()
    last_month = data["Month"].max()
    all_months = pd.date_range(data["Month"].min(), last_month, freq="MS")
    lookback = min(3, len(all_months))
    recent_months = all_months[-lookback:]
    recent = data[data["Month"].isin(recent_months)]
    product_names = sorted(data["product"].dropna().unique().tolist())
    month_grid = pd.MultiIndex.from_product(
        [product_names, recent_months], names=["product", "Month"]
    )
    sums = recent.groupby(["product", "Month"])["units"].sum().reindex(month_grid, fill_value=0)
    avg_monthly = sums.groupby(level="product").mean()
    latest = (data.sort_values("date").groupby("product")["stock"].last()
              if data["stock"].notna().any() else pd.Series(dtype=float))
    historical_unit_cost = pd.Series(dtype=float)
    if data["cost"].notna().any():
        cost_rows = data[data["cost"].notna() & (data["units"] > 0)].copy()
        if not cost_rows.empty:
            cost_rows["_positive_cost"] = cost_rows["cost"].clip(lower=0)
            cost_totals = cost_rows.groupby("product")["_positive_cost"].sum()
            unit_totals = cost_rows.groupby("product")["units"].sum()
            historical_unit_cost = cost_totals.div(unit_totals.where(unit_totals > 0))
    coverage_days = max(0, int(lead_days)) + max(0, int(review_days)) + max(0, int(safety_days))
    rows = []
    for product in product_names:
        demand = float(avg_monthly.get(product, 0))
        target = int(np.ceil(demand * coverage_days / 30.4375))
        stock = latest.get(product, np.nan)
        reorder = max(0, int(np.ceil(target - stock))) if pd.notna(stock) else np.nan
        row = {
            "Product": product,
            f"Average units / {lookback} month(s)": demand,
            "Latest stock": stock,
            "Target stock": target,
            "Suggested reorder": reorder,
        }
        if not historical_unit_cost.empty:
            unit_cost = historical_unit_cost.get(product, np.nan)
            row["Historical average cost / unit"] = unit_cost
            row["Estimated purchase cost"] = (
                float(reorder) * float(unit_cost)
                if pd.notna(reorder) and pd.notna(unit_cost) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Suggested reorder", ascending=False, na_position="last")


def staffing_plan(data, capacity_per_worker=100, lookback_months=3):
    """Estimate monthly staffing from recent order counts or unit volume."""
    n_months = max(1, int(lookback_months))
    all_months = pd.date_range(data["Month"].min(), data["Month"].max(), freq="MS")
    months = all_months[-min(n_months, len(all_months)):]
    recent = data[data["Month"].isin(months)]
    use_orders = bool(data.attrs.get("has_order_id", False))
    if use_orders:
        monthly = recent.groupby("Month")["order_id"].nunique().reindex(months, fill_value=0)
        label = "orders"
    else:
        monthly = recent.groupby("Month")["units"].sum().reindex(months, fill_value=0)
        label = "units / sales rows"
    avg = float(monthly.mean()) if len(monthly) else 0.0
    capacity = max(1, int(capacity_per_worker))
    return {
        "workload_label": label,
        "monthly_workload": avg,
        "workers": int(np.ceil(avg / capacity)) if avg > 0 else 0,
        "capacity_per_worker": capacity,
        "months_used": len(months),
    }


def budget_plan(monthly_forecast, allocation_percent=0, data=None, available_budget=None):
    """Estimate revenue budget and optional costs from uploaded values."""
    revenue = float(monthly_forecast["Revenue"].sum()) if not monthly_forecast.empty else 0.0
    allocation = revenue * max(0.0, float(allocation_percent)) / 100.0
    result = {"forecast_revenue": revenue, "planned_budget": allocation,
              "cost_estimate": None, "gross_estimate": None,
              "available_budget": (float(available_budget) if available_budget is not None else None),
              "budget_remaining": None, "budget_utilization_percent": None}
    if data is not None and data["cost"].notna().any():
        costs = data["cost"].clip(lower=0).fillna(0)
        sales = data["revenue"].sum()
        ratio = float(costs.sum() / sales) if sales > 0 else 0.0
        result["cost_estimate"] = revenue * ratio
        result["gross_estimate"] = revenue - result["cost_estimate"]
        if available_budget is not None and float(available_budget) > 0:
            result["budget_remaining"] = float(available_budget) - result["cost_estimate"]
            result["budget_utilization_percent"] = result["cost_estimate"] / float(available_budget) * 100
    return result

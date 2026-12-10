"""Create a privacy-conscious, validated aggregate context for the assistant."""
import json
import math

import pandas as pd


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _json_safe(value):
    """Convert numpy/pandas values and NaN/inf into JSON-safe plain values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return value if math.isfinite(float(value)) else None
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    return str(value)


def build_business_context(data, monthly=None, forecast=None, inventory=None,
                           staffing=None, budget=None, allocation_percent=None):
    """Summarize uploaded rows without including order/customer identifiers."""
    if data is None or data.empty:
        return {"available": False, "message": "Upload valid business data to begin."}
    revenue = pd.to_numeric(data.get("revenue"), errors="coerce")
    context = {
        "available": True,
        "valid_sales_rows": int(revenue.notna().sum()),
        "total_revenue": _finite(revenue.sum()),
        "date_range": [str(data["date"].min().date()), str(data["date"].max().date())]
        if "date" in data and data["date"].notna().any() else None,
        "product_count": int(data["product"].nunique()) if "product" in data else None,
        "units_sold": _finite(pd.to_numeric(data["units"], errors="coerce").sum())
        if "units" in data else None,
        "cost_available": bool("cost" in data and data["cost"].notna().any()),
        "stock_available": bool("stock" in data and data["stock"].notna().any()),
    }
    if context["cost_available"]:
        costs = pd.to_numeric(data["cost"], errors="coerce").dropna()
        context["total_cost"] = _finite(costs.clip(lower=0).sum())
        context["estimated_gross_profit"] = _finite(context["total_revenue"] - costs.clip(lower=0).sum())
        context["profit_label"] = "estimated gross profit before other expenses"
    else:
        context["total_cost"] = None
        context["estimated_gross_profit"] = None
    if "order_id" in data and data.attrs.get("has_order_id", False):
        context["order_count"] = int(data["order_id"].nunique())
    else:
        context["order_count"] = None
    if monthly is not None and not monthly.empty:
        vals = monthly["Revenue"].astype(float).tolist()
        context["monthly_revenue"] = [{"month": str(pd.Timestamp(row.Month).date()),
                                       "revenue": _finite(row.Revenue)}
                                      for row in monthly.itertuples(index=False)]
        context["recent_monthly_direction"] = (
            "increased" if len(vals) > 1 and vals[-1] > vals[-2] else
            "decreased" if len(vals) > 1 and vals[-1] < vals[-2] else
            "unchanged or unavailable")
    if forecast:
        context["forecast"] = {
            "selected_model": forecast.get("best_model"),
            "best_model_by_holdout_mae": forecast.get("best_model"),
            "warning": forecast.get("warning"),
            "reliability": forecast.get("reliability"),
            "reliable": forecast.get("reliable", False),
            "selection_metric": forecast.get("selection_metric"),
            "validation_origins": len(forecast.get("origins", [])),
            "intervals_available": forecast.get("intervals_available", False),
            "data_quality": forecast.get("quality"),
            "metrics": forecast.get("metrics").to_dict(orient="records")
            if isinstance(forecast.get("metrics"), pd.DataFrame) else None,
            "selected_future": forecast.get("selected_future", pd.DataFrame()).to_dict(orient="records")
            if isinstance(forecast.get("selected_future"), pd.DataFrame) else None,
            "baseline_future": forecast.get("baseline_future", pd.DataFrame()).to_dict(orient="records")
            if isinstance(forecast.get("baseline_future"), pd.DataFrame) else None,
            "lightgbm_future": forecast.get("lightgbm_future", pd.DataFrame()).to_dict(orient="records")
            if isinstance(forecast.get("lightgbm_future"), pd.DataFrame) else None,
        }
    if inventory is not None and not inventory.empty:
        top_items = inventory.sort_values("Suggested reorder", ascending=False, na_position="last").head(10)
        cost_col = "Estimated purchase cost"
        context["inventory"] = {
            "products_requiring_reorder": int((inventory["Suggested reorder"].fillna(0) > 0).sum()),
            "top_reorder_items": top_items.where(pd.notna(top_items), None).to_dict(orient="records"),
            "stock_available": bool(inventory["Latest stock"].notna().any()),
            "estimated_purchase_cost": _finite(inventory[cost_col].sum(min_count=1))
                if cost_col in inventory else None,
            "purchase_cost_available": bool(cost_col in inventory and inventory[cost_col].notna().any()),
        }
    if staffing:
        context["staffing"] = staffing
    if budget:
        context["budget"] = {**budget, "allocation_percent": allocation_percent,
                              "cost_estimate_available": budget.get("cost_estimate") is not None}
    # JSON roundtrip rejects exotic objects and ensures prompt-safe plain data.
    safe = _json_safe(context)
    return json.loads(json.dumps(safe, allow_nan=False))

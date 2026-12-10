import pandas as pd
import numpy as np

from src.ai_business_assistant import answer_question
from src.ai_business_context import build_business_context
from src.business_report import build_report_text, create_pdf_report
from src.uploaded_business_data import (
    budget_plan, inventory_plan, monthly_revenue, normalize_uploaded_sales,
    staffing_plan,
)


def sample_context():
    raw = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
        "revenue": [100, 125, 140, 130, 160, 180],
        "product": ["A", "A", "B", "B", "A", "B"],
        "quantity": [2, 3, 2, 2, 4, 3],
        "stock": [3, 5, 1, 0, 4, 1],
        "cost": [60, 70, 80, 75, 90, 100],
        "order_id": ["o1", "o2", "o3", "o4", "o5", "o6"],
    })
    data, _ = normalize_uploaded_sales(raw, "date", "revenue", "product", "quantity", "stock", "cost", "order_id")
    monthly = monthly_revenue(data)
    inventory = inventory_plan(data)
    staffing = staffing_plan(data, 4)
    future = pd.DataFrame({"Month": pd.date_range("2024-07-01", periods=3, freq="MS"), "Revenue": [180, 185, 190]})
    budget = budget_plan(future, 25, data)
    return build_business_context(data, monthly, inventory=inventory, staffing=staffing,
                                  budget=budget, allocation_percent=25)


def test_context_excludes_order_identifiers_and_contains_actual_metrics():
    context = sample_context()
    assert context["total_revenue"] == 835
    assert context["total_cost"] == 475
    assert context["order_count"] == 6
    assert "o1" not in str(context)
    assert context["inventory"]["products_requiring_reorder"] >= 0
    assert context["inventory"]["purchase_cost_available"]
    assert context["inventory"]["estimated_purchase_cost"] >= 0


def test_rule_based_assistant_answers_from_actual_metrics_without_api(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result, mode = answer_question("How much profit did I generate?", sample_context())
    assert mode == "rules"
    assert "360.00" in result


def test_forecast_explanation_includes_metrics_and_plain_language():
    context = sample_context()
    context["forecast"] = {"best_model_by_holdout_mae": "LightGBM", "warning": None,
        "metrics": [{"Model": "LightGBM", "MAE": 10.0, "RMSE": 12.0, "R²": 0.8}]}
    result, mode = answer_question("Explain the LightGBM forecast and MAE/RMSE", context)
    assert mode == "rules"
    assert "LightGBM: MAE 10.00, RMSE 12.00" in result
    assert "average absolute miss" in result
    assert "gradient-boosted decision-tree" in result


def test_aggregate_context_converts_nan_metrics_to_null():
    raw = pd.DataFrame({"date": ["2024-01-01"], "revenue": [50]})
    data, _ = normalize_uploaded_sales(raw, "date", "revenue")
    forecast = {"best_model": "Trend baseline", "metrics": pd.DataFrame([
        {"Model": "Trend baseline", "MAE": 5.0, "RMSE": 5.0, "R²": np.nan}
    ])}
    context = build_business_context(data, monthly_revenue(data), forecast=forecast)
    assert context["forecast"]["metrics"][0]["R²"] is None


def test_missing_cost_is_explicit_and_report_exports_pdf():
    raw = pd.DataFrame({"date": ["2024-01-01"], "revenue": [50]})
    data, _ = normalize_uploaded_sales(raw, "date", "revenue")
    context = build_business_context(data, monthly_revenue(data))
    assert context["estimated_gross_profit"] is None
    assert "no mapped cost column" in answer_question("How much profit?", context)[0]
    assert "Cost and profit: unavailable" in build_report_text(context)
    pdf = create_pdf_report(context)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000

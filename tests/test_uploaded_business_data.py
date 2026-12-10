import unittest
import pandas as pd
from src.uploaded_business_data import normalize_uploaded_sales, monthly_revenue, inventory_plan, staffing_plan, budget_plan
from src.lightgbm_forecast import evaluate_and_forecast
from src.ai_business_context import build_business_context
from src.ai_business_assistant import answer_question
from src.business_report import build_report_text, create_pdf_report

class UploadedPlanningTests(unittest.TestCase):
    def setUp(self):
        raw=pd.DataFrame({
            "when":["2025-01-03","2025-01-15","2025-03-01","bad"],
            "sales":[20,30,25,9],"sku":["A","A","B","A"],
            "qty":[2,3,1,1],"stock":[1,1,0,2],"order":["o1","o1","o2","o3"],
            "cost":[10,12,10,5]})
        self.data,self.info=normalize_uploaded_sales(raw,"when","sales","sku","qty","stock","cost","order")
    def test_cleaning_and_monthly_gaps(self):
        self.assertEqual(self.info["dropped_rows"],1)
        values=monthly_revenue(self.data).Revenue
        self.assertTrue(pd.isna(values.iloc[0]))
        self.assertTrue(pd.isna(values.iloc[1]))
        self.assertEqual(values.iloc[2],25)
    def test_inventory_and_staff_plans(self):
        inv=inventory_plan(self.data,lead_days=30,review_days=0,safety_days=0)
        self.assertEqual(set(inv.Product),{"A","B"})
        staff=staffing_plan(self.data,capacity_per_worker=1)
        self.assertEqual(staff["workload_label"],"orders")
        self.assertEqual(staff["workers"],1)
    def test_budget_estimate(self):
        result=budget_plan(pd.DataFrame({"Revenue":[100,120]}),25,self.data)
        self.assertEqual(result["planned_budget"],55)
        self.assertIsNotNone(result["cost_estimate"])
    def test_status_mapping_excludes_canceled_and_preserves_period_extent(self):
        raw=pd.DataFrame({"date":["2025-01-10","2025-02-20"],"revenue":[25,80],
                          "status":["delivered","canceled"]})
        cleaned,info=normalize_uploaded_sales(raw,"date","revenue",status_col="status")
        self.assertEqual(info["cancelled_rows_excluded"],1)
        monthly, quality = monthly_revenue(cleaned, return_quality=True)
        self.assertTrue(pd.isna(monthly.Revenue.iloc[0]))
        self.assertTrue(pd.isna(monthly.Revenue.iloc[-1]))
        self.assertEqual(quality["cancelled_only_periods"],["2025-02-01"])

    def test_currency_and_negative_parentheses_formats(self):
        raw = pd.DataFrame({"date": ["2025-01-01", "2025-02-01", "2025-03-01"],
                            "revenue": ["$1,234.50", "(25.00)", "1,25"]})
        cleaned, info = normalize_uploaded_sales(raw, "date", "revenue")
        self.assertEqual(cleaned.revenue.tolist(), [1234.5, -25.0])
        self.assertEqual(info["dropped_rows"], 1)

    def test_invalid_and_missing_values_remain_visible(self):
        raw = pd.DataFrame({"date": ["2025-01-01", "bad", "2025-03-01"],
                            "revenue": [10, 20, None]})
        cleaned, _ = normalize_uploaded_sales(raw, "date", "revenue")
        series, quality = monthly_revenue(cleaned, return_quality=True)
        self.assertEqual(quality["missing_or_invalid_dates"], 1)
        self.assertEqual(quality["missing_or_invalid_revenue"], 1)
        self.assertEqual(series.Revenue.iloc[0], 10)
        self.assertTrue(series.Revenue.iloc[1:].isna().all())

        mixed = pd.DataFrame({"date": ["2025-01-01", "2025-01-20", "2025-02-01"],
                              "revenue": [10, None, 25]})
        cleaned_mixed, _ = normalize_uploaded_sales(mixed, "date", "revenue")
        mixed_series, mixed_quality = monthly_revenue(cleaned_mixed, return_quality=True)
        self.assertTrue(pd.isna(mixed_series.Revenue.iloc[0]))
        self.assertEqual(mixed_series["Observed Revenue"].iloc[0], 10)
        self.assertEqual(mixed_quality["invalid_revenue_periods"], ["2025-01-01"])

    def test_empty_or_all_invalid_upload_is_rejected_with_message(self):
        with self.assertRaisesRegex(ValueError, "no rows"):
            normalize_uploaded_sales(pd.DataFrame(), "date", "revenue")
        raw = pd.DataFrame({"date": ["not a date"], "revenue": ["not money"]})
        with self.assertRaisesRegex(ValueError, "No rows remain"):
            normalize_uploaded_sales(raw, "date", "revenue")

    def test_retail_supermarket_and_manufacturing_workflows(self):
        scenarios = {
            "retail": {"products": ["shirt", "shoe"], "multiplier": 1.0},
            "supermarket": {"products": ["rice", "milk", "fruit"], "multiplier": 1.4},
            "manufacturing": {"products": ["part-a", "part-b"], "multiplier": 2.2},
        }
        for industry, spec in scenarios.items():
            rows = []
            for month_i, month in enumerate(pd.date_range("2023-01-01", periods=24, freq="MS")):
                for product_i, product in enumerate(spec["products"]):
                    demand = (15 + month_i + product_i) * spec["multiplier"]
                    if month_i == 23:
                        demand *= .65  # visible downturn for the assistant test
                    rows.append({"date": month, "order_id": f"{industry}-{month_i}-{product_i}",
                                 "product": product, "units": demand, "revenue": demand * 12,
                                 "stock": 2, "cost": demand * 5, "status": "delivered"})
            raw = pd.DataFrame(rows)
            data, _ = normalize_uploaded_sales(raw, "date", "revenue", "product", "units",
                                                "stock", "cost", "order_id", "status")
            monthly, quality = monthly_revenue(data, return_quality=True)
            forecast = evaluate_and_forecast(monthly, 3, quality=quality, max_origins=3)
            self.assertEqual(len(forecast["selected_future"]), 3, industry)
            self.assertFalse(forecast["metrics"].empty, industry)
            inventory = inventory_plan(data)
            self.assertEqual(len(inventory), len(spec["products"]), industry)
            self.assertTrue((inventory["Suggested reorder"] > 0).all(), industry)
            staffing = staffing_plan(data, capacity_per_worker=100)
            self.assertGreater(staffing["workers"], 0, industry)
            budget = budget_plan(forecast["selected_future"], 20, data, available_budget=100000)
            self.assertGreater(budget["planned_budget"], 0, industry)
            context = build_business_context(data, monthly, forecast, inventory, staffing,
                                             budget, allocation_percent=20)
            self.assertTrue(context["available"], industry)
            for question in ("Why did my revenue decrease?", "Which products require restocking?",
                             "What is my expected revenue?", "How much budget should I allocate?",
                             "Explain my inventory position.", "How many employees might be required?",
                             "Which business areas need attention?"):
                answer, mode = answer_question(question, context, provider="none")
                self.assertEqual(mode, "rules", f"{industry}: {question}")
                self.assertTrue(answer.strip(), f"{industry}: {question}")
            report = build_report_text(context)
            self.assertIn("Inventory analysis", report)
            self.assertIn("Staffing analysis", report)
            self.assertIn("Budget analysis", report)
            self.assertTrue(create_pdf_report(context).startswith(b"%PDF-"))

    def test_rule_fallback_uses_recent_question_for_short_followup(self):
        history = [{"role": "user", "content": "Why did revenue decrease?"}]
        context = build_business_context(self.data, monthly_revenue(self.data))
        context["recent_monthly_direction"] = "decreased"
        result, mode = answer_question("Why?", context, history=history, provider="none")
        self.assertEqual(mode, "rules")
        self.assertIn("Recent monthly revenue", result)
if __name__=="__main__": unittest.main()

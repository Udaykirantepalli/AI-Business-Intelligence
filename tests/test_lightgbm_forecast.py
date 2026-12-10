import unittest

import numpy as np
import pandas as pd

from src.lightgbm_forecast import (
    FEATURES, _score, create_time_features, evaluate_and_forecast,
    prepare_monthly_revenue, prepare_revenue_series, supported_horizons,
    supported_period_horizons,
)
from src.shap_explainer import explain_lightgbm
from src.revenue_forecast import forecast_revenue


class TestForecast(unittest.TestCase):
    def test_monthly_aggregation_keeps_unobserved_and_invalid_periods_unknown(self):
        data = pd.DataFrame({
            "order_purchase_timestamp": ["2024-01-01", "2024-01-20", "2024-03-31", "bad", "2024-04-01"],
            "payment_value": [4, 5, 8, 2, None],
        })
        series, quality = prepare_monthly_revenue(data, return_quality=True)
        self.assertEqual(series.Revenue.iloc[0], 9)
        self.assertTrue(pd.isna(series.Revenue.iloc[1]))
        self.assertEqual(series.Revenue.iloc[2], 8)
        self.assertTrue(pd.isna(series.Revenue.iloc[3]))
        self.assertEqual(quality["missing_or_invalid_dates"], 1)
        self.assertEqual(quality["missing_or_invalid_revenue"], 1)
        self.assertEqual(quality["missing_periods_filled_with_zero"], 0)
        self.assertEqual(quality["unobserved_periods"], ["2024-02-01"])

    def test_cancellations_duplicates_negative_values_and_spikes_are_reported(self):
        data = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-03-31", "bad"],
            "revenue": [10, 10, 2000, -5, 30],
            "status": ["delivered", "delivered", "canceled", "delivered", "delivered"],
        })
        series, quality = prepare_revenue_series(data, "date", "revenue", "M", return_quality=True)
        self.assertEqual(series.Revenue.tolist(), [20, 0, -5])
        self.assertEqual(quality["cancelled_rows_excluded"], 1)
        self.assertEqual(quality["negative_revenue_rows_retained"], 1)
        self.assertEqual(quality["exact_duplicate_rows_reported_not_removed"], 1)
        # Repeated source rows are intentionally summed, not silently discarded.
        self.assertEqual(quality["valid_rows"], 3)

    def test_partial_cancelled_only_final_period_is_detected_and_excluded(self):
        data = pd.DataFrame({"date": ["2024-01-01", "2024-02-20"],
                             "revenue": [25, 100], "status": ["delivered", "cancelled"]})
        series, quality = prepare_revenue_series(data, "date", "revenue", "M", return_quality=True)
        self.assertEqual(series.Revenue.iloc[0], 25)
        self.assertTrue(pd.isna(series.Revenue.iloc[-1]))
        self.assertEqual(quality["cancelled_rows_excluded"], 1)
        self.assertEqual(quality["cancelled_only_periods"], ["2024-02-01"])
        self.assertEqual(quality["incomplete_periods_excluded"], ["2024-02-01"])

    def test_complete_cancelled_only_period_is_an_observed_zero(self):
        data = pd.DataFrame({"date": ["2024-01-01", "2024-02-01", "2024-03-01"],
                             "revenue": [10, 50, 15],
                             "status": ["delivered", "canceled", "delivered"]})
        series, quality = prepare_revenue_series(data, "date", "revenue", "M", return_quality=True)
        self.assertEqual(series.Revenue.tolist(), [10, 0, 15])
        self.assertEqual(series["Observed Revenue"].tolist(), [10, 0, 15])
        self.assertEqual(quality["cancelled_only_periods"], ["2024-02-01"])

    def test_low_coverage_tail_is_flagged_and_kept_as_visible_actual(self):
        rows = []
        for month_index, month in enumerate(pd.date_range("2023-01-01", periods=16, freq="MS")):
            count = 3 if month_index >= 14 else 100
            rows.extend({"date": month, "revenue": 1000.0} for _ in range(count))
        series, quality = prepare_revenue_series(pd.DataFrame(rows), "date", "revenue", "M", return_quality=True)
        self.assertEqual(quality["low_coverage_boundary_periods"], ["2024-03-01", "2024-04-01"])
        self.assertEqual(series["Observed Revenue"].iloc[-1], 3000)
        self.assertTrue(series.Revenue.iloc[-2:].isna().all())
        result = evaluate_and_forecast(series, 3, quality=quality)
        self.assertEqual(result["monthly"].Month.iloc[-1], pd.Timestamp("2024-02-01"))
        self.assertIn("possible export truncation", result["warning"])

    def test_revenue_spikes_are_flagged_but_retained(self):
        data = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10, freq="MS"),
                             "revenue": [100] * 9 + [10000]})
        series, quality = prepare_revenue_series(data, "date", "revenue", "M", return_quality=True)
        self.assertEqual(len(series), 10)
        self.assertEqual(series.Revenue.iloc[-1], 10000)
        self.assertEqual(len(quality["unusual_spikes"]), 1)

    def test_daily_and_weekly_aggregation(self):
        data = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-10"],
                             "revenue": [2, 3, 4]})
        daily = prepare_revenue_series(data, "date", "revenue", "D")
        weekly = prepare_revenue_series(data, "date", "revenue", "W")
        self.assertEqual(daily.Revenue.iloc[0:2].tolist(), [2, 3])
        self.assertTrue(daily.Revenue.iloc[2:9].isna().all())
        self.assertEqual(daily.Revenue.iloc[-1], 4)
        self.assertEqual(weekly.Revenue.sum(), 5)
        self.assertTrue(weekly.Month.dt.weekday.eq(0).all())

    def test_daily_and_weekly_walk_forward_forecasts(self):
        for freq, count, horizon in (("D", 40, 7), ("W", 60, 4)):
            data = pd.DataFrame({"Month": pd.date_range("2022-01-03", periods=count,
                freq={"D": "D", "W": "W-MON"}[freq]),
                "Revenue": 100 + np.arange(count) * .5 + 10 * np.sin(np.arange(count) * 2 * np.pi / (7 if freq == "D" else 52))})
            result = evaluate_and_forecast(data, horizon, frequency=freq, max_origins=3)
            self.assertEqual(len(result["selected_future"]), horizon)
            self.assertIn("Naive", result["metrics"].Model.tolist())

    def test_no_data_and_invalid_columns_are_explicit(self):
        empty, quality = prepare_revenue_series(None, return_quality=True)
        self.assertTrue(empty.empty)
        self.assertEqual(quality["input_rows"], 0)
        with self.assertRaises(ValueError):
            prepare_revenue_series(pd.DataFrame({"x": [1]}))
        no_forecast = evaluate_and_forecast(empty, 3)
        self.assertFalse(no_forecast["reliable"])
        self.assertIn("No valid observations", no_forecast["warning"])
        with self.assertRaises(ValueError):
            evaluate_and_forecast(pd.DataFrame({"Date": ["2024-01-01"]}), 3)
        with self.assertRaises(ValueError):
            evaluate_and_forecast(pd.DataFrame(columns=["Month", "Revenue"]), 0)

    def test_feature_engineering_uses_only_prior_revenue(self):
        data = pd.DataFrame({"Month": pd.date_range("2020-01-01", periods=18, freq="MS"),
                             "Revenue": np.arange(1, 19, dtype=float)})
        features = create_time_features(data)
        changed = data.copy()
        changed.loc[12, "Revenue"] = 99999
        changed_features = create_time_features(changed)
        self.assertEqual(features.loc[12, "lag_1"], 12)
        self.assertEqual(features.loc[12, "lag_12"], 1)
        self.assertEqual(features.loc[12, "roll3"], 11)
        np.testing.assert_allclose(features.loc[12, FEATURES], changed_features.loc[12, FEATURES], equal_nan=True)
        self.assertTrue(pd.isna(features.loc[0, "lag_1"]))

    def test_metrics_mae_rmse_r2_wape_and_zero_actuals(self):
        score = _score("known", [1, 2, 3], [2, 2, 4])
        self.assertAlmostEqual(score["MAE"], 2 / 3)
        self.assertAlmostEqual(score["RMSE"], np.sqrt(2 / 3))
        self.assertAlmostEqual(score["R²"], 0.0)
        self.assertAlmostEqual(score["WAPE (%)"], 2 / 6 * 100)
        zero = _score("zero", [0, 0], [1, 2])
        self.assertTrue(np.isnan(zero["WAPE (%)"]))

    def test_walk_forward_is_chronological_comparable_and_selects_by_validation(self):
        n = 30
        t = np.arange(n)
        data = pd.DataFrame({"Month": pd.date_range("2020-01-01", periods=n, freq="MS"),
                             "Revenue": 100 + 2 * t + 15 * np.sin(2 * np.pi * t / 12)})
        result = evaluate_and_forecast(data, periods=3, max_origins=8)
        self.assertGreaterEqual(len(result["origins"]), 3)
        self.assertTrue(all(a < b for a, b in zip(result["origins"], result["origins"][1:])))
        self.assertIn("Naive", result["metrics"].Model.tolist())
        expected = len(result["origins"]) * 3
        counts = result["validation_predictions"].groupby("Model").size()
        self.assertTrue((counts == expected).all())
        min_row = result["metrics"].sort_values(["WAPE (%)", "MAE"], na_position="last").iloc[0]
        self.assertEqual(result["best_model"], min_row["Model"])
        self.assertEqual(len(result["selected_future"]), 3)
        self.assertEqual(len(result["holdout"]), 3)
        self.assertEqual(result["selection_metric"], "WAPE (%)")
        self.assertTrue(result["reliable"] or result["warning"])
        self.assertTrue(result["intervals_available"])
        self.assertIn("Lower 80% interval", result["selected_future"])
        if result["best_model"] != "LightGBM":
            self.assertIsNone(result["model"])

    def test_seasonal_model_and_sarima_are_used_when_history_supports_them(self):
        n = 72
        t = np.arange(n)
        data = pd.DataFrame({"Month": pd.date_range("2018-01-01", periods=n, freq="MS"),
                             "Revenue": 500 + 30 * np.sin(2 * np.pi * t / 12) + t})
        result = evaluate_and_forecast(data, periods=3, max_origins=3)
        self.assertIn("Seasonal Naive", result["metrics"].Model.tolist())
        self.assertIn("Holt-Winters", result["metrics"].Model.tolist())
        self.assertIn("SARIMA", result["metrics"].Model.tolist())
        self.assertEqual(len(result["selected_future"]), 3)

    def test_missing_periods_are_not_assumed_zero_or_used_across_gap(self):
        data = pd.DataFrame({"Month": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-04-01"]),
                             "Revenue": [10, 11, 15]})
        result = evaluate_and_forecast(data, 3)
        self.assertEqual(len(result["monthly"]), 1)
        self.assertEqual(result["monthly"].Month.iloc[0], pd.Timestamp("2020-04-01"))
        self.assertIn("unobserved period", result["warning"])

    def test_horizon_support(self):
        self.assertEqual(supported_horizons(22), [])
        self.assertEqual(supported_horizons(23), [3])
        self.assertEqual(supported_horizons(26), [3, 6])
        self.assertEqual(supported_horizons(32), [3, 6, 12])
        self.assertIn(7, supported_period_horizons(30, "D"))
        self.assertIn(4, supported_period_horizons(60, "W"))
        x = pd.DataFrame({"Month": pd.date_range("2020-01-01", periods=40, freq="MS"),
                          "Revenue": 100 + np.arange(40) * 2})
        for horizon in (3, 6, 12):
            result = evaluate_and_forecast(x, periods=horizon, max_origins=3)
            self.assertEqual(len(result["selected_future"]), horizon)

    def test_lightgbm_shap_safe_when_model_not_selected(self):
        self.assertFalse(explain_lightgbm(None, None)["available"])

    def test_legacy_forecast_facade_uses_selected_pipeline(self):
        data = pd.DataFrame({"Month": pd.date_range("2024-01-01", periods=5, freq="MS"),
                             "Revenue": [10, 20, 15, 25, 22]})
        out = forecast_revenue(data, periods=3)
        self.assertEqual(out.Type.value_counts()["Forecast"], 3)
        self.assertEqual(out.attrs["selected_model"], "Naive")


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np
import pandas as pd
from src.lightgbm_forecast import (
    prepare_monthly_revenue, create_time_features, evaluate_and_forecast,
    supported_horizons, FEATURES, _score
)
from src.shap_explainer import explain_lightgbm

class TestForecast(unittest.TestCase):
    def test_aggregation_gap(self):
        x=pd.DataFrame({"order_purchase_timestamp":["2024-01-02","2024-01-20","2024-03-01","bad"],"payment_value":[4,5,8,2]})
        self.assertEqual(prepare_monthly_revenue(x).Revenue.tolist(),[9,0,8])

    def test_lags_are_past_only(self):
        x=pd.DataFrame({"Month":pd.date_range("2020-01-01",periods=12,freq="MS"),"Revenue":range(1,13)})
        f=create_time_features(x)
        changed=x.copy()
        changed.loc[6,"Revenue"]=99999
        f2=create_time_features(changed)
        self.assertEqual(f.loc[6,"lag_1"],6)
        self.assertEqual(f.loc[6,"roll3"],5)
        self.assertTrue(pd.isna(f.loc[0,"lag_1"]))
        np.testing.assert_allclose(f.loc[6,FEATURES],f2.loc[6,FEATURES],equal_nan=True)

    def test_metric_calculations(self):
        score=_score("known",[1,2,3],[2,2,4])
        self.assertAlmostEqual(score["MAE"],2/3)
        self.assertAlmostEqual(score["RMSE"],np.sqrt(2/3))
        self.assertAlmostEqual(score["R²"],0.0)

    def test_chronological_split_and_full_history_refit(self):
        x=pd.DataFrame({"Month":pd.date_range("2020-01-01",periods=30,freq="MS"),
                        "Revenue":100+np.arange(30)*2})
        result=evaluate_and_forecast(x,periods=3)
        self.assertEqual(len(result["holdout"]),6)
        self.assertEqual(result["holdout"].Month.min(),x.Month.iloc[24])
        self.assertEqual(len(result["baseline_future"]),3)
        self.assertEqual(len(result["lightgbm_future"]),3)
        self.assertIn("RMSE",result["metrics"])
        self.assertIsNotNone(result["model"])
        self.assertEqual(len(result["X_train"]),24)  # all 30 months less the six lag warm-up rows

    def test_horizon_support(self):
        self.assertEqual(supported_horizons(17),[])
        self.assertEqual(supported_horizons(18),[3])
        self.assertEqual(supported_horizons(24),[3,6])
        self.assertEqual(supported_horizons(36),[3,6,12])
        x=pd.DataFrame({"Month":pd.date_range("2020-01-01",periods=40,freq="MS"),
                        "Revenue":100+np.arange(40)*2})
        result=evaluate_and_forecast(x,periods=12)
        self.assertEqual(len(result["lightgbm_future"]),12)
        for horizon in (3,6):
            shorter=evaluate_and_forecast(x,periods=horizon)
            self.assertEqual(len(shorter["lightgbm_future"]),horizon)

    def test_missing_shap_model_is_safe(self):
        self.assertFalse(explain_lightgbm(None,None)["available"])

if __name__=="__main__":
    unittest.main()

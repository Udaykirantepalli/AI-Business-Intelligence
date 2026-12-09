import unittest
import numpy as np,pandas as pd
from src.lightgbm_forecast import prepare_monthly_revenue,create_time_features,evaluate_and_forecast,supported_horizons
from src.shap_explainer import explain_lightgbm
class TestForecast(unittest.TestCase):
 def test_aggregation_gap(self):
  x=pd.DataFrame({"order_purchase_timestamp":["2024-01-02","2024-01-20","2024-03-01","bad"],"payment_value":[4,5,8,2]});self.assertEqual(prepare_monthly_revenue(x).Revenue.tolist(),[9,0,8])
 def test_lags_are_past_only(self):
  x=pd.DataFrame({"Month":pd.date_range("2020-01-01",periods=12,freq="MS"),"Revenue":range(1,13)});f=create_time_features(x)
  self.assertEqual(f.loc[6,"lag_1"],6);self.assertEqual(f.loc[6,"roll3"],5);self.assertTrue(pd.isna(f.loc[0,"lag_1"]))
 def test_holdout_and_horizons(self):
  x=pd.DataFrame({"Month":pd.date_range("2020-01-01",periods=30,freq="MS"),"Revenue":100+np.arange(30)*2});r=evaluate_and_forecast(x,3)
  self.assertEqual(len(r["holdout"]),6);self.assertEqual(len(r["baseline_future"]),3);self.assertIn("RMSE",r["metrics"]);self.assertEqual(supported_horizons(24),[3,6]);self.assertFalse(explain_lightgbm(None,None)["available"])
if __name__=="__main__":unittest.main()

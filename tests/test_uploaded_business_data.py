import unittest
import pandas as pd
from src.uploaded_business_data import normalize_uploaded_sales, monthly_revenue, inventory_plan, staffing_plan, budget_plan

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
        self.assertEqual(monthly_revenue(self.data).Revenue.tolist(),[50,0,25])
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
if __name__=="__main__": unittest.main()

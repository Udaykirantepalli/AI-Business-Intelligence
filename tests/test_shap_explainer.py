import unittest
from src.shap_explainer import explain_lightgbm
class T(unittest.TestCase):
 def test_empty(self): self.assertFalse(explain_lightgbm(None,None)['available'])
if __name__=='__main__': unittest.main()

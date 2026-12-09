def explain_lightgbm(model,X):
 if model is None or X is None or X.empty:return {"available":False,"message":"A fitted LightGBM model is required."}
 try:
  import shap,numpy as np,pandas as pd
  ex=shap.TreeExplainer(model);v=ex.shap_values(X);v=v[0] if isinstance(v,list) else np.asarray(v);base=ex.expected_value
  if isinstance(base,(list,np.ndarray)):base=float(np.asarray(base).reshape(-1)[0])
  imp=pd.DataFrame({"Feature":X.columns,"Mean absolute SHAP":np.abs(v).mean(axis=0),"Mean SHAP":v.mean(axis=0)}).sort_values("Mean absolute SHAP",ascending=False)
  i=len(X)-1;c=pd.DataFrame({"Feature":X.columns,"Value":X.iloc[i].to_numpy(),"SHAP value":v[i]})
  return {"available":True,"shap":shap,"values":v,"expected_value":base,"importance":imp,"contributions":c,"row_index":i}
 except Exception as e:return {"available":False,"message":f"SHAP unavailable: {e}"}
def business_explanation(r):
 if not r.get("available"):return r.get("message","No SHAP explanation available.")
 p=["The model relied most on "+", ".join(r["importance"].head(3).Feature.tolist())+"."]
 c=r["contributions"];pos=c[c["SHAP value"]>0].nlargest(2,"SHAP value").Feature.tolist();neg=c[c["SHAP value"]<0].nsmallest(2,"SHAP value").Feature.tolist()
 if pos:p.append("Positive model contributions came from "+", ".join(pos)+".")
 if neg:p.append("Negative model contributions came from "+", ".join(neg)+".")
 p.append("These are model patterns, not proof of cause and effect.");return " ".join(p)

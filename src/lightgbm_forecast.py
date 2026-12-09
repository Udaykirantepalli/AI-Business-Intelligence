import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
FEATURES=["year","month","quarter","time_index","lag_1","lag_2","lag_3","lag_6","roll3","roll6","std3","month_sin","month_cos"]
def prepare_monthly_revenue(data,date_col="order_purchase_timestamp",revenue_col="payment_value"):
 if data is None or data.empty:return pd.DataFrame(columns=["Month","Revenue"])
 d=data[[date_col,revenue_col]].copy();d[date_col]=pd.to_datetime(d[date_col],errors="coerce");d[revenue_col]=pd.to_numeric(d[revenue_col],errors="coerce")
 d=d.dropna(subset=[date_col,revenue_col]);d=d[np.isfinite(d[revenue_col])&(d[revenue_col]>=0)]
 if d.empty:return pd.DataFrame(columns=["Month","Revenue"])
 d["Month"]=d[date_col].dt.to_period("M").dt.to_timestamp();m=d.groupby("Month",as_index=False)[revenue_col].sum().rename(columns={revenue_col:"Revenue"})
 return m.set_index("Month").reindex(pd.date_range(m.Month.min(),m.Month.max(),freq="MS"),fill_value=0).rename_axis("Month").reset_index()
def _row(h,date,i):
 h=np.asarray(h,float);m=date.month;lag=lambda k:float(h[-k]) if len(h)>=k else np.nan;a,b=h[-3:],h[-6:]
 return dict(year=date.year,month=m,quarter=date.quarter,time_index=i,lag_1=lag(1),lag_2=lag(2),lag_3=lag(3),lag_6=lag(6),roll3=float(a.mean()) if len(a) else np.nan,roll6=float(b.mean()) if len(b) else np.nan,std3=float(a.std(ddof=1)) if len(a)>1 else 0.,month_sin=np.sin(2*np.pi*m/12),month_cos=np.cos(2*np.pi*m/12))
def create_time_features(d):
 if d.empty:return pd.DataFrame(columns=["Month","Revenue",*FEATURES])
 d=d[["Month","Revenue"]].copy().sort_values("Month").reset_index(drop=True);d.Month=pd.to_datetime(d.Month,errors="coerce");d.Revenue=pd.to_numeric(d.Revenue,errors="coerce");d=d.dropna().reset_index(drop=True)
 return pd.concat([d,pd.DataFrame([_row(d.Revenue.iloc[:i],r.Month,i) for i,r in d.iterrows()])],axis=1)
def _trend(y,n):
 y=np.asarray(y,float)
 if len(y)<2:return np.repeat(max(0.,float(y[-1])) if len(y) else 0.,n)
 a,b=np.polyfit(np.arange(len(y)),y,1);return np.maximum(0.,a*np.arange(len(y),len(y)+n)+b)
def _score(name,y,p):return {"Model":name,"MAE":mean_absolute_error(y,p),"RMSE":np.sqrt(mean_squared_error(y,p)),"R²":r2_score(y,p) if len(y)>1 else np.nan}
def _fit(X,y):
 from lightgbm import LGBMRegressor
 return LGBMRegressor(n_estimators=120,learning_rate=.04,num_leaves=7,max_depth=3,min_child_samples=2,reg_lambda=1.,random_state=42,verbosity=-1,n_jobs=1).fit(X,y)
def evaluate_and_forecast(monthly,periods=3):
 if int(periods)<1:raise ValueError("periods must be positive")
 d=monthly[["Month","Revenue"]].copy();d.Month=pd.to_datetime(d.Month,errors="coerce");d.Revenue=pd.to_numeric(d.Revenue,errors="coerce");d=d.dropna().sort_values("Month").drop_duplicates("Month",keep="last").reset_index(drop=True)
 out={"monthly":d,"metrics":pd.DataFrame(),"baseline_future":pd.DataFrame(),"lightgbm_future":pd.DataFrame(),"holdout":pd.DataFrame(),"model":None,"X_train":pd.DataFrame(),"warning":None,"best_model":"Trend baseline"}
 if d.empty:out["warning"]="No valid monthly observations.";return out
 n=len(d);sz=max(2,int(np.ceil(n*.2))) if n>=10 else max(1,n//4);sz=min(sz,max(1,n-2));sp=n-sz;y=d.Revenue.to_numpy(float);dates=d.Month.iloc[sp:].reset_index(drop=True);bp=_trend(y[:sp],sz)
 hold=pd.DataFrame({"Month":dates,"Actual":y[sp:],"Baseline Predicted":bp});rows=[_score("Trend baseline",hold.Actual,bp)];model=None;X=pd.DataFrame()
 if n>=18 and sp>7:
  tr=create_time_features(d.iloc[:sp]).dropna(subset=FEATURES);X=tr[FEATURES]
  if len(X)>=8:
   try:
    model=_fit(X,tr.Revenue);hist=list(y[:sp]);pred=[]
    for k,date in enumerate(dates):
     v=max(0.,float(model.predict(pd.DataFrame([_row(hist,date,sp+k)])[FEATURES])[0]));pred.append(v);hist.append(v)
    hold["LightGBM Predicted"]=pred;rows.append(_score("LightGBM",hold.Actual,pred))
   except (ImportError,ModuleNotFoundError) as e:out["warning"]=f"LightGBM unavailable; baseline shown. {e}"
   except Exception as e:out["warning"]=f"LightGBM could not fit; baseline shown. {e}"
  else:out["warning"]="Too few safe training rows for LightGBM."
 else:out["warning"]=f"LightGBM requires 18 monthly observations; found {n}."
 fd=pd.date_range(d.Month.iloc[-1]+pd.offsets.MonthBegin(1),periods=int(periods),freq="MS");bf=pd.DataFrame({"Month":fd,"Revenue":_trend(y,int(periods))});lf=pd.DataFrame()
 if model is not None:
  hist=list(y);vals=[]
  for k,date in enumerate(fd):
   v=max(0.,float(model.predict(pd.DataFrame([_row(hist,date,n+k)])[FEATURES])[0]));vals.append(v);hist.append(v)
  lf=pd.DataFrame({"Month":fd,"Revenue":vals})
 scores=pd.DataFrame(rows);out.update(metrics=scores,baseline_future=bf,lightgbm_future=lf,holdout=hold,model=model,X_train=X,best_model=scores.sort_values("MAE").iloc[0].Model)
 return out
def supported_horizons(n):return ([3] if n>=18 else [])+([6] if n>=24 else [])+([12] if n>=36 else [])

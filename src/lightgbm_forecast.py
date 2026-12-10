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
    """Chronologically evaluate models, refit on all history, then forecast."""
    if int(periods)<1:
        raise ValueError("periods must be positive")
    d=monthly[["Month","Revenue"]].copy()
    d.Month=pd.to_datetime(d.Month,errors="coerce")
    d.Revenue=pd.to_numeric(d.Revenue,errors="coerce")
    d=d.dropna().sort_values("Month").drop_duplicates("Month",keep="last").reset_index(drop=True)
    out={"monthly":d,"metrics":pd.DataFrame(),"baseline_future":pd.DataFrame(),
         "lightgbm_future":pd.DataFrame(),"holdout":pd.DataFrame(),"model":None,
         "X_train":pd.DataFrame(),"warning":None,"best_model":"Trend baseline"}
    if d.empty:
        out["warning"]="No valid monthly observations."
        return out

    n=len(d)
    size=max(2,int(np.ceil(n*.2))) if n>=10 else max(1,n//4)
    size=min(size,max(1,n-2))
    split=n-size
    y=d.Revenue.to_numpy(float)
    holdout_dates=d.Month.iloc[split:].reset_index(drop=True)
    baseline_pred=_trend(y[:split],size)
    holdout=pd.DataFrame({"Month":holdout_dates,"Actual":y[split:],
                          "Baseline Predicted":baseline_pred})
    metric_rows=[_score("Trend baseline",holdout.Actual,baseline_pred)]
    warning=None
    model=None
    X_full=pd.DataFrame()

    if n>=18 and split>7:
        train=create_time_features(d.iloc[:split]).dropna(subset=FEATURES)
        X_eval=train[FEATURES]
        if len(X_eval)>=8:
            try:
                eval_model=_fit(X_eval,train.Revenue)
                history=list(y[:split])
                predicted=[]
                for k,date in enumerate(holdout_dates):
                    row=pd.DataFrame([_row(history,date,split+k)])[FEATURES]
                    value=max(0.,float(eval_model.predict(row)[0]))
                    predicted.append(value)
                    history.append(value)
                holdout["LightGBM Predicted"]=predicted
                metric_rows.append(_score("LightGBM",holdout.Actual,predicted))

                # Holdout metrics remain from the model trained only before
                # the split. Refit separately on all known observations for
                # production forecasts, which are made after the holdout.
                full=create_time_features(d).dropna(subset=FEATURES)
                X_full=full[FEATURES]
                model=_fit(X_full,full.Revenue)
            except (ImportError,ModuleNotFoundError) as e:
                warning=f"LightGBM unavailable; baseline shown. {e}"
                model=None
                X_full=pd.DataFrame()
            except Exception as e:
                warning=f"LightGBM could not complete fitting; baseline shown. {e}"
                model=None
                X_full=pd.DataFrame()
        else:
            warning="Too few safe training rows for LightGBM."
    else:
        warning=f"LightGBM requires 18 monthly observations; found {n}."

    future_dates=pd.date_range(
        d.Month.iloc[-1]+pd.offsets.MonthBegin(1),
        periods=int(periods),freq="MS"
    )
    baseline_future=pd.DataFrame({
        "Month":future_dates,"Revenue":_trend(y,int(periods))
    })
    lightgbm_future=pd.DataFrame()
    if model is not None:
        history=list(y)
        future_values=[]
        for k,date in enumerate(future_dates):
            row=pd.DataFrame([_row(history,date,n+k)])[FEATURES]
            value=max(0.,float(model.predict(row)[0]))
            future_values.append(value)
            history.append(value)
        lightgbm_future=pd.DataFrame({
            "Month":future_dates,"Revenue":future_values
        })

    metrics=pd.DataFrame(metric_rows)
    best=metrics.sort_values("MAE").iloc[0].Model
    if best=="LightGBM" and model is None:
        best="Trend baseline"
    out.update(metrics=metrics,baseline_future=baseline_future,
               lightgbm_future=lightgbm_future,holdout=holdout,
               model=model,X_train=X_full,warning=warning,best_model=best)
    return out
def supported_horizons(n):return ([3] if n>=18 else [])+([6] if n>=24 else [])+([12] if n>=36 else [])

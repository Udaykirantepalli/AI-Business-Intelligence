# AI Business Intelligence Platform
Streamlit analytics for Olist e-commerce: executive KPIs, customer and retention analysis, product/seller performance, geography, and monthly revenue forecasting.

## Structure
- `app.py`: dashboard, filters, charts, forecast views.
- `src/`: reusable existing business analysis modules.
- `src/lightgbm_forecast.py`: aggregation, safe time features, chronological evaluation, trend baseline, LightGBM and recursive forecasts.
- `src/shap_explainer.py`: SHAP global and local summaries.
- `Data/Raw/`: Olist input CSV files.

## Forecast method
Sum payment rows per order before monthly aggregation; fill missing months with zero and drop invalid dates/amounts. Calendar fields, lags 1/2/3/6, shifted rolling statistics, and cyclic month values use only earlier observations. Compare the trend baseline and LightGBM on the latest chronological holdout with MAE, RMSE, and R². After scoring the holdout, LightGBM is refit on all available history before producing future forecasts. Horizons require 18/24/36 months for 3/6/12-month outputs. SHAP describes model behavior, not causation.

## Install and run
```powershell
pip install -r requirements.txt
streamlit run app.py
```
Place Olist CSVs in `Data/Raw/`; existing screenshots are in `Screenshots/`.

## Limitations and next steps
A few dozen monthly observations make metrics and forecasts sensitive to the holdout. The baseline remains if LightGBM cannot train; prediction intervals are not provided. Future work: rolling-origin evaluation, calibrated intervals, seasonal naive comparisons, and drift monitoring.


## Upload your own business data

Open **Upload & Planning**, download the header-only CSV template, then upload your sales CSV and map its columns. Date and revenue are required. Product/SKU and quantity enable product-level stock targets; current stock enables suggested reorder quantities. Lead time, review interval, safety buffer, worker capacity, and budget allocation are adjustable assumptions. An order ID lets staffing use order counts; otherwise it uses uploaded units/rows. A row cost/expense column enables a rough cost and gross amount estimate. Forecast model results and historical-vs-predicted views are based on the uploaded series.

The app does not connect to suppliers, payroll, or accounting systems. Inventory, staffing, and budget outputs are estimates from the uploaded file and user assumptions; check them against operational constraints before acting.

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

Choose **Upload Business Data** from the first navigation row (or the prominent button on the home page), download the header-only CSV template, then upload your sales CSV and map its columns. Date and revenue are required. Product/SKU and quantity enable product-level stock targets; current stock enables suggested reorder quantities. If row costs are also mapped, the app shows a rough historical cost-per-unit estimate for suggested purchases; it is not a supplier quote. Lead time, review interval, safety buffer, worker capacity, and budget allocation are adjustable assumptions. An order ID lets staffing use order counts; otherwise it uses uploaded units/rows. A row cost/expense column enables a rough cost and gross amount estimate. Forecast model results and historical-vs-predicted views are based on the uploaded series. **Business Planning** and **AI Business Assistant** use the validated data saved for the current Streamlit session.

## AI assistant and reports

The assistant always has an actual-metrics rule-based mode. To enable OpenAI responses, set an API key in the shell before starting Streamlit:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"  # optional; choose a model enabled for your account
streamlit run app.py
```

Or put the key/model in `.streamlit/secrets.toml` (keep this file private and out of Git):

```toml
OPENAI_API_KEY = "your-api-key"
OPENAI_MODEL = "gpt-4o-mini"
```

Only aggregate metrics and the question are sent to OpenAI; row-level records and order identifiers are not included. Without a key, the app clearly reports that rule-based replies are active. In **Business Planning**, generate and download a Markdown or PDF report built from the current upload. Profit and cost analysis requires a mapped cost field; reorder quantities require product, quantity, and current-stock fields. For remaining-budget estimates, enter an available budget and map costs. Forecasts and staffing counts remain estimates based on the selected data and assumptions.

The app does not connect to suppliers, payroll, or accounting systems. Inventory, staffing, and budget outputs are estimates from the uploaded file and user assumptions; check them against operational constraints before acting.

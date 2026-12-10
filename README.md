# AI Business Intelligence Platform

A Streamlit project for exploring e-commerce performance and turning uploaded sales data into business planning estimates. It combines the Olist public e-commerce dataset with an optional CSV upload workflow. The dashboard is intended for analysis and academic demonstration; it does not replace accounting, inventory, or workforce systems.

## Problem statement

Small teams often keep sales, inventory, and planning information in spreadsheets. This project brings common business questions into one interface: what is selling, how revenue is changing, which products may need replenishment, and what the historical data suggests about staffing and budgets. Forecasts and plans are shown with their assumptions and validation limits.

## Objectives

- Summarize sales, customers, products, sellers, and geography.
- Compare forecasting methods using chronological out-of-sample evidence.
- Explain LightGBM estimates with SHAP when LightGBM is selected.
- Accept a user's sales CSV and calculate inventory, staffing, budget, and report views.
- Make missing, incomplete, and suspicious data visible rather than silently treating it as valid.

## Main features

- Executive overview, filters, sales and customer analytics, customer segmentation and retention, product/seller performance, and geographic analysis.
- Monthly, weekly, or daily revenue aggregation for the Olist forecasting view.
- Forecast model comparison: Naive, Moving Average, Seasonal Naive, Holt-Winters, SARIMA (when enough history and `statsmodels` are available), and LightGBM.
- Upload Business Data with column mapping, a downloadable CSV template, validation, and session-based results.
- Business Planning estimates for revenue, stock reorder targets, estimated reorder costs, staffing workload, and budget allocation.
- AI Business Assistant with an actual-data rule-based fallback, and optional OpenAI responses.
- Markdown and PDF business reports.
- SHAP global and local explanations when LightGBM is the selected model.

## Technology stack

Python, Streamlit, pandas, NumPy, Plotly, scikit-learn, LightGBM, SHAP, statsmodels, ReportLab, and the optional OpenAI Python SDK.

## Project structure

- `app.py` — Streamlit navigation, dashboard, charts, upload flow, and forecast display.
- `src/lightgbm_forecast.py` — aggregation, data quality checks, leakage-safe features, walk-forward model evaluation, selection, and intervals.
- `src/revenue_forecast.py` — compatibility interface for existing forecast callers.
- `src/uploaded_business_data.py` — CSV normalization and inventory, staffing, and budget calculations.
- `src/ai_business_context.py` — aggregate, JSON-safe assistant/report context without row identifiers.
- `src/ai_business_assistant.py` — OpenAI integration and rule-based fallback.
- `src/shap_explainer.py` — LightGBM SHAP summaries and business-friendly feature labels.
- `src/business_report.py` — Markdown and PDF report generation.
- `tests/` — automated tests for forecasting, data handling, planning, assistant context, and reports.
- `Data/Raw/` — Olist CSV source files used by the existing dashboard.

## Installation

Use Python 3.11 or newer in a virtual environment. From the project folder in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the application using the virtual environment's executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Run the dashboard

From the repository root:

```powershell
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Open that address in a browser. The app loads the existing Olist tables from `Data/Raw/`; keep the CSV files in that directory when demonstrating the Olist dashboard.

The first navigation row provides direct access to **Upload Business Data**, **Business Planning**, and **AI Business Assistant**. Upload data to populate the latter two planning pages. Uploaded records and plans are kept in the current Streamlit session.

## CSV input requirements

The minimum upload has a date column and a numeric revenue column. Optional columns can enable more calculations:

| Column | Enables |
|---|---|
| Product or SKU | Product-level demand and inventory tables |
| Quantity / units sold | Demand and reorder estimates |
| Current stock | Suggested reorder quantity |
| Row cost / expense | Rough gross amount and historical reorder cost estimate |
| Order ID | Unique order counts for staffing estimates |
| Status | Consistent exclusion of `cancelled` and `canceled` rows |

The upload accepts ordinary numeric values and common English-formatted values such as `$1,234.50` and `(25.00)` for a negative amount. Ambiguous decimal-comma formats should be converted to a clear numeric format before upload. Duplicate rows are reported where the forecasting source permits, but are not automatically deleted because repeated rows may be valid transactions. Valid negative revenue, such as refunds, is retained.

Dates that cannot be parsed, missing/non-numeric revenue, boundary periods that appear incomplete, periods with no source rows, canceled-only periods, and unusual spikes are surfaced. A period with no source rows is unknown; it is not silently set to zero. A fully represented period containing only canceled transactions is recorded as zero revenue because those transactions are excluded. Partial boundary periods are excluded from fitting when detected. If there is an interior gap, evaluation uses the latest contiguous observed segment and warns that earlier history was omitted. Transaction dates alone cannot prove that the source export is complete; check the source-system coverage.

## Forecasting methodology

The forecasting tools aggregate revenue by calendar month, Monday-based week, or day. Monthly remains available. Feature engineering uses only observations before each prediction: revenue lags 1, 2, 3, 6, and 12; shifted rolling 3- and 6-period averages and standard deviation; time index; month, quarter, and seasonal sine/cosine values. Recursive multi-step predictions use prior predictions for later steps, never future actual revenue.

Models are evaluated on comparable expanding-window chronological forecast origins. At each origin, models train on the past and predict the following horizon. Random splitting is not used. Selection uses pooled validation WAPE (sum of absolute error divided by sum of absolute actual revenue); when total absolute actual revenue is zero, WAPE is undefined and selection falls back to MAE. MAE, RMSE, R², and WAPE are reported. R² can be negative, meaning the predictions performed worse than predicting the validation-set average.

The dashboard does not label a forecast reliable solely because a model returned a result. Its validation-supported status requires at least three origins, non-negative R², and better primary validation performance than the Naive model. Otherwise, it displays a warning. SARIMA is omitted when the series is too short for a comparable evaluation. Empirical 80% uncertainty intervals are displayed only when each forecast step has at least eight walk-forward residuals; these intervals are not guarantees. SHAP is displayed only when LightGBM wins validation-based model selection. SHAP describes patterns in the fitted model and does not establish causation.

## AI Business Assistant configuration

Without credentials, the assistant uses a rule-based fallback based on calculated aggregate context. OpenAI mode is optional. Set the key in the same PowerShell session before starting Streamlit:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"  # optional; use a model enabled for your account
streamlit run app.py
```

Alternatively, add `OPENAI_API_KEY` and optional `OPENAI_MODEL` to `.streamlit/secrets.toml`. Never commit the secrets file or paste an API key into source code. The application sends aggregate metrics and the question to OpenAI, not uploaded row-level records or order/customer identifiers. If the service call fails, the assistant falls back to the rules mode.

## Reports

In **Business Planning**, select **Generate Business Performance Report** and use the Markdown or PDF download. Reports are assembled from current session context and include available revenue, selected forecast and validation metrics, inventory, staffing, budget, and risks. A section is marked unavailable when its required fields were not supplied. Review source values and assumptions before presenting or acting on the estimates.

## Testing and development checks

Run the automated test suite from the repository root:

```powershell
python -m pytest -q
python -m compileall -q app.py src
git diff --check
```

Use Streamlit's `AppTest` for UI smoke checks or start the app with `streamlit run app.py` for a manual demonstration. The project tests cover chronological validation, feature leakage, missing and invalid data, cancellations, zero and negative revenue, horizons, selection, upload planning, assistant context, and report output.

## Demo checklist

1. Start the app and show the Executive Overview and existing analytics tabs.
2. Open **Forecasting** and explain model comparison, data quality warnings, and validation reliability.
3. Open **Upload Business Data**, download the template, then upload a CSV with a date and revenue plus optional product, quantity, stock, cost, order ID, and status columns.
4. Review upload warnings and forecast output, then open **Business Planning** for reorder, staffing, and budget assumptions.
5. Ask a data-backed question in **AI Business Assistant** and generate the Markdown and PDF reports.

Add screenshots to a `Screenshots/` directory if you want them embedded in a presentation or README; screenshots are not generated by the application.

## Known limitations

- Forecast validity depends on the history, source completeness, and business changes; the Olist history is short for some seasonal horizons and has an incomplete latest period.
- A date range cannot prove that every source transaction was exported. Validate completeness with the system that produced the CSV.
- Daily/weekly options work only when enough contiguous periods exist; monthly remains the primary business planning unit.
- Reorder and staffing results are estimates based on historical rows and editable assumptions, not procurement or payroll recommendations.
- Cost-based profit and remaining-budget calculations require correctly mapped cost data and may not include overhead, tax, returns, or all expense categories.
- The application does not connect to suppliers, point-of-sale systems, accounting platforms, or workforce software.
- The OpenAI feature requires user-provided credentials, network access, and an enabled model; the deterministic rule-based fallback remains available without it.
- This repository has not been audited for production deployment, security hardening, or multi-user persistence.

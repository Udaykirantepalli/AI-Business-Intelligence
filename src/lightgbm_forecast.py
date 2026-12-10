"""Leakage-safe aggregation, walk-forward comparison, and forecasting tools."""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "year", "month", "quarter", "time_index", "lag_1", "lag_2", "lag_3",
    "lag_6", "lag_12", "roll3", "roll6", "std3", "season_sin", "season_cos",
]
FREQUENCIES = {"D": ("D", 7), "daily": ("D", 7),
               "W": ("W-MON", 52), "weekly": ("W-MON", 52),
               "M": ("MS", 12), "MS": ("MS", 12), "monthly": ("MS", 12)}
CANCELLED_STATUSES = {"cancelled", "canceled"}


def _frequency(value):
    key = str(value or "M").strip()
    if key not in FREQUENCIES:
        raise ValueError("frequency must be daily/D, weekly/W, or monthly/M")
    return FREQUENCIES[key]


def _period_start(dates, frequency):
    if frequency == "D":
        return dates.dt.floor("D")
    if frequency == "W-MON":
        return dates.dt.to_period("W-SUN").dt.start_time
    return dates.dt.to_period("M").dt.to_timestamp()


def _quality_summary(raw, date_col, revenue_col, status_col, valid, period_data,
                     frequency, cancelled_rows):
    input_count = int(raw.attrs.get("input_rows", len(raw)))
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    amounts = pd.to_numeric(raw[revenue_col], errors="coerce")
    if status_col and status_col in raw:
        cancelled = raw[status_col].astype("string").str.strip().str.lower().isin(CANCELLED_STATUSES)
        not_cancelled = ~cancelled
    else:
        cancelled = pd.Series(False, index=raw.index)
        not_cancelled = pd.Series(True, index=raw.index)
    use = not_cancelled & dates.notna() & amounts.notna() & np.isfinite(amounts.fillna(0))
    valid_amounts = amounts[use]
    duplicate_rows = int(raw.attrs.get("exact_duplicate_rows_reported_not_removed", raw.duplicated().sum()))
    periods = period_data["Month"] if "Month" in period_data else pd.Series(dtype="datetime64[ns]")
    complete = len(period_data)
    start_partial = end_partial = False
    source_dates = dates[dates.notna()]
    cancelled_dates = pd.to_datetime(raw.attrs.get("cancelled_dates", []), errors="coerce")
    cancelled_dates = pd.Series(cancelled_dates).dropna()
    if len(cancelled_dates):
        source_dates = pd.concat([source_dates.reset_index(drop=True), cancelled_dates], ignore_index=True)
    source_min = raw.attrs.get("source_min_date", source_dates.min() if len(source_dates) else None)
    source_max = raw.attrs.get("source_max_date", source_dates.max() if len(source_dates) else None)
    if source_min is not None and source_max is not None and pd.notna(source_min) and pd.notna(source_max):
        start = pd.Timestamp(source_min)
        end = pd.Timestamp(source_max)
        if frequency == "MS":
            start_partial = start.day != 1
            # A day-1 timestamp may be a monthly-period label, not a transaction cutoff.
            end_partial = end.day != end.days_in_month and end.day != 1
        elif frequency == "W-MON":
            start_partial = start.weekday() != 0
            end_partial = end.weekday() != 6
        elif frequency == "D":
            # Intraday transaction times do not establish daily coverage.
            start_partial = end_partial = False
        else:
            start_partial = end_partial = False
    observed_period_data = period_data.dropna(subset=["Revenue"]).reset_index(drop=True)
    values = observed_period_data["Revenue"].astype(float) if complete else pd.Series(dtype=float)
    spikes = []
    if len(values) >= 8:
        median = float(values.median())
        mad = float((values - median).abs().median())
        q1, q3 = values.quantile([.25, .75]).tolist()
        robust_scale = max(1.4826 * mad, (q3 - q1) / 1.349,
                           max(1.0, abs(median) * .05))
        scores = (values - median) / robust_scale
        for i in np.flatnonzero(scores.abs().to_numpy() > 6.0):
            spikes.append({"period": str(observed_period_data.iloc[i]["Month"].date()),
                           "revenue": float(values.iloc[i]),
                           "robust_z": float(scores.iloc[i])})
    return {
        "input_rows": input_count,
        "valid_rows": int(use.sum()),
        "missing_or_invalid_dates": int(dates.isna().sum() + raw.attrs.get("invalid_date_rows", 0)),
        "missing_or_invalid_revenue": int((not_cancelled & (amounts.isna() | ~np.isfinite(amounts.fillna(0)))).sum() + raw.attrs.get("invalid_revenue_rows", 0)),
        "cancelled_rows_excluded": int(cancelled_rows + raw.attrs.get("cancelled_rows_excluded", 0)),
        "negative_revenue_rows_retained": int((use & amounts.lt(0)).sum()),
        "exact_duplicate_rows_reported_not_removed": duplicate_rows,
        "periods": complete,
        "missing_periods_filled_with_zero": 0,
        "unobserved_periods": period_data.attrs.get("unobserved_periods", []),
        "cancelled_only_periods": period_data.attrs.get("cancelled_only_periods", []),
        "invalid_revenue_periods": period_data.attrs.get("invalid_revenue_periods", []),
        "low_coverage_boundary_periods": period_data.attrs.get("low_coverage_boundary_periods", []),
        "incomplete_periods_excluded": period_data.attrs.get("incomplete_periods_excluded", []),
        "partial_start_period_possible": bool(start_partial),
        "partial_end_period_possible": bool(end_partial),
        "unusual_spikes": spikes,
        "frequency": frequency,
        "notes": ["Exact duplicate rows are counted but retained because repeated rows may be legitimate transactions.",
                  "Periods with no usable transactions are left unknown, not assumed to be zero.",
                  "Boundary completeness is inferred from transaction dates and should be checked against source-system coverage."]
    }


def prepare_revenue_series(data, date_col="order_purchase_timestamp", revenue_col="payment_value",
                           frequency="M", status_col=None, return_quality=False):
    """Aggregate transaction values to daily, Monday-weekly, or calendar-month periods.

    Invalid dates and non-numeric/missing revenues cannot be placed in a period and
    are reported. Negative amounts and duplicate transaction rows are retained.
    Cancelled/canceled orders are excluded when a status column is present.
    """
    freq, _ = _frequency(frequency)
    empty = pd.DataFrame(columns=["Month", "Revenue"])
    if data is None or data.empty:
        quality = {"input_rows": 0, "valid_rows": 0, "missing_or_invalid_dates": 0,
                   "missing_or_invalid_revenue": 0, "cancelled_rows_excluded": 0,
                   "negative_revenue_rows_retained": 0,
                   "exact_duplicate_rows_reported_not_removed": 0, "periods": 0,
                   "missing_periods_filled_with_zero": 0, "unobserved_periods": [],
                   "cancelled_only_periods": [], "invalid_revenue_periods": [],
                   "low_coverage_boundary_periods": [], "incomplete_periods_excluded": [], "partial_start_period_possible": False,
                   "partial_end_period_possible": False, "unusual_spikes": [], "frequency": freq,
                   "notes": ["No input rows were supplied."]}
        return (empty, quality) if return_quality else empty
    if date_col not in data.columns or revenue_col not in data.columns:
        raise ValueError(f"Required forecasting columns are missing: {date_col!r}, {revenue_col!r}.")
    raw = data.copy()
    if status_col is None:
        status_col = next((col for col in ("order_status", "status") if col in raw.columns), None)
    if status_col and status_col not in raw.columns:
        status_col = None
    statuses = (raw[status_col].astype("string").str.strip().str.lower()
                if status_col else pd.Series("", index=raw.index, dtype="string"))
    cancelled = statuses.isin(CANCELLED_STATUSES)
    cancelled_rows = int(cancelled.sum())
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    amounts = pd.to_numeric(raw[revenue_col], errors="coerce")
    valid_mask = (~cancelled) & dates.notna() & amounts.notna() & np.isfinite(amounts.fillna(0))
    valid = pd.DataFrame({"_date": dates[valid_mask], "Revenue": amounts[valid_mask]})
    if valid.empty:
        quality = _quality_summary(raw, date_col, revenue_col, status_col, valid,
                                   empty, freq, cancelled_rows)
        result = pd.DataFrame(columns=["Month", "Revenue"])
        return (result, quality) if return_quality else result
    valid["Month"] = _period_start(valid["_date"], freq)
    monthly = valid.groupby("Month", as_index=False)["Revenue"].sum()
    source_dates = dates[dates.notna()]
    cancelled_dates = pd.to_datetime(raw.attrs.get("cancelled_dates", []), errors="coerce")
    cancelled_dates = pd.Series(cancelled_dates).dropna()
    if len(cancelled_dates):
        source_dates = pd.concat([source_dates.reset_index(drop=True), cancelled_dates], ignore_index=True)
    invalid_revenue_dates = pd.to_datetime(raw.attrs.get("invalid_revenue_dates", []), errors="coerce")
    invalid_revenue_dates = pd.Series(invalid_revenue_dates).dropna()
    if len(invalid_revenue_dates):
        source_dates = pd.concat([source_dates.reset_index(drop=True), invalid_revenue_dates], ignore_index=True)
    source_start = pd.Timestamp(raw.attrs.get("source_min_date", source_dates.min() if len(source_dates) else monthly["Month"].min()))
    source_end = pd.Timestamp(raw.attrs.get("source_max_date", source_dates.max() if len(source_dates) else monthly["Month"].max()))
    period_start = _period_start(pd.Series([source_start]), freq).iloc[0]
    period_end = _period_start(pd.Series([source_end]), freq).iloc[0]
    date_index = pd.date_range(period_start, period_end, freq=freq)
    invalid_revenue = (~cancelled) & (amounts.isna() | ~np.isfinite(amounts.fillna(0)))
    period_rows = pd.DataFrame({"Month": _period_start(dates, freq), "_cancelled": cancelled,
                                "_invalid_revenue": invalid_revenue,
                                "_has_date": dates.notna()}).loc[dates.notna()]
    if len(cancelled_dates):
        canceled_period_rows = pd.DataFrame({"Month": _period_start(cancelled_dates, freq),
                                             "_cancelled": True, "_invalid_revenue": False,
                                             "_has_date": True})
        period_rows = pd.concat([period_rows, canceled_period_rows], ignore_index=True)
    if len(invalid_revenue_dates):
        invalid_period_rows = pd.DataFrame({"Month": _period_start(invalid_revenue_dates, freq),
                                            "_cancelled": False, "_invalid_revenue": True,
                                            "_has_date": True})
        period_rows = pd.concat([period_rows, invalid_period_rows], ignore_index=True)
    source_counts = period_rows.groupby("Month").size().reindex(date_index, fill_value=0)
    cancelled_counts = period_rows.groupby("Month")["_cancelled"].sum().reindex(date_index, fill_value=0)
    invalid_counts = period_rows.groupby("Month")["_invalid_revenue"].sum().reindex(date_index, fill_value=0)
    cancelled_only = (source_counts > 0) & (cancelled_counts == source_counts)
    result = monthly.set_index("Month").reindex(date_index).rename_axis("Month").reset_index()
    result["Revenue"] = pd.to_numeric(result["Revenue"], errors="coerce")
    result["Observed Revenue"] = result["Revenue"]
    result["Revenue"] = result["Revenue"].where(source_counts.to_numpy() > 0, np.nan)
    result.loc[cancelled_only.to_numpy(), "Revenue"] = 0.0
    result.loc[cancelled_only.to_numpy(), "Observed Revenue"] = 0.0
    result.loc[invalid_counts.to_numpy() > 0, "Revenue"] = np.nan
    cancelled_only_periods = [str(d.date()) for d in date_index[cancelled_only.to_numpy()]]
    unobserved_periods = [str(d.date()) for d in date_index[(source_counts == 0).to_numpy()]]
    invalid_revenue_periods = [str(d.date()) for d in date_index[(invalid_counts > 0).to_numpy()]]
    partial_start = partial_end = False
    if freq == "MS":
        partial_start = source_start.day != 1
        partial_end = source_end.day != source_end.days_in_month and source_end.day != 1
    elif freq == "W-MON":
        partial_start = source_start.weekday() != 0
        partial_end = source_end.weekday() != 6
    # A very small order count at the end of a long transaction series often
    # signals a truncated export. It is flagged and excluded from fitting, but
    # its observed amount remains visible for review. This is a screening rule,
    # not proof that the business period is incomplete.
    low_coverage_boundary = []
    for pos in range(len(date_index) - 1, -1, -1):
        prior = source_counts.iloc[max(0, pos - 6):pos]
        baseline = float(prior.median()) if len(prior) else 0.0
        if baseline < 10 or float(source_counts.iloc[pos]) >= max(1.0, baseline * 0.25):
            break
        low_coverage_boundary.append(pos)
    low_coverage_periods = [str(date_index[i].date()) for i in reversed(low_coverage_boundary)]
    for pos in low_coverage_boundary:
        result.loc[pos, "Revenue"] = np.nan
    incomplete = []
    if partial_start and len(result):
        result.loc[0, "Revenue"] = np.nan
        incomplete.append(str(result.loc[0, "Month"].date()))
    if partial_end and len(result):
        end_pos = len(result) - 1
        result.loc[end_pos, "Revenue"] = np.nan
        end_period = str(result.loc[end_pos, "Month"].date())
        if end_period not in incomplete:
            incomplete.append(end_period)
    result.attrs["observed_periods"] = int((source_counts > 0).sum())
    result.attrs["unobserved_periods"] = unobserved_periods
    result.attrs["cancelled_only_periods"] = cancelled_only_periods
    result.attrs["invalid_revenue_periods"] = invalid_revenue_periods
    result.attrs["low_coverage_boundary_periods"] = low_coverage_periods
    result.attrs["incomplete_periods_excluded"] = incomplete
    quality = _quality_summary(raw, date_col, revenue_col, status_col, valid,
                               result, freq, cancelled_rows)
    if return_quality:
        return result, quality
    return result


def prepare_monthly_revenue(data, date_col="order_purchase_timestamp", revenue_col="payment_value",
                            status_col=None, return_quality=False):
    """Backward-compatible monthly aggregation wrapper."""
    return prepare_revenue_series(data, date_col, revenue_col, "M", status_col, return_quality)


def _row(history, date, i, season=12):
    h = np.asarray(history, dtype=float)
    month = int(date.month)
    values = {f"lag_{lag}": float(h[-lag]) if len(h) >= lag else np.nan
              for lag in (1, 2, 3, 6, 12)}
    tail3, tail6 = h[-3:], h[-6:]
    phase = (date.weekday() / 7 if season == 7 else
             (month - 1) / 12 if season == 12 else (i % season) / season)
    return {
        "year": int(date.year), "month": month, "quarter": int(date.quarter),
        "time_index": int(i), **values,
        "roll3": float(tail3.mean()) if len(tail3) else np.nan,
        "roll6": float(tail6.mean()) if len(tail6) else np.nan,
        "std3": float(tail3.std(ddof=1)) if len(tail3) > 1 else 0.0,
        "season_sin": float(np.sin(2 * np.pi * phase)),
        "season_cos": float(np.cos(2 * np.pi * phase)),
    }


def create_time_features(monthly, seasonal_period=12):
    """Create predictors for each period from its past only (never its target)."""
    if monthly is None or monthly.empty:
        return pd.DataFrame(columns=["Month", "Revenue", *FEATURES])
    if not {"Month", "Revenue"}.issubset(monthly.columns):
        raise ValueError("monthly data must contain Month and Revenue columns")
    d = monthly[["Month", "Revenue"]].copy()
    d["Month"] = pd.to_datetime(d["Month"], errors="coerce")
    d["Revenue"] = pd.to_numeric(d["Revenue"], errors="coerce")
    d = d.dropna().sort_values("Month").reset_index(drop=True)
    rows = [_row(d["Revenue"].iloc[:i], row.Month, i, seasonal_period)
            for i, row in d.iterrows()]
    return pd.concat([d, pd.DataFrame(rows, index=d.index)], axis=1)


def _score(name, actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("actual and predicted values must have equal non-zero length")
    denom = float(np.abs(actual).sum())
    wape = float(np.abs(actual - predicted).sum() / denom * 100) if denom > 0 else np.nan
    r2 = float(r2_score(actual, predicted)) if len(actual) > 1 and np.ptp(actual) > 0 else np.nan
    return {"Model": name, "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))), "R²": r2,
            "WAPE (%)": wape}


def _origins(n, horizon, min_train, max_origins=8):
    end = n - horizon
    if end < min_train:
        return []
    candidates = np.arange(min_train, end + 1)
    if len(candidates) > max_origins:
        candidates = np.unique(np.linspace(candidates[0], candidates[-1], max_origins).round().astype(int))
    return candidates.tolist()


def _lightgbm_predict(history, dates, frequency, season):
    from lightgbm import LGBMRegressor
    prior_offset = (pd.offsets.MonthBegin(1) if frequency == "MS" else
                    pd.Timedelta(days=7) if frequency == "W-MON" else pd.Timedelta(days=1))
    train = pd.DataFrame({"Month": pd.date_range(end=dates[0] - prior_offset,
                                                   periods=len(history), freq=frequency),
                          "Revenue": history})
    features = create_time_features(train, season).dropna(subset=FEATURES)
    if len(features) < 5:
        raise ValueError("too few leakage-safe feature rows")
    model = LGBMRegressor(n_estimators=80, learning_rate=.04, num_leaves=7,
                          max_depth=3, min_child_samples=2, reg_lambda=1.0,
                          random_state=42, verbosity=-1, n_jobs=1)
    model.fit(features[FEATURES], features["Revenue"])
    h = list(map(float, history))
    predictions = []
    for step, date in enumerate(dates):
        row = pd.DataFrame([_row(h, date, len(h), season)])[FEATURES]
        pred = float(model.predict(row)[0])
        predictions.append(pred)
        h.append(pred)
    return np.asarray(predictions), model, features[FEATURES]


def _holt_winters(history, horizon, season):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    seasonal = "add" if len(history) >= 2 * season + 2 else None
    fit = ExponentialSmoothing(np.asarray(history, dtype=float),
        trend="add" if len(history) >= 8 else None,
        seasonal=seasonal, seasonal_periods=(season if seasonal else None),
        initialization_method="estimated").fit(optimized=True, use_brute=False)
    return np.asarray(fit.forecast(horizon), dtype=float), fit


def _sarima(history, horizon, season):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(np.asarray(history, dtype=float), order=(1, 1, 1),
                        seasonal_order=(1, 1, 0, season),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=80)
        values = fit.forecast(horizon)
    return np.asarray(values, dtype=float), fit


def _predict_model(name, history, dates, frequency, season):
    y = np.asarray(history, dtype=float)
    horizon = len(dates)
    if name == "Naive":
        return np.repeat(y[-1], horizon), None, pd.DataFrame()
    if name == "Moving Average":
        return np.repeat(y[-min(3, len(y)):].mean(), horizon), None, pd.DataFrame()
    if name == "Seasonal Naive":
        values = list(y)
        out = []
        for _ in range(horizon):
            pred = values[-season]
            out.append(pred)
            values.append(pred)
        return np.asarray(out), None, pd.DataFrame()
    if name == "Holt-Winters":
        pred, fitted = _holt_winters(y, horizon, season)
        return pred, fitted, pd.DataFrame()
    if name == "SARIMA":
        pred, fitted = _sarima(y, horizon, season)
        return pred, fitted, pd.DataFrame()
    if name == "LightGBM":
        pred, fitted, x = _lightgbm_predict(y, dates, frequency, season)
        return pred, fitted, x
    raise ValueError(f"Unknown model: {name}")


def _future_dates(last_date, periods, freq):
    if freq == "MS":
        start = pd.Timestamp(last_date) + pd.offsets.MonthBegin(1)
    else:
        start = pd.Timestamp(last_date) + pd.tseries.frequencies.to_offset(freq)
    return pd.date_range(start=start, periods=int(periods), freq=freq)


def evaluate_and_forecast(monthly, periods=3, frequency="M", max_origins=8, quality=None):
    """Compare forecasts using expanding-window, chronological walk-forward tests.

    Model selection uses pooled out-of-sample WAPE (MAE if WAPE is undefined).
    The final selected model is refit on all available history only after scoring.
    """
    if not isinstance(periods, (int, np.integer)) or int(periods) < 1:
        raise ValueError("periods must be a positive integer")
    freq, season = _frequency(frequency)
    if monthly is None or monthly.empty:
        return {"monthly": pd.DataFrame(columns=["Month", "Revenue"]),
                "metrics": pd.DataFrame(columns=["Model", "MAE", "RMSE", "R²", "WAPE (%)"]),
                "validation_predictions": pd.DataFrame(), "holdout": pd.DataFrame(),
                "selected_future": pd.DataFrame(), "baseline_future": pd.DataFrame(),
                "lightgbm_future": pd.DataFrame(), "model": None, "X_train": pd.DataFrame(),
                "best_model": None, "reliability": "insufficient data",
                "reliable": False, "warning": "No valid observations are available for forecasting.",
                "origins": [], "intervals_available": False, "quality": quality}
    if not {"Month", "Revenue"}.issubset(monthly.columns):
        raise ValueError("forecast data must contain Month and Revenue columns")
    d = monthly[["Month", "Revenue"]].copy()
    d["Month"] = pd.to_datetime(d["Month"], errors="coerce")
    d["Revenue"] = pd.to_numeric(d["Revenue"], errors="coerce")
    d = d.dropna(subset=["Month"]).sort_values("Month").reset_index(drop=True)
    d = d.groupby("Month", as_index=False)["Revenue"].agg(lambda values: values.sum(min_count=1))
    d = d[np.isfinite(d["Revenue"].to_numpy(float)) | d["Revenue"].isna()].reset_index(drop=True)
    if d.empty:
        return evaluate_and_forecast(None, periods, frequency, max_origins, quality)
    d["Month"] = _period_start(d["Month"], freq)
    d = d.groupby("Month", as_index=False)["Revenue"].agg(lambda values: values.sum(min_count=1))
    complete_index = pd.date_range(d["Month"].min(), d["Month"].max(), freq=freq)
    d = (d.set_index("Month").reindex(complete_index)
         .rename_axis("Month").reset_index())
    # Drop unobserved leading/trailing periods. For interior data gaps, use only
    # the contiguous suffix after the most recent gap; never invent zero sales.
    observed = d["Revenue"].notna().to_numpy()
    if not observed.any():
        empty_result = evaluate_and_forecast(None, periods, frequency, max_origins, quality)
        empty_result["warning"] = "No observed revenue periods are available; missing periods are not treated as zero."
        return empty_result
    start = int(np.flatnonzero(observed)[0])
    end = int(np.flatnonzero(observed)[-1]) + 1
    trimmed = d.iloc[start:end].reset_index(drop=True)
    missing_inside = np.flatnonzero(trimmed["Revenue"].isna().to_numpy())
    data_warnings = []
    if quality:
        if quality.get("incomplete_periods_excluded"):
            data_warnings.append("Incomplete boundary period(s) were excluded from model fitting: " + ", ".join(quality["incomplete_periods_excluded"]) + ".")
        if quality.get("cancelled_only_periods"):
            data_warnings.append("Cancelled-only period(s) were identified; canceled revenue is excluded: " + ", ".join(quality["cancelled_only_periods"]) + ".")
        if quality.get("unobserved_periods"):
            data_warnings.append("Periods with no source rows were left unknown instead of being assigned zero revenue: " + ", ".join(quality["unobserved_periods"]) + ".")
        if quality.get("low_coverage_boundary_periods"):
            data_warnings.append("A sharp drop in boundary transaction counts was flagged as possible export truncation; those periods are shown as actual observations but excluded from fitting: " + ", ".join(quality["low_coverage_boundary_periods"]) + ".")
    if len(missing_inside):
        last_gap = int(missing_inside[-1])
        later = trimmed.iloc[last_gap + 1:].dropna(subset=["Revenue"]).reset_index(drop=True)
        data_warnings.append("An unobserved period interrupted the series; earlier history was excluded rather than treating the gap as zero.")
        trimmed = later
    d = trimmed
    if d.empty:
        empty_result = evaluate_and_forecast(None, periods, frequency, max_origins, quality)
        empty_result["warning"] = "No contiguous observed revenue history remains after incomplete and unobserved periods were excluded."
        return empty_result
    n = len(d)
    y = d["Revenue"].to_numpy(float)
    minimum = {"Naive": 3, "Moving Average": 3, "Holt-Winters": 8}
    if n >= season + 1:
        minimum["Seasonal Naive"] = season + 1
    sarima_min = max(2 * season + 6, 60)
    statsmodels_available = True
    if n >= sarima_min + int(periods) + 2:
        try:
            import statsmodels  # noqa: F401
            minimum["SARIMA"] = sarima_min
        except ImportError:
            statsmodels_available = False
    else:
        try:
            import statsmodels  # noqa: F401
        except ImportError:
            statsmodels_available = False
    if n >= 18:
        try:
            import lightgbm  # noqa: F401
            minimum["LightGBM"] = 18
        except ImportError:
            pass
    min_train = max(minimum.values()) if minimum else 3
    origins = _origins(n, int(periods), min_train, max_origins)
    predictions = []
    failed = {}
    for origin in origins:
        train_y = y[:origin]
        dates = d["Month"].iloc[origin:origin + int(periods)].to_list()
        actual = y[origin:origin + int(periods)]
        for name in minimum:
            try:
                forecast, _, _ = _predict_model(name, train_y, dates, freq, season)
                for step, (date, a, p) in enumerate(zip(dates, actual, forecast), start=1):
                    predictions.append({"Origin": d["Month"].iloc[origin - 1], "Month": date,
                                        "Horizon step": step, "Model": name,
                                        "Actual": float(a), "Predicted": float(p)})
            except Exception as exc:
                failed.setdefault(name, str(exc))
    validation = pd.DataFrame(predictions, columns=["Origin", "Month", "Horizon step", "Model", "Actual", "Predicted"])
    metrics_rows = []
    if not validation.empty:
        for name in minimum:
            subset = validation[validation["Model"] == name]
            if len(subset) == len(origins) * int(periods):
                row = _score(name, subset["Actual"], subset["Predicted"])
                row["Validation origins"] = len(origins)
                row["Forecast periods"] = len(subset)
                metrics_rows.append(row)
    metrics = pd.DataFrame(metrics_rows, columns=["Model", "MAE", "RMSE", "R²", "WAPE (%)",
                                                  "Validation origins", "Forecast periods"])
    if not metrics.empty:
        metrics = metrics.sort_values(["WAPE (%)", "MAE"], na_position="last").reset_index(drop=True)
        valid_wape = metrics["WAPE (%)"].notna().any()
        selected_name = (metrics.sort_values(["WAPE (%)", "MAE"], na_position="last").iloc[0]["Model"]
                         if valid_wape else metrics.sort_values("MAE").iloc[0]["Model"])
    else:
        selected_name = "Naive"
    warning_messages = list(dict.fromkeys(data_warnings))
    if len(origins) < 3:
        warning_messages.append(f"Only {len(origins)} walk-forward validation origin(s) are available; more history is needed to assess reliability.")
    if failed:
        warning_messages.extend(f"{name} was unavailable in validation: {message}" for name, message in failed.items())
    if "SARIMA" not in minimum:
        warning_messages.append(
            "SARIMA is unavailable because statsmodels is not installed." if not statsmodels_available else
            f"SARIMA is omitted because this series needs at least {sarima_min + int(periods) + 2} observations for a comparable walk-forward test."
        )
    if "LightGBM" not in minimum:
        warning_messages.append("LightGBM requires at least 18 observations and the LightGBM package.")
    if metrics.empty:
        warning_messages.append("No candidate model completed comparable walk-forward validation; showing a naive forecast as an unvalidated reference.")
    selected_metrics = metrics[metrics["Model"] == selected_name]
    naive_metrics = metrics[metrics["Model"] == "Naive"]
    reliable = False
    reliability = "insufficient validation"
    if len(selected_metrics):
        selected_row = selected_metrics.iloc[0]
        naive_row = naive_metrics.iloc[0] if len(naive_metrics) else None
        beats_naive = bool(naive_row is not None and (
            selected_row["WAPE (%)"] < naive_row["WAPE (%)"] if pd.notna(selected_row["WAPE (%)"]) and pd.notna(naive_row["WAPE (%)"])
            else selected_row["MAE"] < naive_row["MAE"]))
        reliable = bool(len(origins) >= 3 and pd.notna(selected_row["R²"])
                        and selected_row["R²"] >= 0 and beats_naive)
        reliability = "validation-supported (monitor as new actuals arrive)" if reliable else "not demonstrated by validation"
        if pd.isna(selected_row["R²"]):
            warning_messages.append("The selected model's walk-forward R² is undefined because the validation actuals do not vary; reliability cannot be established from R².")
        elif selected_row["R²"] < 0:
            warning_messages.append(f"The selected model's walk-forward R² is {selected_row['R²']:.3f}; it does not explain variation better than the mean baseline on this validation set.")
        if selected_name == "Naive":
            warning_messages.append("No candidate outperformed the Naive reference on the primary validation metric.")
        elif not beats_naive:
            warning_messages.append("The selected model does not outperform the Naive model on the primary validation metric.")
    final_dates = _future_dates(d["Month"].iloc[-1], int(periods), freq)
    final_pred = None
    final_model = None
    x_train = pd.DataFrame()
    try:
        final_pred, final_model, x_train = _predict_model(selected_name, y, final_dates, freq, season)
    except Exception as exc:
        warning_messages.append(f"Could not refit {selected_name} on full history; using a naive reference forecast ({exc}).")
        selected_name = "Naive"
        final_pred = np.repeat(y[-1], int(periods))
        final_model = None
        x_train = pd.DataFrame()
        reliable = False
        reliability = "not demonstrated by validation"
    future = pd.DataFrame({"Month": final_dates, "Revenue": final_pred})
    intervals_available = False
    if not validation.empty and len(origins) >= 8:
        errors = validation.loc[validation["Model"] == selected_name].copy()
        errors["Residual"] = errors["Actual"] - errors["Predicted"]
        low, high = [], []
        for step in range(1, int(periods) + 1):
            sample = errors.loc[errors["Horizon step"] == step, "Residual"].dropna()
            if len(sample) < 8:
                low.append(np.nan); high.append(np.nan)
            else:
                low.append(float(sample.quantile(.10))); high.append(float(sample.quantile(.90)))
        if np.isfinite(low).all() and np.isfinite(high).all():
            future["Lower 80% interval"] = future["Revenue"] + np.asarray(low)
            future["Upper 80% interval"] = future["Revenue"] + np.asarray(high)
            intervals_available = True
    holdout = pd.DataFrame()
    if origins:
        last_origin = max(origins)
        holdout = validation[validation["Origin"] == d["Month"].iloc[last_origin - 1]].pivot(
            index=["Month", "Horizon step", "Actual"], columns="Model", values="Predicted").reset_index()
        holdout.columns.name = None
    selected_holdout = validation[validation["Model"] == selected_name]
    residuals = selected_holdout["Actual"] - selected_holdout["Predicted"] if not selected_holdout.empty else pd.Series(dtype=float)
    residual_by_horizon = selected_holdout.groupby("Horizon step").apply(
        lambda x: (x["Actual"] - x["Predicted"]).tolist(), include_groups=False
    ).to_dict() if not selected_holdout.empty else {}
    best_model = selected_name
    # Retain prior keys for callers that still display separate legacy forecasts.
    baseline_future = pd.DataFrame({"Month": final_dates, "Revenue": np.repeat(y[-1], int(periods))})
    lightgbm_future = future.copy() if selected_name == "LightGBM" else pd.DataFrame()
    return {"monthly": d, "metrics": metrics, "validation_predictions": validation,
            "holdout": holdout, "selected_future": future, "baseline_future": baseline_future,
            "lightgbm_future": lightgbm_future, "model": final_model if selected_name == "LightGBM" else None,
            "X_train": x_train if selected_name == "LightGBM" else pd.DataFrame(),
            "best_model": best_model, "reliability": reliability, "reliable": reliable,
            "warning": " ".join(dict.fromkeys(warning_messages)) if warning_messages else None,
            "origins": origins, "intervals_available": intervals_available,
            "validation_residuals": residuals.to_list(), "residuals_by_horizon": residual_by_horizon,
            "quality": quality, "frequency": freq, "seasonal_period": season,
            "failed_models": failed, "selection_metric": "WAPE (%)" if not metrics.empty and metrics["WAPE (%)"].notna().any() else "MAE"}


def supported_horizons(n):
    """Monthly forecast horizons with at least three 18+ month validation origins."""
    return ([3] if n >= 23 else []) + ([6] if n >= 26 else []) + ([12] if n >= 32 else [])


def supported_period_horizons(n, frequency):
    """Return horizon choices for daily, weekly, and monthly series."""
    freq, season = _frequency(frequency)
    if freq == "MS":
        return supported_horizons(n)
    min_train = max(18, season + 1)
    return [h for h in ((7, 14, 30) if freq == "D" else (4, 8, 13))
            if n - h - min_train + 1 >= 3]

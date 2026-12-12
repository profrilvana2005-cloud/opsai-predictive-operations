"""
Time-series forecasting of daily order volume and daily SLA-breach rate.

Candidates (compared on a 28-day hold-out):
  * Seasonal naive  - same weekday last week (baseline every model must beat)
  * Moving average  - mean of the last 28 days
  * Holt-Winters    - exponential smoothing, damped additive trend + weekly seasonality
The best model per series is refit on all history and projects 30 days ahead
with 80% / 95% prediction intervals from the hold-out residuals.
"""
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import ARTIFACTS

HORIZON, HOLDOUT = 30, 28


def _fc_seasonal_naive(y, h):
    last = y.iloc[-7:].values
    return np.tile(last, int(np.ceil(h / 7)))[:h]


def _fc_moving_avg(y, h):
    return np.repeat(y.iloc[-28:].mean(), h)


def _fc_holt_winters(y, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                 seasonal_periods=7, initialization_method="estimated").fit()
    return np.asarray(m.forecast(h))


METHODS = {"Seasonal naive": _fc_seasonal_naive, "Moving average (28d)": _fc_moving_avg,
           "Holt-Winters": _fc_holt_winters}


def _metrics(actual, pred):
    err = actual - pred
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err) / np.clip(np.abs(actual), 1e-9, None)) * 100)}


def forecast_series(y: pd.Series, name: str, clip=(0, None)) -> dict:
    train, test = y.iloc[:-HOLDOUT], y.iloc[-HOLDOUT:]
    comp, preds = {}, {}
    for mname, fn in METHODS.items():
        p = np.clip(fn(train, HOLDOUT), clip[0], clip[1])
        comp[mname] = _metrics(test.values, p)
        preds[mname] = p
    best = min(comp, key=lambda k: comp[k]["MAE"])
    resid_sd = float(np.std(test.values - preds[best]))
    fut = np.clip(METHODS[best](y, HORIZON), clip[0], clip[1])
    fut_idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    widen = np.sqrt(np.arange(1, HORIZON + 1) / 7).clip(1, None)  # uncertainty grows with horizon
    lo80, hi80 = fut - 1.28 * resid_sd * widen, fut + 1.28 * resid_sd * widen
    lo95, hi95 = fut - 1.96 * resid_sd * widen, fut + 1.96 * resid_sd * widen
    r = lambda a: np.clip(a, clip[0], clip[1]).round(4).tolist()
    return {
        "name": name, "best_model": best, "comparison": comp,
        "history": {"date": y.index[-120:].strftime("%Y-%m-%d").tolist(), "y": y.iloc[-120:].round(4).tolist()},
        "holdout": {"date": test.index.strftime("%Y-%m-%d").tolist(), "actual": test.round(4).tolist(),
                    "pred": {k: np.asarray(v).round(4).tolist() for k, v in preds.items()}},
        "forecast": {"date": fut_idx.strftime("%Y-%m-%d").tolist(), "y": r(fut),
                     "lo80": r(lo80), "hi80": r(hi80), "lo95": r(lo95), "hi95": r(hi95)},
    }


def run(df: pd.DataFrame) -> dict:
    daily = df.groupby("order_date").agg(orders=("order_id", "count"),
                                         delay_rate=("is_delayed", "mean")).asfreq("D")
    daily["orders"] = daily["orders"].fillna(0)
    daily["delay_rate"] = daily["delay_rate"].interpolate()
    out = {
        "orders": forecast_series(daily["orders"].astype(float), "Daily order volume"),
        "delay_rate": forecast_series(daily["delay_rate"].rolling(7, min_periods=1).mean(),
                                      "SLA breach rate (7-day avg)", clip=(0, 1)),
    }
    o, d = out["orders"]["forecast"]["y"], out["delay_rate"]["forecast"]["y"]
    out["expected_delayed_orders_next_30d"] = round(float(np.sum(np.array(o) * np.array(d))), 0)
    out["expected_orders_next_30d"] = round(float(np.sum(o)), 0)
    (ARTIFACTS / "forecast.json").write_text(json.dumps(out))
    print(f"Forecast: orders -> {out['orders']['best_model']}, delay rate -> {out['delay_rate']['best_model']}")
    return out

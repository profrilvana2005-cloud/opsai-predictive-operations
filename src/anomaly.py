"""
Anomaly detection for unusual operational behaviour - two complementary layers.

1. ORDER level  - Isolation Forest (unsupervised, multivariate) finds orders whose
                  combination of cost, value, processing and delivery is unusual.
                  Each flagged order gets a human-readable reason from robust z-scores.
2. DAILY level  - KPI monitoring per warehouse-day and company-day. A robust
                  z-score against the PREVIOUS 28 days (median / MAD) flags sudden
                  shifts in delay rate, processing time, downtime and cost ratio.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import ARTIFACTS, RANDOM_STATE

ORDER_FEATURES = ["value_ratio_to_category", "processing_time_hrs", "machine_downtime_min",
                  "cost_ratio", "queue_length", "resource_utilization", "delivery_time_hrs"]
FEATURE_LABELS = {
    "value_ratio_to_category": "Order value vs typical for category",
    "processing_time_hrs": "Processing time", "machine_downtime_min": "Machine downtime",
    "cost_ratio": "Expense / revenue ratio", "queue_length": "Queue length",
    "resource_utilization": "Resource utilization", "delivery_time_hrs": "Delivery time",
}
DAILY_METRICS = {"delay_rate": "SLA breach rate", "processing": "Avg processing time",
                 "downtime": "Avg machine downtime", "cost_ratio": "Expense/revenue ratio",
                 "orders": "Order volume"}


def _order_matrix(df, cat_median):
    X = pd.DataFrame(index=df.index)
    X["value_ratio_to_category"] = np.log((df["order_value"] / df["order_quantity"].clip(lower=1))
                                          / df["product_category"].map(cat_median))
    X["processing_time_hrs"] = df["processing_time_hrs"]
    X["machine_downtime_min"] = df["machine_downtime_min"]
    X["cost_ratio"] = df["expense"] / df["revenue"].clip(lower=1)
    X["queue_length"] = df["queue_length"]
    X["resource_utilization"] = df["resource_utilization"]
    X["delivery_time_hrs"] = df["delivery_time_hrs"]
    return X


class OrderAnomalyDetector:
    def fit(self, df):
        vpi = df["order_value"] / df["order_quantity"].clip(lower=1)
        self.cat_median = vpi.groupby(df["product_category"]).median().to_dict()
        X = _order_matrix(df, self.cat_median)
        self.med = X.median()
        self.mad = (X - self.med).abs().median().replace(0, 1e-6) * 1.4826
        self.iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=RANDOM_STATE).fit(X)
        s = -self.iso.score_samples(X)
        self.score_p99 = float(np.quantile(s, 0.99))
        return self

    def score(self, df):
        X = _order_matrix(df, self.cat_median)
        raw = -self.iso.score_samples(X)
        flag = self.iso.predict(X) == -1
        z = (X - self.med) / self.mad
        reasons = []
        for i in range(len(X)):
            zi = z.iloc[i]
            top = zi.abs().sort_values(ascending=False)
            r = [f"{FEATURE_LABELS[f]} {'high' if zi[f] > 0 else 'low'} (z={zi[f]:.1f})"
                 for f in top.index[:2] if abs(zi[f]) > 3]
            reasons.append("; ".join(r) if r else "Unusual combination of features")
        return raw, flag, reasons


def _robust_flags(series: pd.Series, window=28, thr=5.0):
    """One-sided robust z-score vs the previous `window` days (only 'worse' is flagged)."""
    med = series.shift(1).rolling(window, min_periods=14).median()
    mad = (series.shift(1) - med).abs().rolling(window, min_periods=14).median() * 1.4826
    z = (series - med) / mad.replace(0, np.nan)
    return z, z > thr


THRESH = {"downtime": 8.0, "cost_ratio": 9.0, "processing": 6.0, "orders": 6.0}


def _sustained_shift(company: pd.DataFrame, recent=14, base=56, thr=4.0):
    """Binomial z-test: SLA-breach rate of the last `recent` days vs the `base` days before them.
    Detects SUSTAINED shifts (the advanced-challenge type of problem) rather than one-day noise."""
    delayed = (company["delay_rate"] * company["orders"]).fillna(0)
    n = company["orders"].fillna(0)
    n_r, d_r = n.rolling(recent).sum(), delayed.rolling(recent).sum()
    n_b = n.shift(recent).rolling(base).sum()
    d_b = delayed.shift(recent).rolling(base).sum()
    p_r, p_b = d_r / n_r, d_b / n_b
    z = (p_r - p_b) / np.sqrt(p_b * (1 - p_b) / n_r)
    return z, z > thr


def run(df: pd.DataFrame) -> dict:
    det = OrderAnomalyDetector().fit(df)
    joblib.dump(det, ARTIFACTS / "anomaly_detector.joblib")
    raw, flag, reasons = det.score(df)
    df = df.assign(anomaly_score=raw, is_anomaly=flag.astype(int), anomaly_reason=reasons)
    an = df[df["is_anomaly"] == 1].sort_values("anomaly_score", ascending=False)
    cols = ["order_id", "order_timestamp", "warehouse", "product_category", "order_value",
            "processing_time_hrs", "machine_downtime_min", "expense", "delivery_time_hrs",
            "anomaly_score", "anomaly_reason"]
    top = an[cols].head(150).copy()
    top["order_timestamp"] = top["order_timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    top = top.round(2)

    # ---- daily KPI monitoring (company level + per warehouse) ------------
    def daily_frame(g):
        return g.groupby("order_date").agg(
            orders=("order_id", "count"), delay_rate=("is_delayed", "mean"),
            processing=("processing_time_hrs", "mean"), downtime=("machine_downtime_min", "mean"),
            cost=("expense", "sum"), rev=("revenue", "sum")).assign(
            cost_ratio=lambda x: x["cost"] / x["rev"]).asfreq("D")

    events = []
    company = daily_frame(df)
    series_out = {"date": company.index.strftime("%Y-%m-%d").tolist()}
    for m, label in DAILY_METRICS.items():
        if m == "delay_rate":
            z, f = _sustained_shift(company)
        else:
            z, f = _robust_flags(company[m], thr=THRESH.get(m, 5.0))
        series_out[m] = company[m].round(4).fillna(0).tolist()
        series_out[m + "_flag"] = f.fillna(False).astype(int).tolist()
        for d in company.index[f.fillna(False)]:
            events.append({"date": d.strftime("%Y-%m-%d"), "scope": "Company", "metric": label,
                           "value": round(float(company.loc[d, m]), 3), "z": round(float(z.loc[d]), 1)})
    for wh, g in df.groupby("warehouse"):
        wd = daily_frame(g)
        for m in ["downtime", "cost_ratio", "processing"]:
            z, f = _robust_flags(wd[m], thr=THRESH[m])
            for d in wd.index[f.fillna(False)]:
                events.append({"date": d.strftime("%Y-%m-%d"), "scope": wh, "metric": DAILY_METRICS[m],
                               "value": round(float(wd.loc[d, m]), 3), "z": round(float(z.loc[d]), 1)})
    ev = pd.DataFrame(events).sort_values(["date", "scope"]) if events else pd.DataFrame()

    out = {
        "n_order_anomalies": int(flag.sum()),
        "order_anomaly_rate": float(flag.mean()),
        "by_warehouse": an["warehouse"].value_counts().to_dict(),
        "by_category": an["product_category"].value_counts().to_dict(),
        "top_anomalies": top.to_dict("records"),
        "scatter": {"processing": df["processing_time_hrs"].round(2).tolist()[::3],
                    "cost_ratio": (df["expense"] / df["revenue"]).round(3).tolist()[::3],
                    "flag": df["is_anomaly"].tolist()[::3]},
        "daily": series_out,
        "events": ev.to_dict("records") if len(ev) else [],
    }
    (ARTIFACTS / "anomalies.json").write_text(json.dumps(out, default=str))
    print(f"Anomaly detection: {out['n_order_anomalies']} order anomalies, {len(out['events'])} daily events")
    return out

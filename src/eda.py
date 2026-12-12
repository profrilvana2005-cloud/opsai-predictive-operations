"""Exploratory data analysis: summary stats, distributions, correlations, trends."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ARTIFACTS, FIGURES


def run(df: pd.DataFrame) -> dict:
    out = {}
    out["n_records"] = int(len(df))
    out["kpis"] = {
        "sla_breach_rate": float(df["is_delayed"].mean()),
        "avg_delivery_hrs": float(df["delivery_time_hrs"].mean()),
        "avg_processing_hrs": float(df["processing_time_hrs"].mean()),
        "avg_utilization": float(df["resource_utilization"].mean()),
        "total_revenue": float(df["revenue"].sum()),
        "total_expense": float(df["expense"].sum()),
        "total_profit": float(df["profit"].sum()),
        "delay_penalties": float(df["delay_penalty"].sum()),
    }
    num_cols = ["order_quantity", "order_value", "staff_on_shift", "resource_utilization",
                "machine_downtime_min", "queue_length", "supplier_lead_time_hrs",
                "processing_time_hrs", "transit_time_hrs", "delivery_time_hrs", "delay_hrs", "expense"]
    out["summary"] = df[num_cols].describe().T.round(2).reset_index().rename(columns={"index": "feature"}).to_dict("records")

    # Delay rate by segment
    seg = {}
    for c in ["priority", "warehouse", "supplier", "carrier", "region", "channel", "product_category"]:
        g = df.groupby(c)["is_delayed"].agg(["mean", "count"]).reset_index()
        seg[c] = {"labels": g[c].tolist(), "rate": g["mean"].round(4).tolist(), "count": g["count"].tolist()}
    out["delay_by_segment"] = seg

    # Correlation with target and among numeric features
    corr_cols = ["is_delayed", "queue_length", "resource_utilization", "staff_on_shift",
                 "machine_downtime_min", "supplier_lead_time_hrs", "backorder", "order_quantity",
                 "order_value", "promo_active", "processing_time_hrs", "delivery_time_hrs"]
    cm = df[corr_cols].corr().round(3)
    out["correlation"] = {"cols": corr_cols, "matrix": cm.values.tolist()}

    # Daily trend
    daily = df.groupby("order_date").agg(
        orders=("order_id", "count"), delay_rate=("is_delayed", "mean"),
        utilization=("resource_utilization", "mean"), processing=("processing_time_hrs", "mean"),
        revenue=("revenue", "sum"), expense=("expense", "sum")).reset_index()
    daily["delay_rate_7d"] = daily["delay_rate"].rolling(14, min_periods=7).mean()  # 14-day smoothing
    daily["utilization_7d"] = daily["utilization"].rolling(14, min_periods=7).mean()
    out["daily"] = {
        "date": daily["order_date"].dt.strftime("%Y-%m-%d").tolist(),
        "orders": daily["orders"].tolist(),
        "delay_rate": daily["delay_rate"].round(4).tolist(),
        "delay_rate_7d": daily["delay_rate_7d"].round(4).astype(object).where(daily["delay_rate_7d"].notna(), None).tolist(),
        "utilization_7d": daily["utilization_7d"].round(2).astype(object).where(daily["utilization_7d"].notna(), None).tolist(),
        "processing": daily["processing"].round(2).tolist(),
        "revenue": daily["revenue"].round(0).tolist(),
        "expense": daily["expense"].round(0).tolist(),
    }
    # Distributions (histogram bins)
    hists = {}
    for c in ["delivery_time_hrs", "processing_time_hrs", "resource_utilization", "supplier_lead_time_hrs"]:
        v = df[c].clip(upper=df[c].quantile(0.995))
        counts, edges = np.histogram(v, bins=40)
        hists[c] = {"x": ((edges[:-1] + edges[1:]) / 2).round(2).tolist(), "y": counts.tolist()}
    out["histograms"] = hists

    # Hour x weekday heatmap of delay rate
    hm = df.pivot_table(index="day_of_week", columns="hour", values="is_delayed", aggfunc="mean")
    out["heatmap"] = {"z": hm.round(3).fillna(0).values.tolist(), "hours": hm.columns.tolist(),
                      "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]}

    # static figures for the written report
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(daily["order_date"], daily["delay_rate_7d"] * 100, color="#c0392b", label="SLA breach % (14d)")
    ax2 = ax.twinx()
    ax2.plot(daily["order_date"], daily["utilization_7d"], color="#2c7fb8", alpha=0.7, label="Utilization % (14d)")
    ax.set_ylabel("SLA breach %"); ax2.set_ylabel("Utilization %")
    ax.set_title("Delays rise in May 2026 while utilization stays flat")
    fig.tight_layout(); fig.savefig(FIGURES / "trend_delay_vs_utilization.png", dpi=120); plt.close(fig)

    (ARTIFACTS / "eda.json").write_text(json.dumps(out))
    print("EDA done")
    return out

"""
Recommendation engine driven by predictive outputs.

For one order:
  1. Predict P(SLA breach) with the best model and assign a risk tier
  2. Explain the score with SHAP (top drivers)
  3. Generate candidate corrective actions linked to the drivers
  4. SIMULATE each action with the model (what-if re-scoring) and keep the
     ones that measurably reduce risk, ranked by risk reduction
So every recommendation carries its own evidence: the driver it addresses and
the predicted improvement.
"""
import json
import joblib
import numpy as np
import pandas as pd

from .config import ARTIFACTS, SLA_HOURS
from .explainability import Explainer

ALT_SUPPLIER = {"Electronics": ["SUP-1", "SUP-3"], "Industrial": ["SUP-3", "SUP-4"],
                "Apparel": ["SUP-2", "SUP-5"], "Home": ["SUP-2", "SUP-4"], "Grocery": ["SUP-5", "SUP-1"]}


def risk_tier(p, thr):
    if p >= max(0.7, thr + 0.25):
        return "Critical"
    if p >= thr:
        return "High"
    if p >= thr * 0.5:
        return "Medium"
    return "Low"


class Recommender:
    def __init__(self, df: pd.DataFrame | None = None):
        bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        self.pipe, self.meta = bundle["pipeline"], bundle["meta"]
        self.features, self.thr = self.meta["features"], self.meta["threshold"]
        ctx_path = ARTIFACTS / "recommender_context.joblib"
        if df is not None:
            self.ctx = self._build_context(df)
            joblib.dump(self.ctx, ctx_path)
        else:
            self.ctx = joblib.load(ctx_path)
        self.explainer = Explainer(self.pipe, self.ctx["background"])

    @staticmethod
    def _build_context(df):
        last = df[df["order_date"] >= df["order_date"].max() - pd.Timedelta(days=7)]
        return {
            "background": df[joblib.load(ARTIFACTS / "best_model.joblib")["meta"]["features"]].sample(300, random_state=3),
            "supplier_lead_median": last.groupby("supplier")["supplier_lead_time_hrs"].median().to_dict(),
            "supplier_backorder_rate": last.groupby("supplier")["backorder"].mean().to_dict(),
            "wh_recent_delay": last.groupby("warehouse")["wh_delay_rate_7d"].last().to_dict(),
            "sup_recent_delay": last.groupby("supplier")["supplier_delay_rate_7d"].last().to_dict(),
            "wh_queue_median": last.groupby("warehouse")["queue_length"].median().to_dict(),
            "wh_downtime_median": last.groupby("warehouse")["machine_downtime_min"].median().to_dict(),
            "overall_delay": float(df["is_delayed"].mean()),
        }

    # ------------------------------------------------------------------ helpers
    def build_row(self, order: dict) -> pd.DataFrame:
        o = dict(order)
        ts = pd.to_datetime(o.pop("order_timestamp", None) or pd.Timestamp.now())
        o.setdefault("promo_active", 0)
        o["hour"], o["day_of_week"], o["month"] = ts.hour, ts.dayofweek, ts.month
        o["is_weekend"] = int(ts.dayofweek >= 5)
        o["sla_hours"] = SLA_HOURS[o["priority"]]
        o["orders_per_staff"] = o["queue_length"] / max(1, o["staff_on_shift"])
        o["value_per_item"] = o["order_value"] / max(1, o["order_quantity"])
        o.setdefault("wh_delay_rate_7d", self.ctx["wh_recent_delay"].get(o["warehouse"], self.ctx["overall_delay"]))
        o.setdefault("supplier_delay_rate_7d", self.ctx["sup_recent_delay"].get(o["supplier"], self.ctx["overall_delay"]))
        return pd.DataFrame([o])[self.features]

    def _p(self, row):
        return float(self.pipe.predict_proba(row)[:, 1][0])

    def _refresh(self, r):
        r["orders_per_staff"] = r["queue_length"] / r["staff_on_shift"].clip(lower=1)
        r["sla_hours"] = r["priority"].map(SLA_HOURS)
        return r

    def candidate_actions(self, row: pd.DataFrame):
        o = row.iloc[0]
        acts = []
        if o["backorder"] == 1:
            r = row.copy(); r["backorder"] = 0
            acts.append(("Fulfil from alternate stock or split the shipment (ship available items now)",
                         "Item is on back-order, so delivery waits for the supplier", r))
        alt = [s for s in ALT_SUPPLIER.get(o["product_category"], []) if s != o["supplier"]]
        for s in alt:
            r = row.copy(); r["supplier"] = s
            r["supplier_lead_time_hrs"] = self.ctx["supplier_lead_median"].get(s, o["supplier_lead_time_hrs"])
            r["supplier_delay_rate_7d"] = self.ctx["sup_recent_delay"].get(s, o["supplier_delay_rate_7d"])
            why = (f"{o['supplier']} lead time {o['supplier_lead_time_hrs']:.0f}h vs {s} typical "
                   f"{self.ctx['supplier_lead_median'].get(s, 0):.0f}h")
            if o["backorder"] == 1:
                # expected risk: the alternative supplier may ALSO be out of stock
                bo = float(self.ctx["supplier_backorder_rate"].get(s, 0.3))
                r0, r1 = r.copy(), r.copy()
                r0["backorder"], r1["backorder"] = 0, 1
                acts.append((f"Source from alternative supplier {s}", why + f" (its back-order rate {bo:.0%})",
                             [(r0, 1 - bo), (r1, bo)]))
            else:
                acts.append((f"Source from alternative supplier {s}", why, r))
        if o["carrier"] != "Carrier-X":
            r = row.copy(); r["carrier"] = "Carrier-X"
            acts.append(("Switch to the fastest carrier (Carrier-X)", f"{o['carrier']} has slower transit", r))
        for w in [w for w in self.ctx["wh_queue_median"] if w != o["warehouse"]]:
            r = row.copy(); r["warehouse"] = w
            r["queue_length"] = self.ctx["wh_queue_median"][w]
            r["machine_downtime_min"] = self.ctx["wh_downtime_median"][w]
            r["wh_delay_rate_7d"] = self.ctx["wh_recent_delay"].get(w, o["wh_delay_rate_7d"])
            acts.append((f"Route fulfilment to {w}",
                         f"{o['warehouse']} queue {o['queue_length']:.0f}, downtime {o['machine_downtime_min']:.0f} min", self._refresh(r)))
        if o["resource_utilization"] > 80 or o["orders_per_staff"] > 0.8:
            r = row.copy(); r["staff_on_shift"] = o["staff_on_shift"] + 4
            r["resource_utilization"] = max(50, o["resource_utilization"] - 8)
            acts.append(("Add 4 staff to the shift (overtime / cross-training)",
                         f"Utilisation {o['resource_utilization']:.0f}% and {o['orders_per_staff']:.2f} orders per staff", self._refresh(r)))
        if o["machine_downtime_min"] > 60:
            r = row.copy(); r["machine_downtime_min"] = 15
            acts.append(("Prioritise maintenance on the packing / sorting line",
                         f"Machine downtime {o['machine_downtime_min']:.0f} min today", r))
        return acts

    # ------------------------------------------------------------------ main API
    def recommend(self, order: dict) -> dict:
        row = self.build_row(order)
        p = self._p(row)
        drivers = self.explainer.explain_one(row, top_k=6)
        recs = []
        for action, reason, r in self.candidate_actions(row):
            if isinstance(r, list):   # probability-weighted scenarios
                p2 = sum(w * self._p(x[self.features]) for x, w in r)
            else:
                p2 = self._p(r[self.features])
            if p - p2 >= 0.01:
                recs.append({"action": action, "why": reason, "new_probability": round(p2, 4),
                             "risk_reduction_pp": round((p - p2) * 100, 1)})
        recs.sort(key=lambda x: -x["risk_reduction_pp"])
        # keep one warehouse/supplier alternative each (the best) to avoid near-duplicates
        seen, final = set(), []
        for rcm in recs:
            key = "route" if rcm["action"].startswith("Route") else ("source" if rcm["action"].startswith("Source") else rcm["action"])
            if key not in seen:
                seen.add(key); final.append(rcm)
        tier = risk_tier(p, self.thr)
        if tier == "Low":
            summary = "Low risk - process normally." + (
                f" Optional improvement: {final[0]['action']} (-{final[0]['risk_reduction_pp']} pp)." if final else "")
        elif final:
            summary = f"{tier} risk. Best action: {final[0]['action']} (-{final[0]['risk_reduction_pp']} pp)."
        else:
            summary = f"{tier} risk. No single operational lever reduces risk much; set a realistic customer ETA."
        return {"probability": round(p, 4), "threshold": round(self.thr, 4), "risk_tier": tier,
                "predicted_breach": bool(p >= self.thr), "sla_hours": int(row["sla_hours"].iloc[0]),
                "top_drivers": drivers, "recommendations": final[:4], "summary": summary,
                "model": self.meta["best_model"]}


def run(df: pd.DataFrame) -> dict:
    """Score the most recent week's orders as an 'at-risk queue' for the dashboard."""
    rec = Recommender(df)
    recent = df[df["order_date"] >= df["order_date"].max() - pd.Timedelta(days=6)].copy()
    recent["risk"] = rec.pipe.predict_proba(recent[rec.features])[:, 1]
    top = recent.sort_values("risk", ascending=False).head(25)
    queue = []
    raw_cols = ["region", "warehouse", "channel", "product_category", "priority", "supplier", "carrier",
                "order_quantity", "order_value", "staff_on_shift", "resource_utilization",
                "machine_downtime_min", "queue_length", "supplier_lead_time_hrs", "backorder", "promo_active"]
    for _, r in top.iterrows():
        order = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in raw_cols}
        order["order_timestamp"] = str(r["order_timestamp"])
        res = rec.recommend(order)
        queue.append({"order_id": r["order_id"], "date": str(r["order_date"].date()), "supplier": r["supplier"],
                      "warehouse": r["warehouse"], "priority": r["priority"], "risk": round(float(r["risk"]), 3),
                      "tier": res["risk_tier"], "top_driver": res["top_drivers"][0]["label"],
                      "best_action": res["recommendations"][0]["action"] if res["recommendations"] else "Reset customer ETA",
                      "reduction_pp": res["recommendations"][0]["risk_reduction_pp"] if res["recommendations"] else 0,
                      "actual_breached": int(r["is_delayed"])})
    tiers = recent["risk"].apply(lambda p: risk_tier(p, rec.thr)).value_counts().to_dict()
    out = {"queue": queue, "tier_counts": tiers, "n_recent": int(len(recent)),
           "period": f"{recent['order_date'].min().date()} to {recent['order_date'].max().date()}",
           "by_supplier_risk": recent.groupby("supplier")["risk"].mean().round(3).to_dict()}
    (ARTIFACTS / "recommendations.json").write_text(json.dumps(out, default=str))
    print(f"Recommendations: scored {len(recent)} recent orders")
    return out

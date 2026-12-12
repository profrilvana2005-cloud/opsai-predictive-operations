"""
FastAPI application: Prediction API + interactive dashboard.

    python run_app.py          -> http://127.0.0.1:8000      (dashboard)
                                  http://127.0.0.1:8000/docs (interactive API docs)
"""
import json
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
import re

from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import ARTIFACTS, ROOT
from src.recommender import Recommender

STATIC = ROOT / "app" / "static"

app = FastAPI(
    title="OpsAI - Predictive AI & Anomaly Detection API",
    description=("Predicts the probability that an order breaches its delivery SLA, explains the prediction "
                 "with SHAP, recommends corrective actions (with simulated impact) and checks completed "
                 "orders for anomalies."),
    version="1.0.0",
    docs_url=None,  # served below with local assets so it works offline
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_rec: Optional[Recommender] = None
_anom = None


def rec() -> Recommender:
    global _rec
    if _rec is None:
        _rec = Recommender()
    return _rec


def anom():
    global _anom
    if _anom is None:
        import joblib
        _anom = joblib.load(ARTIFACTS / "anomaly_detector.joblib")
    return _anom


# ------------------------------------------------------------------ schemas
class OrderIn(BaseModel):
    region: Literal["North", "South", "East", "West", "Central"] = "West"
    warehouse: Literal["WH-A", "WH-B", "WH-C"] = "WH-B"
    channel: Literal["Online", "Retail", "B2B"] = "Online"
    product_category: Literal["Electronics", "Apparel", "Home", "Grocery", "Industrial"] = "Electronics"
    priority: Literal["Standard", "Express", "Critical"] = "Standard"
    supplier: Literal["SUP-1", "SUP-2", "SUP-3", "SUP-4", "SUP-5"] = "SUP-3"
    carrier: Literal["Carrier-X", "Carrier-Y", "Carrier-Z"] = "Carrier-Z"
    order_quantity: int = Field(4, ge=1, le=10000)
    order_value: float = Field(900, ge=0)
    staff_on_shift: float = Field(22, ge=1)
    resource_utilization: float = Field(72, ge=0, le=100)
    machine_downtime_min: float = Field(10, ge=0, le=1440)
    queue_length: float = Field(15, ge=0)
    supplier_lead_time_hrs: float = Field(60, ge=0)
    backorder: int = Field(1, ge=0, le=1, description="1 if the item is not in stock and must come from the supplier")
    promo_active: int = Field(0, ge=0, le=1)
    order_timestamp: Optional[str] = Field(None, description="ISO date-time; defaults to now")


class CompletedOrderIn(BaseModel):
    product_category: Literal["Electronics", "Apparel", "Home", "Grocery", "Industrial"] = "Home"
    order_quantity: int = Field(3, ge=1)
    order_value: float = 480
    processing_time_hrs: float = 9
    machine_downtime_min: float = 12
    expense: float = 330
    revenue: Optional[float] = None
    queue_length: float = 14
    resource_utilization: float = 72
    delivery_time_hrs: float = 40


# ------------------------------------------------------------------ pages
@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(openapi_url="/openapi.json", title="OpsAI API docs",
                               swagger_js_url="/static/swagger/swagger-ui-bundle.js",
                               swagger_css_url="/static/swagger/swagger-ui.css",
                               swagger_favicon_url="/static/swagger/swagger-ui.css")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health", tags=["System"])
def health():
    meta = rec().meta
    return {"status": "ok", "model": meta["best_model"], "threshold": meta["threshold"], "kpi": meta["kpi"]}


# ------------------------------------------------------------------ prediction API
@app.post("/api/predict", tags=["Prediction"],
          summary="Predict SLA-breach risk for one order + SHAP explanation + recommended actions")
def predict(order: OrderIn):
    try:
        return rec().recommend(order.model_dump())
    except Exception as e:  # pragma: no cover
        raise HTTPException(400, str(e))


@app.post("/api/predict/batch", tags=["Prediction"], summary="Score many orders at once (risk only)")
def predict_batch(orders: List[OrderIn]):
    r = rec()
    rows = pd.concat([r.build_row(o.model_dump()) for o in orders])
    probs = r.pipe.predict_proba(rows)[:, 1]
    from src.recommender import risk_tier
    return [{"index": i, "probability": round(float(p), 4), "risk_tier": risk_tier(p, r.thr)}
            for i, p in enumerate(probs)]


@app.post("/api/anomaly/check", tags=["Anomaly detection"],
          summary="Check whether a completed order looks anomalous")
def anomaly_check(o: CompletedOrderIn):
    d = o.model_dump()
    d["revenue"] = d["revenue"] or d["order_value"]
    df = pd.DataFrame([d])
    score, flag, reasons = anom().score(df)
    return {"is_anomaly": bool(flag[0]), "anomaly_score": round(float(score[0]), 4),
            "alert_threshold_score": round(anom().score_p99, 4), "reason": reasons[0]}


# ------------------------------------------------------------------ analytics (dashboard data)
def _artifact(name):
    p = ARTIFACTS / name
    if not p.exists():
        raise HTTPException(404, f"{name} not found - run: python train_all.py")
    # NaN/Infinity are not valid JSON -> send them as null
    return Response(re.sub(r"\b(NaN|-?Infinity)\b", "null", p.read_text()), media_type="application/json")


@app.get("/api/analytics/{section}", tags=["Analytics"],
         summary="Dashboard data: eda | models | explainability | anomalies | forecast | root-cause | recommendations | data-quality")
def analytics(section: Literal["eda", "models", "explainability", "anomalies", "forecast",
                               "root-cause", "recommendations", "data-quality"]):
    files = {"eda": "eda.json", "models": "model_comparison.json", "explainability": "explainability.json",
             "anomalies": "anomalies.json", "forecast": "forecast.json", "root-cause": "root_cause.json",
             "recommendations": "recommendations.json", "data-quality": "data_quality.json"}
    return _artifact(files[section])

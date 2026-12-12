"""
Start the dashboard + API on http://127.0.0.1:8000
If the trained models are missing (or were trained with a different library
version), everything is rebuilt automatically first (~2 minutes).
"""
import threading
import time
import webbrowser

import uvicorn

from src.config import ARTIFACTS

REQUIRED = ["best_model.joblib", "anomaly_detector.joblib", "recommender_context.joblib", "eda.json",
            "model_comparison.json", "explainability.json", "anomalies.json", "forecast.json",
            "root_cause.json", "recommendations.json"]


def artifacts_ok() -> bool:
    if not all((ARTIFACTS / f).exists() for f in REQUIRED):
        return False
    try:  # make sure the saved models load with the installed library versions
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from src.recommender import Recommender
            r = Recommender()
            r.recommend({"region": "West", "warehouse": "WH-B", "channel": "Online", "product_category": "Home",
                         "priority": "Standard", "supplier": "SUP-2", "carrier": "Carrier-Y", "order_quantity": 2,
                         "order_value": 200, "staff_on_shift": 22, "resource_utilization": 70,
                         "machine_downtime_min": 10, "queue_length": 10, "supplier_lead_time_hrs": 24,
                         "backorder": 0, "promo_active": 0})
        return True
    except Exception as e:
        print(f"Saved models could not be used ({type(e).__name__}); rebuilding them.")
        return False


if __name__ == "__main__":
    if not artifacts_ok():
        print("Building data, models and reports (first run, ~2 minutes)...")
        import train_all
        train_all.main()
    url = "http://127.0.0.1:8000"
    print(f"\n  Dashboard : {url}\n  API docs  : {url}/docs\n  Press CTRL+C to stop.\n")
    threading.Thread(target=lambda: (time.sleep(2), webbrowser.open(url)), daemon=True).start()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="warning")

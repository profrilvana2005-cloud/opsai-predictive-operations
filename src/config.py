"""Central configuration: paths, constants and the business KPI definition."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_FILE = DATA_RAW / "operations_raw.csv"
CLEAN_FILE = DATA_PROCESSED / "operations_clean.csv"

for p in (DATA_RAW, DATA_PROCESSED, ARTIFACTS, REPORTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Business KPI
# ---------------------------------------------------------------------------
# KPI: "SLA breach" - an order is delivered later than the promised SLA window
# for its priority (Standard 72h, Express 48h, Critical 36h).
# The model predicts P(SLA breach) AT THE TIME THE ORDER IS PLACED, so it can
# only use information that is known at that moment (no leakage).
TARGET = "is_delayed"
SLA_HOURS = {"Standard": 72, "Express": 48, "Critical": 36}

# Columns known at order time -> allowed as model inputs
NUMERIC_FEATURES = [
    "order_quantity", "order_value", "staff_on_shift", "resource_utilization",
    "machine_downtime_min", "queue_length", "supplier_lead_time_hrs",
    "backorder", "promo_active", "hour", "day_of_week", "is_weekend", "month",
    "sla_hours", "orders_per_staff", "value_per_item",
    "wh_delay_rate_7d", "supplier_delay_rate_7d",
]
CATEGORICAL_FEATURES = [
    "region", "warehouse", "channel", "product_category", "priority",
    "supplier", "carrier",
]

# Columns only known AFTER fulfilment -> never used as model inputs (leakage)
LEAKAGE_COLUMNS = [
    "processing_time_hrs", "transit_time_hrs", "delivery_time_hrs",
    "delay_hrs", "expense", "profit", "delay_penalty",
]

# Advanced-challenge window (the period where delays suddenly rise)
INCIDENT_START = "2026-05-15"

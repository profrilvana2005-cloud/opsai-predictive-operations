"""
Data processing pipeline: load -> validate -> clean -> engineer features.
Produces data/processed/operations_clean.csv and artifacts/data_quality.json
"""
import json
import numpy as np
import pandas as pd

from .config import RAW_FILE, CLEAN_FILE, ARTIFACTS

EXPECTED_COLUMNS = [
    "order_id", "order_timestamp", "region", "warehouse", "channel", "product_category",
    "priority", "supplier", "carrier", "order_quantity", "order_value", "staff_on_shift",
    "resource_utilization", "machine_downtime_min", "queue_length", "supplier_lead_time_hrs",
    "backorder", "promo_active", "processing_time_hrs", "transit_time_hrs",
    "delivery_time_hrs", "sla_hours", "delay_hrs", "is_delayed", "revenue", "expense",
]
VALID_RANGES = {
    "order_quantity": (1, 10_000),
    "order_value": (0, 1_000_000),
    "staff_on_shift": (1, 200),
    "resource_utilization": (0, 100),
    "machine_downtime_min": (0, 1440),
    "queue_length": (0, 10_000),
    "supplier_lead_time_hrs": (0, 1000),
}


def validate_schema(df: pd.DataFrame) -> list:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")
    return missing


def clean(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    report["raw_rows"] = int(len(df))
    report["missing_values_before"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}

    # 1. duplicates
    n0 = len(df)
    df = df.drop_duplicates(subset="order_id", keep="first").copy()
    report["duplicates_removed"] = int(n0 - len(df))

    # 2. types
    df["order_timestamp"] = pd.to_datetime(df["order_timestamp"], errors="coerce")
    bad_ts = df["order_timestamp"].isna().sum()
    df = df.dropna(subset=["order_timestamp"])
    report["invalid_timestamps_dropped"] = int(bad_ts)

    # 3. standardise categorical text (e.g. 'NORTH   ' -> 'North')
    cats = ["region", "warehouse", "channel", "product_category", "priority", "supplier", "carrier"]
    fixed = 0
    for c in cats:
        before = df[c].copy()
        df[c] = df[c].astype("string").str.strip()
        if c in ("region", "channel", "product_category", "priority"):
            df[c] = df[c].str.title()
        fixed += int(((before != df[c]) & before.notna()).sum())
    report["categorical_values_standardised"] = fixed

    # 4. range validation
    invalid = {}
    neg_qty = df["order_quantity"] < 0
    invalid["negative_order_quantity_fixed"] = int(neg_qty.sum())
    df.loc[neg_qty, "order_quantity"] = df.loc[neg_qty, "order_quantity"].abs()  # sign-entry error
    for col, (lo, hi) in VALID_RANGES.items():
        bad = (df[col] < lo) | (df[col] > hi)
        if bad.sum():
            invalid[f"{col}_out_of_range_set_to_null"] = int(bad.sum())
            df.loc[bad, col] = np.nan
    report["invalid_values"] = invalid

    # 5. imputation (median within warehouse for numerics, mode for categoricals)
    num_impute = ["staff_on_shift", "resource_utilization", "supplier_lead_time_hrs", "queue_length"]
    for col in num_impute:
        df[col] = df.groupby("warehouse")[col].transform(lambda s: s.fillna(s.median()))
    for col in cats:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    report["missing_values_after"] = int(df.isna().sum().sum())

    # 6. outlier FLAGS (kept, not deleted - the anomaly module investigates them)
    for col in ["processing_time_hrs", "order_value"]:
        logv = np.log1p(df[col].clip(lower=0))  # log scale: values are right-skewed
        q1, q3 = logv.quantile([0.25, 0.75])
        hi = q3 + 2.5 * (q3 - q1)
        df[f"flag_extreme_{col}"] = (logv > hi).astype(int)
    report["extreme_value_flags"] = {
        "processing_time_hrs": int(df["flag_extreme_processing_time_hrs"].sum()),
        "order_value": int(df["flag_extreme_order_value"].sum()),
    }
    return df.sort_values("order_timestamp").reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["order_timestamp"]
    df["order_date"] = ts.dt.normalize()
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = ts.dt.month
    df["orders_per_staff"] = df["queue_length"] / df["staff_on_shift"].clip(lower=1)
    df["value_per_item"] = df["order_value"] / df["order_quantity"].clip(lower=1)
    df["profit"] = df["revenue"] - df["expense"]
    df["margin_pct"] = df["profit"] / df["revenue"].replace(0, np.nan)

    # Recent-history features: delay rate of the same warehouse / supplier over
    # the previous 7 days, lagged by 3 days so only COMPLETED orders are used
    # (an order placed today cannot know outcomes of orders still in transit).
    for key, name in [("warehouse", "wh_delay_rate_7d"), ("supplier", "supplier_delay_rate_7d")]:
        daily = (df.groupby([key, "order_date"])["is_delayed"].mean()
                 .unstack(key).asfreq("D"))
        roll = daily.shift(3).rolling(7, min_periods=3).mean()
        roll = roll.fillna(df["is_delayed"].mean()).stack().rename(name).reset_index()
        df = df.merge(roll, on=["order_date", key], how="left")
        df[name] = df[name].fillna(df["is_delayed"].mean())
    return df


def run() -> pd.DataFrame:
    report = {}
    raw = pd.read_csv(RAW_FILE)
    validate_schema(raw)
    df = clean(raw, report)
    df = engineer_features(df)
    report["clean_rows"] = int(len(df))
    report["date_range"] = [str(df["order_timestamp"].min().date()), str(df["order_timestamp"].max().date())]
    report["kpi_sla_breach_rate"] = round(float(df["is_delayed"].mean()), 4)
    df.to_csv(CLEAN_FILE, index=False)
    (ARTIFACTS / "data_quality.json").write_text(json.dumps(report, indent=2))
    print(f"Pipeline: {report['raw_rows']:,} raw -> {report['clean_rows']:,} clean rows")
    return df


def load_clean() -> pd.DataFrame:
    return pd.read_csv(CLEAN_FILE, parse_dates=["order_timestamp", "order_date"])


if __name__ == "__main__":
    run()

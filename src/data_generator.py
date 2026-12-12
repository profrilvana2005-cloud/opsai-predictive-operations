"""
Synthetic but realistic operational dataset generator.

Creates ~16,000 order records (Jan 2025 - Jun 2026) with:
  * real cause-and-effect structure (queues, staffing, downtime, supplier
    lead times, carriers and priorities all drive delivery time)
  * real-world data-quality problems (missing values, duplicates, typos,
    impossible values) so the cleaning pipeline has work to do
  * injected anomalies (machine breakdowns, billing errors, system glitches)
  * the ADVANCED CHALLENGE scenario: from 15 May 2026 delays rise sharply
    while resource utilisation stays normal. The TRUE cause (known only to
    this generator) is a capacity problem at supplier SUP-3: longer lead
    times and more back-orders. At the same time a marketing promotion runs,
    which is CORRELATED with the delay spike but has NO causal effect.
    The root-cause module must discover this from data alone.
"""
import numpy as np
import pandas as pd

from .config import RAW_FILE, RANDOM_STATE, SLA_HOURS, INCIDENT_START

REGIONS = ["North", "South", "East", "West", "Central"]
WAREHOUSES = ["WH-A", "WH-B", "WH-C"]
CHANNELS = ["Online", "Retail", "B2B"]
CATEGORIES = ["Electronics", "Apparel", "Home", "Grocery", "Industrial"]
CARRIERS = ["Carrier-X", "Carrier-Y", "Carrier-Z"]
CAT_SUPPLIERS = {
    "Electronics": ["SUP-1", "SUP-3"],
    "Industrial": ["SUP-3", "SUP-4"],
    "Apparel": ["SUP-2", "SUP-5"],
    "Home": ["SUP-2", "SUP-4"],
    "Grocery": ["SUP-5", "SUP-1"],
}
SUP_LEAD = {"SUP-1": 30, "SUP-2": 24, "SUP-3": 28, "SUP-4": 38, "SUP-5": 20}
CAT_BASE_PROC = {"Electronics": 10, "Apparel": 6, "Home": 8, "Grocery": 4, "Industrial": 14}
CAT_VALUE = {"Electronics": 420, "Apparel": 85, "Home": 160, "Grocery": 45, "Industrial": 900}
REGION_TRANSIT = {"Central": 8, "North": 14, "South": 16, "East": 12, "West": 18}
CARRIER_FACTOR = {"Carrier-X": 0.9, "Carrier-Y": 1.0, "Carrier-Z": 1.35}
PRIO_PROC = {"Standard": 1.0, "Express": 0.75, "Critical": 0.5}
PRIO_TRANSIT = {"Standard": 1.0, "Express": 0.8, "Critical": 0.6}
PRIO_LEAD = {"Standard": 1.0, "Express": 0.7, "Critical": 0.45}


def generate(seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", "2026-06-30", freq="D")
    incident = pd.Timestamp(INCIDENT_START)

    # ---- warehouse-day operating state --------------------------------
    breakdown_days = set(rng.choice(days[:-60], 6, replace=False))      # WH-B
    billing_error_days = set(rng.choice(days[:-60], 8, replace=False))  # WH-C

    rows = []
    oid = 100000
    for d in days:
        in_incident = d >= incident
        weekday_factor = [1.05, 1.1, 1.1, 1.05, 1.15, 0.75, 0.6][d.dayofweek]
        trend = 1 + 0.12 * (d - days[0]).days / len(days)
        season = 1 + 0.15 * np.sin(2 * np.pi * (d.dayofyear - 300) / 365)
        promo_share = 0.6 if in_incident else 0.08
        volume_boost = 1.2 if in_incident else 1.0
        n = rng.poisson(29 * weekday_factor * trend * season * volume_boost)

        wh_state = {}
        for w in WAREHOUSES:
            staff = rng.normal(22, 2.5)
            if in_incident:
                staff *= 1.2  # management added staff for the promotion
            downtime = max(0, rng.gamma(1.5, 10))
            if w == "WH-B" and d in breakdown_days:
                downtime = rng.uniform(240, 480)
            wh_state[w] = dict(staff=staff, downtime=downtime)

        wh_counts = {w: 0 for w in WAREHOUSES}
        for _ in range(n):
            oid += 1
            ts = d + pd.Timedelta(hours=float(rng.normal(13, 3.5) % 24))
            cat = rng.choice(CATEGORIES, p=[0.22, 0.24, 0.2, 0.2, 0.14])
            sup = rng.choice(CAT_SUPPLIERS[cat], p=[0.5, 0.5])
            promo = int(rng.random() < promo_share)
            ch_p = [0.65, 0.2, 0.15] if promo else [0.42, 0.33, 0.25]
            channel = rng.choice(CHANNELS, p=ch_p)
            priority = rng.choice(["Standard", "Express", "Critical"], p=[0.62, 0.28, 0.10])
            region = rng.choice(REGIONS, p=[0.22, 0.2, 0.2, 0.18, 0.2])
            wh = rng.choice(WAREHOUSES, p=[0.4, 0.35, 0.25])
            carrier = rng.choice(CARRIERS, p=[0.38, 0.4, 0.22])
            qty = max(1, int(rng.lognormal(1.3, 0.6)))
            if channel == "B2B":
                qty *= int(rng.integers(3, 8))
            value = round(qty * CAT_VALUE[cat] * rng.lognormal(0, 0.25) / max(1, qty ** 0.3), 2)

            st = wh_state[wh]
            wh_counts[wh] += 1
            queue = max(0, int(rng.normal(wh_counts[wh] * 0.6 + 4, 3)))
            util = float(np.clip(rng.normal(70 + 0.25 * queue - 0.4 * (st["staff"] - 22), 5), 30, 99))

            # supplier lead time (quoted at order time) and back-order status
            lead = rng.normal(SUP_LEAD[sup], 4)
            bo_prob = {"Electronics": 0.3, "Industrial": 0.35, "Apparel": 0.2, "Home": 0.22, "Grocery": 0.1}[cat]
            if sup == "SUP-3" and in_incident:          # <-- TRUE ROOT CAUSE
                lead += 34
                bo_prob = min(0.85, bo_prob + 0.35)
            backorder = int(rng.random() < bo_prob)

            # ---- fulfilment outcome (after the fact) ------------------
            proc = (CAT_BASE_PROC[cat] + 0.35 * queue + 0.05 * st["downtime"]
                    + max(0, util - 82) * 0.9 - 0.25 * (st["staff"] - 22)
                    + 0.03 * qty + rng.gamma(2, 3)) * PRIO_PROC[priority]
            transit = (REGION_TRANSIT[region] * CARRIER_FACTOR[carrier] * PRIO_TRANSIT[priority]
                       + rng.gamma(2, 4))
            lead_comp = backorder * max(0, lead) * PRIO_LEAD[priority]
            delivery = proc + transit + lead_comp
            sla = SLA_HOURS[priority]
            delay = max(0.0, delivery - sla)

            handling = 3 * qty + 15 + 0.6 * proc
            if wh == "WH-C" and d in billing_error_days:
                handling *= 3.2
            penalty = 0.015 * value * (delay / 24) if delay > 0 else 0.0
            expense = 0.62 * value + handling + penalty

            rows.append(dict(
                order_id=f"ORD-{oid}", order_timestamp=ts, region=region, warehouse=wh,
                channel=channel, product_category=cat, priority=priority, supplier=sup,
                carrier=carrier, order_quantity=qty, order_value=value,
                staff_on_shift=round(st["staff"], 1), resource_utilization=round(util, 1),
                machine_downtime_min=round(st["downtime"], 1), queue_length=queue,
                supplier_lead_time_hrs=round(lead, 1), backorder=backorder, promo_active=promo,
                processing_time_hrs=round(proc, 2), transit_time_hrs=round(transit, 2),
                delivery_time_hrs=round(delivery, 2), sla_hours=sla, delay_hrs=round(delay, 2),
                is_delayed=int(delay > 0), revenue=value, expense=round(expense, 2),
                delay_penalty=round(penalty, 2),
            ))

    df = pd.DataFrame(rows)

    # ---- order-level glitches (true anomalies) -----------------------
    idx = rng.choice(len(df), 40, replace=False)
    df.loc[idx, "processing_time_hrs"] *= 5
    idx = rng.choice(len(df), 20, replace=False)
    df.loc[idx, "order_value"] *= 18
    df["revenue"] = df["order_value"]

    # ---- data-quality problems (to be fixed by the pipeline) ----------
    for col in ["staff_on_shift", "resource_utilization", "supplier_lead_time_hrs", "queue_length", "carrier"]:
        m = rng.random(len(df)) < 0.02
        df.loc[m, col] = np.nan
    m = rng.random(len(df)) < 0.03
    df.loc[m, "region"] = df.loc[m, "region"].str.upper().str.pad(8, side="right")
    idx = rng.choice(len(df), 18, replace=False)
    df.loc[idx, "order_quantity"] = -df.loc[idx, "order_quantity"]
    idx = rng.choice(len(df), 15, replace=False)
    df.loc[idx, "resource_utilization"] = rng.uniform(120, 160, 15).round(1)
    dups = df.sample(150, random_state=seed)
    df = pd.concat([df, dups]).sort_values("order_timestamp").reset_index(drop=True)
    return df


def main():
    df = generate()
    df.to_csv(RAW_FILE, index=False)
    print(f"Generated {len(df):,} raw records -> {RAW_FILE}")
    print(f"Overall SLA breach rate: {df['is_delayed'].mean():.1%}")


if __name__ == "__main__":
    main()

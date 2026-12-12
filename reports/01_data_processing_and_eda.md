# 1. Data Processing & Exploratory Data Analysis

## Dataset
- Records after cleaning: **16,712** (raw: 16,862)
- Period: 2025-01-01 to 2026-06-30
- Grain: one row per customer order, with warehouse-day operating conditions (staffing, utilisation, downtime, queue), supplier and carrier information, revenue and expense.

## Pipeline steps (src/data_pipeline.py)
| Step | What it does | Result |
|---|---|---|
| Schema validation | Checks all required columns exist | passed |
| De-duplication | Removes repeated order IDs | 150 duplicates removed |
| Text standardisation | Trims spaces, fixes case ('NORTH  ' -> 'North') | 502 values fixed |
| Range validation | Negative quantities, utilisation > 100% | 33 invalid values fixed |
| Missing values | Median per warehouse (numeric), mode (categorical) | 1686 -> 0 missing |
| Outlier flags | Extreme values flagged (not deleted) for the anomaly module | 22 flagged |
| Feature engineering | hour, weekday, weekend, month, orders per staff, value per item, 7-day warehouse & supplier delay rates (lagged 3 days to avoid leakage), SLA hours | 9 new features |

## Business KPIs
- SLA breach rate: **13.8%**
- Average delivery time: 42.4 h; average processing time: 15.7 h
- Average resource utilisation: 71.6%
- Revenue 18,904,607; expense 12,305,409; delay penalties 33,684

## Key EDA findings
- SLA breach rate by **priority**: Critical 19.4%, Express 18.9%, Standard 10.7%
- SLA breach rate by **supplier**: SUP-1 12.6%, SUP-2 6.3%, SUP-3 25.1%, SUP-4 25.8%, SUP-5 3.6%
- SLA breach rate by **carrier**: Carrier-X 12.5%, Carrier-Y 13.0%, Carrier-Z 17.8%
- SLA breach rate by **warehouse**: WH-A 13.7%, WH-B 14.1%, WH-C 13.7%
- Strongest correlations with SLA breach: delivery_time_hrs (+0.63), backorder (+0.62), supplier_lead_time_hrs (+0.30), processing_time_hrs (+0.15), order_value (+0.13)
- Delays jump in mid-May 2026 while utilisation stays flat - investigated in report 5.

![trend](figures/trend_delay_vs_utilization.png)

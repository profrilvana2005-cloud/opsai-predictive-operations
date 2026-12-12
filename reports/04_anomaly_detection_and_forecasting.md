# 4a. Anomaly Detection

## Layer 1 - order level (Isolation Forest)
Features: order value relative to its category, processing time, machine downtime, expense/revenue ratio, queue, utilisation, delivery time. Contamination 1%. Each flagged order gets a plain-language reason from robust z-scores.
- Orders flagged: **168** (1.01%)
- By warehouse: {'WH-B': 88, 'WH-A': 55, 'WH-C': 25}

Top examples:
- ORD-106294 (2025-07-30 12:45, WH-B): Machine downtime high (z=23.9); Delivery time high (z=4.6)
- ORD-106353 (2025-08-01 14:16, WH-B): Machine downtime high (z=41.3); Processing time high (z=6.2)
- ORD-111003 (2026-01-09 07:25, WH-B): Machine downtime high (z=37.4); Expense / revenue ratio high (z=6.4)
- ORD-106360 (2025-08-01 12:15, WH-B): Machine downtime high (z=41.3); Processing time high (z=4.5)
- ORD-110976 (2026-01-09 16:12, WH-B): Machine downtime high (z=37.4); Processing time high (z=4.5)
- ORD-106351 (2025-08-01 07:25, WH-B): Machine downtime high (z=41.3); Expense / revenue ratio high (z=5.8)
- ORD-106339 (2025-08-01 10:42, WH-B): Machine downtime high (z=41.3); Delivery time high (z=4.9)
- ORD-110978 (2026-01-09 13:26, WH-B): Machine downtime high (z=37.4); Processing time high (z=4.9)

## Layer 2 - daily KPI monitoring
- Robust z-score of each warehouse-day metric vs the previous 28 days (median / MAD), flagging only 'worse'.
- Sustained-shift test for the SLA-breach rate: last 14 days vs the 56 days before (binomial z-test). This is what detects the advanced-challenge incident.

| Date | Scope | Metric | Value | z |
|---|---|---|---|---|
| 2025-02-12 | Company | Avg machine downtime | 85.777 | 8.3 |
| 2025-02-12 | WH-B | Avg machine downtime | 248.5 | 26.1 |
| 2025-03-03 | WH-B | Expense/revenue ratio | 0.815 | 9.2 |
| 2025-03-04 | WH-C | Expense/revenue ratio | 1.46 | 35.2 |
| 2025-03-30 | WH-A | Expense/revenue ratio | 0.787 | 11.2 |
| 2025-04-06 | WH-C | Expense/revenue ratio | 0.817 | 9.2 |
| 2025-04-26 | WH-C | Expense/revenue ratio | 0.864 | 12.4 |
| 2025-06-15 | WH-B | Expense/revenue ratio | 0.877 | 13.1 |
| 2025-07-13 | WH-C | Expense/revenue ratio | 0.939 | 11.0 |
| 2025-07-30 | Company | Avg machine downtime | 115.554 | 13.8 |
| 2025-07-30 | WH-B | Avg machine downtime | 256.5 | 29.1 |
| 2025-08-01 | Company | Avg machine downtime | 178.397 | 20.3 |
| 2025-08-01 | WH-B | Avg machine downtime | 433.7 | 46.4 |
| 2025-08-01 | WH-B | Avg processing time | 35.298 | 7.2 |
| 2025-08-09 | WH-C | Avg processing time | 37.263 | 8.4 |
| 2025-09-28 | WH-C | Expense/revenue ratio | 0.884 | 10.1 |
| 2025-10-04 | WH-A | Expense/revenue ratio | 0.875 | 9.9 |
| 2025-10-04 | WH-C | Expense/revenue ratio | 0.924 | 14.6 |
| 2025-10-15 | WH-C | Expense/revenue ratio | 0.808 | 11.3 |
| 2025-10-19 | WH-C | Expense/revenue ratio | 0.847 | 11.8 |
| 2025-11-13 | Company | Avg machine downtime | 149.178 | 16.4 |
| 2025-11-13 | WH-B | Avg machine downtime | 354.4 | 49.1 |
| 2025-12-12 | WH-C | Expense/revenue ratio | 0.908 | 14.7 |
| 2025-12-30 | WH-B | Avg machine downtime | 135.0 | 9.4 |
| 2026-01-09 | Company | Avg machine downtime | 140.087 | 18.6 |
| 2026-01-09 | WH-B | Avg machine downtime | 394.0 | 23.4 |
| 2026-01-15 | WH-C | Expense/revenue ratio | 0.941 | 11.1 |
| 2026-01-30 | WH-C | Avg machine downtime | 77.6 | 11.0 |
| 2026-02-22 | Company | Avg machine downtime | 110.7 | 17.0 |
| 2026-02-22 | WH-B | Avg machine downtime | 292.0 | 40.4 |
| 2026-05-22 | Company | SLA breach rate | 0.156 | 4.4 |
| 2026-05-23 | Company | SLA breach rate | 0.045 | 4.6 |
| 2026-05-24 | Company | SLA breach rate | 0.304 | 4.6 |
| 2026-05-25 | Company | SLA breach rate | 0.237 | 4.4 |
| 2026-05-26 | Company | SLA breach rate | 0.27 | 5.2 |
| 2026-05-27 | Company | SLA breach rate | 0.167 | 6.1 |
| 2026-05-28 | Company | SLA breach rate | 0.195 | 6.8 |
| 2026-05-29 | Company | SLA breach rate | 0.292 | 7.0 |
| 2026-05-30 | Company | SLA breach rate | 0.2 | 6.8 |
| 2026-05-31 | Company | SLA breach rate | 0.154 | 6.7 |

# 4b. Time-series Forecasting

## Daily order volume
| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive | 5.3214 | 6.5656 | 17.9% |
| Moving average (28d) | 6.6020 | 8.3327 | 22.4% |
| Holt-Winters **(selected)** | 4.2222 | 5.5608 | 13.4% |

## SLA breach rate (7-day avg)
| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive | 0.0192 | 0.0273 | 10.2% |
| Moving average (28d) | 0.0310 | 0.0358 | 14.5% |
| Holt-Winters **(selected)** | 0.0185 | 0.0231 | 9.5% |

Next 30 days: about **1038 orders**, of which about **221** are expected to breach SLA if nothing changes.

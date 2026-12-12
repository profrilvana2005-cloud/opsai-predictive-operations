# 3. Explainability Report (SHAP)

Model explained: **Gradient Boosting**. Technique: SHAP TreeExplainer (exact Shapley values for tree ensembles), computed on 2,000 test orders. One-hot columns are summed back to their business feature. Permutation importance is used as an independent, model-agnostic cross-check.

## Global drivers of SLA-breach risk
| Rank | Feature | mean abs SHAP |
|---|---|---|
| 1 | Item on back-order | 1.897 |
| 2 | SLA window (hrs) | 0.591 |
| 3 | Order priority | 0.530 |
| 4 | Supplier lead time (hrs) | 0.400 |
| 5 | Delivery region | 0.275 |
| 6 | Carrier | 0.206 |
| 7 | Value per item | 0.206 |
| 8 | Orders per staff | 0.131 |
| 9 | Machine downtime (min) | 0.115 |
| 10 | Supplier recent delay rate | 0.106 |
| 11 | Order value | 0.089 |
| 12 | Hour of day | 0.087 |

Permutation importance (drop in ROC-AUC when a feature is shuffled): Item on back-order (0.326), Supplier lead time (hrs) (0.031), Order priority (0.009), Delivery region (0.009), SLA window (hrs) (0.007), Supplier (0.006)

## How to read this
- **Back-orders and supplier lead time** dominate: when an item is not in stock, delivery waits for the supplier, so lead time decides whether the SLA is met.
- **Priority / SLA window**: tighter SLAs are harder to meet.
- **Carrier and region** set transit time; **queue, staffing, downtime and utilisation** set processing time.
- **Promotion** has almost no effect (mean SHAP per level: 0: +0.005, 1: -0.039).

## Category effects (mean SHAP, positive = raises risk)
- Supplier: SUP-1 -0.04, SUP-2 -0.01, SUP-3 +0.08, SUP-4 -0.03, SUP-5 +0.06
- Carrier: Carrier-X -0.13, Carrier-Y -0.13, Carrier-Z +0.47
- Order priority: Critical +0.79, Express +0.66, Standard -0.43

## Local explanations (individual orders)
**High-risk order** - predicted risk 99.6%, actually breached: yes
  - Item on back-order = 1.0 -> increases risk (+6.05)
  - Supplier lead time (hrs) = 35.5 -> increases risk (+1.16)
  - Delivery region = West -> increases risk (+0.71)
  - Carrier = Carrier-Z -> increases risk (+0.65)
  - Value per item = 613.79 -> increases risk (+0.37)

**Low-risk order** - predicted risk 0.1%, actually breached: no
  - Item on back-order = 0.0 -> reduces risk (-1.13)
  - SLA window (hrs) = 72.0 -> reduces risk (-0.49)
  - Delivery region = Central -> reduces risk (-0.45)
  - Order priority = Standard -> reduces risk (-0.36)
  - Orders per staff = 0.09 -> reduces risk (-0.23)

**Borderline order** - predicted risk 42.1%, actually breached: no
  - Item on back-order = 1.0 -> increases risk (+4.38)
  - Supplier lead time (hrs) = 33.2 -> increases risk (+0.52)
  - Order priority = Standard -> reduces risk (-0.41)
  - SLA window (hrs) = 72.0 -> reduces risk (-0.38)
  - Value per item = 253.27 -> increases risk (+0.28)

![shap](figures/shap_global_importance.png)

![dep](figures/shap_dependence_lead_time.png)

Every API prediction (`POST /api/predict`) returns its own SHAP explanation, so each recommendation can be traced to the drivers behind it.
# 2. Model Comparison & Performance

## KPI being predicted
**Probability that an order breaches its delivery SLA (Standard 72h / Express 48h / Critical 36h), predicted at order time.**

Base rate (share of orders that breach): 13.8%. Only information available when the order is placed is used. Outcome columns (processing time, delivery time, delay hours, expense) are excluded to prevent target leakage.

## Protocol
- Stratified train/test split: 13,369 train / 3,343 test
- 5-fold stratified cross-validation on the training set
- Decision threshold chosen on out-of-fold predictions (max F1), then applied unchanged to the test set
- Selection rule: highest PR-AUC (best metric when positives are the minority), tie-break ROC-AUC

## Results (test set)
| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Brier | CV ROC-AUC | Train time |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.962 | 0.853 | 0.779 | 0.741 | 0.823 | 0.936 | 0.077 | 0.956 ± 0.006 | 0.8s |
| Random Forest | 0.960 | 0.853 | 0.785 | 0.769 | 0.801 | 0.939 | 0.050 | 0.956 ± 0.005 | 18.5s |
| Gradient Boosting **(selected)** | 0.962 | 0.873 | 0.789 | 0.797 | 0.781 | 0.942 | 0.042 | 0.961 ± 0.006 | 95.4s |

## Selected model: Gradient Boosting
- Threshold: 0.422
- Confusion matrix (test): TN=2789, FP=92, FN=101, TP=361
- In plain words: of the orders it flags, 80% really breach; it catches 78% of all breaches.

## Temporal back-test (train on the past, predict the future)
- Train 2025-01-01 to 2026-02-28 (12,689 orders); test 2026-03-01 to 2026-06-30 (4,023 orders, includes the May 2026 incident)
- ROC-AUC 0.971, PR-AUC 0.906, F1 0.822. The model generalises to a future period, including the new incident, because it learned the mechanism (back-orders x lead time) rather than dates.

## Why these three models
- **Logistic Regression**: transparent linear baseline; coefficients are easy to explain.
- **Random Forest**: captures non-linear effects and interactions, robust to outliers.
- **Gradient Boosting**: usually strongest on tabular data; learns interactions such as 'lead time only matters when the item is on back-order'.

![models](figures/model_comparison.png)

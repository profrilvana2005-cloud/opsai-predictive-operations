# 5. Advanced Challenge - Delays rose while utilisation looked normal

## 1. Detection
- Change point found in the SLA-breach rate on **2026-05-15** (likelihood-ratio test, p = 1.4e-13).
- Breach rate **12.5% -> 21.0%** (+67% relative). Average lateness of late orders 9.3h -> 21.5h.
- Utilisation 71.8% -> 69.8% (did not rise). Orders/day 32 -> 34, staff 21.9 -> 26.4. The warehouse is NOT the bottleneck.

## 2. What changed (feature drift, standardised difference)
- staff_on_shift: 21.888 -> 26.402 (std diff +1.52)
- promo_active: 0.08 -> 0.61 (std diff +1.34)
- supplier_lead_time_hrs: 27.596 -> 33.404 (std diff +0.49)
- resource_utilization: 71.841 -> 69.822 (std diff -0.39)
- channel=Online (share): 0.441 -> 0.571 (std diff +0.26)
- backorder: 0.219 -> 0.303 (std diff +0.19)
- machine_downtime_min: 13.695 -> 16.234 (std diff +0.19)
- processing_time_hrs: 15.843 -> 14.917 (std diff -0.14)

## 3. Which segments carry the increase (naive decomposition)
Total increase: 8.5 pp. Top contributors:
- promo_active = 1: 10.3% -> 21.2%, contribution +12.1 pp
- supplier = SUP-3: 19.7% -> 69.7%, contribution +9.0 pp
- channel = Online: 13.6% -> 20.6%, contribution +5.8 pp
- priority = Standard: 9.4% -> 17.9%, contribution +5.5 pp
- product_category = Electronics: 20.0% -> 44.4%, contribution +5.1 pp
- warehouse = WH-A: 12.7% -> 20.1%, contribution +3.3 pp

Note: the **promotion** looks like the biggest contributor here - only because most orders were on promotion during the incident. Correlation is not causation, so each hypothesis is tested below.

## 4. Correlation vs causation tests
**a) Stratification** - comparing promo vs non-promo orders from the same supplier: difference +1.1 pp (daily promo-delay correlation was 0.55).
**b) Difference-in-differences** - SUP-3 orders 19.7% -> 69.7% vs other suppliers 11.1% -> 10.4%. DiD = **+50.6 pp** (95% bootstrap CI 43.7 to 56.2). Pre-period trends were parallel (slope -0.30 pp/week, p = 0.54). Same test for the promotion: +2.8 pp.
**c) Multivariable logistic regression** (controls for priority, carrier, region, queue, utilisation, staffing, downtime, channel, promotion):

| Term | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| sup3:post | 11.10 | 7.37 - 16.71 | 1.1e-30 |
| promo_active | 0.91 | 0.71 - 1.17 | 0.477 |
| online | 1.13 | 0.94 - 1.36 | 0.182 |
| queue_length | 1.01 | 0.98 - 1.03 | 0.578 |
| resource_utilization | 1.01 | 0.99 - 1.02 | 0.537 |
| staff_on_shift | 1.00 | 0.97 - 1.03 | 0.955 |
| machine_downtime_min | 1.01 | 1.00 - 1.01 | 0.00697 |
| post | 0.98 | 0.73 - 1.31 | 0.873 |

**d) Mechanism (mediation)** - SUP-3 x post odds ratio falls from 11.1 to 1.5 (p = 0.54) once back-orders and lead time are added: the effect flows through them.
**e) Timing** - SUP-3 lead time changed on 2026-05-15 (28h -> 61h), back-order rate 31% -> 69%; delays changed on 2026-05-15.
**f) Dose-response** - among back-ordered orders, breach rate by lead time: (0, 20]h 12%, (20, 30]h 38%, (30, 40]h 73%, (40, 50]h 96%, (50, 60]h 100%, (60, 80]h 100%
**g) Counterfactuals (trained model)** - actual 21.3%; if SUP-3 were normal 12.5%; if no promotion 21.3%; 50% of SUP-3 re-routed 17.1%; SUP-3 back-orders on fastest carrier 21.3%.

## 5. Verdicts
| Hypothesis | Correlation | Causal evidence | Verdict | Confidence |
|---|---|---|---|---|
| Supplier SUP-3 capacity problem (longer lead times, more back-orders) | SUP-3 delay rate 20% -> 70%; largest contributor to the increase | DiD +50.6 pp (95% CI 43.7 to 56.2), parallel pre-trends (p=0.54); adjusted OR 11.1 (p<0.001); effect disappears once lead time & back-orders are controlled (mechanism); lead time jumped 28h -> 61h at the same time; fixing it removes ~100% of the predicted increase | **LIKELY ROOT CAUSE** | High |
| Marketing promotion caused the delays | Promotion share rose 8% -> 61% exactly when delays rose (daily corr 0.55) | Within the same supplier, promo vs non-promo orders differ by only +1.1 pp; adjusted OR 0.91 (p=0.48); turning the promotion off in the model changes the rate by ~0 pp | **CORRELATED, NOT CAUSAL (coincident timing)** | High |
| Online channel growth (driven by the promotion) | Online share increased during the incident | Adjusted OR 1.13 (p=0.18) | **CORRELATED, NOT CAUSAL** | Medium-High |
| Warehouse capacity / workload (queue, utilisation, staffing) | Utilisation 71.8% -> 69.8% (not higher); volume up but staff also up | Queue OR/unit 1.007; utilisation OR/pt 1.006; these were stable, so cannot explain a sudden change | **RULED OUT as cause of the spike (affects delays generally)** | High |
| Machine downtime / breakdowns | No downtime increase in the incident window | Downtime mean before 13.7 vs after 16.2 min | **RULED OUT** | High |

## 6. Recommended actions
| # | Action | Evidence | Expected impact | Owner |
|---|---|---|---|---|
| 1 | Escalate with supplier SUP-3 today: confirm capacity, get a recovery date and expedite open back-orders | SUP-3 lead time 28h -> 61h; back-order rate 31% -> 69% | If SUP-3 returns to normal: breach rate 21.3% -> 12.5% (model counterfactual) | Procurement |
| 2 | Dual-source: shift ~50% of SUP-3 volume to SUP-1 (Electronics) and SUP-4 (Industrial) until SUP-3 recovers | SUP-1 and SUP-4 delay rates unchanged during the incident (DiD control group) | Breach rate 21.3% -> 17.1% | Procurement / Category managers |
| 3 | Send customers of SUP-3 back-ordered orders a proactive revised ETA; do NOT pay for carrier upgrades as a fix | Counterfactual: moving these orders to the fastest carrier changes the breach rate by only ~0 pp, because the delay sits upstream at the supplier | Protects customer trust on 198 affected orders and avoids wasted logistics spend | Customer service / Logistics |
| 4 | Do NOT stop the promotion and do NOT add more warehouse staff to fix this | Promotion has no effect after controlling for supplier; utilisation and queues are normal | Stopping the promo would change the breach rate by only ~0 pp while losing revenue | Leadership |
| 5 | Add a supplier-level early-warning alert (lead time and back-order rate per supplier) to the monitoring layer | Supplier lead time shifted on 2026-05-15; company-level delay alert only fired ~1 week later | Detect the next supplier incident days earlier | Operations analytics |

**Caveat:** This is observational data. The evidence (difference-in-differences with parallel pre-trends, adjustment for confounders, a clear mechanism, timing and counterfactual simulation) makes SUP-3 the most probable cause, but it should be confirmed operationally, e.g. supplier confirmation or a controlled re-routing of part of SUP-3 volume.

# OpsAI: Predictive AI & Anomaly Detection System for Business Operations

OpsAI is an end-to-end analytics platform. It studies a company's operational data (orders, processing time, resource use, revenue, expenses and delays), detects unusual behaviour, **predicts which orders will miss their delivery SLA before it happens**, explains each prediction and recommends corrective actions backed by evidence.

Everything runs locally: a **FastAPI** backend serves the prediction API and an **interactive dashboard**. All libraries and assets are bundled, so the app works without internet once it is installed.

---

## 1. Quick start

**Windows:** double-click **`START_WINDOWS.bat`**
**macOS / Linux:** run `./start_mac_linux.sh`

The first run creates a virtual environment and installs the libraries, which takes 3–5 minutes. After that, start-up takes a few seconds. The browser then opens:

| What | URL |
|---|---|
| Dashboard | http://127.0.0.1:8000 |
| Interactive API docs (Swagger) | http://127.0.0.1:8000/docs |

Manual alternative:
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_app.py               # starts the app (rebuilds models automatically if needed)
python train_all.py             # optional: regenerate data, retrain everything, rewrite reports (~2 min)
```
Requirements: Python 3.10–3.13 (3.11 or 3.12 recommended).

---

## 2. Business problem and KPI

**KPI: SLA-breach risk.** This is the probability that an order is delivered later than its promised window (Standard 72h, Express 48h, Critical 36h). It is predicted **when the order is placed**, so the business can act before the delay happens.

Only information available at order time is used as model input. Outcome columns are explicitly excluded to prevent **target leakage**: processing time, delivery time, delay hours, expense and penalties.

---

## 3. How each requirement is met

| # | Requirement | Implementation | Where |
|---|---|---|---|
| 1 | ≥10,000 realistic records | 16,862 raw orders (Jan 2025–Jun 2026) with real cause-and-effect structure, seasonality, trend, injected anomalies and data-quality issues | `src/data_generator.py` |
| 2 | Cleaning, validation, feature engineering | Schema check, de-duplication, text standardisation, range validation, imputation by warehouse, outlier flags. Adds 9 engineered features, including lagged 7-day warehouse and supplier delay rates | `src/data_pipeline.py` |
| 3 | EDA | KPIs, segment analysis, distributions, correlation matrix, weekday×hour heatmap, trends | `src/eda.py`, dashboard page 02 |
| 4 | ≥3 ML models compared | Logistic Regression, Random Forest and Gradient Boosting, compared with 5-fold CV and a held-out test set. The threshold is tuned on out-of-fold predictions. Also includes a temporal back-test | `src/models.py`, page 03 |
| 5 | Predictive model for a KPI | SLA-breach probability. The selected model is Gradient Boosting (ROC-AUC 0.96, PR-AUC 0.87; temporal back-test ROC-AUC 0.97) | `artifacts/best_model.joblib` |
| 6 | Anomaly detection | Order-level Isolation Forest with plain-language reasons, plus daily robust z-score KPI monitoring per warehouse and a sustained-shift test for SLA breaches | `src/anomaly.py`, page 05 |
| 7 | Time-series forecasting | Holt-Winters compared with seasonal-naive and moving-average baselines on a 28-day hold-out. Gives a 30-day forecast with 80%/95% intervals | `src/forecasting.py`, page 06 |
| 8 | Explainability (SHAP) | SHAP TreeExplainer: global importance, beeswarm, dependence plots, category effects and per-order local explanations, cross-checked with permutation importance | `src/explainability.py`, page 04 |
| 9 | Recommendation engine | Turns SHAP drivers into candidate actions, re-scores each action with the model (what-if simulation) and ranks them by risk reduction | `src/recommender.py`, page 08 |
| 10 | Interactive dashboard | 9-page web dashboard with Plotly charts, dropdowns, live prediction and anomaly forms | `app/static/` |
| ★ | Advanced challenge | Change-point detection, drift analysis, segment decomposition, stratification, difference-in-differences, regression with controls, mediation, timing, dose-response, counterfactuals, verdicts and evidence-based actions | `src/root_cause.py`, page 07 |

### Deliverables

| Deliverable | Location |
|---|---|
| Data processing pipeline | `src/data_pipeline.py`, output in `data/processed/` |
| Three trained & evaluated models | `artifacts/model_*.joblib`, `reports/02_model_comparison.md` |
| Anomaly detection module | `src/anomaly.py`, `POST /api/anomaly/check` |
| Prediction API | `app/main.py`, `POST /api/predict`, `/docs` |
| Explainability report | `reports/03_explainability_report.md` |
| Interactive dashboard | http://127.0.0.1:8000 |
| Model comparison & performance documentation | `reports/02_model_comparison.md` |
| Advanced challenge report | `reports/05_root_cause_advanced_challenge.md` |

---

## 4. Results summary

**Model comparison (test set, 3,343 orders):**

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Logistic Regression | 0.962 | 0.853 | 0.779 |
| Random Forest | 0.960 | 0.853 | 0.785 |
| **Gradient Boosting (selected)** | **0.962** | **0.873** | **0.788** |

**Top risk drivers (SHAP):** item on back-order, order priority / SLA window, supplier lead time, delivery region and carrier.

**Advanced challenge:** the SLA-breach rate jumped from **12.5% to 21.0%** on 15 May 2026, while utilisation stayed flat (about 70%).

- **Root cause (high confidence):** supplier **SUP-3** had a capacity problem. Its lead time rose from 28h to 61h and its back-order rate from 31% to 69%. The evidence:
  - Difference-in-differences: **+50.6 pp** (95% CI 43.7–56.2), with parallel pre-trends
  - Adjusted odds ratio: 11.1
  - The effect is fully mediated by back-orders and lead time
  - In the model, fixing SUP-3 brings the rate back to about 12.4%
- **Red herring:** a marketing promotion ran at the same time and looks like the biggest contributor in a naive breakdown. Once supplier is controlled for, it has no effect (adjusted OR 0.91, p = 0.48).
- **Actions:**
  - Escalate with SUP-3.
  - Dual-source 50% of SUP-3 volume (21.2% → 17.0%).
  - Send affected customers a revised ETA.
  - Do **not** stop the promotion or add warehouse staff.
  - Add supplier-level early-warning alerts.

---

## 5. API examples

```bash
curl http://127.0.0.1:8000/api/health

curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d "{\"supplier\":\"SUP-3\",\"backorder\":1,\"supplier_lead_time_hrs\":62,\"carrier\":\"Carrier-Z\",\"priority\":\"Standard\",\"product_category\":\"Electronics\"}"
```
The response contains:
- the probability and risk tier
- the SHAP top drivers
- recommended actions, each with its simulated risk reduction

Python:
```python
import requests
r = requests.post("http://127.0.0.1:8000/api/predict", json={"supplier": "SUP-3", "backorder": 1})
print(r.json()["summary"])
```

---

## 6. Project structure
```
OpsAI/
├── START_WINDOWS.bat / start_mac_linux.sh   one-click start
├── run_app.py            start dashboard + API (auto-rebuilds models if needed)
├── train_all.py          full pipeline: data → models → reports
├── requirements.txt
├── src/
│   ├── config.py         paths, KPI definition, feature lists (leakage control)
│   ├── data_generator.py realistic synthetic dataset + injected incident
│   ├── data_pipeline.py  validation, cleaning, feature engineering
│   ├── eda.py            exploratory analysis
│   ├── models.py         3 models, CV, threshold tuning, temporal back-test
│   ├── explainability.py SHAP global + local, permutation importance
│   ├── anomaly.py        Isolation Forest + KPI monitoring
│   ├── forecasting.py    Holt-Winters vs baselines, prediction intervals
│   ├── root_cause.py     advanced challenge: causal analysis
│   ├── recommender.py    action simulation & ranking
│   └── reports.py        writes Markdown reports
├── app/
│   ├── main.py           FastAPI (API + dashboard)
│   └── static/           dashboard (HTML/CSS/JS, Plotly & Swagger bundled offline)
├── data/raw, data/processed
├── artifacts/            trained models + analysis outputs (JSON)
└── reports/              documentation + figures
```

## 7. Design decisions and limitations
- **Synthetic data:** no real company data was supplied. The generator encodes realistic mechanisms (queues, staffing, downtime, supplier back-orders, carriers) so that the methods can be demonstrated and validated against a known truth. With real data, only `data_generator.py` is replaced. The pipeline expects the same columns.
- **Why PR-AUC for selection:** breaches are about 14% of orders. PR-AUC focuses on how well the model finds them.
- **Causality:** the root-cause analysis uses observational data. Several independent tests make the conclusion strong, but the report recommends confirming it operationally (supplier confirmation, or a controlled re-routing).
- **Production next steps:**
  - Scheduled retraining with drift monitoring
  - Model registry
  - Authentication on the API
  - Probability calibration per segment
  - Streaming ingestion

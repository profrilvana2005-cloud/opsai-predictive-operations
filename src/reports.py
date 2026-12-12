"""Write the documentation deliverables (Markdown) from the saved artifacts."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ARTIFACTS, REPORTS, FIGURES


def _j(name):
    return json.loads((ARTIFACTS / name).read_text())


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def data_report():
    dq, eda = _j("data_quality.json"), _j("eda.json")
    k = eda["kpis"]
    seg = eda["delay_by_segment"]
    lines = ["# 1. Data Processing & Exploratory Data Analysis", "",
             "## Dataset", f"- Records after cleaning: **{dq['clean_rows']:,}** (raw: {dq['raw_rows']:,})",
             f"- Period: {dq['date_range'][0]} to {dq['date_range'][1]}",
             "- Grain: one row per customer order, with warehouse-day operating conditions "
             "(staffing, utilisation, downtime, queue), supplier and carrier information, revenue and expense.", "",
             "## Pipeline steps (src/data_pipeline.py)",
             "| Step | What it does | Result |", "|---|---|---|",
             f"| Schema validation | Checks all required columns exist | passed |",
             f"| De-duplication | Removes repeated order IDs | {dq['duplicates_removed']} duplicates removed |",
             f"| Text standardisation | Trims spaces, fixes case ('NORTH  ' -> 'North') | {dq['categorical_values_standardised']} values fixed |",
             f"| Range validation | Negative quantities, utilisation > 100% | {sum(dq['invalid_values'].values())} invalid values fixed |",
             f"| Missing values | Median per warehouse (numeric), mode (categorical) | {sum(dq['missing_values_before'].values())} -> {dq['missing_values_after']} missing |",
             f"| Outlier flags | Extreme values flagged (not deleted) for the anomaly module | {sum(dq['extreme_value_flags'].values())} flagged |",
             "| Feature engineering | hour, weekday, weekend, month, orders per staff, value per item, "
             "7-day warehouse & supplier delay rates (lagged 3 days to avoid leakage), SLA hours | 9 new features |", "",
             "## Business KPIs",
             f"- SLA breach rate: **{pct(k['sla_breach_rate'])}**",
             f"- Average delivery time: {k['avg_delivery_hrs']:.1f} h; average processing time: {k['avg_processing_hrs']:.1f} h",
             f"- Average resource utilisation: {k['avg_utilization']:.1f}%",
             f"- Revenue {k['total_revenue']:,.0f}; expense {k['total_expense']:,.0f}; delay penalties {k['delay_penalties']:,.0f}", "",
             "## Key EDA findings"]
    for c in ["priority", "supplier", "carrier", "warehouse"]:
        pairs = ", ".join(f"{l} {pct(r)}" for l, r in zip(seg[c]["labels"], seg[c]["rate"]))
        lines.append(f"- SLA breach rate by **{c}**: {pairs}")
    cm = eda["correlation"]
    cols = cm["cols"]
    corr = sorted([(cols[j], cm["matrix"][0][j]) for j in range(1, len(cols))], key=lambda x: -abs(x[1]))
    lines.append("- Strongest correlations with SLA breach: " + ", ".join(f"{c} ({v:+.2f})" for c, v in corr[:5]))
    lines += ["- Delays jump in mid-May 2026 while utilisation stays flat - investigated in report 5.", "",
              "![trend](figures/trend_delay_vs_utilization.png)", ""]
    (REPORTS / "01_data_processing_and_eda.md").write_text("\n".join(lines))


def model_report():
    mc = _j("model_comparison.json")
    res, meta, tb = mc["results"], mc["meta"], mc["temporal_backtest"]
    lines = ["# 2. Model Comparison & Performance", "",
             "## KPI being predicted", f"**{meta['kpi']}.**", "",
             f"Base rate (share of orders that breach): {pct(meta['base_rate'])}. "
             "Only information available when the order is placed is used. Outcome columns "
             "(processing time, delivery time, delay hours, expense) are excluded to prevent target leakage.", "",
             "## Protocol",
             f"- Stratified train/test split: {meta['n_train']:,} train / {meta['n_test']:,} test",
             "- 5-fold stratified cross-validation on the training set",
             "- Decision threshold chosen on out-of-fold predictions (max F1), then applied unchanged to the test set",
             "- Selection rule: highest PR-AUC (best metric when positives are the minority), tie-break ROC-AUC", "",
             "## Results (test set)",
             "| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Brier | CV ROC-AUC | Train time |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in res.items():
        star = " **(selected)**" if n == meta["best_model"] else ""
        lines.append(f"| {n}{star} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['f1']:.3f} | {m['precision']:.3f} | "
                     f"{m['recall']:.3f} | {m['accuracy']:.3f} | {m['brier']:.3f} | {m['cv_roc_auc_mean']:.3f} ± {m['cv_roc_auc_std']:.3f} | {m['train_seconds']}s |")
    b = res[meta["best_model"]]
    cm = b["confusion_matrix"]
    lines += ["", f"## Selected model: {meta['best_model']}",
              f"- Threshold: {b['threshold']:.3f}",
              f"- Confusion matrix (test): TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}",
              f"- In plain words: of the orders it flags, {pct(b['precision'], 0)} really breach; it catches {pct(b['recall'], 0)} of all breaches.", "",
              "## Temporal back-test (train on the past, predict the future)",
              f"- Train {tb['train_period']} ({tb['n_train']:,} orders); test {tb['test_period']} ({tb['n_test']:,} orders, includes the May 2026 incident)",
              f"- ROC-AUC {tb['roc_auc']:.3f}, PR-AUC {tb['pr_auc']:.3f}, F1 {tb['f1']:.3f}. The model generalises to a future period, including the new incident, because it learned the mechanism (back-orders x lead time) rather than dates.", "",
              "## Why these three models",
              "- **Logistic Regression**: transparent linear baseline; coefficients are easy to explain.",
              "- **Random Forest**: captures non-linear effects and interactions, robust to outliers.",
              "- **Gradient Boosting**: usually strongest on tabular data; learns interactions such as 'lead time only matters when the item is on back-order'.",
              "", "![models](figures/model_comparison.png)", ""]
    (REPORTS / "02_model_comparison.md").write_text("\n".join(lines))
    names = list(res)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i, met in enumerate(["roc_auc", "pr_auc", "f1"]):
        ax.bar([x + i * 0.25 for x in range(len(names))], [res[n][met] for n in names], 0.25, label=met.upper())
    ax.set_xticks([x + 0.25 for x in range(len(names))]); ax.set_xticklabels(names); ax.set_ylim(0.5, 1)
    ax.legend(); ax.set_title("Model comparison (test set)")
    fig.tight_layout(); fig.savefig(FIGURES / "model_comparison.png", dpi=120); plt.close(fig)


def explain_report():
    ex = _j("explainability.json")
    g = ex["global"]
    lines = ["# 3. Explainability Report (SHAP)", "",
             f"Model explained: **{ex['model']}**. Technique: SHAP TreeExplainer (exact Shapley values for tree ensembles), "
             "computed on 2,000 test orders. One-hot columns are summed back to their business feature. "
             "Permutation importance is used as an independent, model-agnostic cross-check.", "",
             "## Global drivers of SLA-breach risk", "| Rank | Feature | mean abs SHAP |", "|---|---|---|"]
    for i, (l, v) in enumerate(zip(g["labels"][:12], g["mean_abs_shap"][:12]), 1):
        lines.append(f"| {i} | {l} | {v:.3f} |")
    pi = ex["permutation_importance"]
    lines += ["", "Permutation importance (drop in ROC-AUC when a feature is shuffled): " +
              ", ".join(f"{l} ({v:.3f})" for l, v in zip(pi["labels"][:6], pi["auc_drop"][:6])), "",
              "## How to read this",
              "- **Back-orders and supplier lead time** dominate: when an item is not in stock, delivery waits for the supplier, so lead time decides whether the SLA is met.",
              "- **Priority / SLA window**: tighter SLAs are harder to meet.",
              "- **Carrier and region** set transit time; **queue, staffing, downtime and utilisation** set processing time.",
              "- **Promotion** has almost no effect (mean SHAP per level: " +
              ", ".join(f"{l}: {v:+.3f}" for l, v in zip(ex["categorical_effects"]["promo_active"]["levels"], ex["categorical_effects"]["promo_active"]["mean_shap"])) + ").", "",
              "## Category effects (mean SHAP, positive = raises risk)"]
    for f in ["supplier", "carrier", "priority"]:
        ce = ex["categorical_effects"][f]
        lines.append(f"- {ce['label']}: " + ", ".join(f"{l} {v:+.2f}" for l, v in zip(ce["levels"], ce["mean_shap"])))
    lines += ["", "## Local explanations (individual orders)"]
    for e in ex["examples"]:
        lines.append(f"**{e['title']}** - predicted risk {pct(e['probability'])}, actually breached: {'yes' if e['actual'] else 'no'}")
        for c in e["contributions"][:5]:
            lines.append(f"  - {c['label']} = {c['value']} -> {c['direction']} ({c['shap']:+.2f})")
        lines.append("")
    lines += ["![shap](figures/shap_global_importance.png)", "", "![dep](figures/shap_dependence_lead_time.png)", "",
              "Every API prediction (`POST /api/predict`) returns its own SHAP explanation, so each recommendation can be traced to the drivers behind it."]
    (REPORTS / "03_explainability_report.md").write_text("\n".join(lines))


def anomaly_forecast_report():
    an, fc = _j("anomalies.json"), _j("forecast.json")
    lines = ["# 4a. Anomaly Detection", "",
             "## Layer 1 - order level (Isolation Forest)",
             "Features: order value relative to its category, processing time, machine downtime, expense/revenue ratio, queue, utilisation, delivery time. "
             "Contamination 1%. Each flagged order gets a plain-language reason from robust z-scores.",
             f"- Orders flagged: **{an['n_order_anomalies']}** ({pct(an['order_anomaly_rate'], 2)})",
             f"- By warehouse: {an['by_warehouse']}", "", "Top examples:"]
    for r in an["top_anomalies"][:8]:
        lines.append(f"- {r['order_id']} ({r['order_timestamp']}, {r['warehouse']}): {r['anomaly_reason']}")
    lines += ["", "## Layer 2 - daily KPI monitoring",
              "- Robust z-score of each warehouse-day metric vs the previous 28 days (median / MAD), flagging only 'worse'.",
              "- Sustained-shift test for the SLA-breach rate: last 14 days vs the 56 days before (binomial z-test). "
              "This is what detects the advanced-challenge incident.", "", "| Date | Scope | Metric | Value | z |", "|---|---|---|---|---|"]
    for e in an["events"][:40]:
        lines.append(f"| {e['date']} | {e['scope']} | {e['metric']} | {e['value']} | {e['z']} |")
    lines += ["", "# 4b. Time-series Forecasting", ""]
    for k in ["orders", "delay_rate"]:
        f = fc[k]
        lines += [f"## {f['name']}", "| Model | MAE | RMSE | MAPE |", "|---|---|---|---|"]
        for m, v in f["comparison"].items():
            star = " **(selected)**" if m == f["best_model"] else ""
            lines.append(f"| {m}{star} | {v['MAE']:.4f} | {v['RMSE']:.4f} | {v['MAPE']:.1f}% |")
        lines.append("")
    lines += [f"Next 30 days: about **{fc['expected_orders_next_30d']:.0f} orders**, of which about "
              f"**{fc['expected_delayed_orders_next_30d']:.0f}** are expected to breach SLA if nothing changes.", ""]
    (REPORTS / "04_anomaly_detection_and_forecasting.md").write_text("\n".join(lines))


def root_cause_report():
    rc = _j("root_cause.json")
    h, c = rc["headline"], rc["causal"]
    cf = c["counterfactuals"]
    lines = ["# 5. Advanced Challenge - Delays rose while utilisation looked normal", "",
             "## 1. Detection",
             f"- Change point found in the SLA-breach rate on **{rc['change_point']['date']}** (likelihood-ratio test, p = {rc['change_point']['p_value']:.1e}).",
             f"- Breach rate **{pct(h['delay_rate_before'])} -> {pct(h['delay_rate_after'])}** (+{pct(h['relative_increase'], 0)} relative). Average lateness of late orders {h['avg_delay_hrs_before']:.1f}h -> {h['avg_delay_hrs_after']:.1f}h.",
             f"- Utilisation {h['utilization_before']:.1f}% -> {h['utilization_after']:.1f}% (did not rise). Orders/day {h['orders_per_day_before']:.0f} -> {h['orders_per_day_after']:.0f}, staff {h['staff_before']:.1f} -> {h['staff_after']:.1f}. The warehouse is NOT the bottleneck.", "",
             "## 2. What changed (feature drift, standardised difference)"]
    for d in rc["drift"][:8]:
        lines.append(f"- {d['feature']}: {d['before']} -> {d['after']} (std diff {d['std_diff']:+.2f})")
    lines += ["", "## 3. Which segments carry the increase (naive decomposition)",
              f"Total increase: {rc['total_increase_pp']:.1f} pp. Top contributors:"]
    for d in rc["decomposition"][:6]:
        lines.append(f"- {d['dimension']} = {d['segment']}: {pct(d['rate_before'])} -> {pct(d['rate_after'])}, contribution {d['contribution_pp']:+.1f} pp")
    lines += ["", "Note: the **promotion** looks like the biggest contributor here - only because most orders were on promotion during the incident. Correlation is not causation, so each hypothesis is tested below.", "",
              "## 4. Correlation vs causation tests",
              f"**a) Stratification** - comparing promo vs non-promo orders from the same supplier: difference {c['promo_stratified']['weighted_effect_pp']:+.1f} pp (daily promo-delay correlation was {c['promo_time_correlation']:.2f}).",
              f"**b) Difference-in-differences** - SUP-3 orders {pct(c['did_sup3']['sup3_before'])} -> {pct(c['did_sup3']['sup3_after'])} vs other suppliers {pct(c['did_sup3']['others_before'])} -> {pct(c['did_sup3']['others_after'])}. "
              f"DiD = **+{c['did_sup3']['estimate_pp']:.1f} pp** (95% bootstrap CI {c['did_sup3']['ci95_pp'][0]:.1f} to {c['did_sup3']['ci95_pp'][1]:.1f}). "
              f"Pre-period trends were parallel (slope {c['did_sup3']['pretrend_slope_pp_per_week']:+.2f} pp/week, p = {c['did_sup3']['pretrend_p']:.2f}). Same test for the promotion: {c['did_promo']['estimate_pp']:+.1f} pp.",
              "**c) Multivariable logistic regression** (controls for priority, carrier, region, queue, utilisation, staffing, downtime, channel, promotion):", "",
              "| Term | Odds ratio | 95% CI | p-value |", "|---|---|---|---|"]
    for t, v in c["regression"].items():
        lines.append(f"| {t} | {v['odds_ratio']:.2f} | {v['ci95'][0]:.2f} - {v['ci95'][1]:.2f} | {v['p_value']:.3g} |")
    m = c["mediation"]
    p = c["precedence"]
    lines += ["",
              f"**d) Mechanism (mediation)** - SUP-3 x post odds ratio falls from {m['sup3_post_OR_without_mechanism']['odds_ratio']:.1f} to {m['sup3_post_OR_with_mechanism']['odds_ratio']:.1f} (p = {m['sup3_post_OR_with_mechanism']['p_value']:.2f}) once back-orders and lead time are added: the effect flows through them.",
              f"**e) Timing** - SUP-3 lead time changed on {p['sup3_lead_time_change_date']} ({p['sup3_lead_before']:.0f}h -> {p['sup3_lead_after']:.0f}h), back-order rate {pct(p['sup3_backorder_before'], 0)} -> {pct(p['sup3_backorder_after'], 0)}; delays changed on {p['delay_change_date']}.",
              "**f) Dose-response** - among back-ordered orders, breach rate by lead time: " +
              ", ".join(f"{b}h {pct(r, 0)}" for b, r in zip(c["dose_response"]["bucket"], c["dose_response"]["rate"])),
              f"**g) Counterfactuals (trained model)** - actual {pct(cf['model_predicted_actual'])}; if SUP-3 were normal {pct(cf['if_sup3_back_to_normal'])}; "
              f"if no promotion {pct(cf['if_no_promotion'])}; 50% of SUP-3 re-routed {pct(cf['if_50pct_sup3_rerouted'])}; SUP-3 back-orders on fastest carrier {pct(cf['if_sup3_backorders_use_carrier_x'])}.", "",
              "## 5. Verdicts", "| Hypothesis | Correlation | Causal evidence | Verdict | Confidence |", "|---|---|---|---|---|"]
    for hy in rc["hypotheses"]:
        lines.append(f"| {hy['hypothesis']} | {hy['correlation']} | {hy['causal_evidence']} | **{hy['verdict']}** | {hy['confidence']} |")
    lines += ["", "## 6. Recommended actions", "| # | Action | Evidence | Expected impact | Owner |", "|---|---|---|---|---|"]
    for r in rc["recommendations"]:
        lines.append(f"| {r['priority']} | {r['action']} | {r['evidence']} | {r['expected_impact']} | {r['owner']} |")
    lines += ["", f"**Caveat:** {rc['caveat']}", ""]
    (REPORTS / "05_root_cause_advanced_challenge.md").write_text("\n".join(lines))


def run():
    data_report(); model_report(); explain_report(); anomaly_forecast_report(); root_cause_report()
    print("Reports written to", REPORTS)

"""
Model explainability with SHAP (plus permutation importance as a cross-check).

* Global: which features drive SLA-breach risk overall
* Local : why ONE specific order got its risk score (used by the API)
One-hot encoded columns are summed back to their original business feature,
so explanations read as 'supplier' rather than 'supplier_SUP-3'.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import permutation_importance

from .config import ARTIFACTS, FIGURES, TARGET, CATEGORICAL_FEATURES, NUMERIC_FEATURES

FRIENDLY = {
    "supplier_lead_time_hrs": "Supplier lead time (hrs)", "backorder": "Item on back-order",
    "queue_length": "Warehouse queue length", "priority": "Order priority", "sla_hours": "SLA window (hrs)",
    "carrier": "Carrier", "region": "Delivery region", "resource_utilization": "Resource utilization %",
    "machine_downtime_min": "Machine downtime (min)", "staff_on_shift": "Staff on shift",
    "supplier": "Supplier", "product_category": "Product category", "orders_per_staff": "Orders per staff",
    "supplier_delay_rate_7d": "Supplier recent delay rate", "wh_delay_rate_7d": "Warehouse recent delay rate",
    "order_quantity": "Order quantity", "order_value": "Order value", "promo_active": "Promotion active",
    "channel": "Sales channel", "warehouse": "Warehouse", "hour": "Hour of day", "day_of_week": "Day of week",
    "is_weekend": "Weekend", "month": "Month", "value_per_item": "Value per item",
}


class Explainer:
    """Wraps the best pipeline + a SHAP explainer and returns grouped explanations."""

    def __init__(self, pipeline, background: pd.DataFrame):
        self.pipe = pipeline
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        full = list(self.prep.get_feature_names_out())
        names = [n.split("__", 1)[1] for n in full]
        self.encoded_names = names
        # map each encoded column back to its original feature
        # ('num__queue_length' -> queue_length, 'cat__supplier_SUP-3' -> supplier)
        self.group = []
        for full_name, n in zip(full, names):
            orig = n
            if full_name.startswith("cat__"):
                orig = max((c for c in CATEGORICAL_FEATURES if n.startswith(c + "_")), key=len)
            self.group.append(orig)
        self.features = list(dict.fromkeys(self.group))
        Xb = self.prep.transform(background)
        if hasattr(self.model, "estimators_") or hasattr(self.model, "tree_"):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.LinearExplainer(self.model, Xb)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.prep.transform(X)
        sv = self.explainer.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        enc = pd.DataFrame(sv, columns=self.encoded_names)
        return enc.T.groupby(self.group, sort=False).sum().T[self.features]

    def base_value(self):
        ev = self.explainer.expected_value
        return float(np.atleast_1d(ev)[-1])

    def explain_one(self, row: pd.DataFrame, top_k: int = 8) -> list:
        s = self.shap_values(row).iloc[0]
        order = s.abs().sort_values(ascending=False).index[:top_k]
        out = []
        for f in order:
            val = row.iloc[0][f]
            out.append({"feature": f, "label": FRIENDLY.get(f, f),
                        "value": val if isinstance(val, str) else round(float(val), 3),
                        "shap": round(float(s[f]), 4),
                        "direction": "increases risk" if s[f] > 0 else "reduces risk"})
        return out


def run(df: pd.DataFrame) -> dict:
    bundle = joblib.load(ARTIFACTS / "best_model.joblib")
    pipe, meta = bundle["pipeline"], bundle["meta"]
    feats = meta["features"]
    test = pd.read_csv(ARTIFACTS / "test_set.csv")
    sample = test.sample(min(2000, len(test)), random_state=1)
    exp = Explainer(pipe, df[feats].sample(300, random_state=2))
    sv = exp.shap_values(sample[feats])

    mean_abs = sv.abs().mean().sort_values(ascending=False)
    out = {"model": meta["best_model"], "base_value_logodds": exp.base_value(),
           "global": {"features": mean_abs.index.tolist(),
                      "labels": [FRIENDLY.get(f, f) for f in mean_abs.index],
                      "mean_abs_shap": mean_abs.round(4).tolist()}}

    # beeswarm data for the top numeric features (value normalised 0..1 for colour)
    top_num = [f for f in mean_abs.index if f in NUMERIC_FEATURES][:8]
    bees = {}
    for f in top_num:
        v = sample[f].astype(float)
        norm = ((v - v.quantile(0.02)) / (v.quantile(0.98) - v.quantile(0.02) + 1e-9)).clip(0, 1)
        sub = np.random.default_rng(0).choice(len(sample), 500, replace=False)
        bees[f] = {"label": FRIENDLY.get(f, f), "shap": sv[f].iloc[sub].round(4).tolist(),
                   "value": v.iloc[sub].round(3).tolist(), "norm": norm.iloc[sub].round(3).tolist()}
    out["beeswarm"] = bees

    # dependence plots
    dep = {}
    for f in ["supplier_lead_time_hrs", "queue_length", "resource_utilization", "machine_downtime_min"]:
        dep[f] = {"label": FRIENDLY[f], "x": sample[f].round(2).tolist(), "shap": sv[f].round(4).tolist(),
                  "backorder": sample["backorder"].tolist()}
    out["dependence"] = dep

    # categorical: mean SHAP per category level
    cat_effects = {}
    for f in ["supplier", "carrier", "priority", "region", "promo_active"]:
        g = pd.DataFrame({"lvl": sample[f].astype(str), "s": sv[f].values}).groupby("lvl")["s"].mean()
        cat_effects[f] = {"label": FRIENDLY[f], "levels": g.index.tolist(), "mean_shap": g.round(4).tolist()}
    out["categorical_effects"] = cat_effects

    # local example explanations: highest-risk & lowest-risk orders
    probs = pipe.predict_proba(sample[feats])[:, 1]
    examples = []
    for tag, i in [("High-risk order", int(np.argmax(probs))), ("Low-risk order", int(np.argmin(probs))),
                   ("Borderline order", int(np.argmin(np.abs(probs - meta["threshold"]))))]:
        row = sample[feats].iloc[[i]]
        examples.append({"title": tag, "probability": round(float(probs[i]), 4),
                         "actual": int(sample[TARGET].iloc[i]), "contributions": exp.explain_one(row)})
    out["examples"] = examples

    # cross-check: permutation importance on raw features (model-agnostic)
    pi = permutation_importance(pipe, sample[feats].iloc[:1000], sample[TARGET].iloc[:1000],
                                scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
    pis = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False).head(12)
    out["permutation_importance"] = {"features": pis.index.tolist(),
                                     "labels": [FRIENDLY.get(f, f) for f in pis.index],
                                     "auc_drop": pis.round(4).tolist()}

    # static figures for the report
    top = mean_abs.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([FRIENDLY.get(f, f) for f in top.index], top.values, color="#2c7fb8")
    ax.set_xlabel("mean |SHAP value| (impact on log-odds of SLA breach)")
    ax.set_title(f"Global feature importance - {meta['best_model']}")
    fig.tight_layout(); fig.savefig(FIGURES / "shap_global_importance.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    d = dep["supplier_lead_time_hrs"]
    ax.scatter(d["x"], d["shap"], c=d["backorder"], cmap="coolwarm", s=8, alpha=0.6)
    ax.set_xlabel("Supplier lead time (hrs)"); ax.set_ylabel("SHAP value")
    ax.set_title("Lead time only matters when the item is on back-order (red)")
    fig.tight_layout(); fig.savefig(FIGURES / "shap_dependence_lead_time.png", dpi=120); plt.close(fig)

    (ARTIFACTS / "explainability.json").write_text(json.dumps(out))
    print("Explainability done; top drivers:", ", ".join(mean_abs.index[:5]))
    return out

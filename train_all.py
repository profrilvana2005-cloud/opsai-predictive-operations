"""
One command to (re)build everything:
    python train_all.py
Steps: generate data -> clean & engineer -> EDA -> train/compare 3 models ->
SHAP explainability -> anomaly detection -> forecasting -> root-cause analysis ->
recommendations -> written reports.
"""
import sys
import time

from src.config import RAW_FILE

from src import (anomaly, data_generator, data_pipeline, eda, explainability, forecasting,
                 models, recommender, reports, root_cause)


REGEN = "--regenerate" in sys.argv


def main():
    t0 = time.time()
    steps = [
        ("1/10 Generating dataset", lambda: data_generator.main() if (REGEN or not RAW_FILE.exists())
         else print(f"Using existing dataset {RAW_FILE.name} (run with --regenerate to rebuild it)")),
        ("2/10 Cleaning, validation & feature engineering", lambda: data_pipeline.run()),
    ]
    for title, fn in steps:
        print(f"\n== {title}"); fn()
    df = data_pipeline.load_clean()
    for title, fn in [
        ("3/10 Exploratory data analysis", eda.run),
        ("4/10 Training & comparing 3 models (takes ~1-2 minutes)", models.train_all),
        ("5/10 SHAP explainability", explainability.run),
        ("6/10 Anomaly detection", anomaly.run),
        ("7/10 Time-series forecasting", forecasting.run),
        ("8/10 Root-cause analysis (advanced challenge)", root_cause.run),
        ("9/10 Recommendation engine", recommender.run),
    ]:
        print(f"\n== {title}"); fn(df)
    print("\n== 10/10 Writing reports"); reports.run()
    print(f"\nAll done in {time.time() - t0:.0f}s. Start the app with:  python run_app.py")


if __name__ == "__main__":
    main()

"""Step 8: AutoML with FLAML. Metric = F1 (Decision 5 = D). Time-based holdout inside training data.
Usage: python 08_automl.py <processed_dir> <output_dir> <seconds>"""
import json
import pickle
import sys
from pathlib import Path
import pandas as pd
from flaml import AutoML
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

d, out, budget = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(d / "train.csv").sort_values("arrival_date", kind="stable").reset_index(drop=True)
test = pd.read_csv(d / "test.csv")


def xy(df):
    X = df.drop(columns=["is_canceled", "arrival_date"])
    return X, df["is_canceled"]


X_tr, y_tr = xy(train)
X_te, y_te = xy(test)
for c in X_tr.select_dtypes(exclude="number").columns:
    cats = sorted(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)))
    X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
    X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)

ESTIMATORS = ["lgbm", "xgboost", "catboost", "rf", "extra_tree", "lrl1"]
automl = AutoML()
automl.fit(X_tr, y_tr, task="classification", metric="f1", time_budget=budget,
           eval_method="holdout", split_type="time", split_ratio=0.2,
           estimator_list=ESTIMATORS, seed=42, log_file_name=str(out / "flaml.log"), verbose=1)

NAMES = {"lgbm": "LightGBM (gradient boosting)", "xgboost": "XGBoost (gradient boosting)",
         "catboost": "CatBoost (gradient boosting)", "rf": "Random forest",
         "extra_tree": "Extra trees", "lrl1": "Logistic regression (L1)"}
rows = []
for est in ESTIMATORS:
    loss = automl.best_loss_per_estimator.get(est)
    row = {"estimator": est, "name": NAMES[est],
           "val_f1": None if loss is None or loss == float("inf") else round(1 - loss, 4)}
    m = automl.best_model_for_estimator(est)
    if m is not None and row["val_f1"] is not None:
        try:
            p = m.predict_proba(automl._preprocess(X_te) if hasattr(automl, "_preprocess") else X_te)[:, 1]
            row["test_f1_at_0.5"] = round(f1_score(y_te, (p >= 0.5).astype(int)), 4)
        except Exception as e:  # some estimators may not score on raw frame
            row["test_note"] = str(e)[:80]
    rows.append(row)

p = automl.predict_proba(X_te)[:, 1]
pred = (p >= 0.5).astype(int)
best = {"best_estimator": automl.best_estimator, "best_config": automl.best_config,
        "best_val_f1": round(1 - automl.best_loss, 4),
        "test": {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
                 "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, p)},
        "per_estimator": rows}
(out / "automl_results.json").write_text(json.dumps(best, indent=2, default=str))
pd.DataFrame({"is_canceled": y_te, "p_cancel": p, "adr": test["adr"],
              "nights": test["stays_in_week_nights"] + test["stays_in_weekend_nights"],
              "hotel": test["hotel"], "arrival_date": test["arrival_date"]}).to_csv(out / "test_predictions.csv", index=False)
with open(out / "best_model.pkl", "wb") as f:
    pickle.dump(automl, f)
print(json.dumps(best, indent=2, default=str))

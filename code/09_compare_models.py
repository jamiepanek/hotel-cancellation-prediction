"""Step 9: read the FLAML log, take each model type's best setup, refit it on all training rows, score on test."""
import json
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
from flaml import AutoML
from sklearn.metrics import f1_score, roc_auc_score

d, out = Path(sys.argv[1]), Path(sys.argv[2])
log = [json.loads(l) for l in open(out / "flaml.log") if l.strip().startswith("{")]
log = [r for r in log if "learner" in r]
print("trials:", len(log), dict(Counter(r["learner"] for r in log)))
best = {}
for r in log:
    if r["learner"] not in best or r["validation_loss"] < best[r["learner"]]["validation_loss"]:
        best[r["learner"]] = r

train = pd.read_csv(d / "train.csv").sort_values("arrival_date", kind="stable").reset_index(drop=True)
test = pd.read_csv(d / "test.csv")
X_tr, y_tr = train.drop(columns=["is_canceled", "arrival_date"]), train["is_canceled"]
X_te, y_te = test.drop(columns=["is_canceled", "arrival_date"]), test["is_canceled"]
for c in X_tr.select_dtypes(exclude="number").columns:
    cats = sorted(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)))
    X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
    X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)

rows = []
for est, r in best.items():
    a = AutoML()
    a.fit(X_tr, y_tr, task="classification", metric="f1", estimator_list=[est], max_iter=1,
          starting_points={est: r["config"]}, eval_method="holdout", split_type="time", split_ratio=0.2,
          seed=42, verbose=0)
    p = a.predict_proba(X_te)[:, 1]
    rows.append({"model": est, "trials": sum(x["learner"] == est for x in log),
                 "val_f1": round(1 - r["validation_loss"], 3),
                 "test_f1": round(f1_score(y_te, (p >= 0.5).astype(int)), 3),
                 "test_auc": round(roc_auc_score(y_te, p), 3), "config": r["config"]})
res = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
res.to_csv(out / "model_comparison.csv", index=False)
print(res.drop(columns="config").to_string(index=False))
print("\nbest lgbm config:", best["lgbm"]["config"])

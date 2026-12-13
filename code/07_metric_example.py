"""Step 7: one quick model on the time split, to show what different performance measures report."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

d = Path(sys.argv[1])
train, test = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")


def xy(df):
    X = df.drop(columns=["is_canceled", "arrival_date"])
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype("category")
    return X, df["is_canceled"]


X_tr, y_tr = xy(train)
X_te, y_te = xy(test)
cats = {c: pd.api.types.union_categoricals([X_tr[c], X_te[c]]).categories for c in X_tr.select_dtypes("category")}
for X in (X_tr, X_te):
    for c, cat in cats.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=cat)
        if len(cat) > 255:  # this quick model allows at most 255 categories: use codes as numbers
            X[c] = X[c].cat.codes

m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X_tr, y_tr)
p = m.predict_proba(X_te)[:, 1]
pred = (p >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print(f"TP {tp}  FP {fp}  FN {fn}  TN {tn}")
print(f"accuracy {accuracy_score(y_te, pred):.3f}  precision {precision_score(y_te, pred):.3f}  "
      f"recall {recall_score(y_te, pred):.3f}  f1 {f1_score(y_te, pred):.3f}  roc_auc {roc_auc_score(y_te, p):.3f}")
base = 1 - y_te.mean()
print(f"'predict nobody cancels' accuracy {base:.3f}, recall 0.000")

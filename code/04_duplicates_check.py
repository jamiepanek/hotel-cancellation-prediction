"""Step 4: look at duplicate rows after removing the leakage columns (Decision 2 = C)."""
import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

LEAK = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes"]
df = pd.read_csv(sys.argv[1]).drop(columns=LEAK)

dup = df.duplicated(keep=False)          # every row that has at least one identical twin
extra = df.duplicated(keep="first")      # copies beyond the first
print("rows:", len(df), " rows with a twin:", dup.sum(), " extra copies:", extra.sum(),
      f"({extra.mean():.1%})")
print("cancel rate | rows with twin:", round(df.loc[dup, "is_canceled"].mean(), 3),
      " | unique rows:", round(df.loc[~dup, "is_canceled"].mean(), 3))
print("\nmarket segment of extra copies (share):")
print(df.loc[extra, "market_segment"].value_counts(normalize=True).round(3).head(5))
print("deposit type of extra copies (share):")
print(df.loc[extra, "deposit_type"].value_counts(normalize=True).round(3))
group_size = df.groupby(list(df.columns), dropna=False).size()
print("largest identical group:", group_size.max(), " groups of 10+:", (group_size >= 10).sum())


def run(data, label):
    X = data.drop(columns="is_canceled")
    y = data["is_canceled"]
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype("category")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    seen = set(map(tuple, X_tr.astype(str).values))
    in_train = pd.Series([tuple(r) in seen for r in X_te.astype(str).values]).mean()
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X_tr, y_tr)
    print(f"{label:22s} rows {len(data):6d}  test acc {m.score(X_te, y_te):.3f}  "
          f"test rows with exact twin in train {in_train:.1%}")


print()
run(df, "keep all rows")
run(df.drop_duplicates(), "drop extra copies")

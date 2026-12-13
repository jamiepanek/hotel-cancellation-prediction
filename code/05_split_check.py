"""Step 5: compare ways to split train/test. Identical rows always stay in the same set (Decision 3 = C)."""
import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit

LEAK = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
df = pd.read_csv(sys.argv[1]).drop(columns=LEAK)
arrival = pd.to_datetime(dict(year=df["arrival_date_year"],
                              month=df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
                              day=df["arrival_date_day_of_month"]))
twin_id = df.groupby(list(df.columns), dropna=False, sort=False).ngroup()

X = df.drop(columns="is_canceled")
y = df["is_canceled"]
for c in X.select_dtypes(exclude="number").columns:
    X[c] = X[c].astype("category")


def fit_score(tr, te, label):
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X[tr], y[tr])
    print(f"{label:28s} train {tr.sum():6d}  test {te.sum():6d}  "
          f"test cancel rate {y[te].mean():.3f}  test acc {m.score(X[te], y[te]):.3f}")


tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, twin_id))
tr = pd.Series(False, index=df.index); tr[tr_idx] = True
fit_score(tr, ~tr, "random split, twins together")

cut = pd.Timestamp("2017-04-01")
fit_score(arrival < cut, arrival >= cut, "time split at 2017-04-01")

all_rows = pd.Series(True, index=df.index)
fit_score(all_rows, all_rows, "train and test on all rows")

print("\ntwins split across sets in time split:",
      (twin_id[arrival < cut].isin(twin_id[arrival >= cut])).sum())
print("arrival range:", arrival.min().date(), arrival.max().date())

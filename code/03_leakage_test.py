"""Step 3: quick test - how much do check-in-time columns raise a simple model's score?"""
import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv(sys.argv[1])
y = df["is_canceled"]
outcome = ["is_canceled", "reservation_status", "reservation_status_date"]

sets = {
    "B: drop outcome only": outcome,
    "B minus assigned_room_type": outcome + ["assigned_room_type"],
    "C: drop outcome + check-in": outcome + ["assigned_room_type", "booking_changes"],
}
for name, drop in sets.items():
    X = df.drop(columns=drop)
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype("category")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X_tr, y_tr)
    print(f"{name:32s} test accuracy {m.score(X_te, y_te):.3f}")

# Guests who canceled: how often did their assigned room differ from the reserved room?
diff = df["assigned_room_type"] != df["reserved_room_type"]
print("\nroom differs | canceled:", round(diff[y == 1].mean(), 3), " | kept:", round(diff[y == 0].mean(), 3))

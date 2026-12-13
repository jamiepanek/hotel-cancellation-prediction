"""Step 6: clean the data and make the time split (Decisions 2-4). Writes data/processed/train.csv and test.csv."""
import sys
from pathlib import Path
import pandas as pd

LEAK = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes"]  # Decision 2 = C
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
CUT = pd.Timestamp("2017-04-01")  # Decision 4 = B

src, out_dir = sys.argv[1], Path(sys.argv[2])
df = pd.read_csv(src).drop(columns=LEAK)
n0 = len(df)

# Data quality fixes (made by the analyst, one sensible outcome each)
df = df[(df["adults"] + df["children"].fillna(0) + df["babies"]) > 0]   # bookings with no guests
df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]                          # negative price and one 5,400 entry
df["children"] = df["children"].fillna(0).astype(int)
df["country"] = df["country"].fillna("Unknown")
df["agent"] = df["agent"].fillna(0).astype(int).astype(str).replace("0", "none")
df["has_company"] = df["company"].notna().astype(int)                   # 94% missing: keep only yes/no
df["arrival_date"] = pd.to_datetime(dict(year=df["arrival_date_year"],
                                         month=df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
                                         day=df["arrival_date_day_of_month"]))
df = df.drop(columns=["company", "arrival_date_year"])                  # year cannot repeat in the future
print(f"rows removed by cleaning: {n0 - len(df)}  rows kept: {len(df)}")

train, test = df[df["arrival_date"] < CUT], df[df["arrival_date"] >= CUT]
out_dir.mkdir(parents=True, exist_ok=True)
train.to_csv(out_dir / "train.csv", index=False)
test.to_csv(out_dir / "test.csv", index=False)
print(f"train {len(train)} rows, cancel rate {train['is_canceled'].mean():.3f}")
print(f"test  {len(test)} rows, cancel rate {test['is_canceled'].mean():.3f}")
print("feature columns:", len(df.columns) - 2)

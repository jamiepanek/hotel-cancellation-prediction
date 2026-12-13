"""Step 12: when do flagged guests cancel? Uses reservation_status_date ONLY to plan timing, never as a model input.
Usage: python 12_timing.py <raw_csv> <outputs_dir> <threshold>"""
import sys
from pathlib import Path
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
raw, out, th = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])

# Rebuild the same rows and order as 06_prepare.py
df = pd.read_csv(raw)
df = df[(df["adults"] + df["children"].fillna(0) + df["babies"]) > 0]
df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]
df["arrival"] = pd.to_datetime(dict(year=df["arrival_date_year"],
                                    month=df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
                                    day=df["arrival_date_day_of_month"]))
test = df[df["arrival"] >= pd.Timestamp("2017-04-01")].reset_index(drop=True)
pred = pd.read_csv(out / "test_predictions.csv")
assert (test["is_canceled"].values == pred["is_canceled"].values).all() and len(test) == len(pred)

test["p"] = pred["p_cancel"]
test["booked"] = test["arrival"] - pd.to_timedelta(test["lead_time"], unit="D")
test["status_date"] = pd.to_datetime(test["reservation_status_date"])
hit = test[(test["p"] >= th) & (test["is_canceled"] == 1)].copy()  # correct alerts
hit["days_after_booking"] = (hit["status_date"] - hit["booked"]).dt.days
hit["days_before_arrival"] = (hit["arrival"] - hit["status_date"]).dt.days
print(f"correct alerts at threshold {th}: {len(hit)}")
print("median days booking->cancel:", hit["days_after_booking"].median(),
      " median days cancel->arrival:", hit["days_before_arrival"].median())

plans = {"A. at booking (day 1 after booking)": lambda h: h["days_after_booking"] >= 1,
         "B. 30 days before arrival": lambda h: h["days_before_arrival"] <= 30,
         "C. 7 days before arrival": lambda h: h["days_before_arrival"] <= 7}
for name, still_open in plans.items():
    s = still_open(hit)
    print(f"{name:38s} still not canceled when contacted: {s.mean():.1%}  ({s.sum()})")

all_alerts = test[test["p"] >= th]
lt = all_alerts["lead_time"]
print("alerts with lead time < 30 days:", f"{(lt < 30).mean():.1%}", " < 7 days:", f"{(lt < 7).mean():.1%}")

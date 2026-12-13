"""Step 13: business case for the chosen plan: threshold 0.22 (Decision 6), contact after booking and
30 days before arrival (Decision 7). All money values use imaginary assumptions.
Usage: python 13_business_case.py <raw_csv> <outputs_dir>"""
import json
import sys
from pathlib import Path
import pandas as pd

TH, COST, SAVE = 0.22, 5.0, 0.15
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
raw, out = sys.argv[1], Path(sys.argv[2])

df = pd.read_csv(raw)
df = df[(df["adults"] + df["children"].fillna(0) + df["babies"]) > 0]
df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]
df["arrival"] = pd.to_datetime(dict(year=df["arrival_date_year"],
                                    month=df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}),
                                    day=df["arrival_date_day_of_month"]))
t = df[df["arrival"] >= pd.Timestamp("2017-04-01")].reset_index(drop=True)
pred = pd.read_csv(out / "test_predictions.csv")
assert (t["is_canceled"].values == pred["is_canceled"].values).all()
t["p"] = pred["p_cancel"]
t["value"] = t["adr"] * (t["stays_in_week_nights"] + t["stays_in_weekend_nights"]).clip(lower=1)
t["booked"] = t["arrival"] - pd.to_timedelta(t["lead_time"], unit="D")
status = pd.to_datetime(t["reservation_status_date"])
t["cancel_after_booking"] = (status - t["booked"]).dt.days
t["cancel_before_arrival"] = (t["arrival"] - status).dt.days
DAYS = t["arrival"].nunique()


def case(g):
    flag = g["p"] >= TH
    canc = g["is_canceled"] == 1
    f = g[flag]
    open1 = canc & flag & (g["cancel_after_booking"] >= 1)                      # canceler reachable at contact 1
    has2 = flag & (g["lead_time"] > 30)                                         # a 30-days-before date exists
    active2 = has2 & (~canc | (g["cancel_before_arrival"] <= 30))              # still booked at contact 2
    open2 = active2 & canc
    saved1 = SAVE * g.loc[open1, "value"].sum()
    saved2 = SAVE * (1 - SAVE) * g.loc[open2 & open1, "value"].sum() + SAVE * g.loc[open2 & ~open1, "value"].sum()
    contacts = flag.sum() + active2.sum()
    lost_all = g.loc[canc, "value"].sum()
    return {"bookings": len(g), "cancel_rate": round(canc.mean(), 3), "flagged": int(flag.sum()),
            "flagged_per_day": round(flag.sum() / DAYS, 1), "second_contacts": int(active2.sum()),
            "contacts_per_day": round(contacts / DAYS, 1),
            "precision": round((flag & canc).sum() / flag.sum(), 3), "recall": round((flag & canc).sum() / canc.sum(), 3),
            "revenue_lost_to_cancellations": round(lost_all), "expected_saved_revenue": round(saved1 + saved2),
            "saved_contact1": round(saved1), "saved_contact2": round(saved2),
            "expected_saved_bookings": round(SAVE * open1.sum() + SAVE * (open2 & ~open1).sum() + SAVE * (1 - SAVE) * (open2 & open1).sum()),
            "contact_cost": round(COST * contacts), "net_benefit": round(saved1 + saved2 - COST * contacts)}


res = {"All": case(t), **{h: case(g) for h, g in t.groupby("hotel")}}
res["assumptions"] = {"threshold": TH, "cost_per_contact_eur": COST, "save_rate": SAVE,
                      "test_period": "2017-04-01 to 2017-08-31", "days": DAYS}
(out / "business_case.json").write_text(json.dumps(res, indent=2))
print(pd.DataFrame({k: v for k, v in res.items() if k != "assumptions"}).to_string())

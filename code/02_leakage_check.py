"""Step 2: check columns that may hold information from after the booking (leakage)."""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])

print("BOOKING CHANGES (0 vs 1+)")
print(df.groupby(df["booking_changes"] > 0)["is_canceled"].agg(["size", "mean"]).round(3))

print("\nROOM ASSIGNED DIFFERENT FROM RESERVED")
print(df.groupby(df["assigned_room_type"] != df["reserved_room_type"])["is_canceled"].agg(["size", "mean"]).round(3))

print("\nCOUNTRY PRT vs OTHER")
print(df.groupby(df["country"] == "PRT")["is_canceled"].agg(["size", "mean"]).round(3))

# How well does one rule based on a single column predict cancellation?
y = df["is_canceled"]
rules = {
    "reservation_status == Check-Out -> kept": (df["reservation_status"] != "Check-Out").astype(int),
    "assigned != reserved -> kept": (df["assigned_room_type"] == df["reserved_room_type"]).astype(int),
    "country == PRT -> canceled": (df["country"] == "PRT").astype(int),
    "always predict kept": pd.Series(0, index=df.index),
}
print("\nONE-COLUMN RULE ACCURACY")
for name, pred in rules.items():
    print(f"{name:45s} {(pred == y).mean():.3f}")

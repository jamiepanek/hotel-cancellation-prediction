"""Step 1: load the Hotel Bookings data and inspect it. Changes nothing in the raw file."""
import sys
import pandas as pd

pd.set_option("display.width", 160, "display.max_columns", 50, "display.max_rows", 200)
df = pd.read_csv(sys.argv[1])

print("SHAPE", df.shape)
print("\nCOLUMNS / TYPE / MISSING / UNIQUE")
print(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                    "missing_pct": (df.isna().mean() * 100).round(2), "unique": df.nunique()}))
print("\nFIRST ROWS")
print(df.head(3).T)
print("\nNUMERIC SUMMARY")
print(df.describe().T.round(2))

print("\nTARGET is_canceled")
print(df["is_canceled"].value_counts(), df["is_canceled"].mean().round(4))
print("\nCANCEL RATE BY HOTEL")
print(df.groupby("hotel")["is_canceled"].agg(["size", "mean"]).round(3))
print("\nRESERVATION STATUS x TARGET")
print(pd.crosstab(df["reservation_status"], df["is_canceled"]))
print("\nDEPOSIT TYPE")
print(df.groupby("deposit_type")["is_canceled"].agg(["size", "mean"]).round(3))
print("\nMARKET SEGMENT")
print(df.groupby("market_segment")["is_canceled"].agg(["size", "mean"]).round(3))
print("\nCUSTOMER TYPE")
print(df.groupby("customer_type")["is_canceled"].agg(["size", "mean"]).round(3))
print("\nREPEATED GUEST")
print(df.groupby("is_repeated_guest")["is_canceled"].agg(["size", "mean"]).round(3))
print("\nBY YEAR")
print(df.groupby("arrival_date_year")["is_canceled"].agg(["size", "mean"]).round(3))

months = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
ym = df.assign(m=pd.Categorical(df["arrival_date_month"], months, ordered=True)) \
       .groupby(["arrival_date_year", "m"], observed=True)["is_canceled"].agg(["size", "mean"]).round(3)
print("\nBY MONTH")
print(ym)

print("\nDATA QUALITY")
print("full duplicate rows:", df.duplicated().sum(), round(df.duplicated().mean() * 100, 1), "%")
print("zero guests:", ((df["adults"].fillna(0) + df["children"].fillna(0) + df["babies"].fillna(0)) == 0).sum())
print("zero nights:", ((df["stays_in_week_nights"] + df["stays_in_weekend_nights"]) == 0).sum())
print("adr<0:", (df["adr"] < 0).sum(), " adr==0:", (df["adr"] == 0).sum(), " adr max:", df["adr"].max())
print("adults>10:", (df["adults"] > 10).sum(), " babies>=9:", (df["babies"] >= 9).sum())
print("country top 10:", df["country"].value_counts().head(10).to_dict())
print("country PRT cancel rate:", df.loc[df["country"] == "PRT", "is_canceled"].mean().round(3),
      " others:", df.loc[df["country"] != "PRT", "is_canceled"].mean().round(3))
print("agent missing cancel rate:", df.loc[df["agent"].isna(), "is_canceled"].mean().round(3))
print("company missing cancel rate:", df.loc[df["company"].isna(), "is_canceled"].mean().round(3))
print("room assigned != reserved:", (df["assigned_room_type"] != df["reserved_room_type"]).mean().round(3))
print(df.groupby(df["assigned_room_type"] != df["reserved_room_type"])["is_canceled"].mean().round(3))
print("reservation_status_date range:", df["reservation_status_date"].min(), df["reservation_status_date"].max())

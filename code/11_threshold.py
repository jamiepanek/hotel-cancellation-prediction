"""Step 11: results at different alert thresholds, with imaginary outreach costs and benefits."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

COST_PER_CONTACT = 5.0  # euro: staff time + small perk (imaginary)
SAVE_RATE = 0.15        # share of contacted real cancelers who keep the booking (imaginary)

out = Path(sys.argv[1])
t = pd.read_csv(out / "test_predictions.csv")
t["value"] = t["adr"] * t["nights"].clip(lower=1)
y, p = t["is_canceled"].values, t["p_cancel"].values
print("distinct predicted chances:", len(np.unique(p.round(6))), " days in test:", t["arrival_date"].nunique())


def row(th):
    a = p >= th
    tp, fp = (a & (y == 1)).sum(), (a & (y == 0)).sum()
    gain = SAVE_RATE * t.loc[a & (y == 1), "value"].sum()
    cost = COST_PER_CONTACT * a.sum()
    prec = tp / a.sum() if a.sum() else 0
    rec = tp / (y == 1).sum()
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return dict(threshold=th, alerts=a.sum(), alerts_per_day=round(a.sum() / t["arrival_date"].nunique()),
                TP=tp, FP=fp, FN=(y == 1).sum() - tp, precision=round(prec, 3), recall=round(rec, 3),
                f1=round(f1, 3), gain=round(gain), cost=round(cost), net=round(gain - cost))


res = pd.DataFrame([row(th) for th in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]])
fine = pd.DataFrame([row(th) for th in np.round(np.arange(0.05, 0.96, 0.01), 2)])
print(res.to_string(index=False))
print("\nbest F1 threshold:", fine.loc[fine["f1"].idxmax(), ["threshold", "f1", "net"]].to_dict())
print("best net threshold:", fine.loc[fine["net"].idxmax(), ["threshold", "f1", "net"]].to_dict())
fine.to_csv(out / "threshold_table.csv", index=False)

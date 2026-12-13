"""Step 10: feature importance (total gain) of the best model found by FLAML."""
import pickle
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
automl = pickle.load(open(out / "best_model.pkl", "rb"))
booster = automl.model.estimator.booster_
imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(1)
imp.rename("gain_pct").to_csv(out / "feature_importance.csv")
print(imp.head(12).to_string())
print("trees:", booster.num_trees(), " leaves per tree:", automl.best_config["num_leaves"])

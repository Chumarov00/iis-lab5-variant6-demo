import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .common import FEATURES, LABEL


if __name__ == "__main__":
    train = pd.read_csv("data/prepared/train.csv")
    primary = joblib.load("artifacts/model.joblib")
    experimental = RandomForestClassifier(max_depth=10, n_estimators=120, random_state=17, n_jobs=2)
    experimental.fit(train[FEATURES], train[LABEL])
    joblib.dump({**primary, "model": experimental, "name": "rf-10", "version": "projects-rf10"},
                "artifacts/model-b.joblib")

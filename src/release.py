import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import FEATURES, LABEL, save_json
from .pipeline import settings


if __name__ == "__main__":
    train = pd.read_csv("data/prepared/train.csv")
    test = pd.read_csv("data/prepared/test.csv")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=17, max_iter=500))
    model.fit(train[FEATURES], train[LABEL])
    f1 = float(f1_score(test[LABEL], model.predict(test[FEATURES])))
    if f1 < settings()["quality"]["min_f1"]:
        raise SystemExit(f"Release blocked at F1={f1:.4f}")
    base = joblib.load("artifacts/model.joblib")
    joblib.dump({**base, "name": "logreg-1.0", "version": "projects-v2", "model": model},
                "artifacts/model-v2.joblib")
    save_json("artifacts/release-v2.json", {"name": "logreg-1.0", "version": "projects-v2", "test_f1": f1})

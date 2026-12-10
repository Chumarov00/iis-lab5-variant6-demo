import json
import os
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.common import FEATURES


def test_quality_threshold():
    path = Path(os.getenv("QUALITY_METRICS", "artifacts/metrics.json"))
    metrics = json.loads(path.read_text(encoding="utf-8"))
    minimum = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["quality"]["min_f1"]
    assert metrics["f1"] >= minimum, f"QUALITY GATE BLOCKED: F1 {metrics['f1']:.4f} below {minimum:.2f}"


def test_model_load_and_predict():
    artifact = joblib.load("artifacts/model.joblib")
    row = pd.read_csv("data/prepared/test.csv").head(1)
    probabilities = artifact["model"].predict_proba(row[FEATURES])[0]
    assert len(probabilities) == 2 and abs(sum(probabilities) - 1) < 1e-8
    assert 0 <= probabilities[1] <= 1

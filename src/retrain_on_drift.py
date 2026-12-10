import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import FEATURES, LABEL, save_json
from src.drift import detect


def retrain(reference_path, current_path, output, psi_limit=.25, f1_min=.78):
    baseline = pd.read_csv(reference_path)
    incoming = pd.read_csv(current_path)
    scores = detect(baseline, incoming)
    record = {"psi": scores, "psi_limit": psi_limit, "minimum_f1": f1_min, "status": "no_retraining"}
    if max(scores.values()) > psi_limit:
        train, test = train_test_split(incoming, test_size=.25, stratify=incoming[LABEL], random_state=91)
        candidate = make_pipeline(StandardScaler(), LogisticRegression(C=.1, random_state=17, max_iter=500))
        candidate.fit(train[FEATURES], train[LABEL])
        record["candidate_f1"] = float(f1_score(test[LABEL], candidate.predict(test[FEATURES])))
        record["status"] = "passed_candidate" if record["candidate_f1"] >= f1_min else "candidate_rejected"
        if record["status"] == "passed_candidate":
            output.mkdir(parents=True, exist_ok=True)
            temporary = output / "drift-candidate.tmp"
            joblib.dump({"model": candidate, "name": "logreg-0.1", "version": "drift-candidate"}, temporary)
            os.replace(temporary, output / "drift-candidate.joblib")
    save_json(output / "retrain-report.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    retrain(args.reference, args.current, args.out)

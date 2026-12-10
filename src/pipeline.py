import argparse
import hashlib
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import FEATURES, LABEL, save_json


def settings():
    return yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))


def prepare():
    data = pd.read_csv("data/raw.csv")
    seed = settings()["split"]["seed"]
    train_and_val, test = train_test_split(data, test_size=.2, stratify=data[LABEL], random_state=seed)
    train, val = train_test_split(train_and_val, test_size=.25, stratify=train_and_val[LABEL], random_state=seed)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        path = Path("data/prepared") / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(path, index=False)
        print(f"{name}: {len(split)}")


def train():
    args = settings()["train"]
    seed = args["seed"]
    configs = [
        ("logreg-0.1", {"C": .1}), ("logreg-1.0", {"C": 1.}), ("logreg-5.0", {"C": 5.}),
        ("rf-4", {"max_depth": 4, "n_estimators": 90}),
        ("rf-10", {"max_depth": 10, "n_estimators": 120}),
    ]
    train_data, val = (pd.read_csv(f"data/prepared/{name}.csv") for name in ("train", "val"))
    raw_hash = hashlib.sha256(Path("data/raw.csv").read_bytes()).hexdigest()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("project-deadline-v6")
    runs, best = [], None
    for name, params in configs:
        if name.startswith("logreg"):
            model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=500, **params))
        else:
            model = RandomForestClassifier(random_state=seed, n_jobs=2, **params)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"config": name, "seed": seed, "data_sha256": raw_hash, **params})
            model.fit(train_data[FEATURES], train_data[LABEL])
            predicted = model.predict(val[FEATURES])
            results = {"val_f1": float(f1_score(val[LABEL], predicted)),
                       "val_precision": float(precision_score(val[LABEL], predicted, zero_division=0)),
                       "val_recall": float(recall_score(val[LABEL], predicted, zero_division=0))}
            mlflow.log_metrics(results)
            runs.append({"model": name, **params, **results, "run_id": run.info.run_id})
            print(f"{name}: {results}", flush=True)
            if best is None or results["val_f1"] > best[0]:
                best = (results["val_f1"], name, model, run.info.run_id)
    _, name, winner, run_id = best
    model_path = Path("artifacts/model.joblib")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": winner, "name": name, "version": args["model_version"], "run_id": run_id,
                 "data_sha256": raw_hash}, model_path)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(model_path), artifact_path="model")
        # A registered sklearn flavor is needed to serve and stage the model in MLflow.
        if os.getenv("MLFLOW_REGISTER") == "1":
            mlflow.sklearn.log_model(winner, "sklearn_model", registered_model_name="ProjectDeadlineRisk",
                                             input_example=val[FEATURES].head(3))
            tracking = mlflow.MlflowClient()
            registered = tracking.search_model_versions(f"name='ProjectDeadlineRisk' AND run_id='{run_id}'")
            model_version = max(registered, key=lambda version: int(version.version))
            tracking.set_registered_model_alias(model_version.name, "staging", model_version.version)
            print(f"Registry staging: {model_version.name} v{model_version.version}")
    save_json("artifacts/runs.json", {"best": name, "runs": runs, "raw_sha256": raw_hash})


def evaluate(dataset, destination, explain=False):
    model_info = joblib.load("artifacts/model.joblib")
    frame = pd.read_csv(dataset)
    truth = frame[LABEL]
    predicted = model_info["model"].predict(frame[FEATURES])
    results = {"f1": float(f1_score(truth, predicted)), "recall": float(recall_score(truth, predicted, zero_division=0)),
               "precision": float(precision_score(truth, predicted, zero_division=0)),
               "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
               "rows": len(frame), "positive_rate": float(truth.mean()), "model": model_info["name"]}
    if explain:
        scores = permutation_importance(model_info["model"], frame[FEATURES], truth,
                                        n_repeats=settings()["evaluate"]["permutations"],
                                        scoring="f1", random_state=345)
        results["importance"] = [{"name": f, "mean_drop_f1": float(score), "std": float(std)}
                                 for f, score, std in sorted(zip(FEATURES, scores.importances_mean,
                                                                 scores.importances_std),
                                                              key=lambda e: -e[1])]
    save_json(destination, results)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--dataset", default="data/prepared/test.csv")
    parser.add_argument("--output", default="artifacts/metrics.json")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train()
    else:
        evaluate(args.dataset, args.output, args.explain)

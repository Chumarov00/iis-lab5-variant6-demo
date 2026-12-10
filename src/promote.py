import json

import mlflow

from .pipeline import settings


if __name__ == "__main__":
    from pathlib import Path

    f1 = json.loads(Path("artifacts/metrics.json").read_text())["f1"]
    if f1 < settings()["quality"]["min_f1"]:
        raise SystemExit("Quality gate blocked promotion")
    client = mlflow.MlflowClient("sqlite:///mlflow.db")
    model = client.get_model_version_by_alias("ProjectDeadlineRisk", "staging")
    client.set_registered_model_alias(model.name, "production", model.version)
    print(f"Production alias: {model.name} v{model.version}")

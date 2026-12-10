import json
import logging
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .common import FEATURES

log = logging.getLogger("uvicorn.error")
PREDICTIONS = Counter("ml_predictions", "Predictions by model and decision", ("model", "decision"))
LATENCY = Histogram("ml_prediction_seconds", "Model latency", ("model",))
MODELS = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    MODELS["default"] = joblib.load(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    alternate = Path(os.getenv("MODEL_B_PATH", "artifacts/model-b.joblib"))
    if alternate.is_file():
        MODELS["b"] = joblib.load(alternate)
    sample = pd.DataFrame([[2, 20, 10, 4, 1, 0, 3, .2]], columns=FEATURES)
    for model in MODELS.values():
        model["model"].predict_proba(sample)
    yield
    MODELS.clear()


app = FastAPI(title="Оценка риска срыва срока задачи", version="1.0", lifespan=lifespan,
              root_path=os.getenv("ROOT_PATH", ""))


class ProjectRisk(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    open_tasks: int = Field(ge=0, le=500)
    estimated_hours: float = Field(ge=0, le=20000)
    logged_hours: float = Field(ge=0, le=20000)
    days_left: int = Field(ge=0, le=730)
    blocked_tasks: int = Field(ge=0, le=500)
    scope_changes: int = Field(ge=0, le=500)
    team_size: int = Field(ge=1, le=1000)
    past_delay_rate: float = Field(ge=0, le=1)


@app.get("/health")
def health():
    if "default" not in MODELS:
        raise HTTPException(503, "Model has not loaded")
    return {"ok": True, "model_version": MODELS["default"]["version"], "pod": socket.gethostname(),
            "variants": list(MODELS)}


@app.post("/predict")
def predict(body: ProjectRisk, x_model_variant: str | None = Header(default=None)):
    if body.blocked_tasks > body.open_tasks:
        raise HTTPException(422, "blocked_tasks exceeds open_tasks")
    selected = (x_model_variant or "default").lower()
    if selected not in MODELS:
        raise HTTPException(404, "Requested model variant is unavailable")
    model = MODELS[selected]
    with LATENCY.labels(model["version"]).time():
        features = body.model_dump()
        frame = pd.DataFrame([features], columns=FEATURES)
        probability = float(model["model"].predict_proba(frame)[0, 1])
        result = {"risk": round(probability, 6), "late": probability >= .5, "model_version": model["version"],
                  "variant": selected, "pod": socket.gethostname()}
    PREDICTIONS.labels(model["version"], str(result["late"]).lower()).inc()
    record = json.dumps({"event": "prediction", "features": features, **result}, ensure_ascii=False)
    log.info("%s", record)
    if path := os.getenv("PREDICTION_LOG"):
        with Path(path).open("a", encoding="utf-8") as file:
            file.write(record + "\n")
    return result


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

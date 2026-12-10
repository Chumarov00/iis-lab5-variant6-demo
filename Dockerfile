# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS dependencies
WORKDIR /build
COPY requirements-serve.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip wheel -w /wheels -r requirements-serve.txt

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN groupadd --gid 10001 ml && useradd --uid 10001 --gid 10001 --no-create-home ml
WORKDIR /srv
RUN --mount=type=bind,from=dependencies,source=/wheels,target=/wheels pip install --no-index --no-cache-dir /wheels/*.whl
COPY src ./src
ARG MODEL_FILE=model.joblib
COPY artifacts/${MODEL_FILE} ./artifacts/model.joblib
COPY artifacts/model-b.joblib ./artifacts/model-b.joblib
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

"""Recreate the recorded synthetic results; this is not a new training run."""
import json
from pathlib import Path
import mlflow

mlflow.set_tracking_uri('sqlite:////data/mlflow.db')
experiment = mlflow.set_experiment('ЛР 5 — сохранённые результаты')
if not mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=1).empty:
    raise SystemExit(0)
record = json.loads(Path('/app/runs.json').read_text(encoding='utf-8'))
for run in record['runs']:
    with mlflow.start_run(run_name=run['model']):
        mlflow.set_tag('source', 'Recorded synthetic lab results; imported for demonstration')
        mlflow.set_tag('original_run_id', run['run_id'])
        for key in ('C', 'max_depth', 'n_estimators'):
            if key in run:
                mlflow.log_param(key, run[key])
        for key in ('val_f1', 'val_precision', 'val_recall'):
            mlflow.log_metric(key, run[key])


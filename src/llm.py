import argparse
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx
import pika
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .common import save_json

app = FastAPI(title="Сводка по проекту через очередь", version="1.0")
QUEUE = os.getenv("LLM_QUEUE", "lab5-project-summary")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11445")
STORE = Path(os.getenv("LLM_JOB_DB", "llm-jobs.sqlite")).resolve()


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: str = Field(min_length=1, max_length=70)
    closed: int = Field(ge=0, le=500)
    blocked: int = Field(ge=0, le=500)
    note: str = Field(max_length=180)


def db():
    handle = sqlite3.connect(STORE, timeout=15)
    handle.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT, result TEXT)")
    return handle


def rabbit():
    url = os.getenv("RABBIT_URL", "amqp://project:local-lab-only@127.0.0.1:15673/%2f")
    options = pika.URLParameters(url)
    options.heartbeat = 600
    options.blocked_connection_timeout = 10
    return pika.BlockingConnection(options)


@app.post("/summarize", status_code=202)
def submit(brief: Brief):
    job = uuid.uuid4().hex
    with db() as handle:
        handle.execute("INSERT INTO jobs VALUES (?, 'queued', NULL)", (job,))
    try:
        with rabbit() as conn:
            ch = conn.channel()
            ch.queue_declare(QUEUE, durable=True)
            ch.confirm_delivery()
            ch.basic_publish("", QUEUE, json.dumps({"job": job, "payload": brief.model_dump()}, ensure_ascii=False),
                             pika.BasicProperties(content_type="application/json", delivery_mode=2), mandatory=True)
    except (pika.exceptions.AMQPError, OSError):
        with db() as handle:
            handle.execute("UPDATE jobs SET status='failed' WHERE id=?", (job,))
        raise HTTPException(503, "Broker unavailable")
    return {"job_id": job, "status": "queued"}


@app.get("/summarize/{job_id}")
def status(job_id: str):
    with db() as handle:
        row = handle.execute("SELECT status, result FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown job")
    return {"job_id": job_id, "status": row[0], "result": json.loads(row[1]) if row[1] else None}


def sample_rss(stop, samples):
    container = os.getenv("OLLAMA_CONTAINER")
    if not container:
        return
    while not stop.is_set():
        try:
            result = subprocess.run([os.getenv("DOCKER_CLI", "docker"), "top", container, "-eo", "pid,rss,comm"],
                                    capture_output=True, text=True, timeout=10, check=True)
            rss = sum(int(line.strip().split()[1]) for line in result.stdout.splitlines()[1:] if line.strip())
            samples.append(rss / 1024)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        stop.wait(.25)


def generate(payload):
    prompt = ("Составь короткую сводку из одного предложения по этим данным. Не придумывай новые сведения. "
              f"Название проекта: {payload['project']}. Выполнено {payload['closed']} задач. "
              f"Отдельно есть ещё {payload['blocked']} заблокированных задач. "
              f"Комментарий: {payload['note']}. Включи название проекта, оба количества и комментарий в ответ. Сводка:")
    parts, samples = [], []
    stop = threading.Event()
    monitor = threading.Thread(target=sample_rss, args=(stop, samples), daemon=True)
    monitor.start()
    started = time.perf_counter()
    first = final = None
    try:
        with httpx.Client(base_url=OLLAMA, timeout=180, trust_env=False) as client:
            with client.stream("POST", "/api/generate", json={"model": MODEL, "prompt": prompt,
                               "stream": True, "keep_alive": "90s",
                               "options": {"seed": 180, "temperature": 0.1, "num_predict": 96,
                                           "num_ctx": 512, "num_thread": 2}}) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    token = json.loads(line)
                    if "error" in token:
                        raise RuntimeError(token["error"])
                    if text := token.get("response"):
                        if first is None:
                            first = time.perf_counter() - started
                        parts.append(text)
                    if token.get("done"):
                        final = token
    finally:
        stop.set()
        monitor.join(4)
    if first is None or final is None:
        raise RuntimeError("No complete response from model")
    duration = final.get("eval_duration") or 0
    return {"text": "".join(parts).strip(), "ttft_s": round(first, 4), "total_seconds": round(time.perf_counter() - started, 4),
            "tokens": final.get("eval_count"), "tokens_per_s": round(final["eval_count"] / (duration / 1e9), 2) if duration else None,
            "load_seconds": round(final.get("load_duration", 0) / 1e9, 4),
            "container_rss_mib": round(max(samples), 1) if samples else None}


def work(limit):
    with rabbit() as conn:
        channel = conn.channel()
        channel.queue_declare(QUEUE, durable=True)
        channel.basic_qos(prefetch_count=1)
        completed = 0
        for delivery, _, body in channel.consume(QUEUE, inactivity_timeout=4):
            if delivery is None:
                continue
            task = json.loads(body)
            with db() as handle:
                previous = handle.execute("SELECT status FROM jobs WHERE id=?", (task["job"],)).fetchone()
                if previous and previous[0] != "done":
                    handle.execute("UPDATE jobs SET status='running' WHERE id=?", (task["job"],))
            if previous and previous[0] != "done":
                try:
                    result = generate(task["payload"])
                    state = "done"
                except Exception as error:
                    result = {"error": str(error)}
                    state = "failed"
                with db() as handle:
                    handle.execute("UPDATE jobs SET status=?, result=? WHERE id=?",
                                   (state, json.dumps(result, ensure_ascii=False), task["job"]))
            channel.basic_ack(delivery.delivery_tag)
            completed += 1
            if limit and completed >= limit:
                break


SCENARIOS = [
    ("Сайт", 7, 2, "Макет готов, требуется согласование."),
    ("Расписание", 3, 0, "Срок без изменений."),
    ("Склад", 16, 5, "Поставщик ждёт смету."),
    ("Мобильное приложение", 9, 1, "Тестирование продолжается."),
    ("Витрина", 12, 4, "Нужны материалы от дизайнера."),
    ("Отчётность", 6, 3, "Подтверждена проверка данных."),
    ("Интеграция", 21, 2, "Команда уточняет форматы."),
    ("База заявок", 4, 8, "Не хватает доступов для тестов."),
    ("Обновление кабинета", 10, 0, "Показ назначен на пятницу."),
    ("Архив", 2, 1, "Проверяется перенос документов."),
]


def evaluate(out):
    with httpx.Client(base_url="http://127.0.0.1:15006", timeout=10, trust_env=False) as client:
        jobs, results = [], []
        for case in SCENARIOS:
            brief = dict(zip(("project", "closed", "blocked", "note"), case))
            started = time.perf_counter()
            response = client.post("/summarize", json=brief)
            assert response.status_code == 202, response.text
            jobs.append((brief, response.json()["job_id"], round(1000 * (time.perf_counter()-started), 1)))
        for brief, uid, queue_ms in jobs:
            until = time.perf_counter() + 360
            record = {"status": "timeout"}
            while time.perf_counter() < until:
                response = client.get(f"/summarize/{uid}")
                response.raise_for_status()
                record = response.json()
                if record["status"] in {"done", "failed"}:
                    break
                time.sleep(.4)
            if record["status"] != "done":
                results.append({"input": brief, "status": record["status"], "job_id": uid,
                                "result": record.get("result"), "submit_ms": queue_ms})
                save_json(out, results)
                print(f"{brief['project']}: {record['status']}", flush=True)
                continue
            result = record["result"]
            original_numbers = {brief["closed"], brief["blocked"]}
            seen = set(map(int, re.findall(r"\b\d+\b", result["text"])))
            result.update({"input": brief, "job_id": uid, "submit_ms": queue_ms,
                           "both_numbers_given": original_numbers.issubset(seen),
                           "extra_numbers": sorted(seen - original_numbers)})
            results.append(result)
            save_json(out, results)
            print(f"{brief['project']}: {result['ttft_s']}s, {result['tokens_per_s']} tokens/s, {result['text']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["worker", "evaluate"])
    parser.add_argument("--out", default="evidence/llm.json")
    parser.add_argument("--count", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "worker":
        work(args.count)
    else:
        evaluate(args.out)

import itertools
import json
import socket
import time

import httpx
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

BACKEND_HOST = "model-serving"
BACKEND_PORT = 8080
LABELS = {0: "Tidak Layak", 1: "Layak"}

REQUESTS = Counter("model_requests_total",
                   "Jumlah request inferensi", ["replica", "status"])
LATENCY = Histogram(
    "model_inference_latency_seconds",
    "Latensi inferensi",
    ["replica"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTIONS = Counter("model_predictions_total",
                      "Jumlah prediksi per kelas", ["label"])
WIND_SPEED = Histogram("input_wind_speed", "Distribusi input wind_speed", buckets=(
    5, 10, 15, 18, 20, 25, 30, 40))
PRESSURE_DROP = Histogram(
    "input_pressure_drop_3h_shifted",
    "Distribusi pressure_drop_3h + 2 (digeser agar sum tidak negatif)",
    buckets=(0, 1, 2, 3, 4, 5, 6, 8, 12),
)
RAIN = Histogram("input_rain", "Distribusi input rain",
                 buckets=(0, 0.5, 1, 2, 5, 10, 20))

INPUT_METRICS = {"wind_speed": WIND_SPEED,
                 "pressure_drop_3h": PRESSURE_DROP, "rain": RAIN}

app = FastAPI()
client = httpx.AsyncClient(timeout=30)
counter = itertools.count()


def replicas():
    try:
        infos = socket.getaddrinfo(
            BACKEND_HOST, BACKEND_PORT, family=socket.AF_INET, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return []
    return sorted({info[4][0] for info in infos})


def record_inputs(payload):
    split = payload.get("dataframe_split")
    if not split:
        return
    columns = split.get("columns", [])
    for row in split.get("data", []):
        values = dict(zip(columns, row))
        for name, metric in INPUT_METRICS.items():
            if name in values:
                value = float(values[name])
                if name == "pressure_drop_3h":
                    value = max(value + 2, 0)
                metric.observe(value)


@app.post("/invocations")
async def invocations(request: Request):
    body = await request.body()
    try:
        record_inputs(json.loads(body))
    except (ValueError, TypeError, AttributeError):
        pass

    targets = replicas()
    if not targets:
        return Response(content='{"error": "tidak ada replika"}', status_code=503, media_type="application/json")

    replica = targets[next(counter) % len(targets)]
    start = time.perf_counter()
    try:
        upstream = await client.post(
            f"http://{replica}:{BACKEND_PORT}/invocations",
            content=body,
            headers={"Content-Type": "application/json"},
        )
    except httpx.HTTPError:
        REQUESTS.labels(replica=replica, status="502").inc()
        return Response(content='{"error": "replika tidak dapat dihubungi"}', status_code=502, media_type="application/json")

    LATENCY.labels(replica=replica).observe(time.perf_counter() - start)
    REQUESTS.labels(replica=replica, status=str(upstream.status_code)).inc()

    if upstream.status_code == 200:
        try:
            for value in upstream.json().get("predictions", []):
                PREDICTIONS.labels(label=LABELS.get(
                    int(value), str(value))).inc()
        except (ValueError, TypeError, AttributeError):
            pass

    return Response(content=upstream.content, status_code=upstream.status_code, media_type="application/json")


@app.get("/health")
async def health():
    return {"status": "ok", "replicas": replicas()}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

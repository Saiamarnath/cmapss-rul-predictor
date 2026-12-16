"""FastAPI service. It only knows MLflow's pyfunc API, so it never imports PyTorch itself.

MODEL_URI=models:/ada-rul@champion uvicorn src.serve:app --port 8000
"""

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, FiniteFloat

from src.data import FEATURES, WINDOW_SIZE

REQUESTS = Counter("ada_requests_total", "HTTP requests", ["path", "status"])
LATENCY = Histogram("ada_request_latency_seconds", "HTTP request latency", ["path"])

Timestep = Annotated[list[FiniteFloat], Field(min_length=len(FEATURES), max_length=len(FEATURES))]


class PredictRequest(BaseModel):
    """One engine's last 50 cycles, oldest first, in raw sensor units."""

    sensors: Annotated[list[Timestep], Field(min_length=WINDOW_SIZE, max_length=WINDOW_SIZE)]


class PredictResponse(BaseModel):
    rul_cycles: float
    model_run_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load before accepting traffic. If loading fails the process exits and K8s restarts it."""
    app.state.model = mlflow.pyfunc.load_model(os.environ["MODEL_URI"])
    yield


app = FastAPI(title="ADA-Ops RUL API", lifespan=lifespan)


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    start = time.perf_counter()
    status = 500  # kept if the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Use the route, not the raw URL, so random URLs can't create endless label values.
        route = request.scope.get("route")
        path = route.path if route else "unknown"
        REQUESTS.labels(path, status).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """FastAPI's default 422 echoes the input back, which crashes (500) if the input has NaN."""
    details = [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]
    return JSONResponse({"detail": details}, status_code=422)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    """Run id shows which model this pod holds, e.g. to confirm a rollback."""
    return {"status": "ok", "model_run_id": request.app.state.model.metadata.run_id}


@app.post("/predict")
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Plain `def`: FastAPI runs it in a thread, so inference doesn't block /health."""
    model = request.app.state.model
    batch = np.array([body.sensors], dtype=np.float64)
    rul = model.predict(batch)[0]
    return PredictResponse(rul_cycles=float(rul), model_run_id=model.metadata.run_id)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

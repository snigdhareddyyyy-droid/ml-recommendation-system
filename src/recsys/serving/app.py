"""FastAPI inference service.

Exposes recommendation, health, and Prometheus metrics endpoints. The two-stage
recommender and A/B router are constructed once on startup. Request latency and
per-arm traffic are exported so the p99 latency SLA can be tracked in Grafana.
"""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app

from recsys.serving.ab import ABRouter
from recsys.serving.recommender import Recommender
from recsys.serving.schemas import (
    HealthResponse,
    RecommendedItem,
    RecommendRequest,
    RecommendResponse,
)
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)

REQUEST_LATENCY = Histogram(
    "recsys_request_latency_seconds",
    "End-to-end recommendation latency",
    ["variant"],
    buckets=(0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.25, 0.5),
)
REQUEST_COUNT = Counter("recsys_requests_total", "Total recommendation requests", ["variant"])

app = FastAPI(title="Recommender API", version="0.1.0")
app.mount("/metrics", make_asgi_app())

_state: dict = {}


@app.on_event("startup")
def _startup() -> None:
    cfg = load_config()
    _state["recommender"] = Recommender(cfg).load()
    _state["router"] = ABRouter("ranker_vs_retrieval", control_weight=0.5)
    log.info("Service ready")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    rec: Recommender | None = _state.get("recommender")
    return HealthResponse(
        status="ok" if rec else "starting",
        retrieval_loaded=bool(rec and rec.index is not None),
        ranker_loaded=bool(rec and rec.ranker is not None),
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    rec: Recommender = _state.get("recommender")
    router: ABRouter = _state.get("router")
    if rec is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    variant = router.assign(req.user_id) if rec.known_user(req.user_id) else "cold_start"
    start = time.perf_counter()
    items = rec.recommend(req.user_id, req.k, variant, exclude_seen=req.exclude_seen)
    elapsed = time.perf_counter() - start

    REQUEST_LATENCY.labels(variant=variant).observe(elapsed)
    REQUEST_COUNT.labels(variant=variant).inc()

    return RecommendResponse(
        user_id=req.user_id,
        model_variant=variant,
        items=[RecommendedItem(item_id=i, score=s) for i, s in items],
        latency_ms=round(elapsed * 1000, 2),
    )

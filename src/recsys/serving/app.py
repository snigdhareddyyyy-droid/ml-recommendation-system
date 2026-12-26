"""FastAPI inference with lifespan-managed artifacts and bounded request concurrency."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from anyio import Semaphore, WouldBlock, to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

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


def load_recommender() -> Recommender:
    return Recommender(load_config()).load()


def create_app(recommender_factory=None, max_inflight: int | None = None) -> FastAPI:
    factory = recommender_factory or load_recommender
    inflight = max_inflight if max_inflight is not None else int(os.getenv("RECSYS_MAX_INFLIGHT", "8"))
    if inflight <= 0:
        raise ValueError("RECSYS_MAX_INFLIGHT must be positive")

    registry = CollectorRegistry()
    ready = Gauge("recsys_ready", "Verified inference artifacts are ready", registry=registry)
    count = Counter("recsys_requests_total", "Recommendation HTTP responses", ["variant", "status"],
                    registry=registry)
    latency = Histogram(
        "recsys_request_latency_seconds", "Recommendation HTTP handler duration",
        ["variant", "status"], registry=registry,
        buckets=(.001, .0025, .005, .01, .02, .03, .04, .05, .06, .08, .1, .25, .5, 1, 2.5),
    )

    @asynccontextmanager
    async def lifespan(service):
        service.state.recommender = factory()
        service.state.router = ABRouter("ranker_vs_retrieval", control_weight=.5)
        service.state.slots = Semaphore(inflight)
        ready.set(1)
        log.info("Service ready with %d inference slots", inflight)
        try:
            yield
        finally:
            ready.set(0)
            service.state.recommender = None

    service = FastAPI(title="Recommender API", version="0.2.0", lifespan=lifespan)
    service.state.recommender = None

    @service.middleware("http")
    async def measure(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/recommend":
            return await call_next(request)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            labels = {"variant": getattr(request.state, "variant", "unassigned"), "status": str(status)}
            count.labels(**labels).inc()
            latency.labels(**labels).observe(time.perf_counter() - started)

    @service.get("/live")
    def live():
        return {"status": "ok"}

    @service.get("/health", response_model=HealthResponse)
    @service.get("/ready", response_model=HealthResponse)
    def readiness(response: Response) -> HealthResponse:
        rec = service.state.recommender
        if rec is None:
            response.status_code = 503
        return HealthResponse(status="ok" if rec is not None else "unready",
                              retrieval_loaded=bool(rec and rec.index is not None),
                              ranker_loaded=bool(rec and rec.ranker is not None))

    @service.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @service.post("/recommend", response_model=RecommendResponse)
    async def recommend(req: RecommendRequest, request: Request) -> RecommendResponse:
        rec = service.state.recommender
        if rec is None:
            raise HTTPException(503, "Model not loaded")
        if req.k > rec.top_k:
            raise HTTPException(422, "k exceeds configured retrieval candidate count")
        variant = service.state.router.assign(req.user_id) if rec.known_user(req.user_id) else "cold_start"
        request.state.variant = variant
        slots = service.state.slots
        try:
            slots.acquire_nowait()
        except WouldBlock as exc:
            raise HTTPException(503, "Inference capacity reached", headers={"Retry-After": "1"}) from exc
        started = time.perf_counter()
        try:
            items = await to_thread.run_sync(rec.recommend, req.user_id, req.k, variant, req.exclude_seen)
            return RecommendResponse(
                user_id=req.user_id, model_variant=variant,
                items=[RecommendedItem(item_id=item, score=score) for item, score in items],
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            log.exception("Recommendation failed for variant %s", variant)
            raise HTTPException(500, "Recommendation failed") from exc
        finally:
            slots.release()

    return service


app = create_app()

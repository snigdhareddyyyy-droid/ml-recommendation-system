import asyncio
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from recsys.serving.app import create_app


class FakeRecommender:
    top_k = 3
    index = ranker = object()

    def known_user(self, user):
        return user in {42, 43}

    def recommend(self, user, k, variant, exclude_seen):
        if user == 43:
            raise RuntimeError("private failure detail")
        return [(22 if exclude_seen else 11, 1.)]


def test_lifespan_readiness_validation_and_metrics():
    app = create_app(FakeRecommender)
    client = TestClient(app)
    assert client.get("/live").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.post("/recommend", json={"user_id": 42}).status_code == 503
    with client:
        assert client.get("/health").json()["ranker_loaded"]
        assert client.post("/recommend", json={"user_id": "42", "k": 1}).status_code == 422
        assert client.post("/recommend", json={"user_id": 42, "k": 4}).status_code == 422
        response = client.post("/recommend", json={"user_id": 42, "k": 1, "exclude_seen": False})
        assert response.json()["items"] == [{"item_id": 11, "score": 1.}]
        assert client.post("/recommend", json={"user_id": 100, "k": 1}).json()["model_variant"] == "cold_start"
        error = client.post("/recommend", json={"user_id": 43, "k": 1})
        assert error.status_code == 500
        assert error.json() == {"detail": "Recommendation failed"}
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert 'recsys_requests_total{status="422",variant="unassigned"} 2.0' in metrics.text
        assert 'recsys_requests_total{status="200",variant="cold_start"} 1.0' in metrics.text
        assert 'recsys_ready 1.0' in metrics.text
    assert client.get("/ready").status_code == 503


def test_failed_artifact_startup_is_visible():
    def fail():
        raise ValueError("bad artifacts")

    with pytest.raises(ValueError, match="bad artifacts"):
        with TestClient(create_app(fail)):
            pass


def test_overload_releases_capacity():
    started, release = threading.Event(), threading.Event()

    class Slow(FakeRecommender):
        def recommend(self, *args):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test did not release inference")
            return super().recommend(*args)

    async def scenario():
        app = create_app(Slow, max_inflight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                first = asyncio.create_task(client.post("/recommend", json={"user_id": 42, "k": 1}))
                try:
                    assert await asyncio.to_thread(started.wait, 2)
                    other = await client.post("/recommend", json={"user_id": 42, "k": 1})
                    assert other.status_code == 503
                    assert other.headers["retry-after"] == "1"
                finally:
                    release.set()
                assert (await first).status_code == 200
                assert (await client.post("/recommend", json={"user_id": 42, "k": 1})).status_code == 200

    asyncio.run(scenario())

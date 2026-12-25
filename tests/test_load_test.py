import asyncio

import httpx

from scripts.load_test import run


def test_paced_load_counts_failures_and_dropped_requests():
    async def handler(request):
        await asyncio.sleep(.025)
        return httpx.Response(503)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run(client, "http://test", [42], rps=200, duration=.05, concurrency=1)

    report = asyncio.run(scenario())
    assert report["scheduled"] == report["errors"] == 10
    assert report["client_dropped"] > 0
    assert report["sent"] == report["statuses"]["503"]
    assert report["client_dropped"] + report["sent"] == report["scheduled"]
    assert report["error_rate"] == 1
    assert report["latency_ms"] is None

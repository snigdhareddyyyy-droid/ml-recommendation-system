"""Paced HTTP load test with bounded concurrency and explicit failure accounting."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


def percentiles(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))


async def run(client, url, users, *, rps, duration, concurrency, k=10, seed=42,
              unknown_fraction=0.0, exclude_seen=True):
    if (not len(users) or rps <= 0 or duration <= 0 or concurrency <= 0
            or not 0 <= unknown_fraction <= 1 or not 1 <= k <= 100):
        raise ValueError("Invalid load settings or empty original-ID cohort")
    total = int(rps * duration)
    if not total:
        raise ValueError("Offered load must schedule at least one request")
    loop = asyncio.get_running_loop()
    rng = random.Random(seed)
    unknown = int(max(users)) + 1
    statuses, failures, variants = Counter(), Counter(), Counter()
    latencies, schedule_lag = [], []
    pending = set()
    started = loop.time()

    async def request(user, scheduled):
        sent = loop.time()
        schedule_lag.append(max(0, (sent - scheduled) * 1000))
        try:
            response = await client.post(f"{url.rstrip('/')}/recommend", json={
                "user_id": user, "k": k, "exclude_seen": exclude_seen,
            })
        except httpx.RequestError as exc:
            failures[type(exc).__name__] += 1
            return
        statuses[str(response.status_code)] += 1
        if response.status_code != 200:
            failures[f"http_{response.status_code}"] += 1
            return
        try:
            body = response.json()
            items = [item["item_id"] for item in body["items"]]
            variant = body["model_variant"]
            if (body["user_id"] != user or len(items) > k or len(set(items)) != len(items)
                    or variant not in {"control", "treatment", "cold_start"}):
                raise ValueError("Unexpected recommendation payload")
        except (TypeError, ValueError, KeyError):
            failures["invalid_response"] += 1
            return
        variants[variant] += 1
        latencies.append((loop.time() - sent) * 1000)

    for tick in range(total):
        scheduled = started + tick / rps
        delay = scheduled - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        if len(pending) >= concurrency:
            failures["client_concurrency_limit"] += 1
            continue
        user = unknown if rng.random() < unknown_fraction else int(rng.choice(users))
        task = asyncio.create_task(request(user, scheduled))
        pending.add(task)
        task.add_done_callback(pending.discard)
    if pending:
        await asyncio.gather(*pending)
    remaining = started + duration - loop.time()
    if remaining > 0:
        await asyncio.sleep(remaining)
    elapsed = loop.time() - started
    dropped = failures["client_concurrency_limit"]
    sent = total - dropped
    successful = len(latencies)
    return {
        "target_rps": rps, "duration_seconds": duration, "elapsed_seconds": elapsed,
        "scheduled": total, "sent": sent, "successful": successful,
        "errors": total - successful, "error_rate": (total - successful) / total,
        "client_dropped": dropped, "statuses": dict(statuses), "failure_counts": dict(failures),
        "served_variants": dict(variants), "sent_rps": sent / elapsed,
        "successful_rps": successful / elapsed, "latency_ms": percentiles(latencies),
        "schedule_lag_ms": percentiles(schedule_lag), "concurrency": concurrency,
        "k": k, "seed": seed, "exclude_seen": exclude_seen, "unknown_fraction": unknown_fraction,
    }


async def benchmark(args):
    mapping = pd.read_parquet(args.user_map, columns=["idx"])
    users = mapping.index.to_numpy(dtype=np.int64)
    if len(np.unique(users)) != len(users) or not len(users) or (users < 0).any():
        raise ValueError("Mapping must contain unique nonnegative original user IDs")
    async with httpx.AsyncClient(
        timeout=args.timeout, limits=httpx.Limits(max_connections=args.concurrency,
                                                 max_keepalive_connections=args.concurrency),
    ) as client:
        (await client.get(f"{args.url.rstrip('/')}/ready")).raise_for_status()
        if args.warmup:
            await run(client, args.url, users, rps=args.rps, duration=args.warmup,
                      concurrency=args.concurrency, k=args.k, seed=args.seed + 1,
                      unknown_fraction=args.unknown_fraction, exclude_seen=args.exclude_seen)
        return await run(client, args.url, users, rps=args.rps, duration=args.duration,
                         concurrency=args.concurrency, k=args.k, seed=args.seed,
                         unknown_fraction=args.unknown_fraction, exclude_seen=args.exclude_seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--user-map", type=Path, default=Path("data/processed/user_map.parquet"))
    parser.add_argument("--rps", type=int, default=100)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--warmup", type=float, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unknown-fraction", type=float, default=0)
    parser.add_argument("--exclude-seen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.timeout <= 0:
        parser.error("Warmup must be nonnegative and timeout must be positive")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    result = asyncio.run(benchmark(args))
    result.update(platform=platform.platform(), warmup_seconds=args.warmup, url=args.url,
                  user_map=str(args.user_map), timeout_seconds=args.timeout)
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            out.write(report + "\n")


if __name__ == "__main__":
    main()

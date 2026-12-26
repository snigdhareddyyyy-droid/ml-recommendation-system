"""Controlled validation-only FAISS recall, quality, coverage and latency benchmark."""

import argparse
import json
import platform
import time
from pathlib import Path

import faiss
import numpy as np

from recsys.evaluation.evaluate_faiss import exact_reference, validation_sets
from recsys.evaluation.metrics import evaluate_recommendations
from recsys.retrieval.ann_index import ANNIndex, positive_int
from recsys.retrieval.embedding_archive import EmbeddingArchive
from recsys.retrieval.search import search_unseen
from recsys.utils.config import load_config


def neighbor_recall(recommendations, reference, k):
    """Mean recall of the exact eligible top-k neighbors for each query."""
    recalls = []
    for user, exact in reference.items():
        relevant = set(exact[:k])
        if relevant:
            recalls.append(len(set(recommendations[user][:k]) & relevant) / len(relevant))
    return float(np.mean(recalls)) if recalls else 0.0


def benchmark_index(index, archive, seen, truth, ks, repeats, reference=None):
    k = max(ks)
    queries = list(zip(archive.user_ids, archive.user_vectors, strict=True))
    for user, vector in queries[:32]:
        search_unseen(index, vector, seen.get(int(user), set()), k)
    times_ms = []
    recommendations = {}
    expanded = 0
    calls = 0
    for repeat in range(repeats):
        for user, vector in queries:
            user = int(user)
            started = time.perf_counter_ns()
            result = search_unseen(index, vector, seen.get(user, set()), k)
            times_ms.append((time.perf_counter_ns() - started) / 1_000_000)
            if repeat == 0:
                recommendations[user] = result.items.tolist()
                calls += result.search_calls
                expanded += result.final_nprobe != index.nprobe
    if reference is None:
        reference = recommendations
    catalog = set().union(*(set(items) for items in recommendations.values()))
    expected = {user: min(k, len(archive.item_ids) - len(seen.get(user, set())))
                for user in recommendations}
    filled = sum(map(len, recommendations.values()))
    eligible_slots = sum(expected.values())
    percentiles = np.percentile(times_ms, [50, 95, 99])
    result = {
        "index_type": index.index_type,
        "nlist": index.nlist,
        "nprobe": index.nprobe,
        "neighbor_recall": {f"recall@{cutoff}": neighbor_recall(recommendations, reference, cutoff)
                            for cutoff in ks},
        "recommendation_metrics": evaluate_recommendations(recommendations, truth, ks),
        "candidate_fill": filled / eligible_slots if eligible_slots else 1.0,
        "full_candidate_users": sum(len(items) == expected[u] for u, items in recommendations.items()),
        "catalog_coverage": len(catalog) / len(archive.item_ids),
        "expanded_probe_users": expanded,
        "mean_search_calls": calls / len(queries),
        "latency_ms": dict(zip(("p50", "p95", "p99"), percentiles.tolist(), strict=True)),
        "timed_queries": len(times_ms),
        "index_bytes": int(faiss.serialize_index(index.index).nbytes),
    }
    return result, recommendations


def select_configuration(rows, k, neighbor_threshold=0.98, quality_threshold=0.99):
    exact = next(row for row in rows if row["index_type"] == "FlatIP")
    recall_key = f"recall@{k}"
    quality_keys = [recall_key, "ndcg@10"]
    eligible = [
        row for row in rows
        if row["neighbor_recall"][recall_key] >= neighbor_threshold
        and row["candidate_fill"] >= exact["candidate_fill"]
        and all(row["recommendation_metrics"][key] >= quality_threshold *
                exact["recommendation_metrics"][key] for key in quality_keys)
    ]
    return min(eligible, key=lambda row: (row["latency_ms"]["p95"], row["latency_ms"]["p99"]))


def main():
    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nlists", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    parser.add_argument("--nprobes", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    positive_int(args.repeats, "repeats")
    faiss.omp_set_num_threads(positive_int(args.threads, "threads"))
    for nlist in args.nlists:
        positive_int(nlist, "nlist")
    for nprobe in args.nprobes:
        positive_int(nprobe, "nprobe")
    archive = EmbeddingArchive.load(args.embeddings)
    seen, truth = validation_sets(archive, args.processed_dir, args.checkpoint)
    if any(nlist > len(archive.item_ids) for nlist in args.nlists):
        raise ValueError("nlist must not exceed catalog size")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ks = sorted(set(cfg.model["two_tower"]["eval_k"] + [cfg.model["retrieval"]["top_k"], 10]))

    started = time.perf_counter()
    flat = exact_reference(archive)
    build_seconds = time.perf_counter() - started
    row, reference = benchmark_index(flat, archive, seen, truth, ks, args.repeats)
    row["build_seconds"] = build_seconds
    rows = [row]
    print(json.dumps(row), flush=True)
    indexes = {None: flat}
    for nlist in sorted(set(args.nlists)):
        started = time.perf_counter()
        index = ANNIndex(archive.dim, nlist=nlist, nprobe=1).build(
            archive.item_vectors, archive.item_ids, fingerprints=archive.fingerprints)
        build_seconds = time.perf_counter() - started
        indexes[nlist] = index
        for nprobe in sorted(set(args.nprobes)):
            if nprobe > nlist:
                continue
            index.set_nprobe(nprobe)
            row, _ = benchmark_index(index, archive, seen, truth, ks, args.repeats, reference)
            row["build_seconds"] = build_seconds
            rows.append(row)
    selected = select_configuration(rows, max(ks))
    index = indexes[selected["nlist"]]
    if index.index_type == "IVFFlat":
        index.set_nprobe(selected["nprobe"])
    index.save(args.output_dir / "retrieval.faiss", args.output_dir / "item_ids.npy")
    report = {
        "split": "val",
        "evaluated_users": len(truth),
        "eligible_relevant_items": sum(map(len, truth.values())),
        "fingerprints": archive.fingerprints,
        "threads": args.threads,
        "repeats": args.repeats,
        "warmup_queries": min(32, len(truth)),
        "platform": platform.platform(),
        "faiss_version": faiss.__version__,
        "numpy_version": np.__version__,
        "latency_scope": "single-query CPU search, normalization, seen filtering and refill",
        "neighbor_reference": "FlatIP eligible unseen neighbors",
        "selection": "lowest p95 among full-fill settings with >=98% neighbor recall "
                     "and >=99% exact recommendation Recall@max_k and NDCG@10",
        "results": rows,
        "selected": selected,
    }
    with (args.output_dir / "benchmark.json").open("x") as output:
        json.dump(report, output, indent=2)
    print("Selected:", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()

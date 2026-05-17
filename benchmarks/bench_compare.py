import time
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.flat_index import FlatIndex
from core.hnsw import HNSWIndex


def bench_speed(index, queries: list, k: int) -> float:
    start = time.perf_counter()
    for q in queries:
        index.search(q, k=k)
    elapsed = time.perf_counter() - start
    return (elapsed / len(queries)) * 1000


def bench_recall(flat, hnsw, queries: list, k: int) -> float:
    recalls = []
    for q in queries:
        flat_ids = {r[0] for r in flat.search(q, k)}
        hnsw_ids = {r[0] for r in hnsw.search(q, k)}
        recalls.append(len(flat_ids & hnsw_ids) / k)
    return float(np.mean(recalls))


def run(n_vectors: int, dim: int, k: int, n_queries: int = 100):
    rng = np.random.default_rng(42)

    vectors = [rng.random(dim).astype(np.float32) for _ in range(n_vectors)]
    queries = [rng.random(dim).astype(np.float32) for _ in range(n_queries)]

    flat = FlatIndex(dim=dim)
    for i, v in enumerate(vectors):
        flat.add(v, doc_id=i)

    hnsw = HNSWIndex(dim=dim, M=32, ef_construction=400, ef_search=20)
    t0 = time.perf_counter()
    for i, v in enumerate(vectors):
        hnsw.add(v, doc_id=i)
    build_time = time.perf_counter() - t0

    flat_ms = bench_speed(flat, queries, k)
    hnsw_ms = bench_speed(hnsw, queries, k)
    recall = bench_recall(flat, hnsw, queries, k)
    speedup = flat_ms / hnsw_ms if hnsw_ms > 0 else 0

    return {
        "n_vectors": n_vectors,
        "flat_ms": flat_ms,
        "hnsw_ms": hnsw_ms,
        "speedup": speedup,
        "recall": recall,
        "build_time": build_time,
    }


if __name__ == "__main__":
    DIM = 128
    K = 10

    print(f"Benchmark: FlatIndex vs HNSWIndex  |  dim={DIM}, k={K}\n")
    print(
        f"{'Vectors':>10} | {'Flat ms':>9} | {'HNSW ms':>9} | "
        f"{'Speedup':>9} | {'Recall@10':>10} | {'Build time':>11}"
    )
    print("-" * 73)

    for n in [1_000, 5_000, 10_000, 50_000]:
        r = run(n_vectors=n, dim=DIM, k=K)
        print(
            f"{r['n_vectors']:>10,} | "
            f"{r['flat_ms']:>9.2f} | "
            f"{r['hnsw_ms']:>9.2f} | "
            f"{r['speedup']:>8.1f}x | "
            f"{r['recall']:>10.1%} | "
            f"{r['build_time']:>9.1f}s"
        )

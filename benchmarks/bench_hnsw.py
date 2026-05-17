import time
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.hnsw import HNSWIndex


def bench_hnsw(
    n_vectors: int,
    dim: int,
    k: int,
    M: int = 32,
    ef_construction: int = 400,
    ef_search: int = 50,
    n_queries: int = 200,
) -> dict:
    rng = np.random.default_rng(42)
    vectors = [rng.random(dim).astype(np.float32) for _ in range(n_vectors)]
    queries = [rng.random(dim).astype(np.float32) for _ in range(n_queries)]

    hnsw = HNSWIndex(dim=dim, M=M, ef_construction=ef_construction, ef_search=ef_search)
    t0 = time.perf_counter()
    for i, v in enumerate(vectors):
        hnsw.add(v, doc_id=i)
    build_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in queries:
        hnsw.search(q, k=k)
    search_ms = (time.perf_counter() - t0) / n_queries * 1000

    return {
        "n_vectors": n_vectors,
        "layers": hnsw._graph.max_layer + 1,
        "build_time": build_time,
        "search_ms": search_ms,
        "qps": 1000 / search_ms,
    }


if __name__ == "__main__":
    DIM = 128
    K = 10
    M = 32
    EF_CONSTRUCTION = 100
    EF_SEARCH = 50

    print(f"HNSWIndex Benchmark  |  dim={DIM}, k={K}, M={M}, ef_construction={EF_CONSTRUCTION}, ef_search={EF_SEARCH}\n")
    print(f"{'Vectors':>10} | {'Layers':>7} | {'Build time':>11} | {'ms/query':>9} | {'QPS':>8}")
    print("-" * 57)

    for n in [1_000, 5_000, 10_000, 50_000, 100_000]:
        r = bench_hnsw(
            n_vectors=n,
            dim=DIM,
            k=K,
            M=M,
            ef_construction=EF_CONSTRUCTION,
            ef_search=EF_SEARCH,
        )
        print(
            f"{r['n_vectors']:>10,} | "
            f"{r['layers']:>7} | "
            f"{r['build_time']:>9.1f}s | "
            f"{r['search_ms']:>9.2f} | "
            f"{r['qps']:>8,.0f}"
        )

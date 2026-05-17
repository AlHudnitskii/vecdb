import time
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.flat_index import FlatIndex


def bench(n_vectors: int, dim: int, k: int, n_queries: int = 100) -> float:
    idx = FlatIndex(dim=dim)
    for i in range(n_vectors):
        idx.add(np.random.rand(dim).astype(np.float32), doc_id=i)

    queries = [np.random.rand(dim).astype(np.float32) for _ in range(n_queries)]

    start = time.perf_counter()
    for q in queries:
        idx.search(q, k=k)
    elapsed = time.perf_counter() - start

    return (elapsed / n_queries) * 1000


if __name__ == "__main__":
    DIM = 128
    K = 10

    print(f"{'Vectors':>10} | {'ms/query':>10} | {'vectors/sec':>12}")
    print("-" * 40)

    for n in [1_000, 10_000, 50_000, 100_000]:
        ms = bench(n_vectors=n, dim=DIM, k=K)
        vps = n / (ms / 1000)
        print(f"{n:>10,} | {ms:>10.2f} | {vps:>12,.0f}")

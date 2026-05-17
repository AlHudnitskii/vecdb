import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.flat_index import FlatIndex
from core.hnsw import HNSWIndex


class TestHNSWBasic:
    def test_empty_search(self):
        idx = HNSWIndex(dim=4)
        result = idx.search(np.ones(4), k=5)
        assert result == []

    def test_len(self):
        idx = HNSWIndex(dim=3)
        for i in range(10):
            idx.add(np.random.rand(3).astype(np.float32), doc_id=i)
        assert len(idx) == 10

    def test_wrong_dim_raises(self):
        idx = HNSWIndex(dim=4)
        with pytest.raises(ValueError):
            idx.add(np.ones(3), doc_id=0)

    def test_search_returns_k(self):
        idx = HNSWIndex(dim=4)
        for i in range(20):
            idx.add(np.random.rand(4).astype(np.float32), doc_id=i)
        results = idx.search(np.random.rand(4).astype(np.float32), k=5)
        assert len(results) == 5

    def test_search_less_than_k(self):
        idx = HNSWIndex(dim=4)
        idx.add(np.ones(4).astype(np.float32), doc_id=0)
        results = idx.search(np.ones(4).astype(np.float32), k=10)
        assert len(results) == 1

    def test_single_vector_is_found(self):
        idx = HNSWIndex(dim=3)
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        idx.add(v, doc_id=42)
        results = idx.search(v, k=1)
        assert results[0][0] == 42
        assert results[0][1] == pytest.approx(1.0, abs=1e-5)

    def test_result_sorted_descending(self):
        idx = HNSWIndex(dim=8)
        for i in range(30):
            idx.add(np.random.rand(8).astype(np.float32), doc_id=i)
        results = idx.search(np.random.rand(8).astype(np.float32), k=10)
        scores = [r[1] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_same_interface_as_flat(self):
        from core.base import BaseIndex
        assert issubclass(HNSWIndex, BaseIndex)
        assert issubclass(FlatIndex, BaseIndex)


class TestHNSWRecall:
    def _recall(self, dim: int, n: int, k: int, seed: int = 42) -> float:
        rng = np.random.default_rng(seed)

        flat = FlatIndex(dim=dim)
        hnsw = HNSWIndex(dim=dim, M=16, ef_construction=200)

        for i in range(n):
            v = rng.random(dim).astype(np.float32)
            flat.add(v, doc_id=i)
            hnsw.add(v, doc_id=i)

        recalls = []
        for _ in range(20):
            query = rng.random(dim).astype(np.float32)
            flat_ids = {r[0] for r in flat.search(query, k)}
            hnsw_ids = {r[0] for r in hnsw.search(query, k)}
            recalls.append(len(flat_ids & hnsw_ids) / k)

        return float(np.mean(recalls))

    def test_recall_small(self):
        recall = self._recall(dim=32, n=500, k=10)
        assert recall >= 0.8, f"Recall too low: {recall:.2f}"

    def test_recall_medium(self):
        recall = self._recall(dim=64, n=2000, k=10)
        assert recall >= 0.75, f"Recall too low: {recall:.2f}"

    def test_recall_high_dim(self):
        recall = self._recall(dim=128, n=1000, k=10)
        assert recall >= 0.7, f"Recall too low: {recall:.2f}"


class TestHNSWvsFlatIndex:
    def test_top1_matches_flat(self):
        rng = np.random.default_rng(0)
        dim, n = 32, 200

        flat = FlatIndex(dim=dim)
        hnsw = HNSWIndex(dim=dim)

        for i in range(n):
            v = rng.random(dim).astype(np.float32)
            flat.add(v, doc_id=i)
            hnsw.add(v, doc_id=i)

        matches = 0
        trials = 50
        for _ in range(trials):
            query = rng.random(dim).astype(np.float32)
            flat_top1 = flat.search(query, k=1)[0][0]
            hnsw_top1 = hnsw.search(query, k=1)[0][0]
            if flat_top1 == hnsw_top1:
                matches += 1

        match_rate = matches / trials
        assert match_rate >= 0.7, f"Top-1 matches in only {match_rate:.0%} of queries"

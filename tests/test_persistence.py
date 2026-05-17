import numpy as np
import pytest
import tempfile
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.hnsw import HNSWIndex


class TestPersistence:
    def test_save_and_load_returns_same_results(self):
        rng = np.random.default_rng(0)
        dim, n = 32, 200

        index = HNSWIndex(dim=dim, M=16, ef_construction=50)
        vectors = rng.random((n, dim)).astype(np.float32)
        index.add_batch(vectors, list(range(n)))

        query = rng.random(dim).astype(np.float32)
        results_before = index.search(query, k=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            index.save(tmpdir)
            loaded = HNSWIndex.load(tmpdir)

        results_after = loaded.search(query, k=10)

        ids_before = [r[0] for r in results_before]
        ids_after = [r[0] for r in results_after]
        assert ids_before == ids_after

    def test_save_and_load_preserves_metadata(self):
        index = HNSWIndex(dim=64, M=32, ef_construction=100, ef_search=50)
        vectors = np.random.rand(100, 64).astype(np.float32)
        index.add_batch(vectors, list(range(100)))

        with tempfile.TemporaryDirectory() as tmpdir:
            index.save(tmpdir)
            loaded = HNSWIndex.load(tmpdir)

        assert loaded.dim == index.dim
        assert loaded.M == index.M
        assert loaded.ef_construction == index.ef_construction
        assert loaded.ef_search == index.ef_search
        assert len(loaded) == len(index)

    def test_save_creates_expected_files(self):
        index = HNSWIndex(dim=16, M=8, ef_construction=50)
        vectors = np.random.rand(50, 16).astype(np.float32)
        index.add_batch(vectors, list(range(50)))

        with tempfile.TemporaryDirectory() as tmpdir:
            index.save(tmpdir)
            files = os.listdir(tmpdir)

        assert "meta.json" in files
        assert "matrix.npy" in files
        assert "n2r.npy" in files
        assert "id_map.pkl" in files
        assert "graph.pkl" in files

    def test_loaded_index_accepts_new_vectors(self):
        index = HNSWIndex(dim=32, M=16, ef_construction=50)
        vectors = np.random.rand(100, 32).astype(np.float32)
        index.add_batch(vectors, list(range(100)))

        with tempfile.TemporaryDirectory() as tmpdir:
            index.save(tmpdir)
            loaded = HNSWIndex.load(tmpdir)

        new_vec = np.random.rand(32).astype(np.float32)
        loaded.add(new_vec, doc_id=999)
        assert len(loaded) == 101

    def test_recall_preserved_after_load(self):
        from core.flat_index import FlatIndex

        rng = np.random.default_rng(42)
        dim, n = 64, 500

        flat = FlatIndex(dim=dim)
        index = HNSWIndex(dim=dim, M=16, ef_construction=100)
        vectors = rng.random((n, dim)).astype(np.float32)

        for i, v in enumerate(vectors):
            flat.add(v, doc_id=i)
        index.add_batch(vectors, list(range(n)))

        with tempfile.TemporaryDirectory() as tmpdir:
            index.save(tmpdir)
            loaded = HNSWIndex.load(tmpdir)

        recalls = []
        for _ in range(20):
            q = rng.random(dim).astype(np.float32)
            flat_ids = {r[0] for r in flat.search(q, 10)}
            hnsw_ids = {r[0] for r in loaded.search(q, 10)}
            recalls.append(len(flat_ids & hnsw_ids) / 10)

        recall = float(np.mean(recalls))
        assert recall >= 0.7, f"Recall after load too low: {recall:.2f}"

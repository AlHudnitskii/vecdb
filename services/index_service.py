from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from core.hnsw import HNSWIndex
from storage.serializer import HNSWSerializer


@dataclass
class SearchResult:
    doc_id: int
    score: float


@dataclass
class IndexStats:
    vectors: int
    dim: int
    M: int
    ef_construction: int
    ef_search: int
    layers: int


class IndexNotInitializedError(Exception):
    pass


class DimensionMismatchError(Exception):
    pass


class IndexService:
    def __init__(self):
        self._index: Optional[HNSWIndex] = None

    @property
    def index(self) -> HNSWIndex:
        if self._index is None:
            raise IndexNotInitializedError(
                "Index not initialized. Call init_index first."
            )
        return self._index

    def init_index(self, dim: int, M: int = 32, ef_construction: int = 100,
        ef_search: int = 50, n_threads: int = 8, ) -> None:
        self._index = HNSWIndex(
            dim=dim,
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
            n_threads=n_threads,
        )

    def add_vector(self, vector: List[float], doc_id: int) -> None:
        v = np.array(vector, dtype=np.float32)
        if v.shape[0] != self.index.dim:
            raise DimensionMismatchError(
                f"Expected vector of dim {self.index.dim}, got {v.shape[0]}"
            )
        self.index.add(v, doc_id=doc_id)

    def add_vectors(self, vectors: List[List[float]], doc_ids: List[int]) -> None:
        if len(vectors) != len(doc_ids):
            raise ValueError("vectors and doc_ids must have the same length")
        matrix = np.array(vectors, dtype=np.float32)
        if matrix.shape[1] != self.index.dim:
            raise DimensionMismatchError(
                f"Expected vectors of dim {self.index.dim}, got {matrix.shape[1]}"
            )
        self.index.add_batch(matrix, doc_ids)

    def search(self, vector: List[float], k: int = 10) -> List[SearchResult]:
        query = np.array(vector, dtype=np.float32)
        if query.shape[0] != self.index.dim:
            raise DimensionMismatchError(
                f"Expected vector of dim {self.index.dim}, got {query.shape[0]}"
            )
        results = self.index.search(query, k=k)
        return [SearchResult(doc_id=doc_id, score=score) for doc_id, score in results]

    def get_stats(self) -> IndexStats:
        return IndexStats(
            vectors=len(self.index),
            dim=self.index.dim,
            M=self.index.M,
            ef_construction=self.index.ef_construction,
            ef_search=self.index.ef_search,
            layers=self.index._graph.max_layer + 1,
        )

    def save(self, path: str) -> None:
        HNSWSerializer.save(self.index, path)

    def load(self, path: str) -> None:
        self._index = HNSWSerializer.load(path)

    @property
    def is_initialized(self) -> bool:
        return self._index is not None

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from core.hnsw import HNSWIndex
from storage.serializer import HNSWSerializer


@dataclass
class SearchResult:
    doc_id: int
    score: float


@dataclass
class IndexStats:
    name: str
    vectors: int
    deleted: int
    dim: int
    M: int
    ef_construction: int
    ef_search: int
    layers: int


class IndexNotFoundError(Exception):
    pass


class IndexAlreadyExistsError(Exception):
    pass


class DimensionMismatchError(Exception):
    pass


class IndexService:
    def __init__(self):
        self._indexes: Dict[str, HNSWIndex] = {}

    def _get(self, name: str) -> HNSWIndex:
        if name not in self._indexes:
            raise IndexNotFoundError(
                f"Index '{name}' not found. Available: {list(self._indexes.keys())}"
            )
        return self._indexes[name]

    def init_index(
        self,
        name: str,
        dim: int,
        M: int = 32,
        ef_construction: int = 100,
        ef_search: int = 50,
        n_threads: int = 8,
        overwrite: bool = False,
    ) -> None:
        if name in self._indexes and not overwrite:
            raise IndexAlreadyExistsError(
                f"Index '{name}' already exists. Use overwrite=True to replace it."
            )
        self._indexes[name] = HNSWIndex(
            dim=dim,
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
            n_threads=n_threads,
        )

    def drop_index(self, name: str) -> None:
        if name not in self._indexes:
            raise IndexNotFoundError(f"Index '{name}' not found.")
        del self._indexes[name]

    def list_indexes(self) -> List[str]:
        return list(self._indexes.keys())

    def add_vector(self, name: str, vector: List[float], doc_id: int) -> None:
        index = self._get(name)
        v = np.array(vector, dtype=np.float32)
        if v.shape[0] != index.dim:
            raise DimensionMismatchError(
                f"Index '{name}' expects dim={index.dim}, got {v.shape[0]}"
            )
        index.add(v, doc_id=doc_id)

    def add_vectors(self, name: str, vectors: List[List[float]], doc_ids: List[int]) -> None:
        index = self._get(name)
        if len(vectors) != len(doc_ids):
            raise ValueError("vectors and doc_ids must have the same length")
        matrix = np.array(vectors, dtype=np.float32)
        if matrix.shape[1] != index.dim:
            raise DimensionMismatchError(
                f"Index '{name}' expects dim={index.dim}, got {matrix.shape[1]}"
            )
        index.add_batch(matrix, doc_ids)

    def delete_vector(self, name: str, doc_id: int) -> bool:
        index = self._get(name)
        return index.delete(doc_id)

    def rebuild_index(self, name: str) -> int:
        index = self._get(name)
        deleted_count = index.deleted_count
        index.rebuild()
        return deleted_count

    def search(self, name: str, vector: List[float], k: int = 10) -> List[SearchResult]:
        index = self._get(name)
        query = np.array(vector, dtype=np.float32)
        if query.shape[0] != index.dim:
            raise DimensionMismatchError(
                f"Index '{name}' expects dim={index.dim}, got {query.shape[0]}"
            )
        results = index.search(query, k=k)
        return [SearchResult(doc_id=doc_id, score=score) for doc_id, score in results]

    def get_stats(self, name: str) -> IndexStats:
        index = self._get(name)
        return IndexStats(
            name=name,
            vectors=len(index),
            deleted=index.deleted_count,
            dim=index.dim,
            M=index.M,
            ef_construction=index.ef_construction,
            ef_search=index.ef_search,
            layers=index._graph.max_layer + 1,
        )

    def save(self, name: str, path: str) -> None:
        HNSWSerializer.save(self._get(name), path)

    def load(self, name: str, path: str) -> None:
        self._indexes[name] = HNSWSerializer.load(path)

    def is_initialized(self, name: str) -> bool:
        return name in self._indexes

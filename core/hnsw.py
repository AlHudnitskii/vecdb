import os
import sys
import math
import random
from typing import Dict, List, Set, Tuple

import numpy as np

from core.base import BaseIndex

_CPP_AVAILABLE = False
try:
    _cpp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp")
    sys.path.insert(0, _cpp_path)
    import distance_cpp
    _CPP_AVAILABLE = True
except ImportError:
    raise RuntimeError("C++ extension not found. Run: cd core/cpp && python setup.py build_ext --inplace")


class HNSWIndex(BaseIndex):
    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        n_threads: int = 8,
    ):
        self.dim = dim
        self.M = M
        self.M_max0 = M * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.n_threads = n_threads
        self.ml = 1 / math.log(M)

        self._id_map: Dict[int, int] = {}
        self._doc_to_node: Dict[int, int] = {}
        self._deleted: Set[int] = set()
        self._next_id: int = 0

        self._capacity = 1000
        self._matrix = np.empty((self._capacity, dim), dtype=np.float32)
        self._size = 0
        self._node_to_row_arr = np.empty(self._capacity, dtype=np.int32)

        self._graph = distance_cpp.HNSWGraph()

    def _random_level(self) -> int:
        return int(-math.log(random.random()) * self.ml)

    def _vec(self, node_id: int) -> np.ndarray:
        return self._matrix[self._node_to_row_arr[node_id]]

    def _grow_if_needed(self, n: int = 1):
        while self._size + n > self._capacity:
            self._capacity *= 2
            new_matrix = np.empty((self._capacity, self.dim), dtype=np.float32)
            new_matrix[:self._size] = self._matrix[:self._size]
            self._matrix = new_matrix
            new_n2r = np.empty(self._capacity, dtype=np.int32)
            new_n2r[:self._size] = self._node_to_row_arr[:self._size]
            self._node_to_row_arr = new_n2r

    def _search_layer(self, query: np.ndarray, entry_id: int, ef: int, lc: int) -> List[Tuple[float, int]]:
        raw = self._graph.search_layer(
            query,
            entry_id,
            ef,
            lc,
            self._matrix[:self._size],
            self._node_to_row_arr[:self._size],
        )
        return [(dist, node_id) for dist, node_id in raw]

    def _select_neighbors(self, query: np.ndarray, candidates: List[Tuple[float, int]], M: int) -> List[int]:
        if not candidates:
            return []
        dists_arr, node_ids_arr = zip(*candidates)
        node_ids = np.array(node_ids_arr, dtype=np.int32)
        row_indices = self._node_to_row_arr[node_ids]
        result = distance_cpp.select_neighbors(
            query,
            self._matrix[row_indices],
            node_ids,
            self._matrix[:self._size],
            row_indices,
            M,
        )
        return result.tolist()

    def _find_valid_entry_point(self) -> int:
        ep = self._graph.entry_point
        if ep not in self._deleted:
            return ep
        for node_id in self._id_map:
            if node_id not in self._deleted:
                return node_id
        return -1

    def add(self, vector: np.ndarray, doc_id: int) -> None:
        if vector.shape != (self.dim,):
            raise ValueError(f"Expected vector ({self.dim},), got {vector.shape}")

        node_id = self._next_id
        self._next_id += 1
        v = vector.astype(np.float32)

        self._id_map[node_id] = doc_id
        self._doc_to_node[doc_id] = node_id
        self._grow_if_needed()

        row = self._size
        self._matrix[row] = v
        self._node_to_row_arr[row] = row
        self._size += 1

        level = self._random_level()
        for lc in range(level + 1):
            self._graph.ensure_layer(lc, node_id + 1)

        if self._graph.entry_point == -1:
            self._graph.entry_point = node_id
            self._graph.max_layer = level
            return

        current_ep = self._graph.entry_point
        query = self._vec(node_id)

        for lc in range(self._graph.max_layer, level, -1):
            found = self._search_layer(query, current_ep, ef=1, lc=lc)
            current_ep = found[0][1]

        for lc in range(min(level, self._graph.max_layer), -1, -1):
            found = self._search_layer(query, current_ep, self.ef_construction, lc)
            current_ep = found[0][1]

            M = self.M_max0 if lc == 0 else self.M
            neighbors = self._select_neighbors(query, found, M)

            self._graph.add_node_to_layer(lc, node_id, neighbors)
            for n_id in neighbors:
                self._graph.add_neighbor_to_layer(lc, n_id, node_id)

                if self._graph.get_neighbor_count(lc, n_id) > M:
                    current_nbrs = self._graph.get_neighbors(lc, n_id)
                    nbr_ids = np.array(current_nbrs, dtype=np.int32)
                    row_indices = self._node_to_row_arr[nbr_ids]
                    pruned = distance_cpp.select_neighbors(
                        self._vec(n_id),
                        self._matrix[row_indices],
                        nbr_ids,
                        self._matrix[:self._size],
                        row_indices,
                        M,
                    )
                    self._graph.set_neighbors_in_layer(lc, n_id, pruned.tolist())

        if level > self._graph.max_layer:
            self._graph.max_layer = level
            self._graph.entry_point = node_id

    def add_batch(self, vectors: np.ndarray, doc_ids: List[int]) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected (n, {self.dim}) array, got {vectors.shape}")
        for i, doc_id in enumerate(doc_ids):
            self.add(vectors[i].astype(np.float32), doc_id)

    def delete(self, doc_id: int) -> bool:
        if doc_id not in self._doc_to_node:
            return False
        node_id = self._doc_to_node[doc_id]
        self._deleted.add(node_id)
        return True

    def rebuild(self) -> None:
        if not self._deleted:
            return

        alive_nodes = [
            node_id for node_id in self._id_map
            if node_id not in self._deleted
        ]

        vectors = np.array([self._vec(nid) for nid in alive_nodes], dtype=np.float32)
        doc_ids = [self._id_map[nid] for nid in alive_nodes]

        self._id_map.clear()
        self._doc_to_node.clear()
        self._deleted.clear()
        self._next_id = 0
        self._size = 0
        self._capacity = max(1000, len(alive_nodes) + 1)
        self._matrix = np.empty((self._capacity, self.dim), dtype=np.float32)
        self._node_to_row_arr = np.empty(self._capacity, dtype=np.int32)
        self._graph = distance_cpp.HNSWGraph()

        if vectors.shape[0] > 0:
            self.add_batch(vectors, doc_ids)

    @property
    def deleted_count(self) -> int:
        return len(self._deleted)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        if self._graph.entry_point == -1:
            return []

        ep = self._find_valid_entry_point()
        if ep == -1:
            return []

        current_ep = ep
        query = query.astype(np.float32)

        for lc in range(self._graph.max_layer, 0, -1):
            found = self._search_layer(query, current_ep, ef=1, lc=lc)
            found = [(d, n) for d, n in found if n not in self._deleted]
            if not found:
                break
            current_ep = found[0][1]

        ef = max(k * 2, self.ef_search)
        if self._deleted:
            ef = max(ef, k + len(self._deleted))

        found = self._search_layer(query, current_ep, ef=ef, lc=0)

        results = []
        for dist, node_id in found:
            if node_id in self._deleted:
                continue
            results.append((self._id_map[node_id], 1.0 - dist))
            if len(results) == k:
                break

        return results

    def __len__(self) -> int:
        return self._size - len(self._deleted)

    def save(self, path: str) -> None:
        from storage.serializer import HNSWSerializer
        HNSWSerializer.save(self, path)

    @classmethod
    def load(cls, path: str) -> "HNSWIndex":
        from storage.serializer import HNSWSerializer
        return HNSWSerializer.load(path)

    def __repr__(self) -> str:
        return (
            f"HNSWIndex(dim={self.dim}, vectors={len(self)}, "
            f"deleted={self.deleted_count}, M={self.M}, "
            f"layers={self._graph.max_layer + 1})"
        )

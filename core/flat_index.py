import numpy as np
from typing import List, Tuple

from core.base import BaseIndex
from core.distance import cosine_similarity_batch


class FlatIndex(BaseIndex):
    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: List[np.ndarray] = []
        self._ids: List[int] = []

    def add(self, vector: np.ndarray, doc_id: int) -> None:
        if vector.shape != (self.dim,):
            raise ValueError(
                f"Expected vector with dimension {self.dim}, but given {vector.shape}"
            )
        self._vectors.append(vector.astype(float))
        self._ids.append(doc_id)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        if not self._vectors:
            return []

        matrix = np.array(self._vectors)
        similarities = cosine_similarity_batch(query.astype(np.float32), matrix)

        k = min(k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:k]

        return [(self._ids[i], float(similarities[i])) for i in top_indices]


    def __len__(self) -> int:
        return len(self._vectors)

    def __repr__(self) -> str:
        return f"FlatIndex(dim={self.dim}, vectors={len(self)})"

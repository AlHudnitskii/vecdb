import numpy as np
from typing import List, Tuple

from core.base import BaseIndex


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
        self._vectors.append(vector.astype(float32))
        self._ids.append(doc_id)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        pass

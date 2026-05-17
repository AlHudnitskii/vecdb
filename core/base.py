from abc import ABC, abstractmethod
import numpy as np
from typing import List, Tuple


class BaseIndex(ABC):

    @abstractmethod
    def add(self, vector: np.ndarray, doc_id: int) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]: ...

    @abstractmethod
    def __len__(self) -> int: ...

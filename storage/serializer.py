import os
import json
import pickle
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.hnsw import HNSWIndex


class HNSWSerializer:
    VERSION = 1

    @staticmethod
    def save(index: "HNSWIndex", path: str) -> None:
        os.makedirs(path, exist_ok=True)

        meta = {
            "version": HNSWSerializer.VERSION,
            "dim": index.dim,
            "M": index.M,
            "M_max0": index.M_max0,
            "ef_construction": index.ef_construction,
            "ef_search": index.ef_search,
            "n_threads": index.n_threads,
            "size": index._size,
            "next_id": index._next_id,
            "entry_point": index._graph.entry_point,
            "max_layer": index._graph.max_layer,
        }
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        np.save(os.path.join(path, "matrix.npy"), index._matrix[:index._size])
        np.save(os.path.join(path, "n2r.npy"), index._node_to_row_arr[:index._size])

        with open(os.path.join(path, "id_map.pkl"), "wb") as f:
            pickle.dump(index._id_map, f)

        layers = index._graph.export_layers()
        with open(os.path.join(path, "graph.pkl"), "wb") as f:
            pickle.dump(list(layers), f)

    @staticmethod
    def load(path: str) -> "HNSWIndex":
        from core.hnsw import HNSWIndex

        with open(os.path.join(path, "meta.json"), "r") as f:
            meta = json.load(f)

        if meta["version"] != HNSWSerializer.VERSION:
            raise ValueError(f"Unsupported index version: {meta['version']}")

        index = HNSWIndex(
            dim=meta["dim"],
            M=meta["M"],
            ef_construction=meta["ef_construction"],
            ef_search=meta["ef_search"],
            n_threads=meta["n_threads"],
        )

        matrix = np.load(os.path.join(path, "matrix.npy"))
        n2r = np.load(os.path.join(path, "n2r.npy"))

        index._size = meta["size"]
        index._next_id = meta["next_id"]
        index._capacity = meta["size"]

        index._matrix = np.empty((index._size, index.dim), dtype=np.float32)
        index._matrix[:] = matrix
        index._node_to_row_arr = n2r.astype(np.int32)

        with open(os.path.join(path, "id_map.pkl"), "rb") as f:
            index._id_map = pickle.load(f)

        with open(os.path.join(path, "graph.pkl"), "rb") as f:
            layers = pickle.load(f)

        index._graph.entry_point = meta["entry_point"]
        index._graph.max_layer = meta["max_layer"]
        index._graph.import_layers(layers)

        return index

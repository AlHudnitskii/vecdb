from typing import List
import strawberry
from strawberry.types import Info

from api.schema import OperationResult
from api.context import AppContext
from services.index_service import IndexNotInitializedError, DimensionMismatchError


@strawberry.type
class Mutation:
    @strawberry.mutation
    def init_index(self, info: Info[AppContext, None], dim: int, M: int = 32,
        ef_construction: int = 100, ef_search: int = 50, n_threads: int = 8, ) -> OperationResult:
        info.context.index_service.init_index(
            dim=dim,
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
            n_threads=n_threads,
        )
        return OperationResult(
            success=True,
            message=f"Index initialized: dim={dim}, M={M}, ef_construction={ef_construction}",
        )

    @strawberry.mutation
    def add_vector(self, info: Info[AppContext, None], vector: List[float],
        doc_id: int, ) -> OperationResult:
        try:
            info.context.index_service.add_vector(vector, doc_id=doc_id)
            return OperationResult(success=True, message=f"Added vector doc_id={doc_id}")
        except IndexNotInitializedError as e:
            return OperationResult(success=False, message=str(e))
        except DimensionMismatchError as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def add_vectors(self, info: Info[AppContext, None], vectors: List[List[float]],
        doc_ids: List[int], ) -> OperationResult:
        try:
            info.context.index_service.add_vectors(vectors, doc_ids)
            return OperationResult(
                success=True, message=f"Added {len(doc_ids)} vectors"
            )
        except IndexNotInitializedError as e:
            return OperationResult(success=False, message=str(e))
        except (DimensionMismatchError, ValueError) as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def save_index(self, info: Info[AppContext, None], path: str, ) -> OperationResult:
        try:
            info.context.index_service.save(path)
            return OperationResult(success=True, message=f"Index saved to {path}")
        except IndexNotInitializedError as e:
            return OperationResult(success=False, message=str(e))
        except Exception as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def load_index(self, info: Info[AppContext, None], path: str, ) -> OperationResult:
        try:
            info.context.index_service.load(path)
            stats = info.context.index_service.get_stats()
            return OperationResult(
                success=True,
                message=f"Index loaded from {path}: {stats.vectors} vectors, dim={stats.dim}",
            )
        except Exception as e:
            return OperationResult(success=False, message=str(e))

from typing import List
import strawberry
from strawberry.types import Info

from api.schema import OperationResult
from api.context import AppContext
from services.index_service import (
    IndexNotFoundError,
    IndexAlreadyExistsError,
    DimensionMismatchError,
)


@strawberry.type
class Mutation:
    @strawberry.mutation
    def init_index(
        self,
        info: Info[AppContext, None],
        name: str,
        dim: int,
        M: int = 32,
        ef_construction: int = 100,
        ef_search: int = 50,
        n_threads: int = 8,
        overwrite: bool = False,
    ) -> OperationResult:
        try:
            info.context.index_service.init_index(
                name=name,
                dim=dim,
                M=M,
                ef_construction=ef_construction,
                ef_search=ef_search,
                n_threads=n_threads,
                overwrite=overwrite,
            )
            return OperationResult(
                success=True,
                message=f"Index '{name}' initialized: dim={dim}, M={M}",
            )
        except IndexAlreadyExistsError as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def drop_index(
        self,
        info: Info[AppContext, None],
        name: str,
    ) -> OperationResult:
        try:
            info.context.index_service.drop_index(name)
            return OperationResult(success=True, message=f"Index '{name}' dropped")
        except IndexNotFoundError as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def add_vector(
        self,
        info: Info[AppContext, None],
        name: str,
        vector: List[float],
        doc_id: int,
    ) -> OperationResult:
        try:
            info.context.index_service.add_vector(name, vector, doc_id=doc_id)
            return OperationResult(
                success=True, message=f"Added vector doc_id={doc_id} to '{name}'"
            )
        except (IndexNotFoundError, DimensionMismatchError) as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def add_vectors(
        self,
        info: Info[AppContext, None],
        name: str,
        vectors: List[List[float]],
        doc_ids: List[int],
    ) -> OperationResult:
        try:
            info.context.index_service.add_vectors(name, vectors, doc_ids)
            return OperationResult(
                success=True,
                message=f"Added {len(doc_ids)} vectors to '{name}'",
            )
        except (IndexNotFoundError, DimensionMismatchError, ValueError) as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def delete_vector(
        self,
        info: Info[AppContext, None],
        name: str,
        doc_id: int,
    ) -> OperationResult:
        try:
            deleted = info.context.index_service.delete_vector(name, doc_id)
            if deleted:
                return OperationResult(
                    success=True,
                    message=f"Vector doc_id={doc_id} marked as deleted in '{name}'",
                )
            return OperationResult(
                success=False,
                message=f"doc_id={doc_id} not found in '{name}'",
            )
        except IndexNotFoundError as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def rebuild_index(
        self,
        info: Info[AppContext, None],
        name: str,
    ) -> OperationResult:
        try:
            removed = info.context.index_service.rebuild_index(name)
            return OperationResult(
                success=True,
                message=f"Index '{name}' rebuilt, removed {removed} deleted vectors",
            )
        except IndexNotFoundError as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def save_index(
        self,
        info: Info[AppContext, None],
        name: str,
        path: str,
    ) -> OperationResult:
        try:
            info.context.index_service.save(name, path)
            return OperationResult(success=True, message=f"Index '{name}' saved to {path}")
        except (IndexNotFoundError, Exception) as e:
            return OperationResult(success=False, message=str(e))

    @strawberry.mutation
    def load_index(
        self,
        info: Info[AppContext, None],
        name: str,
        path: str,
    ) -> OperationResult:
        try:
            info.context.index_service.load(name, path)
            stats = info.context.index_service.get_stats(name)
            return OperationResult(
                success=True,
                message=f"Index '{name}' loaded: {stats.vectors} vectors, dim={stats.dim}",
            )
        except Exception as e:
            return OperationResult(success=False, message=str(e))

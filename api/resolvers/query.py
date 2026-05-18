from typing import List
import strawberry
from strawberry.types import Info

from api.schema import SearchResultType, IndexStatsType
from api.context import AppContext
from services.index_service import IndexNotFoundError, DimensionMismatchError


@strawberry.type
class Query:
    @strawberry.field
    def search(
        self,
        info: Info[AppContext, None],
        name: str,
        vector: List[float],
        k: int = 10,
    ) -> List[SearchResultType]:
        try:
            results = info.context.index_service.search(name, vector, k=k)
            return [
                SearchResultType(doc_id=r.doc_id, score=r.score)
                for r in results
            ]
        except (IndexNotFoundError, DimensionMismatchError) as e:
            raise ValueError(str(e))

    @strawberry.field
    def stats(
        self,
        info: Info[AppContext, None],
        name: str,
    ) -> IndexStatsType:
        try:
            s = info.context.index_service.get_stats(name)
            return IndexStatsType(
                name=s.name,
                vectors=s.vectors,
                dim=s.dim,
                M=s.M,
                ef_construction=s.ef_construction,
                ef_search=s.ef_search,
                layers=s.layers,
            )
        except IndexNotFoundError as e:
            raise ValueError(str(e))

    @strawberry.field
    def list_indexes(self, info: Info[AppContext, None]) -> List[str]:
        return info.context.index_service.list_indexes()

    @strawberry.field
    def is_initialized(self, info: Info[AppContext, None], name: str) -> bool:
        return info.context.index_service.is_initialized(name)

from typing import List, Annotated
import strawberry
from strawberry.types import Info

from api.schema import SearchResultType, IndexStatsType
from api.context import AppContext
from services.index_service import IndexNotInitializedError, DimensionMismatchError


@strawberry.type
class Query:
    @strawberry.field
    def search(self, info: Info[AppContext, None], vector: List[float], k: int = 10, ) -> List[SearchResultType]:
        try:
            results = info.context.index_service.search(vector, k=k)
            return [
                SearchResultType(doc_id=r.doc_id, score=r.score)
                for r in results
            ]
        except IndexNotInitializedError as e:
            raise ValueError(str(e))
        except DimensionMismatchError as e:
            raise ValueError(str(e))

    @strawberry.field
    def stats(self, info: Info[AppContext, None]) -> IndexStatsType:
        try:
            s = info.context.index_service.get_stats()
            return IndexStatsType(
                vectors=s.vectors,
                dim=s.dim,
                M=s.M,
                ef_construction=s.ef_construction,
                ef_search=s.ef_search,
                layers=s.layers,
            )
        except IndexNotInitializedError as e:
            raise ValueError(str(e))

    @strawberry.field
    def is_initialized(self, info: Info[AppContext, None]) -> bool:
        return info.context.index_service.is_initialized

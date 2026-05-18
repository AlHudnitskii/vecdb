import strawberry


@strawberry.type
class SearchResultType:
    doc_id: int
    score: float


@strawberry.type
class IndexStatsType:
    name: str
    vectors: int
    dim: int
    M: int
    ef_construction: int
    ef_search: int
    layers: int


@strawberry.type
class OperationResult:
    success: bool
    message: str

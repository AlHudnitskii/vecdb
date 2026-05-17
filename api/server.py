import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import strawberry
from strawberry.fastapi import GraphQLRouter
from fastapi import FastAPI

from api.context import AppContext
from api.resolvers.query import Query
from api.resolvers.mutation import Mutation
from services.index_service import IndexService

index_service = IndexService()


async def get_context() -> AppContext:
    return AppContext(index_service=index_service)


schema = strawberry.Schema(query=Query, mutation=Mutation)
graphql_router = GraphQLRouter(schema, context_getter=get_context)

app = FastAPI(title="vecdb")
app.include_router(graphql_router, prefix="/graphql")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_initialized": index_service.is_initialized,
    }

from strawberry.fastapi import BaseContext
from services.index_service import IndexService


class AppContext(BaseContext):
    def __init__(self, index_service: IndexService):
        self.index_service = index_service

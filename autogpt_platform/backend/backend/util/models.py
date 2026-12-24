"""
Shared models and types used across the backend to avoid circular imports.
"""

from typing import Annotated

import pydantic

# Keeps `(page - 1) * page_size` far inside the 64-bit offset a query can carry.
MAX_PAGE = 1_000_000
# Above the largest page our frontend asks for: 1,000 store agents, on the marketplace home.
MAX_PAGE_SIZE = 1_000
# The largest number the database columns that hold a graph version can keep.
MAX_GRAPH_VERSION = 2_147_483_647
# A version a request names.
GraphVersion = Annotated[int, pydantic.Field(ge=1, le=MAX_GRAPH_VERSION)]
# A version on a model that also reads stored rows, so it takes any the column can.
StoredGraphVersion = Annotated[
    int, pydantic.Field(ge=-MAX_GRAPH_VERSION - 1, le=MAX_GRAPH_VERSION)
]


class Pagination(pydantic.BaseModel):
    total_items: int = pydantic.Field(
        description="Total number of items.", examples=[42]
    )
    total_pages: int = pydantic.Field(
        description="Total number of pages.", examples=[2]
    )
    current_page: int = pydantic.Field(
        description="Current_page page number.", examples=[1]
    )
    page_size: int = pydantic.Field(
        description="Number of items per page.", examples=[25]
    )

    @staticmethod
    def empty() -> "Pagination":
        return Pagination(
            total_items=0,
            total_pages=0,
            current_page=0,
            page_size=0,
        )

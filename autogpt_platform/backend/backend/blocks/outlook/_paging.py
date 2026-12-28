"""Reading lists that Microsoft Graph sends a page at a time.

Paging: https://learn.microsoft.com/graph/paging
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from ._api import GraphAPI, Record, parse

# A page can be all messages or events the caller filters out. This many are
# read before handing back an empty page and the token to carry on from.
MAX_PAGES_PER_RUN = 5


class _Page(BaseModel):
    value: list[Any]
    next_link: str = Field(default="", alias="@odata.nextLink")


async def read_matching(
    api: GraphAPI,
    path: str,
    params: dict[str, str],
    page_token: str,
    model: type[Record],
    keep: Callable[[Record], bool],
    *,
    prefer: str = "",
) -> tuple[list[Record], str]:
    """The next records that pass `keep`, and the token for the page after them."""
    collection = path.rsplit("/", 1)[-1]
    token = page_token.strip()
    matches: list[Record] = []
    for page_number in range(MAX_PAGES_PER_RUN):
        reply = (
            await api.get_page(token, collection, prefer=prefer)
            if token
            else await api.get(path, params, prefer=prefer)
        )
        page = parse(_Page, reply)
        records = [parse(model, item) for item in page.value]
        matches = [record for record in records if keep(record)]
        token = page.next_link
        if matches or not token:
            break
    return matches, token


async def read_all(
    api: GraphAPI,
    path: str,
    params: dict[str, str],
    model: type[Record],
    limit: int,
    *,
    prefer: str = "",
) -> tuple[list[Record], bool]:
    """Every record, up to `limit`, and whether that was all of them."""
    collection = path.rsplit("/", 1)[-1]
    page = parse(_Page, await api.get(path, params, prefer=prefer))
    records = [parse(model, item) for item in page.value]
    while page.next_link and len(records) < limit:
        page = parse(
            _Page, await api.get_page(page.next_link, collection, prefer=prefer)
        )
        records.extend(parse(model, item) for item in page.value)
    return records[:limit], not page.next_link and len(records) <= limit

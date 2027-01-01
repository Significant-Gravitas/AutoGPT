"""Reading the call list, and picking a marketing source out of it.

https://apidocs.callrail.com/#listing-all-calls
"""

from asyncio import timeout

from backend.util.request import HTTPServerError

from ._api import TRY_LATER, CallRailAPI, Params
from ._calls import CALL_FIELDS, CallRailCall
from ._paging import MAX_PAGE_SIZE, Page
from ._records import Record

# CallRail can't filter calls by source, so those are picked out here; a run
# reads at most this many pages, for about this long.
MAX_SCAN_PAGES = 10
MAX_SCAN_SECONDS = 120


async def call_page(
    api: CallRailAPI, path: str, params: Params, page: int, size: int
) -> Page[CallRailCall]:
    """One page, by the paging CallRail recommends for calls: its offset counts
    pages, not calls, and there is no total."""
    reply = await api.get(
        _CallsReply,
        path,
        [
            *params,
            ("fields", ",".join(CALL_FIELDS)),
            ("sort", "start_time"),
            ("order", "desc"),
            ("relative_pagination", "true"),
            ("offset", str(page - 1)),
            ("per_page", str(size)),
        ],
    )
    return Page(
        records=reply.calls, next_page=page + 1 if reply.has_next_page else None
    )


async def calls_from(
    source: str, api: CallRailAPI, path: str, params: Params, page: int, size: int
) -> Page[CallRailCall]:
    """The source's calls from `page` on, until there are `size` of them.

    Pages are the same ones as without a source, `size` calls each, so a page
    number stays right when the source changes. CallRail is asked for as many
    of them at a time as it allows."""
    at_once = MAX_PAGE_SIZE // size
    batch, skipped = divmod(page - 1, at_once)
    # Keyed by ID, since a new call moves the ones before it along a page.
    found: dict[str, CallRailCall] = {}
    upcoming = page  # counts the workflow's pages, not requests to CallRail
    try:
        async with timeout(MAX_SCAN_SECONDS):
            for number in range(batch + 1, batch + 1 + MAX_SCAN_PAGES):
                read = await call_page(api, path, params, number, at_once * size)
                for start in range(skipped * size, at_once * size, size):
                    found |= {
                        call.id: call
                        for call in read.records[start : start + size]
                        if source in call.source.casefold()
                    }
                    upcoming += 1
                    if not read.next_page and len(read.records) <= start + size:
                        return Page(records=list(found.values()))
                    if len(found) >= size:
                        return Page(records=list(found.values()), next_page=upcoming)
                skipped = 0
    except TimeoutError:
        if upcoming == page:
            raise HTTPServerError(
                f"CallRail took too long to list the calls. {TRY_LATER}", 504
            ) from None
    return Page(records=list(found.values()), next_page=upcoming)


class _CallsReply(Record):
    calls: list[CallRailCall]
    has_next_page: bool

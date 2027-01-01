import difflib
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.blocks.mcp import tool_pages
from backend.copilot.tools.test.mcp_tool_search_catalog import (
    HIGGSFIELD_DESCRIPTIONS,
    catalog,
    description_word,
    numbered_tools,
    shared_words_tools,
    tool,
)
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    Account,
    Server,
    connected_account,
    executed,
)

from ._test_data import make_session
from .base import _DIGEST_THRESHOLD
from .describe_capability import DescribeCapabilityTool
from .mcp_discovery import RUN_NAME_INDEX_MAX_CHARS
from .run_capability import RunCapabilityTool

SHARED = "4 sharing every word"
LISTS: dict[str, list[dict[str, Any]]] = {
    "0": numbered_tools(0),
    "1": numbered_tools(1),
    "2": numbered_tools(2),
    "100": numbered_tools(100),
    "101": numbered_tools(101),
    "275 Higgsfield-sized": catalog(HIGGSFIELD_DESCRIPTIONS),
    "1000": numbered_tools(1000),
    "1001": numbered_tools(1001),
    "1500": numbered_tools(1500),
    "600 with 40-character names": numbered_tools(600, name_length=40),
    SHARED: shared_words_tools(),
}
MODES = ("describe", "run", "search last", "search none", "tool last", "tool missing")
SHARED_WORD = "workspace"
NO_WORD = "zzqxv"
MISSING = "get_missing_tool"
# On a server that pages 150 tools 120 at a time, whole or cut short.
PAGED = numbered_tools(150)
PAGED_LOOKUPS: dict[str, tuple[str, dict[str, str]]] = {
    "names": ("describe", {}),
    "run's names": ("run", {}),
    "search hit": ("search", {"query": description_word(0)}),
    "search for a later page's word": ("search", {"query": description_word(140)}),
    "a later page's tool": ("tool", {"tool": "get_item_0140"}),
}
PARTIAL = (
    " The server's tool list continues past what was read here, so a tool missing "
    "from it may still exist; run_capability with its exact name still reaches it."
)
Seen = tuple[str, list[str], int | None]


@pytest_asyncio.fixture(scope="module")
async def account(page_size: int | None) -> AsyncIterator[Account]:
    async with connected_account(page_size=page_size) as connected:
        yield connected


@pytest.mark.parametrize("page_size", [None], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", LISTS)
async def test_every_lookup_says_what_it_shows_at_every_size(
    account: Account, page_size: None, era: str, mode: str, size: str
):
    tools = LISTS[size]
    server = account.servers[era]
    server.serve(tools)
    word = SHARED_WORD if size == SHARED else NO_WORD
    if tools and size != SHARED:
        word = description_word(len(tools) - 1)
    arguments = {
        "describe": {},
        "run": {},
        "search last": {"query": word},
        "search none": {"query": NO_WORD},
        "tool last": {"tool": tools[-1]["name"] if tools else MISSING},
        "tool missing": {"tool": MISSING},
    }[mode]
    how = mode.split()[0]

    received = await _look_up(account, server, how, arguments)

    response = json.loads(received)
    assert _seen(response) == _expected(tools, how, server.url, **arguments)
    if mode == "run":
        assert len(received) <= _DIGEST_THRESHOLD
    elif mode == "describe" or "tool_names" in response:
        assert len(received) <= 22_000
    elif mode.startswith("search"):
        assert len(received) <= 12_000
    assert server.calls == []


@pytest.mark.parametrize("page_size", [None], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("size", ["1001", "1500"])
async def test_a_tool_past_the_first_1000_is_described_and_run_by_its_exact_name(
    account: Account, page_size: None, era: str, size: str
):
    tools = LISTS[size]
    server = account.servers[era]
    server.serve(tools)
    last = tools[-1]["name"]

    described = json.loads(await _look_up(account, server, "tool", {"tool": last}))
    ran = json.loads(await _run(account, server, last))

    assert [listed["name"] for listed in described["tools"]] == [last]
    assert (ran["type"], ran["result"]) == ("mcp_tool_output", f"ran {last}")
    assert server.calls == [last]


@pytest.mark.parametrize("page_size", [None], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_run_lists_names_up_to_its_budget_as_sent(
    account: Account, page_size: None, era: str
):
    tools = [tool(f"t{index:04d}", "Does one thing.") for index in range(857)]
    names = [listed["name"] for listed in tools]
    server = account.servers[era]
    server.serve(tools)

    shown = json.loads(await _look_up(account, server, "run", {}))["tool_names"]

    sent = len(json.dumps(shown, ensure_ascii=False, separators=(",", ":")))
    assert shown == names[: len(shown)]
    assert (
        sent <= RUN_NAME_INDEX_MAX_CHARS < sent + len(json.dumps(names[len(shown)])) + 1
    )


@pytest.mark.parametrize("page_size", [None], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("field", ["description", "inputSchema"])
async def test_a_tool_with_a_field_that_cannot_be_read_is_counted_and_reached(
    account: Account, page_size: None, era: str, field: str
):
    """Beside a name listed twice, which is one tool to call, and an entry
    without a name, which is none."""
    first, odd = numbered_tools(2)
    nameless = {key: value for key, value in first.items() if key != "name"}
    server = account.servers[era]
    server.serve([first, first, nameless, odd | {field: 5}])
    name = odd["name"]

    listed = json.loads(await _look_up(account, server, "describe", {}))
    described = json.loads(await _look_up(account, server, "tool", {"tool": name}))
    missing = json.loads(await _look_up(account, server, "tool", {"tool": MISSING}))

    tools = [first, odd]
    assert _seen(listed) == _expected(tools, "describe", server.url)
    assert _seen(described) == _expected(tools, "tool", server.url, tool=name)
    assert _seen(missing) == _expected(tools, "tool", server.url, tool=MISSING)
    server.serve([first, odd | {field: 5}])
    ran = json.loads(await _run(account, server, name))
    assert (ran["type"], ran["result"]) == ("mcp_tool_output", f"ran {name}")


@pytest.mark.parametrize("page_size", [50], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("how", ["describe", "run"])
async def test_a_listing_of_a_paged_server_shows_every_page(
    account: Account, page_size: int, era: str, how: str
):
    tools = numbered_tools(80)
    server = account.servers[era]
    server.serve(tools)

    received = await _look_up(account, server, how, {})

    assert _seen(json.loads(received)) == _expected(tools, how, server.url)
    assert server.calls == []


@pytest.mark.parametrize("page_size", [50], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("how", ["describe", "run"])
async def test_a_listing_cut_short_says_the_list_goes_on(
    account: Account, page_size: int, era: str, how: str
):
    tools = numbered_tools(80)
    server = account.servers[era]
    server.serve(tools, failing_page=2)

    received = await _look_up(account, server, how, {})

    expected = _expected(tools[:page_size], how, server.url, partial=True)
    assert _seen(json.loads(received)) == expected
    assert server.calls == []


@pytest.mark.parametrize("page_size", [50], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_a_first_page_that_uses_up_the_time_is_a_list_cut_short(
    account: Account, page_size: int, era: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0)
    tools = numbered_tools(80)
    server = account.servers[era]
    server.serve(tools)

    received = await _look_up(account, server, "describe", {})

    expected = _expected(tools[:page_size], "describe", server.url, partial=True)
    assert _seen(json.loads(received)) == expected


@pytest.mark.parametrize("page_size", [120], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("case", PAGED_LOOKUPS)
async def test_a_lookup_on_a_paged_server_answers_for_every_page(
    account: Account, page_size: int, era: str, case: str
):
    how, arguments = PAGED_LOOKUPS[case]
    server = account.servers[era]
    server.serve(PAGED)

    received = await _look_up(account, server, how, arguments)

    assert _seen(json.loads(received)) == _expected(PAGED, how, server.url, **arguments)
    assert server.calls == []


@pytest.mark.parametrize("page_size", [120], scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("case", PAGED_LOOKUPS)
async def test_a_lookup_on_a_list_cut_short_answers_for_the_part_read(
    account: Account, page_size: int, era: str, case: str
):
    how, arguments = PAGED_LOOKUPS[case]
    server = account.servers[era]
    server.serve(PAGED, failing_page=2)

    received = await _look_up(account, server, how, arguments)

    expected = _expected(PAGED[:page_size], how, server.url, partial=True, **arguments)
    assert _seen(json.loads(received)) == expected
    assert server.calls == []


@pytest.mark.parametrize("page_size", [120], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_a_paged_server_runs_a_later_tool_and_hints_from_every_page(
    account: Account, page_size: int, era: str
):
    server = account.servers[era]
    server.serve(PAGED)

    later = json.loads(await _run(account, server, "get_item_0140"))
    made_up = json.loads(await _run(account, server, "list_invoices"))

    first = ", ".join(listed["name"] for listed in PAGED[:40])
    assert (later["type"], later["result"]) == ("mcp_tool_output", "ran get_item_0140")
    assert made_up["message"] == (
        "MCP tool 'list_invoices' returned an error: Unknown tool: list_invoices No "
        "tool named 'list_invoices' exists on this server. Search its tools with "
        f"describe_capability(id='{server.url}', query='<what you need>'). The "
        f"first 40 of its {len(PAGED)} tools: {first}."
    )
    assert server.calls == ["get_item_0140", "list_invoices"]


@pytest.mark.parametrize("page_size", [120], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_a_list_cut_short_still_runs_a_later_tool_and_hints_at_a_made_up_one(
    account: Account, page_size: int, era: str
):
    server = account.servers[era]
    server.serve(PAGED, failing_page=2)

    later = json.loads(await _run(account, server, "get_item_0140"))
    made_up = json.loads(await _run(account, server, "list_invoices"))

    first = ", ".join(listed["name"] for listed in PAGED[:40])
    assert (later["type"], later["result"]) == ("mcp_tool_output", "ran get_item_0140")
    assert made_up["message"] == (
        "MCP tool 'list_invoices' returned an error: Unknown tool: list_invoices No "
        "tool named 'list_invoices' is in the part of this server's tool list that "
        f"was read. Search its tools with describe_capability(id='{server.url}', "
        f"query='<what you need>'). The first 40 of its {page_size} tools: "
        f"{first}.{PARTIAL}"
    )
    assert server.calls == ["get_item_0140", "list_invoices"]


async def _look_up(
    account: Account, server: Server, how: str, arguments: dict[str, str]
) -> str:
    session = make_session(account.user_id)
    if how == "run":
        return await executed(
            RunCapabilityTool(), account, session, id=server.url, input={}
        )
    return await executed(
        DescribeCapabilityTool(), account, session, id=server.url, **arguments
    )


async def _run(account: Account, server: Server, name: str) -> str:
    return await executed(
        RunCapabilityTool(),
        account,
        make_session(account.user_id),
        id=server.url,
        input={"tool": name, "arguments": {}},
    )


def _seen(response: dict[str, Any]) -> Seen:
    names = [listed["name"] for listed in response.get("tools", [])]
    return (
        response["message"],
        response.get("tool_names", names),
        response.get("total_tools"),
    )


def _expected(
    read: list[dict[str, Any]],
    how: str,
    url: str,
    query: str = "",
    tool: str = "",
    partial: bool = False,
) -> Seen:
    total = len(read)
    searchable = [t for t in read[:1000] if 0 < len(t["name"]) <= 128]
    names = [t["name"] for t in searchable]
    note = PARTIAL if partial else ""
    if how in ("describe", "run") and total <= 100:
        return _all_text(how, total, url) + note, [t["name"] for t in read], None
    if how in ("describe", "run"):
        shown = _shown(names, RUN_NAME_INDEX_MAX_CHARS if how == "run" else 20_000)
        return _names_text(url, total, len(names), len(shown)) + note, shown, total
    if how == "search":
        hits = [t["name"] for t in searchable if query in t["description"]]
        if hits:
            text = _search_text(url, query, len(hits), total, len(names))
            return text + note, hits[:10], total
        shown = _shown(names, 20_000)
        text = _no_matches_text(query, total, len(names), len(shown), partial)
        return text + note, shown, total
    match = next((t for t in read if t["name"] == tool), None)
    if match is None:
        closest = difflib.get_close_matches(tool, list(dict.fromkeys(names)), n=10)
        return _no_such_tool_text(tool, closest, url, partial) + note, [], None
    return _one_tool_text(match, url), [tool], None


def _shown(names: list[str], budget: int) -> list[str]:
    size = 2
    for count, name in enumerate(names):
        size += len(json.dumps(name, ensure_ascii=False)) + (1 if count else 0)
        if size > budget:
            return names[:count]
    return names


def _run_hint(url: str) -> str:
    return (
        f"Run one with run_capability(id='{url}', input={{'tool': <name>, "
        "'arguments': {...}}); an argument error returns that tool's schema."
    )


def _outside(total: int, searchable: int) -> str:
    if searchable == total:
        return ""
    return (
        f" {total - searchable} of its {total} tools are outside the names and "
        "search (past the first 1000, or a name over 128 characters); "
        "describe_capability with tool='<exact name>' and run_capability still "
        "reach them."
    )


def _all_text(how: str, total: int, url: str) -> str:
    if how == "run":
        return (
            f"Discovered {total} tool(s) on 127.0.0.1. Full input schemas are "
            "omitted to save context — `params` lists each tool's argument names "
            "with required ones marked `*`. Call run_capability again with input "
            "{tool, arguments} to execute one; if the arguments are wrong, the "
            "error response includes a schema hint for that tool. Do NOT re-run "
            "discovery after an argument error."
        )
    return (
        f"127.0.0.1 exposes {total} tool(s); `params` lists each tool's arguments "
        f"with required ones marked *. Run one with run_capability(id='{url}', "
        "input={'tool': <name>, 'arguments': {...}}). An argument error returns "
        "that tool's schema; do not re-list."
    )


def _names_text(url: str, total: int, searchable: int, shown: int) -> str:
    names = (
        "`tool_names` has their names only."
        if shown == total
        else f"`tool_names` has names only, for {shown} of them."
    )
    text = (
        f"127.0.0.1 lists {total} tools, too many to show with details, so {names} "
        f"Search them with describe_capability(id='{url}', query='<what you "
        "need>'), or read one tool's description and input schema with "
        f"describe_capability(id='{url}', tool='<name>'). {_run_hint(url)}"
    )
    if shown < searchable:
        text += (
            f" Search also covers the {searchable - shown} tool(s) whose names "
            "are not shown."
        )
    return text + _outside(total, searchable)


def _search_text(
    url: str, query: str, matched: int, total: int, searchable: int
) -> str:
    found = (
        f"{matched} of 127.0.0.1's {total} tools match '{query}'."
        if searchable == total
        else f"{matched} of the {searchable} tools searched on 127.0.0.1 match "
        f"'{query}'."
    )
    return (
        f"{found} The best {min(matched, 10)} are listed, best first; `params` "
        f"names each tool's arguments, required ones marked *. {_run_hint(url)} "
        "For a tool's full description and input schema first, "
        f"describe_capability(id='{url}', tool='<name>'). If none fits, search "
        f"again with other words.{_outside(total, searchable)}"
    )


def _no_matches_text(
    query: str, total: int, searchable: int, shown: int, partial: bool
) -> str:
    found = (
        f"No tool in the part of 127.0.0.1's tool list that was read matches "
        f"'{query}'."
        if partial
        else f"No tool on 127.0.0.1 matches '{query}'."
    )
    listed = f"its {total} tools" if shown == total else f"{shown} of its {total} tools"
    text = (
        f"{found} `tool_names` lists {listed}; search again with other words, "
        "such as part of a tool's name."
    )
    if shown < searchable:
        text += f" Search covers the {searchable - shown} not shown too."
    return text + _outside(total, searchable)


def _one_tool_text(listed: dict[str, Any], url: str) -> str:
    name = listed["name"]
    text = (
        f"'{name}' on 127.0.0.1: its description and input schema. Run it with "
        f"run_capability(id='{url}', input={{'tool': '{name}', 'arguments': "
        "{...}})."
    )
    if (
        len(listed["description"]) > 2000
        or len(json.dumps(listed["inputSchema"])) > 8000
    ):
        text += (
            " Part of it was shortened; describe again with expand=true for all "
            "of it."
        )
    return text


def _no_such_tool_text(name: str, closest: list[str], url: str, partial: bool) -> str:
    missing = (
        f"No tool named '{name}' in the part of 127.0.0.1's tool list that was read."
        if partial
        else f"No tool named '{name}' on 127.0.0.1."
    )
    return (
        missing
        + (f" Closest names: {', '.join(closest)}." if closest else "")
        + f" Search with describe_capability(id='{url}', query='<what you need>')."
    )

import difflib
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.copilot.tools.test.mcp_tool_search_catalog import (
    HIGGSFIELD_DESCRIPTIONS,
    catalog,
    description_word,
    numbered_tools,
    shared_words_tools,
)
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    Account,
    connected_account,
    executed,
)

from ._test_data import make_session
from .base import _DIGEST_THRESHOLD
from .describe_capability import DescribeCapabilityTool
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
Expected = tuple[str, list[str], int | None]


@pytest_asyncio.fixture(scope="module")
async def account() -> AsyncIterator[Account]:
    async with connected_account() as connected:
        yield connected


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", LISTS)
async def test_every_lookup_says_what_it_shows_at_every_size(
    account: Account, era: str, mode: str, size: str
):
    tools = LISTS[size]
    server = account.servers[era]
    server.serve(tools)
    session = make_session(account.user_id)
    word = SHARED_WORD if size == SHARED else NO_WORD
    if tools and size != SHARED:
        word = description_word(len(tools) - 1)
    lookups = {
        "describe": {},
        "search last": {"query": word},
        "search none": {"query": NO_WORD},
        "tool last": {"tool": tools[-1]["name"] if tools else MISSING},
        "tool missing": {"tool": MISSING},
    }

    if mode == "run":
        received = await executed(
            RunCapabilityTool(), account, session, id=server.url, input={}
        )
    else:
        received = await executed(
            DescribeCapabilityTool(), account, session, id=server.url, **lookups[mode]
        )

    response = json.loads(received)
    shown = response.get("tool_names", [t["name"] for t in response.get("tools", [])])
    assert (response["message"], shown, response.get("total_tools")) == _expected(
        tools, mode, word, server.url
    )
    if mode == "run":
        assert len(received) <= _DIGEST_THRESHOLD
    elif mode == "describe" or "tool_names" in response:
        assert len(received) <= 22_000
    elif mode.startswith("search"):
        assert len(received) <= 12_000
    assert server.calls == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("size", ["1001", "1500"])
async def test_a_tool_past_the_first_1000_is_described_and_run_by_its_exact_name(
    account: Account, era: str, size: str
):
    tools = LISTS[size]
    server = account.servers[era]
    server.serve(tools)
    session = make_session(account.user_id)
    last = tools[-1]["name"]

    described = json.loads(
        await executed(
            DescribeCapabilityTool(), account, session, id=server.url, tool=last
        )
    )
    ran = json.loads(
        await executed(
            RunCapabilityTool(),
            account,
            session,
            id=server.url,
            input={"tool": last, "arguments": {}},
        )
    )

    assert [listed["name"] for listed in described["tools"]] == [last]
    assert (ran["type"], ran["result"]) == ("mcp_tool_output", f"ran {last}")
    assert server.calls == [last]


def _expected(tools: list[dict[str, Any]], mode: str, word: str, url: str) -> Expected:
    total = len(tools)
    searchable = [t for t in tools[:1000] if 0 < len(t["name"]) <= 128]
    names = [t["name"] for t in searchable]
    if mode in ("describe", "run") and total <= 100:
        return _all_text(mode, total, url), [t["name"] for t in tools], None
    if mode in ("describe", "run"):
        shown = _shown(names, 6_000 if mode == "run" else 20_000)
        text = _names_text(url, total, len(names), len(shown))
        return text, shown, total
    if mode.startswith("search"):
        query = word if mode == "search last" else NO_WORD
        hits = [t["name"] for t in searchable if query in t["description"]]
        if hits:
            text = _search_text(url, query, len(hits), total, len(names))
            return text, hits[:10], total
        shown = _shown(names, 20_000)
        return _no_matches_text(query, total, len(names), len(shown)), shown, total
    name = tools[-1]["name"] if mode == "tool last" and tools else MISSING
    match = next((t for t in tools if t["name"] == name), None)
    if match is None:
        closest = difflib.get_close_matches(name, list(dict.fromkeys(names)), n=10)
        return _no_such_tool_text(name, closest, url), [], None
    return _one_tool_text(match, url), [name], None


def _shown(names: list[str], budget: int) -> list[str]:
    size = 0
    for count, name in enumerate(names):
        size += len(json.dumps(name, ensure_ascii=False))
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


def _all_text(mode: str, total: int, url: str) -> str:
    if mode == "run":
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


def _no_matches_text(query: str, total: int, searchable: int, shown: int) -> str:
    listed = f"its {total} tools" if shown == total else f"{shown} of its {total} tools"
    text = (
        f"No tool on 127.0.0.1 matches '{query}'. `tool_names` lists {listed}; "
        "search again with other words, such as part of a tool's name."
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


def _no_such_tool_text(name: str, closest: list[str], url: str) -> str:
    return (
        f"No tool named '{name}' on 127.0.0.1."
        + (f" Closest names: {', '.join(closest)}." if closest else "")
        + f" Search with describe_capability(id='{url}', query='<what you need>')."
    )

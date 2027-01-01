"""Finding calls, and getting one."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from backend.blocks.callrail import _scan
from backend.blocks.callrail._calls import TEST_CALL
from backend.blocks.callrail._fake_callrail_test import (
    ACCOUNT,
    CALL,
    CALL_ID,
    fake_callrail,
    reply,
    run,
)
from backend.blocks.callrail.calls import CallRailFindCallsBlock, CallRailGetCallBlock
from backend.util.exceptions import BlockError, BlockExecutionError, BlockUnknownError

CALLS = f"GET {ACCOUNT}/calls.json"
RECORDING = f"GET {ACCOUNT}/calls/{CALL_ID}/recording.json"
PLAYER = "https://app.callrail.com/calls/1/recording?access_key=3b91eb7f"


def call(number: int, source: str = "Google Ads") -> dict:
    return {**TEST_CALL, "id": f"CAL{number}", "source": source}


def listed(*found: dict, more: bool = False) -> dict:
    return {"calls": list(found), "has_next_page": more}


def paged(*found: dict) -> Callable[[dict[str, str]], Awaitable[dict]]:
    """A call list that CallRail hands out page by page."""

    async def answer(params: dict[str, str]) -> dict:
        size = int(params["per_page"])
        start = int(params["offset"]) * size
        return listed(*found[start : start + size], more=start + size < len(found))

    return answer


async def never_answers(params: dict[str, str]) -> dict:
    await asyncio.Event().wait()
    return {}


async def sent_params(**inputs) -> list[tuple[str, str]]:
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed())
        await run(CallRailFindCallsBlock(), **inputs)
        return callrail.sent(CALLS)[0]["params"]


async def test_a_call_is_shown_with_what_brought_it_in():
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(TEST_CALL))
        [found] = (await run(CallRailFindCallsBlock()))["calls"]
    assert found["duration_seconds"] == 184
    assert found["tracker_name"] == "Google Ads number"
    assert (found["source"], found["campaign"]) == ("Google Ads", "Spring tune-up")
    assert (found["value"], found["tags"]) == ("250.00", ["Quote"])


async def test_fields_callrail_leaves_out_are_asked_for():
    fields = dict(await sent_params())["fields"].split(",")
    assert {"source", "campaign", "tags", "lead_status", "value", "note"} <= {*fields}


async def test_every_filter_reaches_callrail():
    params = await sent_params(
        start_date="2026-11-01",
        end_date="2026-11-30",
        time_zone="America/Chicago",
        answer_status="missed",
        direction="inbound",
        lead_status="not_scored",
        search="any",
        tags=["Quote", " ", "Repair"],
        min_duration_seconds=30,
        company_id="COM1",
        tracker_id="TRK1",
        page_size=20,
        page=3,
    )
    paging_and_fields = {"fields", "sort", "order", "relative_pagination"}
    assert [pair for pair in params if pair[0] not in paging_and_fields] == [
        ("start_date", "2026-11-01"),
        ("end_date", "2026-11-30"),
        ("time_zone", "America/Chicago"),
        ("company_id", "COM1"),
        ("min_duration", "30"),
        ("answer_status", "missed"),
        ("direction", "inbound"),
        ("lead_status", "not_scored"),
        ("search", "any"),
        ("tracker_id", "TRK1"),
        ("tags[]", "Quote"),
        ("tags[]", "Repair"),
        ("offset", "2"),
        ("per_page", "20"),
    ]


async def test_without_filters_only_the_period_narrows_the_list():
    params = dict(await sent_params())
    assert params.pop("date_range") == "recent"
    assert {*params} == {
        "fields",
        "sort",
        "order",
        "relative_pagination",
        "offset",
        "per_page",
    }
    assert (params["sort"], params["order"]) == ("start_time", "desc")


async def test_a_start_date_takes_the_place_of_the_period():
    params = dict(await sent_params(period="yesterday", start_date="2026-11-01"))
    assert params["start_date"] == "2026-11-01"
    assert "date_range" not in params and "end_date" not in params


@pytest.mark.parametrize(
    ("inputs", "problem"),
    [
        ({"end_date": "2026-11-01"}, "Give a start_date"),
        ({"start_date": "2026-11-02", "end_date": "2026-11-01"}, "before the start"),
        ({"time_zone": "America/Toronto"}, "a bigger city with the same time"),
        ({"company_id": "Patel Plumbing"}, "not a CallRail company ID"),
        ({"tracker_id": "COM1"}, "not a CallRail tracker ID"),
    ],
)
async def test_a_filter_that_would_mislead_is_refused_before_asking(inputs, problem):
    with fake_callrail() as callrail:
        with pytest.raises(BlockExecutionError, match=problem):
            await run(CallRailFindCallsBlock(), **inputs)
        assert callrail.calls == []


async def test_a_list_that_goes_on_names_the_next_page():
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(call(1), more=True))
        found = await run(CallRailFindCallsBlock(), page=2)
    assert (found["has_more"], found["next_page"]) == (True, 3)


async def test_the_last_page_has_no_next_page():
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(call(1)))
        found = await run(CallRailFindCallsBlock(), page=2)
    assert found["has_more"] is False and "next_page" not in found


async def test_a_list_that_does_not_say_whether_it_goes_on_is_not_called_complete():
    with fake_callrail() as callrail:
        callrail.on(CALLS, {"calls": []})
        with pytest.raises(BlockUnknownError, match="could not be read"):
            await run(CallRailFindCallsBlock())


def ids(found: dict) -> list[str]:
    return [one["id"] for one in found["calls"]]


async def test_a_source_is_looked_for_past_pages_without_it():
    bing = [call(n, "Bing") for n in range(260)]
    google = [call(300), call(301, "Google Organic"), call(302)]
    with fake_callrail() as callrail:
        callrail.on(CALLS, paged(*bing, *google))
        found = await run(CallRailFindCallsBlock(), source=" google ", page_size=2)
        asked = [dict(sent["params"]) for sent in callrail.sent(CALLS)]
    assert ids(found) == ["CAL300", "CAL301"]
    assert [(one["offset"], one["per_page"]) for one in asked] == [
        ("0", "250"),
        ("1", "250"),
    ]
    assert (found["has_more"], found["next_page"]) == (True, 132)


@pytest.mark.parametrize("size", [1, 3, 7, 100, 130, 250])
async def test_a_page_is_the_same_calls_with_and_without_a_source(size: int):
    """So next_page still leads to the right calls when the source is cleared."""
    everything = [call(n, "Bing" if n % 3 else "Google Ads") for n in range(1200)]
    with fake_callrail() as callrail:
        callrail.on(CALLS, paged(*everything))
        first = await run(CallRailFindCallsBlock(), source="google", page_size=size)
        rest = await run(
            CallRailFindCallsBlock(), page=first["next_page"], page_size=size
        )
    looked_through = (first["next_page"] - 1) * size
    assert ids(first) == [f"CAL{n}" for n in range(0, looked_through, 3)]
    assert size <= len(first["calls"]) < 2 * size
    assert ids(rest)[0] == f"CAL{looked_through}"


@pytest.mark.parametrize("size", [2, 50, 180])
async def test_pages_of_a_source_leave_no_call_out_and_repeat_none(size: int):
    everything = [call(n, "Bing" if n % 2 else "Google Ads") for n in range(533)]
    seen: list[str] = []
    page: int | None = 1
    with fake_callrail() as callrail:
        callrail.on(CALLS, paged(*everything))
        while page:
            found = await run(
                CallRailFindCallsBlock(), source="google", page_size=size, page=page
            )
            seen += ids(found)
            page = found.get("next_page")
    assert seen == [f"CAL{n}" for n in range(0, 533, 2)]


async def test_a_call_pushed_onto_the_next_page_is_shown_once():
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(call(1), more=True), listed(call(1), call(2)))
        found = await run(CallRailFindCallsBlock(), source="google")
    assert ids(found) == ["CAL1", "CAL2"]


async def test_a_long_search_for_a_source_stops_and_says_there_is_more(monkeypatch):
    monkeypatch.setattr(_scan, "MAX_SCAN_PAGES", 2)
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(call(1, "Bing"), more=True))
        found = await run(CallRailFindCallsBlock(), source="google")
        assert len(callrail.sent(CALLS)) == 2
    assert found == {"calls": [], "has_more": True, "next_page": 11}


async def test_a_slow_search_for_a_source_gives_what_it_has_so_far(monkeypatch):
    monkeypatch.setattr(_scan, "MAX_SCAN_SECONDS", 0)
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(call(1), more=True), never_answers)
        found = await run(CallRailFindCallsBlock(), source="google")
    assert ids(found) == ["CAL1"]
    assert (found["has_more"], found["next_page"]) == (True, 6)


async def test_a_search_for_a_source_that_gets_nowhere_is_an_error(monkeypatch):
    monkeypatch.setattr(_scan, "MAX_SCAN_SECONDS", 0)
    with fake_callrail() as callrail:
        callrail.on(CALLS, never_answers)
        with pytest.raises(BlockUnknownError, match="took too long"):
            await run(CallRailFindCallsBlock(), source="google")


async def test_a_call_with_nothing_filled_in_is_still_listed():
    blank = b"""{"has_next_page": false, "calls": [{"id": "CAL1", "answered": null,
        "duration": null, "customer_name": null, "source": null, "tags": null,
        "value": null, "lead_status": null, "recording": null, "keywords": null}]}"""
    with fake_callrail() as callrail:
        callrail.on(CALLS, reply(blank))
        [found] = (await run(CallRailFindCallsBlock()))["calls"]
    assert found["answered"] is None and found["duration_seconds"] is None
    assert (found["value"], found["tags"], found["source"]) == ("", [], "")
    assert found["has_recording"] is False


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        (b"5.0", "5.00"),
        (b"0", "0.00"),
        (b'"$1,250.5"', "1250.50"),
        (b'"--"', ""),
        (b"NaN", ""),
        (b"Infinity", ""),
        (b'"999,999,999,999"', "999999999999.00"),
        (b'"1e50000000"', ""),
        (b'"1e-50000000"', "0.00"),
    ],
)
async def test_a_value_is_shown_as_an_amount_or_not_at_all(raw: bytes, shown: str):
    body = b'{"has_next_page": false, "calls": [{"id": "CAL1", "value": %b}]}' % raw
    with fake_callrail() as callrail:
        callrail.on(CALLS, reply(body))
        [found] = (await run(CallRailFindCallsBlock()))["calls"]
    assert found["value"] == shown


async def test_tags_sent_as_objects_are_shown_by_name():
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed({**TEST_CALL, "tags": [{"id": 1, "name": "Quote"}]}))
        [found] = (await run(CallRailFindCallsBlock()))["calls"]
    assert found["tags"] == ["Quote"]


async def test_a_list_says_a_call_was_recorded_without_giving_the_open_link():
    recorded = {**TEST_CALL, "recording": "https://x/1", "recording_player": PLAYER}
    with fake_callrail() as callrail:
        callrail.on(CALLS, listed(recorded))
        [found] = (await run(CallRailFindCallsBlock()))["calls"]
    assert found["has_recording"] is True
    assert "3b91eb7f" not in str(found)


async def test_a_call_alone_costs_one_request_and_no_transcript():
    with fake_callrail() as callrail:
        callrail.on(f"GET {CALL}", {**TEST_CALL, "recording": "https://x/1"})
        got = await run(CallRailGetCallBlock(), call_id=CALL_ID)
        fields = callrail.params(f"GET {CALL}")["fields"].split(",")
    assert {*got} == {"call"}
    assert "transcription" not in fields and "call_summary" in fields


async def test_a_transcript_and_a_recording_are_given_when_asked_for():
    answer = {
        **TEST_CALL,
        "recording": "https://x/1",
        "transcription": "Hi, my sink is leaking.",
        "call_summary": ["Leaking sink.", "Wants a quote."],
    }
    with fake_callrail() as callrail:
        callrail.on(f"GET {CALL}", answer)
        callrail.on(RECORDING, {"url": PLAYER})
        got = await run(
            CallRailGetCallBlock(),
            call_id=CALL_ID,
            include_transcript=True,
            include_recording=True,
        )
        assert "transcription" in callrail.params(f"GET {CALL}")["fields"].split(",")
    assert got["transcript"] == "Hi, my sink is leaking."
    assert got["recording_url"] == PLAYER
    assert got["call"]["call_summary"] == "Leaking sink. Wants a quote."


async def test_a_call_with_neither_gives_both_empty_and_asks_for_no_recording():
    body = b'{"id": "CAL1", "recording": null, "transcription": null}'
    with fake_callrail() as callrail:
        callrail.on(f"GET {CALL}", reply(body))
        got = await run(
            CallRailGetCallBlock(),
            call_id=CALL_ID,
            include_transcript=True,
            include_recording=True,
        )
    assert (got["transcript"], got["recording_url"]) == ("", "")


async def test_a_call_that_is_not_there_says_so():
    with fake_callrail() as callrail:
        callrail.on(f"GET {CALL}", reply({}, 404))
        with pytest.raises(BlockError, match="no such record"):
            await run(CallRailGetCallBlock(), call_id=CALL_ID)

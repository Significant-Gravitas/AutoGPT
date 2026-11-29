"""The onboarding interview's two lookups: their limits, held in code per
interview, and what each returns there. Other chats are unchanged."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis.aioredis import FakeRedis

from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.context import set_execution_context
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.copilot.session_permissions import resolve_session_permissions

from . import interview_lookups
from ._test_data import make_session
from .find_capability import FindCapabilityTool
from .interview_lookups import (
    INTERVIEW_FETCH_MAX_CHARS,
    INTERVIEW_FETCH_TIMEOUT_S,
    LOOKUP_REFUSED,
)
from .models import (
    CapabilityListResponse,
    ErrorResponse,
    NoResultsResponse,
    WebFetchResponse,
)
from .web_fetch import WebFetchTool

USER = "user-interview-lookups"


def _interview():
    session = make_session(USER)
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    return session


@pytest.fixture(autouse=True)
def counts(mocker):
    redis = FakeRedis(decode_responses=True)
    mocker.patch.object(
        interview_lookups, "get_redis_async", new=AsyncMock(return_value=redis)
    )
    return redis


@pytest.fixture(autouse=True)
def _no_skills():
    with (
        patch(
            "backend.copilot.tools.session_registry.is_skills_feature_enabled",
            AsyncMock(return_value=True),
        ),
        patch(
            "backend.copilot.tools.session_registry.list_all_skills",
            AsyncMock(return_value=[]),
        ),
        patch(
            "backend.copilot.tools.find_capability.load_connection_state",
            AsyncMock(return_value=ConnectionState()),
        ),
        # The hiring roster is read from the database; none here.
        patch(
            "backend.copilot.tools.session_registry.session_expert_entries",
            AsyncMock(return_value=[]),
        ),
    ):
        yield


@pytest.fixture
def interview_context():
    """An interview's turn, with the interview's own tool permissions."""
    session = _interview()
    set_execution_context(
        USER, session, permissions=resolve_session_permissions(session)
    )
    yield session
    set_execution_context(None, None)


def _page(text: str = "Hand-poured candles from a small studio.", *, html=None):
    response = MagicMock()
    response.headers = {"content-type": "text/html; charset=utf-8"}
    body = html or f"<html><title>Studio</title><body><p>{text}</p></body></html>"
    response.content = body.encode()
    response.url = "https://candles.example.com/"
    response.status = 200
    client = MagicMock()
    client.get = AsyncMock(return_value=response)
    return client


async def _fetch(session, client):
    with patch("backend.copilot.tools.web_fetch.Requests", return_value=client):
        return await WebFetchTool()._execute(
            user_id=USER, session=session, url="https://candles.example.com"
        )


async def _find(session, query: str = "hubspot"):
    return await FindCapabilityTool()._execute(USER, session, query=query)


# ---------- web_fetch ----------


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_reads_two_pages_and_is_refused_a_third():
    session = _interview()
    client = _page()

    first = await _fetch(session, client)
    second = await _fetch(session, client)
    third = await _fetch(session, client)

    assert isinstance(first, WebFetchResponse)
    assert isinstance(second, WebFetchResponse)
    assert isinstance(third, ErrorResponse)
    assert third.error == LOOKUP_REFUSED
    assert "Carry on without it" in third.message
    # The refused call never reaches the network.
    assert client.get.await_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_fetch_gives_up_after_six_seconds():
    client = _page()

    await _fetch(_interview(), client)

    assert client.get.await_args.kwargs["timeout"].total == INTERVIEW_FETCH_TIMEOUT_S
    assert INTERVIEW_FETCH_TIMEOUT_S == 6


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_fetch_returns_at_most_six_thousand_characters():
    client = _page("Candles and wax melts. " * 2_000)

    result = await _fetch(_interview(), client)

    assert isinstance(result, WebFetchResponse)
    assert INTERVIEW_FETCH_MAX_CHARS == 6_000
    assert len(result.content) <= INTERVIEW_FETCH_MAX_CHARS
    assert result.truncated is True


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_is_told_to_carry_on_when_a_page_needs_a_browser():
    shell = (
        '<html><body><div id="root"></div><script src="/app.js"></script></body></html>'
    )
    result = await _fetch(_interview(), _page(html=shell))

    assert isinstance(result, ErrorResponse)
    assert "Carry on without it" in result.message
    assert "browser_navigate" not in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_fetch_keeps_the_address_checks():
    """The interview's fetch goes through the same SSRF-checked client; an
    address it blocks is refused as in any chat."""
    result = await WebFetchTool()._execute(
        user_id=USER, session=_interview(), url="http://127.0.0.1:8006/admin"
    )

    assert isinstance(result, ErrorResponse)
    assert result.error == "url_blocked"


@pytest.mark.asyncio(loop_scope="session")
async def test_another_chat_fetches_without_the_interviews_limits(counts):
    session = make_session(USER)
    client = _page("Candles and wax melts. " * 2_000)

    for _ in range(3):
        result = await _fetch(session, client)
        assert isinstance(result, WebFetchResponse)

    assert client.get.await_args.kwargs["timeout"].total == 15
    assert len(result.content) > INTERVIEW_FETCH_MAX_CHARS
    assert await counts.keys("*") == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_lookup_that_cannot_be_counted_is_refused(mocker):
    mocker.patch.object(
        interview_lookups,
        "get_redis_async",
        new=AsyncMock(side_effect=ConnectionError("redis down")),
    )
    client = _page()

    result = await _fetch(_interview(), client)

    assert isinstance(result, ErrorResponse)
    assert result.error == LOOKUP_REFUSED
    client.get.assert_not_awaited()


# ---------- find_capability ----------


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_checks_three_tools_and_is_refused_a_fourth(
    interview_context,
):
    results = [await _find(interview_context) for _ in range(4)]

    assert all(
        isinstance(result, (CapabilityListResponse, NoResultsResponse))
        for result in results[:3]
    )
    assert isinstance(results[3], ErrorResponse)
    assert results[3].error == LOOKUP_REFUSED


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_hears_only_names_and_kinds_of_integrations(
    interview_context,
):
    result = await _find(interview_context, "github issue")

    assert isinstance(result, CapabilityListResponse)
    assert result.capabilities
    assert all(set(match) == {"name", "kind"} for match in result.capabilities)
    assert all(
        match["kind"] in {"block", "mcp_server"} for match in result.capabilities
    )
    assert result.fallback == []
    assert result.other_kinds == []
    for invitation in ("run_capability", "describe_capability", "sign in"):
        assert invitation not in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_hears_plainly_when_nothing_connects(interview_context):
    with patch(
        "backend.copilot.capabilities.index.CapabilityIndex.search",
        return_value=MagicMock(hits=[], fallback=[], other_kinds=[], service=None),
    ):
        result = await _find(interview_context, "zzqx")

    assert isinstance(result, NoResultsResponse)
    assert result.message == "Nothing on the platform connects to 'zzqx'."
    assert result.suggestions == []


@pytest.mark.asyncio(loop_scope="session")
async def test_another_chat_searches_capabilities_as_before(counts):
    session = make_session(USER)
    set_execution_context(USER, session)
    try:
        result = await _find(session, "github issue")
    finally:
        set_execution_context(None, None)

    assert isinstance(result, CapabilityListResponse)
    assert "id" in result.capabilities[0]
    assert await counts.keys("*") == []

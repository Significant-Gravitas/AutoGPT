"""The onboarding interview's two lookups: their limits, held in code per
interview, and what each returns there. Other chats are unchanged."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis.aioredis import FakeRedis

from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.context import set_execution_context
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatMessage
from backend.copilot.onboarding_interview import (
    ONBOARDING_INTERVIEW_KICKOFF_MESSAGE,
    onboarding_interview_kickoff_message_id,
    onboarding_interview_kickoff_metadata,
)
from backend.copilot.session_permissions import resolve_session_permissions

from . import interview_lookups, web_fetch
from ._test_data import make_session
from .find_capability import FindCapabilityTool
from .interview_lookups import (
    INTERVIEW_FETCH_CONTENT_TYPE_CHARS,
    INTERVIEW_FETCH_MAX_CHARS,
    INTERVIEW_FETCH_TIMEOUT_S,
    INTERVIEW_FETCH_TITLE_CHARS,
    INTERVIEW_FETCH_URL_CHARS,
    LOOKUP_REFUSED,
    PAGE_NOT_NAMED,
    PAGE_NOT_NAMED_MESSAGE,
    PAGE_UNREADABLE_MESSAGE,
    page_was_named,
)
from .models import (
    CapabilityListResponse,
    ErrorResponse,
    NoResultsResponse,
    WebFetchResponse,
)
from .web_fetch import WebFetchTool

USER = "user-interview-lookups"


def _interview(*typed: str):
    """An interview in which the person typed *typed*; by default they named
    the sample shop's site."""
    session = make_session(USER)
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    for text in typed or ("I sell candles at candles.example.com.",):
        session.messages.append(ChatMessage(role="user", content=text))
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


async def _fetch(session, client, url: str = "https://candles.example.com", **kw):
    with patch("backend.copilot.tools.web_fetch.Requests", return_value=client):
        return await WebFetchTool()._execute(
            user_id=USER, session=session, url=url, **kw
        )


def _failing(error: Exception):
    client = MagicMock()
    client.get = AsyncMock(side_effect=error)
    return client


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
async def test_an_address_the_client_will_not_read_gets_one_fixed_sentence():
    """The interview's fetch goes through the same address-checked client; a
    blocked or invalid address answers in one sentence naming no address."""
    client = _failing(ValueError("Access to blocked IP 10.1.2.3 is not allowed"))

    result = await _fetch(
        _interview("My site is intranet.example.com"),
        client,
        url="https://intranet.example.com/admin",
    )

    assert isinstance(result, ErrorResponse)
    assert result.error == "url_blocked"
    assert result.message == "That page can't be read. Carry on without it."
    assert result.message == PAGE_UNREADABLE_MESSAGE
    assert "10.1.2.3" not in result.model_dump_json()
    assert "intranet" not in result.model_dump_json()


@pytest.mark.asyncio(loop_scope="session")
async def test_another_chat_keeps_the_blocked_address_message():
    client = _failing(ValueError("Access to blocked IP 10.1.2.3 is not allowed"))

    result = await _fetch(make_session(USER), client, url="https://10.1.2.3/")

    assert isinstance(result, ErrorResponse)
    assert result.message == "URL blocked: Access to blocked IP 10.1.2.3 is not allowed"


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


# ---------- web_fetch: only a page the person named ----------


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_refuses_a_page_the_person_never_named_without_counting_it(
    counts,
):
    client = _page()
    session = _interview()

    result = await _fetch(session, client, url="https://elsewhere.example.org/")

    assert isinstance(result, ErrorResponse)
    assert result.error == PAGE_NOT_NAMED
    assert result.message == "Only a page they named can be read. Carry on without it."
    assert result.message == PAGE_NOT_NAMED_MESSAGE
    client.get.assert_not_awaited()
    assert await counts.keys("*") == []


def _redirect(location: str):
    response = MagicMock()
    response.headers = {"location": location}
    response.content = b""
    response.status = 302
    return response


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_follows_a_redirect_to_the_same_named_site():
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(
        side_effect=[_redirect("https://www.candles.example.com/shop"), page]
    )

    result = await _fetch(_interview(), client)

    assert isinstance(result, WebFetchResponse)
    assert [call.args[0] for call in client.get.await_args_list] == [
        "https://candles.example.com",
        "https://www.candles.example.com/shop",
    ]
    assert all(
        call.kwargs["allow_redirects"] is False for call in client.get.await_args_list
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_stops_at_a_redirect_to_a_site_the_person_never_named():
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(
        side_effect=[_redirect("https://elsewhere.example.org/landing?from=shop"), page]
    )

    result = await _fetch(_interview(), client)

    assert isinstance(result, ErrorResponse)
    assert result.message == "That page couldn't be read. Carry on without it."
    assert "elsewhere" not in result.model_dump_json()
    assert client.get.await_count == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_gives_up_on_a_page_that_keeps_redirecting():
    client = MagicMock()
    client.get = AsyncMock(return_value=_redirect("/again"))

    result = await _fetch(_interview(), client)

    assert isinstance(result, ErrorResponse)
    assert result.message == "That page couldn't be read. Carry on without it."
    assert client.get.await_count == 6


@pytest.mark.asyncio(loop_scope="session")
async def test_pages_never_named_leave_both_reads_for_pages_that_were():
    session = _interview()
    client = _page()

    for _ in range(3):
        await _fetch(session, client, url="https://elsewhere.example.org/")
    first = await _fetch(session, client)
    second = await _fetch(session, client)

    assert isinstance(first, WebFetchResponse)
    assert isinstance(second, WebFetchResponse)
    assert client.get.await_count == 2


@pytest.mark.parametrize(
    "typed, url",
    [
        ("Find us at candles.example.com", "https://candles.example.com/shop"),
        ("Find us at https://candles.example.com/", "http://CANDLES.example.com"),
        ("Find us at www.candles.example.com", "https://candles.example.com"),
        ("Find us at candles.example.com", "https://www.candles.example.com/about"),
        ("Find us at Candles.Example.COM.", "candles.example.com"),
    ],
)
def test_a_named_host_matches_without_case_scheme_or_www(typed, url):
    assert page_was_named(_interview(typed), url)


@pytest.mark.parametrize(
    "typed, url",
    [
        ("Email me at owner@candles.example.com", "https://candles.example.com"),
        ("We use example.com for testing", "https://candles.example.com"),
        ("Find us at candles.example.com", "https://candles.example.com.evil.test"),
        ("Find us at candles.example.com", "not a url"),
    ],
)
def test_a_host_the_person_did_not_type_is_not_named(typed, url):
    assert not page_was_named(_interview(typed), url)


def test_only_the_persons_own_typed_words_name_a_page():
    session = _interview("Hi! We make candles.")
    session.messages[0:0] = [
        ChatMessage(
            id=onboarding_interview_kickoff_message_id(USER, session.session_id),
            role="user",
            content=f"{ONBOARDING_INTERVIEW_KICKOFF_MESSAGE} kickoff.example.com",
            metadata=onboarding_interview_kickoff_metadata(),
        ),
    ]
    session.messages += [
        ChatMessage(role="assistant", content="Is your shop at otto.example.com?"),
        ChatMessage(role="tool", content="See tool.example.com", tool_call_id="t1"),
        ChatMessage(
            role="user",
            content="<user_context>\nWebsite: profile.example.com\n</user_context>"
            "\n\nNo website yet.",
        ),
    ]

    for host in ("kickoff", "otto", "tool", "profile"):
        assert not page_was_named(session, f"https://{host}.example.com/")


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_reads_a_page_as_text_whatever_it_asks_for():
    html = "<html><title>Studio</title><body><p>Hand-poured candles.</p></body></html>"
    result = await _fetch(_interview(), _page(html=html), extract_text=False)

    assert isinstance(result, WebFetchResponse)
    assert "<p>" not in result.content
    assert "Hand-poured candles." in result.content


@pytest.mark.asyncio(loop_scope="session")
async def test_a_read_that_fails_after_it_was_counted_still_counts():
    session = _interview()

    failed = await _fetch(session, _failing(ConnectionError("reset")))
    second = await _fetch(session, _page())
    third = await _fetch(session, _page())

    assert isinstance(failed, ErrorResponse)
    assert "Carry on without it" in failed.message
    assert "reset" not in failed.model_dump_json()
    assert isinstance(second, WebFetchResponse)
    assert isinstance(third, ErrorResponse)
    assert third.error == LOOKUP_REFUSED


@pytest.mark.asyncio(loop_scope="session")
async def test_one_deadline_bounds_a_read_across_several_slow_hops(monkeypatch):
    """Each hop is well inside the deadline; together they are not."""
    monkeypatch.setattr(web_fetch, "INTERVIEW_FETCH_TIMEOUT_S", 0.3)
    hops: list[int] = []

    async def slow_redirects(*_args, **_kwargs):
        for hop in range(5):
            hops.append(hop)
            await asyncio.sleep(0.12)
        raise AssertionError("the read outlived its deadline")

    client = MagicMock()
    client.get = slow_redirects

    result = await _fetch(_interview(), client)

    assert isinstance(result, ErrorResponse)
    assert result.message == "That page couldn't be read. Carry on without it."
    assert len(hops) < 5


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_fetch_returns_a_short_title_url_and_type():
    long_title = "Candles " * 100
    client = _page(
        html=f"<html><title>{long_title}</title><body><p>Wax.</p></body></html>"
    )
    response = client.get.return_value
    response.url = "https://candles.example.com/" + "a" * 2_000
    response.headers = {"content-type": "text/html; " + "x" * 500}

    result = await _fetch(_interview(), client)

    assert isinstance(result, WebFetchResponse)
    assert result.title is not None
    assert len(result.title) <= INTERVIEW_FETCH_TITLE_CHARS == 200
    assert len(result.url) <= INTERVIEW_FETCH_URL_CHARS == 300
    assert len(result.content_type) <= INTERVIEW_FETCH_CONTENT_TYPE_CHARS == 100
    assert len(result.message) <= INTERVIEW_FETCH_URL_CHARS + 40
    assert len(result.model_dump_json(exclude_none=True)) < 8_000


async def _screened(result, url: str = "https://candles.example.com") -> AsyncMock:
    """Runs *result* through the read screen, held on, and returns the judge."""
    from backend.copilot.gate import reads

    judge = AsyncMock(return_value=MagicMock(held=False))
    output = result.model_dump_json(exclude_none=True)
    with (
        patch.object(reads, "screen_mode", AsyncMock(return_value="enforce")),
        patch.object(reads, "resolve_mode", MagicMock(return_value="supervised")),
        patch.object(reads, "judge_content", judge),
    ):
        await reads.screen_read(
            "web_fetch",
            {"url": url},
            USER,
            _interview(),
            output=output,
            success=False,
            text=output,
            outside=result.outside,
            full=output,
        )
    return judge


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_refusals_and_failures_are_never_screened():
    shell = '<html><body><div id="root"></div></body></html>'
    named = _interview()
    exhausted = _interview()
    for _ in range(2):
        await _fetch(exhausted, _page())
    slow = MagicMock()
    slow.get = AsyncMock(side_effect=TimeoutError())

    results = {
        "not named": await _fetch(named, _page(), url="https://other.example.org"),
        "limit": await _fetch(exhausted, _page()),
        "timeout": await _fetch(_interview(), slow),
        "not rendered": await _fetch(_interview(), _page(html=shell)),
        "blocked": await _fetch(_interview(), _failing(ValueError("blocked"))),
        "failed": await _fetch(_interview(), _failing(OSError("refused"))),
    }

    for case, result in results.items():
        assert isinstance(result, ErrorResponse), case
        assert result.outside == (), case
        judge = await _screened(result)
        judge.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_page_is_still_screened():
    result = await _fetch(_interview(), _page())

    judge = await _screened(result)

    judge.assert_awaited_once()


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

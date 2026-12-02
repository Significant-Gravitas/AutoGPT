"""The onboarding interview's two lookups: their limits, held in code per
interview, and what each returns there. Other chats are unchanged."""

import asyncio
import threading
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis.aioredis import FakeRedis
from pydantic import BaseModel, ConfigDict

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
    INTERVIEW_CAPABILITY_QUERY_CHARS,
    INTERVIEW_FETCH_CONTENT_TYPE_CHARS,
    INTERVIEW_FETCH_MAX_BYTES,
    INTERVIEW_FETCH_MAX_CHARS,
    INTERVIEW_FETCH_TIMEOUT_S,
    INTERVIEW_FETCH_TITLE_CHARS,
    INTERVIEW_FETCH_URL_CHARS,
    LOOKUP_REFUSED,
    PAGE_NOT_NAMED,
    PAGE_NOT_NAMED_MESSAGE,
    PAGE_UNREADABLE_MESSAGE,
    domains_in,
    select_typed_address,
    typed_addresses,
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


async def _find(session, query: str = "hubspot", **kw):
    return await FindCapabilityTool()._execute(USER, session, query=query, **kw)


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
        _interview("My site is intranet.example.com/admin"),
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


def _redirect(location: str, url: str = "https://candles.example.com"):
    response = MagicMock()
    response.url = url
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
    "typed, url, read",
    [
        (
            "Find us at https://candles.example.com/",
            "http://CANDLES.example.com",
            "https://candles.example.com/",
        ),
        (
            "Find us at www.candles.example.com",
            "https://candles.example.com",
            "https://www.candles.example.com",
        ),
        (
            "Find us at candles.example.com",
            "https://www.candles.example.com/",
            "https://candles.example.com",
        ),
        (
            "Find us at Candles.Example.COM.",
            "candles.example.com",
            "https://candles.example.com",
        ),
        (
            "Our menu: http://candles.example.com/Menu?Season=Fall, enjoy",
            "HTTPS://WWW.Candles.Example.com/Menu?Season=Fall",
            "http://candles.example.com/Menu?Season=Fall",
        ),
        (
            "Shop is at (candles.example.com:8443/shop/).",
            "https://candles.example.com:8443/shop",
            "https://candles.example.com:8443/shop/",
        ),
    ],
)
def test_a_typed_address_is_picked_apart_from_scheme_www_slash_and_host_case(
    typed, url, read
):
    address = select_typed_address(_interview(typed), url)

    assert address is not None
    assert address.url == read


@pytest.mark.parametrize(
    "typed, url",
    [
        ("Find us at candles.example.com", "https://candles.example.com/shop"),
        ("Find us at candles.example.com", "https://candles.example.com/?ref=otto"),
        ("Find us at candles.example.com", "https://candles.example.com:8080/"),
        ("Find us at candles.example.com/shop", "https://candles.example.com/SHOP"),
        ("Find us at candles.example.com/shop", "https://candles.example.com/shop/x"),
        ("Find us at candles.example.com/?a=1", "https://candles.example.com/?a=2"),
        ("Email me at owner@candles.example.com", "https://candles.example.com"),
        ("We use example.com for testing", "https://candles.example.com"),
        ("Find us at candles.example.com", "https://candles.example.com.other.test"),
        ("Find us at candles.example.com", "not a url"),
        ("Find us at candles.example.com", "ftp://candles.example.com"),
    ],
)
def test_an_address_the_person_did_not_type_picks_nothing(typed, url):
    assert select_typed_address(_interview(typed), url) is None


@pytest.mark.parametrize(
    "url",
    [
        "https://other.example\\@named.example/x",
        "https://named.example@other.example/",
        "https://other.example%2F@named.example",
        "https://user:pass@named.example/",
        "https://named.example\\other.example",
    ],
)
def test_an_address_with_userinfo_or_a_backslash_picks_nothing(url):
    session = _interview("Our site is named.example")

    assert select_typed_address(session, url) is None


@pytest.mark.parametrize(
    "typed",
    [
        "Mine is https://other.example\\@named.example/x",
        "Mine is https://named.example@other.example/",
        "Mine is https://other.example%2F@named.example",
    ],
)
def test_a_typed_address_with_userinfo_or_a_backslash_is_not_an_address(typed):
    session = _interview(typed)

    for url in ("https://named.example", "https://other.example"):
        assert select_typed_address(session, url) is None


def test_a_bare_host_picks_the_one_address_typed_on_it():
    one = _interview("Our shop is candles.example.com/shop")
    two = _interview("See candles.example.com/shop and candles.example.com/about")

    picked = select_typed_address(one, "candles.example.com")
    assert picked is not None
    assert picked.url == "https://candles.example.com/shop"
    assert select_typed_address(two, "https://candles.example.com") is None


@pytest.mark.parametrize(
    "first, then, read",
    [
        (
            "Find us at https://candles.example.com/",
            "Find us at candles.example.com",
            "https://candles.example.com/",
        ),
        (
            "Find us at http://candles.example.com",
            "Find us at candles.example.com/",
            "http://candles.example.com",
        ),
        (
            "Find us at www.candles.example.com",
            "Find us at candles.example.com",
            "https://www.candles.example.com",
        ),
    ],
)
def test_one_page_typed_two_ways_is_read_as_first_typed(first, then, read):
    picked = select_typed_address(_interview(first, then), "candles.example.com")

    assert picked is not None
    assert picked.url == read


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
        ChatMessage(
            role="user",
            content="hidden.example.com",
            metadata={"hidden": True},
        ),
    ]

    for host in ("kickoff", "otto", "tool", "profile", "hidden"):
        assert select_typed_address(session, f"https://{host}.example.com/") is None


def _card(question: str, options: list[str]) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": "q1",
                "type": "function",
                "function": {
                    "name": "ask_question",
                    "arguments": (
                        '{"question": "%s", "keyword": "site", "options": [%s]}'
                        % (question, ", ".join(f'"{o}"' for o in options))
                    ),
                },
            }
        ],
    )


def _card_answer(question: str, answer: str) -> ChatMessage:
    return ChatMessage(
        role="user",
        content=f"**Here are my answers:**\n\n> {question}\n\n{answer}"
        "\n\nPlease proceed.",
    )


@pytest.mark.parametrize(
    "produced",
    [
        [ChatMessage(role="assistant", content="Is it shop.example.org?")],
        [ChatMessage(role="assistant", content="Try https://SHOP.example.org/x")],
        [_card("Is your shop at shop.example.org?", ["Yes", "No"])],
        [_card("Where is your shop?", ["shop.example.org", "Somewhere else"])],
        [
            ChatMessage(
                role="tool",
                content='{"title": "see shop.example.org"}',
                tool_call_id="t",
            )
        ],
        [ChatMessage(role="assistant", content="Visit shop%2Eexample%2Eorg")],
    ],
)
def test_a_host_otto_produced_first_is_not_the_persons_even_when_typed_back(
    produced,
):
    session = _interview("Hi, we sell candles.")
    session.messages += produced
    session.messages += [
        _card_answer("Where is your shop?", "shop.example.org"),
        ChatMessage(role="user", content="Yes, it's shop.example.org"),
        ChatMessage(role="user", content="Exactly shop.example.org/about"),
    ]

    for url in ("shop.example.org", "https://shop.example.org/about"):
        assert select_typed_address(session, url) is None


def test_a_question_cards_answer_names_no_page():
    session = _interview("Hi, we sell candles.")
    session.messages.append(
        _card_answer("What's your site?", "Mine is candles.example.com")
    )

    assert select_typed_address(session, "candles.example.com") is None


def test_an_address_the_person_typed_before_otto_repeated_it_still_counts():
    session = _interview("Our site is candles.example.com/shop")
    session.messages += [
        ChatMessage(role="assistant", content="Shall I read candles.example.com/shop?"),
        _card("Read candles.example.com/shop?", ["Yes", "No"]),
        ChatMessage(role="tool", content="candles.example.com/shop", tool_call_id="t"),
        ChatMessage(role="user", content="Yes, candles.example.com/shop"),
    ]

    picked = select_typed_address(session, "https://candles.example.com/shop")
    assert picked is not None
    assert picked.url == "https://candles.example.com/shop"


def test_an_address_on_a_host_otto_named_after_the_person_does_not_count():
    session = _interview("Our site is candles.example.com")
    session.messages += [
        ChatMessage(role="assistant", content="Is there a candles.example.com/sale?"),
        ChatMessage(role="user", content="Yes: candles.example.com/sale"),
    ]

    assert select_typed_address(session, "candles.example.com") is not None
    assert select_typed_address(session, "candles.example.com/sale") is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "url",
    [
        "https://candles.example.com/?ref=otto",
        "https://candles.example.com/admin",
        "https://candles.example.com:8080",
        "https://other.example\\@candles.example.com/x",
        "https://candles.example.com@other.example/",
        "https://other.example%2F@candles.example.com",
    ],
)
async def test_a_model_address_that_differs_from_the_typed_one_is_never_requested(
    url, counts
):
    client = _page()

    result = await _fetch(_interview(), client, url=url)

    assert isinstance(result, ErrorResponse)
    assert result.error == PAGE_NOT_NAMED
    client.get.assert_not_awaited()
    assert await counts.keys("*") == []


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "url",
    [
        "HTTP://WWW.CANDLES.EXAMPLE.COM/Shop",
        "candles.example.com/Shop/",
        "https://Candles.Example.Com/Shop",
    ],
)
async def test_the_read_address_is_the_persons_text_whatever_the_model_wrote(url):
    client = _page()

    result = await _fetch(
        _interview("Find us at Candles.Example.com/Shop today"), client, url=url
    )

    assert isinstance(result, WebFetchResponse)
    assert client.get.await_args.args == ("https://candles.example.com/Shop",)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interviews_read_downloads_at_most_one_megabyte():
    client = _page()

    await _fetch(_interview(), client)

    assert client.get.await_args.kwargs["max_body_bytes"] == INTERVIEW_FETCH_MAX_BYTES
    assert INTERVIEW_FETCH_MAX_BYTES == 1_048_576


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "location",
    [
        "https://other.example/x",
        "//other.example/x",
        "https://other.example\\@candles.example.com/x",
        "https://candles.example.com@other.example/",
        "https://other.example%2F@candles.example.com",
        "https://user@candles.example.com/",
        "http://candles.example.com/",
        "https://candles.example.com:8443/",
    ],
)
async def test_a_redirect_off_the_persons_host_ends_the_read(location):
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(side_effect=[_redirect(location), page])

    result = await _fetch(_interview(), client)

    assert isinstance(result, ErrorResponse)
    assert result.message == "That page couldn't be read. Carry on without it."
    assert client.get.await_count == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "location, followed",
    [
        ("other.example/x", "https://candles.example.com/other.example/x"),
        ("https:other.example", "https://candles.example.com/other.example"),
        ("/\\other.example/x", "https://candles.example.com//other.example/x"),
        (
            "https://WWW.candles.example.com/shop",
            "https://WWW.candles.example.com/shop",
        ),
    ],
)
async def test_a_redirect_without_a_host_stays_on_the_persons_host(location, followed):
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(side_effect=[_redirect(location), page])

    result = await _fetch(_interview(), client)

    assert isinstance(result, WebFetchResponse)
    assert client.get.await_args_list[1].args == (followed,)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_redirect_from_http_to_https_on_the_same_host_is_followed():
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(
        side_effect=[
            _redirect("https://candles.example.com/", url="http://candles.example.com"),
            page,
        ]
    )

    result = await _fetch(
        _interview("Site: http://candles.example.com"),
        client,
        url="candles.example.com",
    )

    assert isinstance(result, WebFetchResponse)
    assert [call.args[0] for call in client.get.await_args_list] == [
        "http://candles.example.com",
        "https://candles.example.com/",
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_redirect_is_joined_against_the_responses_own_address():
    client = _page()
    page = client.get.return_value
    client.get = AsyncMock(
        side_effect=[
            _redirect("next", url="https://candles.example.com/a/b"),
            page,
        ]
    )

    await _fetch(_interview(), client)

    assert client.get.await_args_list[1].args == ("https://candles.example.com/a/next",)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_deadline_covers_turning_the_page_into_text(monkeypatch):
    monkeypatch.setattr(web_fetch, "INTERVIEW_FETCH_TIMEOUT_S", 0.2)

    release = threading.Event()
    converted = threading.Event()

    def held_conversion(html: str) -> str:
        release.wait(10)
        converted.set()
        return html

    monkeypatch.setattr(web_fetch, "_interview_html_to_text", held_conversion)

    try:
        result = await _fetch(_interview(), _page())
        # The read answered at its deadline, with the conversion still held.
        assert not converted.is_set()
    finally:
        release.set()

    assert isinstance(result, ErrorResponse)
    assert result.message == "That page couldn't be read. Carry on without it."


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


class _Screen(BaseModel):
    """What the read screen did with one read."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stub: str | None
    judge: AsyncMock
    judge_later: MagicMock
    hold: AsyncMock
    find_review: AsyncMock


async def _screened(
    result,
    *,
    session=None,
    mode: str = "enforce",
    url: str = "https://candles.example.com",
) -> _Screen:
    """Runs *result* through the read screen in *mode*, with a judge that
    holds whatever it reads, and reports what the screen did."""
    from backend.copilot.gate import reads

    session = session if session is not None else _interview()
    judge = AsyncMock(
        return_value=MagicMock(held=True, judged=True, passage="", decided_by="")
    )
    judge_later = MagicMock()
    hold = AsyncMock(return_value="held")
    find_review = AsyncMock(return_value=None)
    output = result.model_dump_json(exclude_none=True)
    with (
        patch.object(reads, "screen_mode", AsyncMock(return_value=mode)),
        patch.object(reads, "resolve_mode", MagicMock(return_value="supervised")),
        patch.object(reads, "judge_content", judge),
        patch.object(reads.shadow, "judge_later", judge_later),
        patch.object(reads, "_hold", hold),
        patch.object(reads, "capture_cost_context", AsyncMock(return_value=None)),
        patch.object(reads.review_store, "find_review", find_review),
    ):
        await reads.release_held_read("web_fetch", {"url": url}, USER, session)
        stub = await reads.screen_read(
            "web_fetch",
            {"url": url},
            USER,
            session,
            output=output,
            success=True,
            text=output,
            outside=result.outside,
            full=output,
        )
    return _Screen(
        stub=stub,
        judge=judge,
        judge_later=judge_later,
        hold=hold,
        find_review=find_review,
    )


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
        screen = await _screened(result)
        screen.judge.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("mode", ["enforce", "shadow"])
async def test_an_interviews_page_is_handed_over_unjudged(mode):
    result = await _fetch(_interview(), _page())

    screen = await _screened(result, mode=mode)

    assert screen.stub is None
    screen.judge.assert_not_awaited()
    screen.judge_later.assert_not_called()
    screen.hold.assert_not_awaited()
    screen.find_review.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_every_page_read_in_an_interview_takes_the_interviews_bounded_read():
    """The read the screen leaves unjudged is always the bounded one."""
    bounded = AsyncMock(return_value="the interview's read")
    client = _page()

    with patch.object(WebFetchTool, "_interview_fetch", bounded):
        result = await _fetch(_interview(), client)

    assert result == "the interview's read"
    bounded.assert_awaited_once()
    client.get.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_the_same_page_in_an_ordinary_chat_is_judged_and_held():
    result = await _fetch(_interview(), _page())

    screen = await _screened(result, session=make_session(USER), mode="enforce")

    screen.judge.assert_awaited_once()
    screen.hold.assert_awaited_once()
    assert screen.stub == "held"


@pytest.mark.asyncio(loop_scope="session")
async def test_the_same_page_in_an_ordinary_chat_is_judged_in_shadow():
    result = await _fetch(_interview(), _page())

    screen = await _screened(result, session=make_session(USER), mode="shadow")

    assert screen.stub is None
    screen.judge_later.assert_called_once()
    screen.hold.assert_not_awaited()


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
@pytest.mark.parametrize(
    "narrowing", [{"kind": "tool"}, {"context": "graph"}, {"kind": "skill"}]
)
async def test_an_interview_searches_the_same_whatever_kind_or_context_it_names(
    interview_context, narrowing
):
    plain = await _find(interview_context, "gmail")
    narrowed = await _find(interview_context, "gmail", **narrowing)

    assert isinstance(plain, CapabilityListResponse)
    assert plain.capabilities
    assert narrowed.model_dump() == plain.model_dump()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "narrowing, searched",
    [
        ({"kind": "tool"}, {"kind": "tool", "context": "direct"}),
        ({"context": "graph"}, {"kind": None, "context": "graph"}),
    ],
)
async def test_another_chat_searches_with_the_kind_and_context_it_names(
    counts, narrowing, searched
):
    session = make_session(USER)
    set_execution_context(USER, session)
    try:
        with patch(
            "backend.copilot.capabilities.index.CapabilityIndex.search",
            return_value=MagicMock(hits=[], fallback=[], other_kinds=[], service=None),
        ) as search:
            await _find(session, "gmail", **narrowing)
    finally:
        set_execution_context(None, None)

    assert {key: search.call_args.kwargs[key] for key in searched} == searched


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


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_cuts_a_long_query_to_two_hundred_characters(
    interview_context,
):
    query = "github " + "x" * 400
    with patch(
        "backend.copilot.capabilities.index.CapabilityIndex.search",
        return_value=MagicMock(hits=[], fallback=[], other_kinds=[], service=None),
    ) as search:
        result = await _find(interview_context, query)

    assert INTERVIEW_CAPABILITY_QUERY_CHARS == 200
    searched = search.call_args.args[0]
    assert searched == query[:INTERVIEW_CAPABILITY_QUERY_CHARS]
    assert isinstance(result, NoResultsResponse)
    assert f"'{searched}'" in result.message
    assert query not in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_another_chat_keeps_a_long_query_whole(counts):
    session = make_session(USER)
    query = "github " + "x" * 400
    set_execution_context(USER, session)
    try:
        with patch(
            "backend.copilot.capabilities.index.CapabilityIndex.search",
            return_value=MagicMock(hits=[], fallback=[], other_kinds=[], service=None),
        ) as search:
            await _find(session, query)
    finally:
        set_execution_context(None, None)

    assert search.call_args.args[0] == query


# ---------- the person's own words ----------


def test_a_message_sent_from_another_session_names_no_page():
    session = _interview("Hi, we sell candles.")
    session.messages.append(
        ChatMessage(
            role="user",
            content="Read relay.example.com",
            metadata={"from_session_id": "another-session"},
        )
    )

    assert select_typed_address(session, "relay.example.com") is None


def test_a_page_context_after_the_persons_words_names_no_page():
    session = _interview(
        "My shop is shop.example.com\n\n[Page URL: https://context.example.com/a]"
        "\n\n[Page content]\nSee also content.example.org",
        "And the blog.\n\n[Page content]\nnotes.example.net",
    )

    assert [address.host for address in typed_addresses(session)] == [
        "shop.example.com"
    ]


# ---------- the scan for hosts Otto produced ----------

_SCAN_CHARS = 64_000
# CPU seconds, far above what a linear pass takes and far below a pass that
# grows with the square of its input.
_CHEAP_CPU_SECONDS = 5.0
# The host scan's own bound: it runs on every lookup, over every row.
_SCAN_CPU_SECONDS = 3.0


@pytest.mark.parametrize(
    "text",
    [
        "a" * _SCAN_CHARS,
        ("a." * _SCAN_CHARS)[:_SCAN_CHARS],
        ("ab." * _SCAN_CHARS)[:_SCAN_CHARS],
        ("ab-cd9." * _SCAN_CHARS)[:_SCAN_CHARS],
        (("a" * 63 + ".") * _SCAN_CHARS)[: _SCAN_CHARS - 1] + "1",
        ("1-" * _SCAN_CHARS)[: _SCAN_CHARS - 3] + ".ab",
        ("a_" * _SCAN_CHARS)[: _SCAN_CHARS - 3] + ".ab",
        ("ab-cd." * _SCAN_CHARS)[:_SCAN_CHARS],
        ("a." * _SCAN_CHARS)[: _SCAN_CHARS - 2] + "ab",
    ],
    ids=[
        "one-word",
        "dots-and-letters",
        "short-labels",
        "labels-no-ending",
        "long",
        "hyphens",
        "underscores",
        "hyphenated-labels",
        "short-labels-then-an-ending",
    ],
)
def test_scanning_a_long_text_for_hosts_takes_linear_time(text):
    started = time.thread_time()
    list(domains_in(text))
    assert time.thread_time() - started < _SCAN_CPU_SECONDS


@pytest.mark.parametrize(
    "sentence, hosts",
    [
        ("Visit www.example.com today.", ["www.example.com"]),
        ("My shop is at shop.example.co.uk/about?x=1", ["shop.example.co.uk"]),
        ("email me at a@b.example", ["b.example"]),
        (
            "foo_bar.example.com and x-bar.example.org",
            ["foo_bar.example.com", "x-bar.example.org"],
        ),
        ("https://sub.domain.example:8080/path", ["sub.domain.example"]),
        ("Tráiler.example.es ok", ["Tráiler.example.es"]),
        ("no domains here.", []),
        ("a.b c.de 1.2.3.4 ex.-ample.com", ["c.de", "ample.com"]),
        ("a1.b2.cd", ["a1.b2.cd"]),
        ("π.example.com ü.de", ["π.example.com", "ü.de"]),
        ("trailing dot www.example.com. next", ["www.example.com"]),
        ("--x.example.com", ["x.example.com"]),
    ],
)
def test_the_hosts_found_in_ordinary_sentences(sentence, hosts):
    assert list(domains_in(sentence)) == hosts


def test_a_host_in_a_long_reply_is_still_found():
    session = _interview()
    session.messages.insert(
        0,
        ChatMessage(
            role="assistant",
            content=("a." * 16_000) + " Is it candles.example.com?",
        ),
    )

    started = time.thread_time()
    assert typed_addresses(session) == []
    assert time.thread_time() - started < _SCAN_CPU_SECONDS


def test_a_rows_hosts_are_read_once_however_often_the_interview_looks():
    session = _interview()
    session.messages.insert(
        0,
        ChatMessage(
            id="reply-1",
            role="assistant",
            content="See candles.example.com today.",
            sequence=1,
            created_at=datetime(2026, 1, 2, 3, 4, 5, 260000, tzinfo=timezone.utc),
        ),
    )
    interview_lookups._hosts_in_text.cache_clear()

    typed_addresses(session)
    typed_addresses(session)
    typed_addresses(session)

    read = interview_lookups._hosts_in_text.cache_info()
    assert read.misses == 1
    assert read.hits >= 2
    # The row's time holds no host, so it takes no place among those kept.
    assert read.currsize == 1


def test_a_long_interview_of_hyphenated_text_is_scanned_quickly():
    session = _interview()
    for _ in range(16):
        session.messages.insert(
            0,
            ChatMessage(role="assistant", content=("1-" * 7_000) + " shop.example.org"),
        )
    interview_lookups._hosts_in_text.cache_clear()

    started = time.thread_time()
    assert typed_addresses(session) != []
    assert time.thread_time() - started < _SCAN_CPU_SECONDS


# ---------- an interview's page as text ----------

_MB = 1_048_576
_LAID_OUT_PAGE = (
    "<html><body><h1>Candle   Studio</h1>\n\n<p>Hand-poured\n   candles &amp; "
    "<b>wax</b>\n\n\n\nmelts.</p><pre>a\n  b\n</pre><span> </span><br><br><br>"
    "<ul><li>Soy</li><li>Beeswax</li></ul>"
    '<p><a href="https://shop.example.com/a">Shop</a></p></body></html>'
)


@pytest.mark.parametrize(
    "html",
    [
        "<p>" + "\n" * _MB + "</p>",
        "<span> </span>" * (_MB // 14),
        "<b>\n\n</b>" * (_MB // 10),
        "<p>" + "&#10;" * (_MB // 5) + "</p>",
        "<p>" + "a" * _MB + "</p>",
    ],
    ids=["blank-lines", "blank-text-nodes", "blank-lines-in-nodes", "refs", "word"],
)
def test_an_interviews_page_turns_into_text_in_linear_time(html):
    started = time.thread_time()
    text = web_fetch._interview_html_to_text(html)
    assert time.thread_time() - started < _CHEAP_CPU_SECONDS
    assert len(text) <= 10 * INTERVIEW_FETCH_MAX_CHARS


def test_an_interviews_page_gives_its_text_and_its_title_together():
    text, title = web_fetch._interview_text_and_title(
        "<html><title>Studio</title><body><p>Candles.</p></body></html>"
    )

    assert "Candles." in text
    assert title == "Studio"


def test_a_title_that_cannot_be_read_is_left_out_of_an_interviews_page(monkeypatch):
    def unreadable(_html: str) -> str | None:
        raise ValueError("not a title")

    monkeypatch.setattr(web_fetch, "_extract_title", unreadable)

    text, title = web_fetch._interview_text_and_title(
        "<html><title>Studio</title><body><p>Candles.</p></body></html>"
    )

    assert "Candles." in text
    assert title is None


@pytest.mark.asyncio(loop_scope="session")
async def test_reading_a_page_of_blank_lines_leaves_the_event_loop_free(monkeypatch):
    convert = web_fetch._interview_html_to_text
    converted_on: list[int] = []

    def recording(html: str) -> str:
        converted_on.append(threading.get_ident())
        return convert(html)

    monkeypatch.setattr(web_fetch, "_interview_html_to_text", recording)
    page = "<p>Candles." + "\n" * (_MB - 20) + "</p>"

    result = await _fetch(_interview(), _page(html=page))

    assert isinstance(result, WebFetchResponse)
    assert result.content == "Candles."
    # The page was turned into text on another thread than the event loop's.
    assert converted_on and threading.get_ident() not in converted_on


def test_an_interviews_page_reads_as_prose():
    assert web_fetch._interview_html_to_text(_LAID_OUT_PAGE) == (
        "# Candle Studio\n\nHand-poured candles & **wax** melts.\n    \n    \n"
        "    a b \n\n  \n  \n\n\n  * Soy\n  * Beeswax\n\n\n\n"
        "[Shop](https://shop.example.com/a)"
    )


def test_another_callers_page_text_keeps_its_layout():
    assert web_fetch._html_to_text(_LAID_OUT_PAGE) == (
        "# Candle Studio\n\nHand-poured candles & **wax** melts.\n    \n    \n"
        "    a\n      b\n    \n\n  \n  \n  \n\n\n  * Soy\n  * Beeswax\n\n\n\n"
        "[Shop](https://shop.example.com/a)"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_interview_reads_an_ordinary_page_as_its_words():
    html = (
        "<html><title>Studio</title><body><nav>\n  <a href='/'>Home</a>\n</nav>"
        "<p>Hand-poured\n\n   candles,   made in small batches.</p></body></html>"
    )
    result = await _fetch(_interview(), _page(html=html))

    assert isinstance(result, WebFetchResponse)
    assert "Hand-poured candles, made in small batches." in result.content
    assert "[Home](/)" in result.content

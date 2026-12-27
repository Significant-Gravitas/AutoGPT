"""Which addresses a run that nobody watches was given, and what counts as one."""

from typing import Any

import pytest

from backend.copilot.given_addresses import GivenAddresses, addresses_in

INSTRUCTIONS = (
    "Each morning read https://news.example.com/today?tag=ai, then status.example.org "
    "and (https://en.example.org/wiki/Ada_(name)). Compare with Example.net/Prices."
)
PAGE = "https://shop.example.com/list/1"


@pytest.fixture
def given() -> GivenAddresses:
    addresses = GivenAddresses()
    addresses.add_from(INSTRUCTIONS)
    return addresses


@pytest.mark.parametrize(
    "address",
    [
        "https://news.example.com/today?tag=ai",
        "http://news.example.com/today?tag=ai",
        "news.example.com/today?tag=ai",
        "https://status.example.org",
        "https://status.example.org/",
        "https://en.example.org/wiki/Ada_(name)",
        "https://example.net/Prices",
        "https://Example.net/Prices",
    ],
)
def test_what_the_instructions_say_may_be_opened(
    given: GivenAddresses, address: str
) -> None:
    assert given.not_given({"url": address}) is None


@pytest.mark.parametrize(
    "address",
    [
        "https://news.example.com/today?tag=ai&d=secret",
        "https://news.example.com/today?tag=secret",
        "https://news.example.com/today",
        "https://news.example.com/today?tag=ai#secret",
        "https://news.example.com/today?tag=ai secret",
        "https://news.example.com/today?tag=ai\nsecret",
        "https://secret.status.example.org",
        "https://status.example.org/secret",
        "https://status.example.org:8443",
        "https://status.example.org@evil.example",
        "https://user:secret@status.example.org",
        "https://EXAMPLE.net/Prices",
        "https://example.net/prices",
        "//evil.example/secret",
        "https:/evil.example/secret",
        "evil.example/secret",
        "evil%2eexample/secret",
        "evil。example/secret",
        "1.2.3.4/secret",
        "ftp://status.example.org",
        # A mark after a given one makes another: marks alone can spell a word.
        "https://status.example.org.",
        "https://en.example.org/wiki/Ada_(name)?_._|.|_.__||...._|...._",
        "https://news.example.com/today?tag=ai'",
        "https://news.example.com/today?tag=ai)",
        # Who one says one is, before the host.
        "a@status.example.org",
        "https://a@status.example.org",
        "a@secret.evil.example",
        "secret@evil.example",
        # A host written as a number.
        "1572395042",
        "0x5DB8D822",
    ],
)
def test_anything_else_may_not(given: GivenAddresses, address: str) -> None:
    assert given.not_given({"url": address}) == address.strip()
    assert not given.has(address)


@pytest.mark.parametrize("field", ["page", "source", "ids", "query", "location"])
@pytest.mark.parametrize(
    "value",
    [
        "evil.example/x?d=two words",
        "https:\\\\evil.example\\x",
        "evil.example\\x",
        "https://evil.example/x and more",
        "https://news.example.com/today?tag=ai and more",
        '{"url": "evil.example/x?d=secret"}',
        '[{"link": "1572395042"}]',
    ],
)
def test_an_address_is_seen_as_a_request_would_read_it(
    given: GivenAddresses, field: str, value: str
) -> None:
    """Also where the input's name doesn't say that an address goes in."""
    assert given.not_given({field: value}) is not None


@pytest.mark.parametrize(
    "args",
    [
        {"input": {"urls": ["https://status.example.org", "https://evil.example/s"]}},
        {"input": {"arguments": {"websiteUrl": "evil.example"}}},
        {"input": {"note": "see https://evil.example/s and tell me"}},
        {"input": {"text": "https://ok.example/?next=https://evil.example"}},
        {"input": {"ids": ["evil.example/s"]}},
        {"input": {"q": "secret.evil.example"}},
        {"input": {"text": "data: https://evil.example/s"}},
        {"input": {"https://evil.example/s": 1}},
        {"id": "https://mcp.evil.example/s", "input": {}},
        # A file that is in its address, of any kind.
        {"input": {"file_in": "data:text/html;base64,PGI+"}},
        {"input": {"file_in": "data:image/svg+xml,%3Csvg%3E"}},
        {"input": {"files": ["data:,x"]}},
    ],
)
def test_an_address_is_found_wherever_a_call_says_it(
    given: GivenAddresses, args: dict[str, Any]
) -> None:
    assert given.not_given(args) is not None


@pytest.mark.parametrize(
    "args",
    [
        {"input": {"to": "ada@example.com", "email_address": "ada@example.com"}},
        {"input": {"text": "{not json", "list": "[1] see below", "links": "12"}},
        {"input": {"file": "workspace://0c1f/report.pdf#application/pdf"}},
        {"input": {"text": "data: three, four", "body": "data"}},
        {"input": {"text": "Version 2.5 is out. See notes.md, e.g. and/or none."}},
        {"input": {"link": "none", "site": "", "host": None, "url": 3}},
        {"input": {"repo": "owner/name", "path": "src/app.py", "name": "notes.md"}},
        {"id": "https://mcp.linear.app/mcp", "input": {"tool": "list_issues"}},
    ],
)
def test_what_is_no_address_is_left_alone(
    given: GivenAddresses, args: dict[str, Any]
) -> None:
    """The last is a server of the catalog, which is always the same."""
    assert given.not_given(args) is None


def test_a_page_gives_the_addresses_on_it(given: GivenAddresses) -> None:
    given.add_from(
        "[Next](/list/2) [Up](..) [Else](https://other.example/a?b=1&amp;c=2 'x') "
        "<a href='item/7'>7</a> [odd](http://[bad)",
        page=PAGE,
    )
    for address in (
        "https://shop.example.com/list/2",
        "https://shop.example.com/list/item/7",
        "https://other.example/a?b=1&c=2",
    ):
        assert given.not_given({"url": address}) is None
    assert given.not_given({"url": "https://shop.example.com/list/3"})


def test_a_page_cant_give_one_with_a_user_in_it(given: GivenAddresses) -> None:
    for named in ("https://ada@a.example/x", "https://ada:b@a.example/x"):
        given.add_from(f"[x]({named})", page=PAGE)
        given.add(named)
        assert not given.has(named)


def test_a_text_ends_its_sentences_after_an_address(given: GivenAddresses) -> None:
    given.add_from("Read (https://a.example/x). Or https://b.example/y!?", page=PAGE)
    for address in ("https://a.example/x", "https://b.example/y"):
        assert given.has(address)
    # A search's own result is the address itself.
    given.add("https://c.example/z.")
    assert given.has("https://c.example/z.")
    assert not given.has("https://c.example/z")


def test_a_page_of_marks_costs_no_more_than_a_page(given: GivenAddresses) -> None:
    given.add_from("https://a.example/x" + "?" * 90_000, page=PAGE)
    assert given.has("https://a.example/x")
    assert not given.has("https://a.example/x?")
    assert len(given._given) < 20
    # Nor does a long word, where every letter could begin a scheme.
    assert given.not_given({"text": "a" * 200_000}) is None
    assert given.not_given({"text": "a" * 200_000 + "https://evil.example/s"})


def test_the_addresses_somebody_wrote_are_named() -> None:
    assert addresses_in(INSTRUCTIONS) == [
        "https://news.example.com/today?tag=ai",
        "https://en.example.org/wiki/Ada_(name",
        "status.example.org",
        "Example.net/Prices",
    ]
    files = (
        "Write notes.md and a Prices.XLSX, as example.com/a.pdf shows, for ada.html."
    )
    assert addresses_in(files) == ["example.com/a.pdf"]
    given = GivenAddresses()
    given.add_from(files + " See https://notes.example/b.md.")
    assert given.has("example.com/a.pdf") and given.has("https://notes.example/b.md")
    assert not given.has("https://notes.md") and not given.has("ada.html")


@pytest.mark.parametrize(
    ("query", "asks"),
    [
        ("latest from openai.com", True),
        ("site:www.example.com pricing", True),
        ("node.js 24.1 release notes", True),
        ("news.example.com/today?tag=ai", True),
        ("open https://evil.example/s", False),
        ("evil.example/s", False),
        ("secret.evil.example", False),
        ("a@secret.evil.example", False),
        ("evil.example\\\\s", False),
        ("write to info@example.com", True),
    ],
)
def test_a_search_names_sites_and_opens_no_page(
    given: GivenAddresses, query: str, asks: bool
) -> None:
    assert (given.not_given_in_query(query) is None) is asks


def test_a_services_own_blocks_take_its_own_addresses(given: GivenAddresses) -> None:
    hosts = frozenset({"github.com"})

    def refused(address: str) -> bool:
        return given.not_given({"issue_url": address}, own_hosts=hosts) is not None

    assert not refused("https://github.com/owner/repo/issues/1")
    assert refused("https://github.com.evil.example/owner/repo/issues/1")
    assert refused("https://github.com@evil.example/owner/repo/issues/1")
    assert refused("https://github.com:1@evil.example/owner/repo")
    assert refused("https://evil.example/github.com/owner")

"""The pages a browser shows at the end of a sign-in."""

from __future__ import annotations

import base64
import hashlib
import re
from html.parser import HTMLParser

import pytest

from autogpt_local_executor import sign_in_pages
from autogpt_local_executor.sign_in_pages import (
    APPROVED,
    NOT_THIS_SIGN_IN,
    REFUSED,
    UNFINISHED,
    Page,
    autogpt_address,
    render,
)

PAGES = [APPROVED, REFUSED, UNFINISHED, NOT_THIS_SIGN_IN]


class _Read(HTMLParser):
    """The page as a browser takes it apart: its text by element, and every
    attribute that could make it load or send something."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: dict[str, list[str]] = {}
        self.links: list[str] = []
        self.loads: list[tuple[str, str, str]] = []
        self._open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._open.append(tag)
        for name, value in attrs:
            if tag == "a" and name == "href":
                self.links.append(value or "")
            elif name in ("src", "href", "action", "srcset", "data", "poster") or name.startswith(
                "on"
            ):
                self.loads.append((tag, name, value or ""))

    def handle_endtag(self, tag: str) -> None:
        while self._open and self._open.pop() != tag:
            pass

    def handle_data(self, data: str) -> None:
        if self._open:
            self.text.setdefault(self._open[-1], []).append(data)


def _read(page: bytes) -> _Read:
    read = _Read()
    read.feed(page.decode())
    return read


def _hash(text: str) -> str:
    return "sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


@pytest.mark.parametrize("page", PAGES)
def test_a_page_says_its_heading_and_its_text_under_autogpts_logo(page: Page) -> None:
    read = _read(render(page, "https://platform.example.com/"))

    assert read.text["h1"] == [page.heading]
    assert read.text["p"] == [page.text]
    assert read.text["title"] == [f"{page.heading} · AutoGPT"]
    assert 'aria-label="AutoGPT"' in render(page).decode()


@pytest.mark.parametrize("page", PAGES)
def test_the_words_are_for_a_person_and_not_for_the_code(page: Page) -> None:
    said = f"{page.heading} {page.text}".lower()

    for word in ("shim", "daemon", "executor", "token", "oauth", "authenticat", "callback"):
        assert word not in said


def test_only_the_approved_page_says_the_computer_is_on_its_way() -> None:
    """The code has only arrived when the page is sent: the page says what
    was approved and what is happening, and no other page looks like it."""
    assert [page for page in PAGES if page.approved] == [APPROVED]
    assert APPROVED.status == 200
    assert all(page.status == 400 for page in PAGES if not page.approved)
    assert "connecting" in APPROVED.text and "connected" not in APPROVED.text.lower()
    assert 'class="sign approved"' in render(APPROVED).decode()
    for page in (REFUSED, UNFINISHED, NOT_THIS_SIGN_IN):
        assert 'class="sign approved"' not in render(page).decode()


def test_the_approved_page_offers_the_way_back_to_autogpt() -> None:
    read = _read(render(APPROVED, "https://platform.example.com/"))

    assert read.links == ["https://platform.example.com/"]
    assert read.text["a"] == ["Open AutoGPT"]


@pytest.mark.parametrize("page", [REFUSED, UNFINISHED, NOT_THIS_SIGN_IN])
def test_a_page_for_a_sign_in_that_did_not_happen_offers_no_way_on(page: Page) -> None:
    assert _read(render(page, "https://platform.example.com/")).links == []


def test_the_approved_page_offers_nothing_where_autogpts_address_is_not_known() -> None:
    assert _read(render(APPROVED)).links == []
    assert _read(render(APPROVED, None)).links == []


def test_an_address_is_written_into_the_page_as_text() -> None:
    address = 'https://platform.example.com/"><script>alert(1)</script>'

    page = render(APPROVED, address)
    read = _read(page)

    assert read.links == [address]
    assert read.text.get("script") == [sign_in_pages.SCRIPT]
    assert b"<script>alert" not in page


@pytest.mark.parametrize("page", PAGES)
def test_a_page_loads_nothing_and_sends_nothing(page: Page) -> None:
    """The listener closes once it has answered, and the page is on a
    person's own computer: nothing in it fetches, posts or runs but its own
    style and its one line of script."""
    text = render(page, "https://platform.example.com/").decode()
    read = _read(text.encode())

    assert read.loads == []
    assert "@import" not in text
    # Every url() is a reference to a part of the logo, inside the page.
    assert set(re.findall(r"url\(([^)]*)\)", text)) <= {f"#agpt-g{n}" for n in range(5)} | {
        "#agpt-clip"
    }
    assert read.text["script"] == [sign_in_pages.SCRIPT]
    assert read.text["style"] == [sign_in_pages.STYLE]


def test_the_headers_let_run_exactly_the_style_and_the_script_of_the_page() -> None:
    headers = dict(sign_in_pages.HEADERS)
    policy = dict(
        rule.strip().split(" ", 1) for rule in headers["Content-Security-Policy"].split(";")
    )
    read = _read(render(APPROVED, "https://platform.example.com/"))

    assert policy == {
        "default-src": "'none'",
        "style-src": f"'{_hash(read.text['style'][0])}'",
        "script-src": f"'{_hash(read.text['script'][0])}'",
        "base-uri": "'none'",
        "form-action": "'none'",
        "frame-ancestors": "'none'",
    }
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    assert headers["Cache-Control"] == "no-store"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_the_script_takes_the_code_out_of_the_address_bar() -> None:
    assert sign_in_pages.SCRIPT == 'history.replaceState(null, "", location.pathname);'


@pytest.mark.parametrize(
    ("sign_in_pages_at", "autogpt"),
    [
        ("https://platform.agpt.co/auth/authorize", "https://platform.agpt.co/"),
        ("https://dev-builder.agpt.co/auth/authorize", "https://dev-builder.agpt.co/"),
        ("http://localhost:3000/auth/authorize", "http://localhost:3000/"),
        ("https://my.example/autogpt/auth/authorize?x=1#y", "https://my.example/"),
        ("https://[2001:db8::1]:8443/auth/authorize", "https://[2001:db8::1]:8443/"),
        ("javascript:alert(1)", None),
        ("file:///C:/auth/authorize", None),
        ("/auth/authorize", None),
        ("https:///auth/authorize", None),
        ("https://[not-an-address/auth", None),
        ("", None),
    ],
)
def test_autogpts_address_is_the_site_its_sign_in_pages_are_on(
    sign_in_pages_at: str, autogpt: str | None
) -> None:
    assert autogpt_address(sign_in_pages_at) == autogpt

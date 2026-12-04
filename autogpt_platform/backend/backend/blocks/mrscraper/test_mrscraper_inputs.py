"""MrScraper inputs are refused before sending where v1.3 and its reference
client refuse them. Limits are written out so a change to a module constant
fails here."""

import pytest

from backend.blocks.mrscraper._inputs import (
    MrScraperInputError,
    check_screenshot_area,
    check_url,
)
from backend.blocks.mrscraper._requests import web_search_request


@pytest.mark.parametrize("area", ["full", "top", "100x100", "3840x3840-300"])
def test_a_valid_screenshot_area_is_sent_as_given(area: str):
    assert check_screenshot_area(area) == area


@pytest.mark.parametrize(
    "area",
    [
        "99x800",
        "1280x3841",
        "1280x800-24",
        "1280x800-301",
        # The reference pattern takes ASCII digits only, is case-sensitive, and
        # does not match past a trailing newline.
        "１２８０x８００",
        "1280x800-٧٥",
        "FULL",
        "1280X800",
        " top",
        "1280x800\n",
    ],
)
def test_an_invalid_screenshot_area_is_refused(area: str):
    with pytest.raises(MrScraperInputError, match="not a screenshot area"):
        check_screenshot_area(area)


def test_a_url_is_trimmed():
    assert check_url("  https://example.com/a b  ") == "https://example.com/a b"


@pytest.mark.parametrize(
    "url",
    [
        "example.com",
        "ftp://example.com",
        "https://exa mple.com",
        "https://:80",
        "https://example.com:65536",
        "http://[::1",
    ],
)
def test_a_url_the_reference_parser_refuses_is_refused(url: str):
    with pytest.raises(MrScraperInputError, match="absolute HTTP or HTTPS URL"):
        check_url(url)


@pytest.mark.parametrize("num_results", [10, 100])
def test_web_search_sends_num_results_from_10_to_100(num_results: int):
    request = web_search_request(query="news", country=None, num_results=num_results)
    assert dict(request.query)["numResults"] == str(num_results)


@pytest.mark.parametrize("num_results", [9, 101])
def test_web_search_refuses_num_results_outside_10_to_100(num_results: int):
    with pytest.raises(MrScraperInputError, match="from 10 to 100"):
        web_search_request(query="news", country=None, num_results=num_results)


def test_web_search_query_has_1_to_1000_characters_after_trimming():
    query = "q" * 1000
    request = web_search_request(query=f" {query} ", country=None, num_results=10)
    assert dict(request.query)["query"] == query
    for refused in ("   ", query + "q"):
        with pytest.raises(MrScraperInputError, match="1 to 1000 characters"):
            web_search_request(query=refused, country=None, num_results=10)

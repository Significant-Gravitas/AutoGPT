"""MrScraper requests follow the Standard Service Reference v1.3 query order."""

from typing import Any
from urllib.parse import urlencode

import pytest

from backend.blocks.mrscraper._fields import MAX_AGE_LIMIT
from backend.blocks.mrscraper._inputs import MrScraperInputError
from backend.blocks.mrscraper._requests import (
    MrScraperRequest,
    scrape_brand_request,
    scrape_html_request,
    scrape_json_request,
    scrape_markdown_request,
    screenshot_request,
    status_request,
    web_search_request,
)

PAGE: dict[str, Any] = {
    "url": "https://example.com",
    "timeout": 300,
    "wait_for_selector": None,
    "geo_code": None,
    "max_age": 0,
    "max_retries": None,
    "token_cap": None,
}
LOADING: dict[str, Any] = {
    "browser_rendering": None,
    "warm_start": False,
    "block_resources": False,
}
# Every optional page setting set, to pin where each one goes.
ALL_SET: dict[str, Any] = {
    "browser_rendering": False,
    "wait_for_selector": "  #main  ",
    "geo_code": "GB",
    "max_age": 60000,
    "max_retries": 2,
    "token_cap": 500,
}
COOKIES = "session=abc; theme=dark"
# v1.3 values, written out so that a change to the module's constants fails here.
SCRAPER_API = "https://api.mrscraper.com/"
ACCOUNT_STATUS = "https://api.app.mrscraper.com/api/v1/subscription-accounts"
DEFAULT_PROMPT = "Extract all data as complete as possible."


def html(**overrides: Any) -> MrScraperRequest:
    return scrape_html_request(
        **{**PAGE, **LOADING, "screenshot": False, "cookies": None, **overrides}
    )


def markdown(**overrides: Any) -> MrScraperRequest:
    return scrape_markdown_request(**{**PAGE, **LOADING, "cookies": None, **overrides})


def screenshot(**overrides: Any) -> MrScraperRequest:
    return screenshot_request(
        **{**PAGE, "screenshot": "full", "cookies": None, **overrides}
    )


def json_req(**overrides: Any) -> MrScraperRequest:
    return scrape_json_request(
        **{
            **PAGE,
            **LOADING,
            "prompt": None,
            "html": True,
            "screenshot": False,
            **overrides,
        }
    )


def names(request: MrScraperRequest) -> list[str]:
    return [name for name, _ in request.query]


def test_status_has_no_query_and_a_fixed_600_second_deadline():
    request = status_request()
    assert (request.method, request.url, request.query) == (
        "GET",
        ACCOUNT_STATUS,
        [],
    )
    assert request.deadline_seconds == 600


def test_scrape_html_defaults_leave_browser_rendering_out():
    request = html()
    assert (request.method, request.url) == ("GET", SCRAPER_API)
    assert request.query == [
        ("url", "https://example.com"),
        ("html", "true"),
        ("markdown", "false"),
        ("timeout", "300"),
        ("warmStart", "false"),
        ("blockResources", "false"),
        ("saveResult", "true"),
        ("maxAge", "0"),
        ("screenshot", "false"),
    ]
    assert request.deadline_seconds == 330


def test_scrape_html_sends_every_setting_in_order_with_cookies_last():
    request = html(**ALL_SET, screenshot=True, cookies=COOKIES, timeout=120)
    assert request.query == [
        ("url", "https://example.com"),
        ("html", "true"),
        ("markdown", "false"),
        ("browserRendering", "true"),
        ("timeout", "120"),
        ("warmStart", "false"),
        ("blockResources", "false"),
        ("waitForSelector", "#main"),
        ("geoCode", "gb"),
        ("saveResult", "true"),
        ("tokenCap", "500"),
        ("maxAge", "60000"),
        ("maxRetries", "2"),
        ("screenshot", "true"),
        ("cookies", COOKIES),
    ]
    assert urlencode(request.query).endswith(
        "&screenshot=true&cookies=session%3Dabc%3B+theme%3Ddark"
    )
    assert request.deadline_seconds == 150


@pytest.mark.parametrize("browser_rendering", [None, False, True])
def test_scrape_html_screenshot_forces_browser_rendering(browser_rendering):
    query = dict(html(browser_rendering=browser_rendering, screenshot=True).query)
    assert (query["browserRendering"], query["screenshot"]) == ("true", "true")


@pytest.mark.parametrize("build", [html, markdown, json_req])
def test_wait_for_selector_forces_browser_rendering(build):
    query = dict(build(browser_rendering=False, wait_for_selector=" .price ").query)
    assert query["browserRendering"] == "true"
    assert query["waitForSelector"] == ".price"


@pytest.mark.parametrize("build", [html, markdown, json_req])
def test_browser_rendering_false_is_sent_and_unset_is_left_out(build):
    assert dict(build(browser_rendering=False).query)["browserRendering"] == "false"
    assert "browserRendering" not in names(build(browser_rendering=None))


def test_scrape_markdown_example():
    request = markdown(warm_start=True, max_age=86400000, cookies=COOKIES)
    assert request.query == [
        ("url", "https://example.com"),
        ("markdown", "true"),
        ("html", "false"),
        ("screenshot", "false"),
        ("timeout", "300"),
        ("warmStart", "true"),
        ("blockResources", "false"),
        ("saveResult", "true"),
        ("maxAge", "86400000"),
        ("cookies", COOKIES),
    ]
    assert request.deadline_seconds == 330


def test_get_screenshot_sends_every_setting_in_order_with_cookies_last():
    settings = {k: v for k, v in ALL_SET.items() if k != "browser_rendering"}
    request = screenshot(**settings, screenshot="top", cookies=COOKIES, timeout=120)
    assert request.query == [
        ("url", "https://example.com"),
        ("screenshot", "top"),
        ("html", "false"),
        ("markdown", "false"),
        ("browserRendering", "true"),
        ("timeout", "120"),
        ("waitForSelector", "#main"),
        ("geoCode", "gb"),
        ("saveResult", "true"),
        ("tokenCap", "500"),
        ("maxAge", "60000"),
        ("maxRetries", "2"),
        ("cookies", COOKIES),
    ]


@pytest.mark.parametrize("area", ["99x800", "1280x3841", "1280x800-301", "side"])
def test_get_screenshot_rejects_an_invalid_area(area: str):
    with pytest.raises(MrScraperInputError, match="not a screenshot area"):
        screenshot(screenshot=area)


def test_scrape_brand_example():
    request = scrape_brand_request(url="https://example.com")
    assert urlencode(request.query) == (
        "action=brand-scraping&url=https%3A%2F%2Fexample.com&bundle=none"
    )
    assert request.deadline_seconds == 120


def test_scrape_json_example_is_a_get_with_the_encoded_prompt():
    request = json_req(prompt="Extract titles: {title}", token_cap=500)
    assert request.method == "GET"
    assert urlencode(request.query) == (
        "url=https%3A%2F%2Fexample.com&prompt=Extract+titles%3A+%7Btitle%7D"
        "&agent=general&html=true&timeout=300&warmStart=false"
        "&blockResources=false&saveResult=true&tokenCap=500&maxAge=0"
        "&screenshot=false"
    )


def test_scrape_json_sends_the_prompt_as_given_or_the_default():
    assert dict(json_req(prompt="  Titles only ").query)["prompt"] == "  Titles only "
    assert dict(json_req(prompt=None).query)["prompt"] == DEFAULT_PROMPT


def test_scrape_json_switches_to_post_only_past_8000_characters():
    base = len(f"{SCRAPER_API}?{urlencode(json_req(prompt='x').query)}") - 1
    longest_get = json_req(prompt="x" * (8000 - base))
    assert len(f"{SCRAPER_API}?{urlencode(longest_get.query)}") == 8000
    assert longest_get.method == "GET"

    prompt = "x" * (8000 - base + 1)
    request = json_req(prompt=prompt, geo_code="GB", token_cap=500)
    assert request.method == "POST"
    assert request.body == {
        "url": "https://example.com",
        "prompt": prompt,
        "agent": "general",
    }
    assert names(request) == [
        "html",
        "timeout",
        "warmStart",
        "blockResources",
        "geoCode",
        "saveResult",
        "tokenCap",
        "maxAge",
        "screenshot",
    ]


def test_web_search_example():
    request = web_search_request(
        query="  site:example.com documentation ", country="ID", num_results=20
    )
    assert urlencode(request.query) == (
        "action=websearch&query=site%3Aexample.com+documentation"
        "&country=id&numResults=20"
    )
    assert request.deadline_seconds == 120


@pytest.mark.parametrize("build", [html, markdown, screenshot, json_req])
def test_max_age_is_capped_at_seven_days(build):
    assert dict(build(max_age=MAX_AGE_LIMIT).query)["maxAge"] == "604800000"
    with pytest.raises(MrScraperInputError, match="max_age"):
        build(max_age=MAX_AGE_LIMIT + 1)


def test_a_selector_counts_its_length_after_trimming():
    selector = "a" * 500
    assert dict(html(wait_for_selector=f"  {selector}  ").query)["waitForSelector"] == (
        selector
    )
    with pytest.raises(MrScraperInputError, match="at most 500"):
        html(wait_for_selector=selector + "a")


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: html(wait_for_selector="   "), "wait_for_selector must not be"),
        (lambda: screenshot(wait_for_selector=""), "wait_for_selector must not be"),
        (lambda: markdown(cookies=" "), "cookies must not be blank"),
        (lambda: json_req(prompt="  "), "prompt must not be blank"),
        (lambda: html(token_cap=-1), "token_cap must be a nonnegative"),
        (lambda: json_req(max_retries=-1), "max_retries must be a nonnegative"),
        (lambda: markdown(timeout=331), "timeout must be an integer from 1"),
        (lambda: html(url="example.com"), "absolute HTTP or HTTPS URL"),
        (lambda: html(geo_code="usa"), "two-letter country code"),
    ],
)
def test_invalid_input_fails_before_sending(build, message: str):
    with pytest.raises(MrScraperInputError, match=message):
        build()


def test_token_cap_zero_is_sent():
    assert dict(markdown(token_cap=0).query)["tokenCap"] == "0"

"""Input fields the MrScraper page blocks share.

Descriptions are MrScraper's Standard Service Reference v1.3 text, verbatim, and
the limits are the ones its reference client enforces.
"""

from typing import Any

from backend.sdk import SchemaField

DEFAULT_TIMEOUT_SECONDS = 300
MAX_TIMEOUT_SECONDS = 330
# The longest cache age maxAge accepts: 7 days in milliseconds.
MAX_AGE_LIMIT = 604_800_000
DEFAULT_PROMPT = "Extract all data as complete as possible."


def url_field() -> Any:
    return SchemaField(
        description="Absolute HTTP or HTTPS URL of the page to process.",
        placeholder="https://example.com",
    )


def browser_rendering_field() -> Any:
    return SchemaField(
        description="Whether to load the page in a browser: true enables it, false "
        "disables it unless required. Omit to try without a browser first and "
        "switch automatically if blocked. waitForSelector forces true.",
        default=None,
    )


def timeout_field() -> Any:
    return SchemaField(
        description="Maximum seconds to wait for the page to fully load before the "
        "request times out. Increase for slow or complex pages.",
        default=DEFAULT_TIMEOUT_SECONDS,
        ge=1,
        le=MAX_TIMEOUT_SECONDS,
    )


def warm_start_field() -> Any:
    return SchemaField(
        description="Warm up session before going directly to the target URL.",
        default=False,
    )


def block_resources_field() -> Any:
    return SchemaField(
        description="Block images, fonts, and stylesheets from loading. Speeds up "
        "scraping and reduces bandwidth usage.",
        default=False,
    )


def wait_for_selector_field() -> Any:
    return SchemaField(
        description="Pause until a specific CSS selector or text appears on the "
        "page. Useful for content that loads asynchronously after the initial page "
        "load. Requires a rendered page. Setting this parameter automatically "
        "forces browserRendering to true.",
        default=None,
    )


def geo_code_field() -> Any:
    return SchemaField(
        description="Two-letter country code to load the page from, sent in "
        "lowercase.",
        default=None,
    )


def max_age_field() -> Any:
    return SchemaField(
        description="Return a cached result of the same request when it is newer "
        "than the selected age. Set to 0 to always fetch fresh results. A cached "
        "result costs the same tokens as the original scrape.",
        default=0,
        ge=0,
        le=MAX_AGE_LIMIT,
    )


def max_retries_field() -> Any:
    return SchemaField(
        description="Maximum number of retries, as a nonnegative integer. Omit this "
        "parameter for no limit.",
        default=None,
        ge=0,
    )


def token_cap_field() -> Any:
    return SchemaField(
        description="Maximum total tokens the scrape and its retries can use. "
        "Automatic retries are bounded by this cap, so the total tokens for a "
        "single run stay at or below the value you set. Omit for no limit.",
        default=None,
        ge=0,
    )


def cookies_field() -> Any:
    return SchemaField(
        description="Cookies to send to the target site, as name=value pairs "
        "separated by semicolons (URL-encoded), for pages behind a login session. "
        "The gateway sends them as the Cookie header and never forwards the "
        "parameter itself. A standard Cookie request header works too; this "
        "parameter wins when both are sent. Requests with cookies skip the result "
        "cache.",
        default=None,
        secret=True,
    )

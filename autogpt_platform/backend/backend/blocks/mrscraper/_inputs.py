"""Input checks for MrScraper requests, matching MrScraper's reference client.

Each check runs before anything is sent and raises MrScraperInputError with a
message that names the block input to fix.
"""

import re
from urllib.parse import urlsplit

from ._fields import DEFAULT_PROMPT

MAX_SELECTOR_LENGTH = 500

# ASCII digits only, as in the reference pattern; matched with fullmatch, since
# "$" would also accept a trailing newline.
_VIEWPORT = re.compile(r"([0-9]{3,4})x([0-9]{3,4})(?:-([0-9]{2,3}))?")
_COUNTRY_CODE = re.compile(r"^[a-z]{2}$")


class MrScraperInputError(ValueError):
    """An input the standard refuses, found before anything is sent."""


def check_url(url: str) -> str:
    text = url.strip()
    if not _is_http_url(text):
        raise MrScraperInputError(
            f"'{url}' is not an absolute HTTP or HTTPS URL, such as "
            "https://example.com."
        )
    return text


def _is_http_url(text: str) -> bool:
    """http or https with a host. Like the reference client's URL parser, this
    refuses a host with whitespace and a port outside 0 to 65535."""
    try:
        parts = urlsplit(text)
        _ = parts.port  # ValueError unless the port is an integer from 0 to 65535
    except ValueError:  # urlsplit also raises it for an unclosed IPv6 bracket
        return False
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host:
        return False
    return not any(char.isspace() for char in host)


def check_country(value: str | None, field: str) -> str | None:
    if value is None or not value.strip():
        return None
    code = value.strip().lower()
    if not _COUNTRY_CODE.match(code):
        raise MrScraperInputError(
            f"{field} must be a two-letter country code, such as us or gb."
        )
    return code


def check_screenshot_area(value: str) -> str:
    """full, top, or a WIDTHxHEIGHT[-ZOOM] viewport, as given: like the reference
    client, other casing or surrounding whitespace is refused, not normalized."""
    if value in ("full", "top"):
        return value
    match = _VIEWPORT.fullmatch(value)
    if match:
        width, height, zoom = match.groups()
        if (
            100 <= int(width) <= 3840
            and 100 <= int(height) <= 3840
            and (zoom is None or 25 <= int(zoom) <= 300)
        ):
            return value
    raise MrScraperInputError(
        f"'{value}' is not a screenshot area. Use full, top, or a WIDTHxHEIGHT "
        "viewport from 100 to 3840 pixels with an optional -ZOOM percent from 25 "
        "to 300, such as 1280x800 or 1920x1080-75."
    )


def check_selector(value: str | None) -> str | None:
    """Trimmed; a blank or over-long selector is refused rather than sent."""
    if value is None:
        return None
    selector = value.strip()
    if not selector:
        raise MrScraperInputError("wait_for_selector must not be blank.")
    if len(selector) > MAX_SELECTOR_LENGTH:
        raise MrScraperInputError(
            f"wait_for_selector must be at most {MAX_SELECTOR_LENGTH} characters."
        )
    return selector


def check_cookies(value: str | None) -> str | None:
    """Sent as given; the query encoding URL-encodes them."""
    if value is not None and not value.strip():
        raise MrScraperInputError("cookies must not be blank.")
    return value


def check_prompt(value: str | None) -> str:
    prompt = DEFAULT_PROMPT if value is None else value
    if not prompt.strip():
        raise MrScraperInputError("prompt must not be blank.")
    return prompt


def check_range(field: str, value: int, low: int, high: int) -> int:
    if not low <= value <= high:
        raise MrScraperInputError(f"{field} must be an integer from {low} to {high}.")
    return value


def check_nonnegative(field: str, value: int | None) -> int | None:
    if value is not None and value < 0:
        raise MrScraperInputError(f"{field} must be a nonnegative integer.")
    return value

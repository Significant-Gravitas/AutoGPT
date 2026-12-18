import pytest

from backend.api.model import UpdateTimezoneRequest
from backend.util.timezone_name import canonicalize_timezone_name


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("Asia/Calcutta", "Asia/Kolkata"),
        ("Europe/Kiev", "Europe/Kyiv"),
        ("Asia/Saigon", "Asia/Ho_Chi_Minh"),
        ("Asia/Katmandu", "Asia/Kathmandu"),
        ("Asia/Rangoon", "Asia/Yangon"),
        ("US/Central", "America/Chicago"),
        ("America/Buenos_Aires", "America/Argentina/Buenos_Aires"),
        ("Asia/Kolkata", "Asia/Kolkata"),
        ("Europe/Kyiv", "Europe/Kyiv"),
        ("Europe/Stockholm", "Europe/Stockholm"),
        ("Europe/Oslo", "Europe/Oslo"),
        ("Europe/Vienna", "Europe/Vienna"),
        ("Iceland", "Iceland"),
        ("UTC", "UTC"),
    ],
)
def test_update_timezone_request_canonicalizes_legacy_aliases(
    alias: str, expected: str
) -> None:
    assert canonicalize_timezone_name(alias) == expected
    req = UpdateTimezoneRequest(timezone=alias)
    assert str(req.timezone) == expected


def test_update_timezone_request_rejects_invalid_timezone() -> None:
    with pytest.raises(ValueError, match="Invalid timezone name."):
        UpdateTimezoneRequest(timezone="Mars/Olympus")

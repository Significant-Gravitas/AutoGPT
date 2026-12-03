"""The lookalike table the name check reads client names through. Its entries
look like the Latin letters they stand for, so a mistake in it can't be seen."""

import pytest
from pydantic import ValidationError

from backend.api.features.oauth_client_policy import _LOOKALIKES
from backend.util.settings import Config


def test_every_lookalike_is_a_letter_from_beyond_ascii_read_as_an_ascii_one():
    """An ASCII letter in the table would rewrite every name that has it."""
    for source, letter in _LOOKALIKES.items():
        assert chr(source).isalpha() and not chr(source).isascii(), hex(source)
        assert letter.isascii() and letter.isalpha(), hex(source)


@pytest.mark.parametrize(
    "entry", ["https://evil.example", "evil.example/callback", "evil.example:443"]
)
def test_a_blocklist_entry_that_could_never_match_is_refused_at_startup(entry: str):
    """A URL or a port never equals a host, so the block would do nothing."""
    with pytest.raises(ValidationError):
        Config(oauth_blocked_client_hosts=[entry])


def test_hosts_link_schemes_and_addresses_are_blocklist_entries():
    entries = ["evil.example", "*.evil.example", "com.evil.app", "2001:db8::1"]

    assert Config(oauth_blocked_client_hosts=entries).oauth_blocked_client_hosts == (
        entries
    )

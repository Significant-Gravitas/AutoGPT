"""The lookalike table the name check reads client names through. Its entries
look like the Latin letters they stand for, so a mistake in it can't be seen."""

from backend.api.features.oauth_client_policy import _LOOKALIKES


def test_every_lookalike_is_a_letter_from_beyond_ascii_read_as_an_ascii_one():
    """An ASCII letter in the table would rewrite every name that has it."""
    for source, letter in _LOOKALIKES.items():
        assert chr(source).isalpha() and not chr(source).isascii(), hex(source)
        assert letter.isascii() and letter.isalpha(), hex(source)

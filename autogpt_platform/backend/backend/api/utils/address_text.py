"""Text a request looks something up by: an id in its address or body, or a
filter."""

from typing import Annotated

from pydantic import AfterValidator


def _without_nul(value: str) -> str:
    if "\x00" in value:
        raise ValueError("Contains an invisible character that can't be used here")
    return value


# In an address %00 is a NUL, and in a JSON body \u0000 is. Postgres takes none
# in a value it is sent, so looking one up would fail as our fault; this answers
# 422 instead.
NO_NUL = AfterValidator(_without_nul)
AddressText = Annotated[str, NO_NUL]

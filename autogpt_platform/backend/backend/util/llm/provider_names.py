"""Reading a name, such as an error code, out of a provider's answer."""

from collections.abc import Collection
from typing import TypeGuard


def is_one_of(value: object, names: Collection[str]) -> TypeGuard[str]:
    """Whether the provider sent one of ``names``.

    A proxy can send any JSON where a name belongs, and looking up a list or an
    object in a set or a dict raises.
    """
    return isinstance(value, str) and value in names

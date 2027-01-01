"""Knows when a list that starts with the newest has nothing new left."""


class NewestFirst:
    """Meta doesn't say how it sorts every list. One that turns out to have another
    order never counts as passed, so it is read to its end."""

    def __init__(self, since: int):
        self._since = since
        self._first: int | None = None
        self._last: int | None = None
        self._in_order = True

    def is_past(self, times: list[int]) -> bool:
        """`times` are those of the list's next items."""
        for at in times:
            if self._first is None:
                self._first = at
            elif self._last is not None and at > self._last:
                self._in_order = False
            self._last = at
        if self._first is None or self._last is None:
            return False
        # Times that are all the same don't tell which way the list goes.
        return self._in_order and self._first > self._last < self._since

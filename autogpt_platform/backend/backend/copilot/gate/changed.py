"""What there is to tell of the files on the person's own computer that changed since a chat
began, for a command there that may load them (``changed_files``)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from .file_kinds import is_data, is_loaded_by_itself

# Of the files that are not shown, so many are told by name.
_MOST_NAMED = 10


class Seen(BaseModel):
    """One of them, as it is now."""

    path: str
    # As a model may be shown it. None where it could not be read, or not whole, and where
    # no model may be shown it.
    text: str | None = None
    # The words of all of its text, of which a model may be shown less.
    said: frozenset[str] = frozenset()
    # A digest of all of its text, where that was read, and what its folder's list says of
    # it, where that has it.
    digest: str = ""
    mark: str = ""
    # All of its text, of one with commands in it. Never to be written out.
    whole: str = Field(default="", exclude=True, repr=False)


class Unnamed(BaseModel):
    """How many there are besides those named, and how many of them a tool loads by itself
    or are other code."""

    count: int
    loaded: int
    code: int


class Changed(BaseModel):
    # As they are now, each whole, by path.
    shown: dict[str, str] = {}
    # By name: there was no room, or it could not be read. First the ones that the command
    # would most likely load.
    left_out: list[str] = []
    # By name: that says that it holds secrets, so no model is shown it.
    secret: list[str] = []
    # By name: plain text, tables, pictures and archives that are not shown. Nothing runs
    # them unless it is told to.
    texts: list[str] = []
    # Not shown either: they are as they were when the command last ran, by their text, or
    # where that was not read by their size and time.
    known: int = 0
    known_by_mark: int = 0
    # Whether the folders where they could be were looked through (``changed_on_disk``).
    # ``most`` is told to nobody: in a big project it is what a harmless command has.
    look: Literal["whole", "most", "cut", "failed"] = "whole"
    look_ms: int = 0
    # Places that the command names and where nobody looked (``places_outside``), and those
    # of which only the shell can tell where they are.
    outside: list[str] = []
    unknown: list[str] = []
    # How many the chat's words told of, and how many the disk.
    by_words: int = 0
    on_disk: int = 0
    # Digests of their text, to be kept once the command runs (``shown_before``).
    state: dict[str, Any] = {}

    @property
    def can_be_more(self) -> bool:
        """Whether one that changed can be neither shown nor among those told of."""
        return self.look in ("cut", "failed")

    def named_and_more(self) -> tuple[list[str], Unnamed]:
        """Of those left out."""
        named, more = self.left_out[:_MOST_NAMED], self.left_out[_MOST_NAMED:]
        others = [name for name in more if not is_loaded_by_itself(name)]
        return named, Unnamed(
            count=len(more),
            loaded=len(more) - len(others),
            code=sum(not is_data(name) for name in others),
        )

    def counts(self) -> dict[str, int | str]:
        """For the events."""
        return {
            "changed_by_words": self.by_words,
            "changed_on_disk": self.on_disk,
            "changed_shown": len(self.shown),
            "changed_not_shown": len(self.left_out),
            "changed_secret": len(self.secret),
            "changed_texts": len(self.texts),
            "changed_as_before": self.known + self.known_by_mark,
            "changed_outside": len(self.outside) + len(self.unknown),
            "changed_look": self.look,
            "changed_look_ms": self.look_ms,
        }

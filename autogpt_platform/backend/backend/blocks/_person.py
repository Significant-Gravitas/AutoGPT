"""Which blocks work with what is kept for the person a run is for.

A block is told whose run it is, so it can use what is kept under that person's
id, with no connection between them. An expert a team owns works for a person
and never with what is theirs, so it runs only a block that says it does nothing
with it: by its `Block.person_use`, or in the list of those there were before a
block had to say (`_person_unaware.py`). One that says nothing is refused.

Only what is written there counts at run time. Whether it is true is checked by
`architecture_block_person_test.py`, which reads the blocks' source.
"""

import logging
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, Any, assert_never

from ._person_unaware import UNAWARE

if TYPE_CHECKING:
    from backend.blocks._base import Block


logger = logging.getLogger(__name__)


class PersonUse(Enum):
    """What a block does with the person it runs for."""

    CANT_TELL = "cant_tell"
    """It takes no id of theirs and reaches nothing of the platform's."""
    NOTHING_OF_THEIRS = "nothing"
    """It can tell. Their id is for billing, a log line or a check; or what it
    keeps for them is kept apart for a team's expert."""
    THEIR_ACCOUNT = "account"
    """It reads or changes something of theirs: their library, their inbox, what
    their other workflows remember."""


def declared_use(block_type: "type[Block[Any, Any]]") -> PersonUse | None:
    """What *block_type* says it does, itself or in the list; None if nothing. What
    the block it is derived from says doesn't count: this one may do more."""
    said = vars(block_type).get("person_use")
    if said is not None:
        return said
    module = block_type.__module__.removeprefix("backend.blocks.")
    if block_type.__name__ in UNAWARE.get(module, ()):
        return PersonUse.CANT_TELL
    return None


def refusal_for_a_teams_expert(block: "Block[Any, Any]") -> str | None:
    """Why an expert a team owns can't run *block*; None when it can."""
    match declared_use(type(block)):
        case PersonUse.CANT_TELL | PersonUse.NOTHING_OF_THEIRS:
            return None
        case PersonUse.THEIR_ACCOUNT:
            why = "it works with one person's own account"
        case None:
            _log_undeclared(type(block).__module__, type(block).__name__)
            why = "it doesn't say yet whether it works with one person's own account"
        case never:
            assert_never(never)
    return (
        f'An expert a team owns can\'t use the "{block.display_name}" step, because '
        f"{why}."
    )


@cache
def _log_undeclared(module: str, name: str) -> None:
    """Once for each block, so that a forgotten line shows before anybody asks."""
    logger.warning(
        "Block %s (%s) sets no `person_use`, so experts that a team owns are refused it",
        name,
        module,
    )

"""Approval modes a chat runs in.

A leaf module so callers that only need the type (the expert models and
``experts_db``) do not import the whole copilot session model with it.
"""

from typing import Literal, get_args

AutopilotMode = Literal["ask_first", "auto", "unsupervised"]
AUTOPILOT_MODES: frozenset[str] = frozenset(get_args(AutopilotMode))

DEFAULT_MODE: AutopilotMode = "auto"

# Strictest first: a chat in ``ask_first`` asks the most.
_MODES_BY_STRICTNESS: tuple[AutopilotMode, ...] = ("ask_first", "auto", "unsupervised")


def strictest_mode(*modes: AutopilotMode) -> AutopilotMode:
    return min(modes, key=_MODES_BY_STRICTNESS.index)


def kept_to_the_teams(
    teams: AutopilotMode | None, *asked: AutopilotMode | None
) -> AutopilotMode:
    """The mode a chat with a team's expert has: the one asked for, unless what
    whoever manages the team's experts set (*teams*) is stricter."""
    wanted: list[AutopilotMode] = [mode for mode in asked if mode is not None]
    return strictest_mode(teams or DEFAULT_MODE, *wanted)


def is_looser_than_the_teams(teams: AutopilotMode | None, asked: AutopilotMode) -> bool:
    return kept_to_the_teams(teams, asked) != asked

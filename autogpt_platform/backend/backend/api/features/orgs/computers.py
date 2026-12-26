"""A team organization's settings about its members' own computers.

Whether members may use them in the organization's chats, and whether Otto may
see and control their screens there. Both are kept in ``Organization.settings``
under ``membersComputers``, beside ``memory.holdBuffer``. Each reads as on until
somebody turns it off, and the screens read as off while the computers are.

Only the settings are here. What they refuse, and in which words, is in
``local_executor/organization.py``, which everything that reaches a member's
computer asks.
"""

from pydantic import BaseModel, ConfigDict

_KEY = "membersComputers"
_COMPUTERS = "allowed"
_SCREENS = "screensAllowed"


class MembersComputers(BaseModel):
    """What members may do with their own computers in the organization."""

    model_config = ConfigDict(frozen=True)

    computers: bool = True
    screens: bool = True


class OrgComputers(MembersComputers):
    """The same, with the organization's name for whom it refuses."""

    name: str


def members_computers(settings: dict) -> MembersComputers:
    """What *settings*, the organization's, say. Anything but true or nothing
    is off: a value nobody here wrote lets nobody in."""
    kept = settings.get(_KEY)
    if kept is None:
        return MembersComputers()
    if not isinstance(kept, dict):
        return MembersComputers(computers=False, screens=False)
    computers = _is_on(kept.get(_COMPUTERS))
    return MembersComputers(
        computers=computers, screens=computers and _is_on(kept.get(_SCREENS))
    )


def with_members_computers(
    settings: dict, *, computers: bool | None, screens: bool | None
) -> dict:
    """*settings* with what is given changed and everything else kept."""
    kept = _kept(settings)
    if computers is not None:
        kept[_COMPUTERS] = computers
    if screens is not None:
        kept[_SCREENS] = screens
    return {**settings, _KEY: kept}


def _is_on(value: object) -> bool:
    # Not ``in (None, True)``, which a 1 is in as well.
    return value is None or value is True


def _kept(settings: dict) -> dict:
    kept = settings.get(_KEY)
    return dict(kept) if isinstance(kept, dict) else {}

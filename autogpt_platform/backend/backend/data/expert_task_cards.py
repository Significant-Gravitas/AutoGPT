"""Which of a task's approval links hold a waiting card: read the same way
by Home, Otto's task email and level 1 of the keeper. Pure functions over
links already read; the links' storage is ``expert_task_links``."""

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from backend.data.expert_task_models import ExpertTaskLink


class WaitingCard(BaseModel):
    """An approval card still waiting, as the links that hold it read it."""

    payload: Any = None
    parked_at: datetime | None = None
    """When the card was parked: its review row was written."""


def card_links(
    links: Iterable[ExpertTaskLink], cards: Mapping[str, WaitingCard]
) -> list[ExpertTaskLink]:
    """The links of *links* that wait on a card, one per card: *cards* holds
    each WAITING card by review id. A card that names no call (an MCP
    tool's) is held by every link of its review id: the same call proposed
    again while it waits returns the same card, and each proposal is linked
    on its own. It is one card all the same, so it counts once, by its first
    link made since it was parked (a link made before is an earlier park's,
    answered), else its first. Home, the email and level 1 all count cards
    this way."""
    held: dict[str, list[ExpertTaskLink]] = {}
    for link in links:
        card = cards.get(link.ref_id)
        if card is not None and waits_on_card(link, card.payload):
            held.setdefault(link.ref_id, []).append(link)
    return [_first_since(found, cards[ref].parked_at) for ref, found in held.items()]


def waits_on_card(link: ExpertTaskLink, payload: Any) -> bool:
    """Whether *link* still waits on the WAITING card stored under its review
    id, whose payload is *payload*: the link has no answer yet, and the card
    was parked for the link's call. Home, the email and level 1 all read a
    card as waiting this way."""
    if link.state not in (None, "waiting"):
        return False
    return holds_call(link, link.ref_id, call_of(payload))


def holds_call(link: ExpertTaskLink, review_id: str, tool_call_id: str) -> bool:
    """Whether *link* is the approval of this review and parked call. Review
    ids repeat across parks, so a link or an answer that names a call holds
    only that call; one that names none (an older row) holds the review."""
    if link.kind != "approval" or link.ref_id != review_id:
        return False
    return not (
        link.tool_call_id and tool_call_id and link.tool_call_id != tool_call_id
    )


def call_of(payload: Any) -> str:
    """The parked call a card's payload names; "" when it names none."""
    call_id = payload.get("tool_call_id") if isinstance(payload, dict) else None
    return call_id if isinstance(call_id, str) else ""


def _first_since(
    links: list[ExpertTaskLink], parked_at: datetime | None
) -> ExpertTaskLink:
    since = [link for link in links if parked_at and link.created_at >= parked_at]
    return min(since or links, key=lambda link: link.created_at)

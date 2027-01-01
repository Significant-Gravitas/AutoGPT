"""Where the last check ended, as a text the workflow saves for its next run.

The time of the newest item alone would lose some: several can share a second, and Meta
can show one after a newer one. So a check reads again from a little before the last
item it returned, and the checkpoint names the ones returned since then.
"""

from collections.abc import Collection
from datetime import timedelta
from time import time
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from ._api import ApiModel

# How much later than a newer item Meta may show one.
LOOK_BACK = int(timedelta(minutes=10).total_seconds())

Record = TypeVar("Record", bound=BaseModel)


class Checkpoint(ApiModel):
    # The list it is for: read with another one, it would skip items.
    about: str
    # Times are Unix seconds, which is how finely Meta gives them.
    since: int
    # The IDs that were already returned, and their times.
    seen: dict[str, int] = {}

    def is_new(self, item_id: str, at: int) -> bool:
        return at >= self.since and item_id not in self.seen


class NewItem(ApiModel, Generic[Record]):
    """`at` places it among the others. `covers` has the IDs and times of all that
    counts as returned with it."""

    id: str
    at: int
    record: Record
    covers: dict[str, int]


class Batch(ApiModel, Generic[Record]):
    records: list[Record]
    checkpoint: str
    has_more: bool


def read_checkpoint(text: str, about: str, first_check_hours: int) -> Checkpoint:
    if not text.strip():
        return Checkpoint(about=about, since=int(time()) - first_check_hours * 3600)
    try:
        checkpoint = Checkpoint.model_validate_json(text)
    except ValidationError:
        raise ValueError(
            "This is not a checkpoint. Use the `checkpoint` output of the last check "
            "exactly as it was, or leave it empty to start again."
        ) from None
    if checkpoint.about != about:
        raise ValueError(
            "This checkpoint is from another list, such as another Page, form or "
            "post. Leave it empty to start here."
        )
    return checkpoint


def next_batch(
    checkpoint: Checkpoint,
    items: list[NewItem[Record]],
    handled_ids: Collection[str],
    limit: int,
) -> Batch[Record]:
    """The oldest `limit` items, and a checkpoint that ends with them. What did not
    fit is newer, so the next check still finds it."""
    handled = {item_id.strip() for item_id in handled_ids}
    fresh = [item for item in items if item.id not in handled]
    fresh.sort(key=lambda item: (item.at, item.id))
    returned = fresh[:limit]
    since = max([checkpoint.since, *(item.at - LOOK_BACK for item in returned)])
    seen = dict(checkpoint.seen)
    for item in (*returned, *(item for item in items if item.id in handled)):
        seen |= item.covers
    after = Checkpoint(
        about=checkpoint.about,
        since=since,
        seen={item_id: at for item_id, at in seen.items() if at >= since},
    )
    return Batch(
        records=[item.record for item in returned],
        checkpoint=after.model_dump_json(),
        has_more=len(fresh) > limit,
    )

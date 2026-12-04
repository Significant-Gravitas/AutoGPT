"""Which roster templates a user may see.

A template is visible to a user when it is not a draft, or the staff flag
(``Flag.EXPERT_DRAFTS``) is on for them, and when it names no access flag, or
that PostHog flag is on for them. A signed-out caller sees no hidden template.

Only this module and the seed spell out a query for template rows, and only
the modules ``backend/util/architecture_expert_templates_test.py`` lists read
them unfiltered, so no surface can show a draft by reading the table itself.
"""

import asyncio
from collections.abc import Sequence

import prisma.types

from backend.api.features.experts.models import Expert
from backend.util.feature_flag import Flag, is_flag_key_enabled

# Every unarchived template, hidden ones included.
TEMPLATE_ROWS: prisma.types.ExpertWhereInput = {"isTemplate": True, "isArchived": False}

_STAFF = Flag.EXPERT_DRAFTS.value


async def visible_templates(
    templates: Sequence[Expert], user_id: str | None
) -> list[Expert]:
    """*templates* without the ones *user_id* may not see, in order."""
    on = await _flags_on(user_id, [(t.is_draft, t.access_flag) for t in templates])
    return [t for t in templates if _shown(t.is_draft, t.access_flag, on)]


async def template_visible(
    is_draft: bool, access_flag: str | None, user_id: str | None
) -> bool:
    on = await _flags_on(user_id, [(is_draft, access_flag)])
    return _shown(is_draft, access_flag, on)


async def _flags_on(
    user_id: str | None, gates: list[tuple[bool, str | None]]
) -> set[str]:
    """The flags among those *gates* need that are on for *user_id*.

    Each flag is read once and all of them at once, and only for a gated
    template, so an ungated roster reads none. A non-boolean or failed read
    is off, and a signed-out caller has every flag off.
    """
    needed = sorted(
        {_STAFF for is_draft, _ in gates if is_draft}
        | {flag for _, flag in gates if flag}
    )
    if user_id is None or not needed:
        return set()
    values = await asyncio.gather(
        *(is_flag_key_enabled(flag, user_id) for flag in needed)
    )
    return {flag for flag, on in zip(needed, values) if on}


def _shown(is_draft: bool, access_flag: str | None, on: set[str]) -> bool:
    return (not is_draft or _STAFF in on) and (not access_flag or access_flag in on)

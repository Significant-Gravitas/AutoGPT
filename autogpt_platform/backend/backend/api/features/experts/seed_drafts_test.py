"""The seed writes who may see each template, and lets a draft ship without a
workflow nobody has listed yet."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

import prisma.models
import pytest

from backend.api.features.experts import seed
from backend.api.features.experts.roster_types import RosterEntry


def _entry(key: str, preloads: list[str], **gates: object) -> RosterEntry:
    return cast(
        RosterEntry,
        {
            "key": key,
            "name": key.title(),
            "role": "Marketing",
            "job_title": "Marketing Generalist",
            "tagline": "Does all of marketing.",
            "avatar_url": None,
            "bio": "A generalist marketer.",
            "bundled_skills": [],
            "categories": ["marketing"],
            "identity": "You are a generalist marketer.",
            "voice_preferences": "",
            "voice_samples": [],
            "boundaries": "",
            "day_one": [],
            "preloads": [{"slug": slug, "cron": None} for slug in preloads],
            "routines": [],
            **gates,
        },
    )


@pytest.mark.parametrize("previous", [None, SimpleNamespace(id="template-1")])
async def test_every_publish_writes_who_may_see_the_template(previous):
    db = SimpleNamespace(create=AsyncMock(), update=AsyncMock())
    with patch.object(prisma.models.Expert, "prisma", return_value=db):
        await seed._upsert_template(
            _entry("dana", [], is_draft=True, access_flag="beta"), previous
        )
        await seed._upsert_template(_entry("dana", []), previous)

    write = db.create if previous is None else db.update
    drafted, launched = (call.kwargs["data"] for call in write.await_args_list)
    assert (drafted["isDraft"], drafted["accessFlag"]) == (True, "beta")
    assert (launched["isDraft"], launched["accessFlag"]) == (False, None)


async def test_a_draft_ships_without_a_workflow_nobody_has_listed():
    roster = [
        _entry("dana", ["unlisted-flow"], is_draft=True),
        _entry("max", ["listed-flow"]),
    ]
    resolve = AsyncMock(
        side_effect=lambda slug: "version-1" if slug == "listed-flow" else None
    )

    with patch.object(seed, "_resolve_active_version_id", resolve):
        resolved = await seed._resolve_roster_preloads(roster)

    assert resolved == {"listed-flow": "version-1"}


async def test_a_live_expert_still_needs_every_workflow_listed():
    roster = [
        _entry("dana", ["unlisted-flow"], is_draft=True),
        _entry("max", ["unlisted-flow"]),
    ]

    with (
        patch.object(seed, "_resolve_active_version_id", AsyncMock(return_value=None)),
        pytest.raises(RuntimeError, match="unlisted-flow"),
    ):
        await seed._resolve_roster_preloads(roster)

"""The skills an expert created in an area starts with.

Nobody curates a set per area: an area's starter skills are the marketplace
skills filed under it that people install most, and General, which no skill
is filed under, takes the most installed of all. The create screen lists them
(``GET /experts/starter-skills``) and the create call attaches them.
"""

import asyncio
from typing import get_args

from fastapi import APIRouter
from pydantic import BaseModel

from backend.api.features.experts.avatar_generation import GenerationCategory
from backend.api.features.experts.models import RaiseAttachment
from backend.api.features.store import skill_db
from backend.api.features.store.skill_model import MarketplaceSkill
from backend.util.cache import cached

# Few enough to read on a phone before tapping Create, and to leave a new
# expert room for the skills it is given later.
STARTER_SKILL_COUNT = 4
AREAS: tuple[GenerationCategory, ...] = get_args(GenerationCategory)
_LIST_TTL_SECONDS = 300

router = APIRouter()


class AreaStarterSkills(BaseModel):
    category: GenerationCategory
    skills: list[MarketplaceSkill]


@router.get("/starter-skills", operation_id="list_expert_starter_skills")
async def list_starter_skills() -> list[AreaStarterSkills]:
    """Each area an expert can be created in, with the skills it starts with."""
    return await all_starter_skills()


# Only the listing is cached. A create reads its area afresh, so it never
# attaches a skill that was taken down a minute ago.
@cached(ttl_seconds=_LIST_TTL_SECONDS, maxsize=1)
async def all_starter_skills() -> list[AreaStarterSkills]:
    per_area = await asyncio.gather(*(starter_skills(area) for area in AREAS))
    return [
        AreaStarterSkills(category=area, skills=skills)
        for area, skills in zip(AREAS, per_area)
    ]


async def starter_skills(category: GenerationCategory) -> list[MarketplaceSkill]:
    return await skill_db.get_most_installed_skills(
        category=None if category == "general" else category,
        limit=STARTER_SKILL_COUNT,
    )


def as_attachments(skills: list[MarketplaceSkill]) -> list[RaiseAttachment]:
    return [
        RaiseAttachment(kind="skill", source="marketplace", id=skill.slug)
        for skill in skills
    ]


def stored_categories(category: GenerationCategory | None) -> list[str]:
    """What goes on ``Expert.categories``: General is the lack of an area."""
    return [category] if category and category != "general" else []

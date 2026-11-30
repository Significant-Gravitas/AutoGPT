from collections.abc import Iterator
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock

from backend.api.features.experts import starter_skills
from backend.api.features.store.skill_model import MarketplaceSkill

app = fastapi.FastAPI()
app.include_router(starter_skills.router, prefix="/experts")
client = fastapi.testclient.TestClient(app)


def _skill(slug: str) -> MarketplaceSkill:
    return MarketplaceSkill(
        slug=slug,
        name=slug,
        title=slug.replace("-", " ").title(),
        description=f"{slug} description",
        categories=[],
        required_providers=[],
        install_count=0,
    )


@pytest.fixture
def most_installed(mocker: pytest_mock.MockerFixture) -> Iterator[AsyncMock]:
    async def by_area(*, category: str | None, limit: int) -> list[MarketplaceSkill]:
        return [_skill(f"{category or 'any'}-skill")]

    # The listing is cached, and no other test may read this one's answer.
    starter_skills.all_starter_skills.cache_clear()
    yield mocker.patch.object(
        starter_skills.skill_db,
        "get_most_installed_skills",
        new_callable=AsyncMock,
        side_effect=by_area,
    )
    starter_skills.all_starter_skills.cache_clear()


def test_every_area_is_listed_with_its_own_skills(most_installed: AsyncMock) -> None:
    response = client.get("/experts/starter-skills")

    assert response.status_code == 200
    by_area = {
        area["category"]: [skill["slug"] for skill in area["skills"]]
        for area in response.json()
    }
    assert set(by_area) == set(starter_skills.AREAS)
    assert by_area["finance"] == ["finance-skill"]
    # No skill is filed under General, so it takes the most installed of all.
    assert by_area["general"] == ["any-skill"]


@pytest.mark.asyncio
async def test_an_area_asks_for_a_handful_of_its_most_installed(
    most_installed: AsyncMock,
) -> None:
    await starter_skills.starter_skills("marketing")

    most_installed.assert_awaited_once_with(
        category="marketing", limit=starter_skills.STARTER_SKILL_COUNT
    )


def test_starter_skills_attach_as_marketplace_skills() -> None:
    [attachment] = starter_skills.as_attachments([_skill("ad-copy")])

    assert (attachment.kind, attachment.source, attachment.id) == (
        "skill",
        "marketplace",
        "ad-copy",
    )


@pytest.mark.parametrize(
    ("category", "stored"),
    [("finance", ["finance"]), ("general", []), (None, [])],
)
def test_general_is_stored_as_no_area(category, stored: list[str]) -> None:
    assert starter_skills.stored_categories(category) == stored

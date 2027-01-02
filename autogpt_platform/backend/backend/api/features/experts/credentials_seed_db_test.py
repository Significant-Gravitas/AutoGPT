"""Which credentials an expert may use, against a real database: the ones its
workflows need, from the organization it works in and no other."""

import uuid
from typing import Any

import prisma.models
import pytest
from pydantic import SecretStr

from backend.api.features.experts.credentials import (
    expert_allowed_credential_ids,
    seeded_expert_credential_ids,
    settle_credential_seed,
)
from backend.api.features.orgs import db as orgs_db
from backend.blocks.exa.search import ExaSearchBlock
from backend.blocks.google import sheets
from backend.blocks.tavily.search import TavilySearchBlock
from backend.data.graph import Graph, Node, create_graph
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.data.user import get_or_create_user, set_user_credentials
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_an_expert_is_seeded_from_its_own_organization_only(
    server: SpinTestServer,
):
    user_id = await _user()
    personal, _ = await orgs_db.get_user_default_team(user_id)
    assert personal is not None
    companies = [
        (await orgs_db.create_org("Seed org", f"seed-{uuid.uuid4()}", user_id)).id
        for _ in range(2)
    ]
    places = (personal, *companies)
    keys = {place: await _store_keys(user_id, place) for place in places}
    experts = {place: await _expert(user_id, place) for place in places}
    for place, expert_id in experts.items():
        await _install(user_id, place, expert_id, TavilySearchBlock().id)

    # The first expert made is read last, and the others are still pending while
    # each one is read, so a lookup that isn't tied to the expert shows.
    for place in reversed(places):
        expert_id = experts[place]
        assert await seeded_expert_credential_ids(user_id, expert_id) is None
        # The first read seeds the list and the next one finds it seeded.
        for _ in range(2):
            allowed = await expert_allowed_credential_ids(user_id, expert_id)
            assert allowed == [keys[place]["tavily"]]
        assert await seeded_expert_credential_ids(user_id, expert_id) == allowed


async def test_a_workflow_installed_after_the_seed_is_settled_grants_nothing(
    server: SpinTestServer,
):
    user_id = await _user()
    company = (
        await orgs_db.create_org("Settled org", f"settled-{uuid.uuid4()}", user_id)
    ).id
    keys = await _store_keys(user_id, company)
    expert_id = await _expert(user_id, company)
    await _install(user_id, company, expert_id, TavilySearchBlock().id)

    await settle_credential_seed(user_id, expert_id)
    await _install(user_id, company, expert_id, ExaSearchBlock().id)

    assert await expert_allowed_credential_ids(user_id, expert_id) == [keys["tavily"]]


async def test_a_login_picked_with_a_file_counts_only_in_the_experts_organization(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    # The block is off where no Google app is set up, as in CI.
    monkeypatch.setattr(sheets, "GOOGLE_SHEETS_DISABLED", False)
    user_id = await _user()
    personal, _ = await orgs_db.get_user_default_team(user_id)
    assert personal is not None
    companies = [
        (await orgs_db.create_org("Picker org", f"picker-{uuid.uuid4()}", user_id)).id
        for _ in range(2)
    ]
    places = (personal, *companies)
    logins = {place: await _store_google_login(user_id, place) for place in places}
    experts = {place: await _expert(user_id, place) for place in places}
    # Every expert's workflows name a file picked with each of the logins.
    for place, expert_id in experts.items():
        for login in logins.values():
            await _install(
                user_id,
                place,
                expert_id,
                sheets.GoogleSheetsReadBlock().id,
                {
                    "spreadsheet": {
                        "_credentials_id": login,
                        "id": "sheet",
                        "name": "Sheet",
                    },
                    "range": "A1:B2",
                },
            )

    for place in reversed(places):
        allowed = await expert_allowed_credential_ids(user_id, experts[place])
        assert allowed == [logins[place]]


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"seed-{uuid.uuid4().hex}@example.com"}
    )
    return user.id


async def _store_keys(user_id: str, organization_id: str) -> dict[str, str]:
    """Store a Tavily and an Exa key there; the id of each by provider."""
    keys = [
        APIKeyCredentials(provider=provider, api_key=SecretStr("key"), title=provider)
        for provider in ("tavily", "exa")
    ]
    await set_user_credentials(user_id, list(keys), organization_id)
    return {key.provider: key.id for key in keys}


async def _store_google_login(user_id: str, organization_id: str) -> str:
    login = OAuth2Credentials(
        provider="google",
        access_token=SecretStr("token"),
        scopes=["https://www.googleapis.com/auth/drive.file"],
        title="Google",
    )
    await set_user_credentials(user_id, [login], organization_id)
    return login.id


async def _expert(user_id: str, organization_id: str) -> str:
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "organizationId": organization_id,
            "name": "Scout",
            "role": "Research",
            "identity": "You are Scout.",
        }
    )
    return expert.id


async def _install(
    user_id: str,
    organization_id: str,
    expert_id: str,
    block_id: str,
    input_default: dict[str, Any] | None = None,
) -> None:
    graph = await create_graph(
        Graph(
            name="Search",
            description="",
            nodes=[
                Node(
                    block_id=block_id, input_default=input_default or {"query": "news"}
                )
            ],
        ),
        user_id,
        organization_id=organization_id,
    )
    library_agent = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": organization_id,
        }
    )
    await prisma.models.ExpertWorkflow.prisma().create(
        data={"expertId": expert_id, "libraryAgentId": library_agent.id}
    )
